"""Bucketed NeuronX inference behind Triton's existing text protocol."""

import importlib
import json
import os
from pathlib import Path
from typing import TypedDict, cast

from embeddingserver.engine import EncodedBatch, InputTooLong
from embeddingserver.settings import ModelConfiguration
from embeddingserver_triton.backend import TritonPythonModel as TextBackend

CORE_COUNT = 2
BATCH_SIZE = 4
SEQUENCE_LENGTHS = [384, 1024]
MAX_TOKENS = SEQUENCE_LENGTHS[-1]
DIMENSIONS = 256


class CompilationMetadata(TypedDict):
    revision: str
    batch_size: int
    sequence_lengths: list[int]
    bucketing: str
    dimensions: int
    dtype: str
    status: str


class Inf2Encoder:
    """Load a compiled model once; pad incomplete batches without truncating text."""

    def __init__(self, directory: Path, profile: ModelConfiguration) -> None:
        metadata = cast(CompilationMetadata, json.loads(
            (directory / 'compilation-result.json').read_text(encoding='utf-8')))
        if (metadata['revision'] != profile.revision or metadata['batch_size'] != BATCH_SIZE
                or metadata['sequence_lengths'] != SEQUENCE_LENGTHS
                or metadata['bucketing'] != 'independent'
                or metadata['dimensions'] != DIMENSIONS or metadata['dtype'] != 'float32'
                or profile.precision != 'float32' or profile.dimensions != DIMENSIONS
                or profile.max_tokens != MAX_TOKENS or not profile.normalized):
            raise ValueError('Compiled artifact differs from the configured Inf2 profile')
        tokenizers = importlib.import_module('tokenizers')
        self.tokenizer = tokenizers.Tokenizer.from_file(str(directory / 'tokenizer/tokenizer.json'))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        configuration = json.loads((directory / 'tokenizer/tokenizer_config.json').read_text(
            encoding='utf-8'))
        if configuration['padding_side'] != 'right':
            raise ValueError('Only right padding was validated for this compiled artifact')
        pad_id = self.tokenizer.token_to_id(configuration['pad_token'])
        if pad_id is None:
            raise ValueError('Tokenizer has no configured padding token')
        self.pad_id: int = pad_id
        self.torch = importlib.import_module('torch')
        # Register the custom Neuron TorchScript operators before loading the file.
        # This pinned NeuronX release imports distutils, removed from Python 3.12.
        importlib.import_module('setuptools')
        neuronx = importlib.import_module('torch_neuronx')
        self.torch.set_num_threads(2)
        self.models = {}
        for length in SEQUENCE_LENGTHS:
            model = self.torch.jit.load(str(directory / f'model-{length}.pt'))
            # Each independent graph has external weights. Place both replicas on
            # this worker's only visible core once, before accepting requests.
            neuronx.move_trace_to_device(model, 0)
            model.eval()
            self.models[length] = model

    def validate_inputs(self, texts: list[str]) -> list[int]:
        """Count special tokens too; reject overlength text before hardware inference."""
        lengths = [len(value.ids) for value in self.tokenizer.encode_batch(texts)]
        for index, length in enumerate(lengths):
            if length > MAX_TOKENS:
                raise InputTooLong(f'input[{index}] has {length} tokens; '
                                   f'this Inf2 image supports {MAX_TOKENS}')
        return lengths

    def encode(self, texts: list[str]) -> EncodedBatch:
        """Select a compiled shape, pad without truncation, and preserve output row order."""
        if not 1 <= len(texts) <= BATCH_SIZE:
            raise ValueError(f'Inf2 accepts 1 to {BATCH_SIZE} texts per inference batch')
        lengths = self.validate_inputs(texts)
        encoded = self.tokenizer.encode_batch(texts)
        width = next(length for length in SEQUENCE_LENGTHS if max(lengths) <= length)
        ids = [value.ids + [self.pad_id] * (width - len(value.ids)) for value in encoded]
        masks = [value.attention_mask + [0] * (width - len(value.ids)) for value in encoded]
        # Duplicate a valid row: an all-padding dummy row may produce invalid pooling.
        ids.extend([ids[-1]] * (BATCH_SIZE - len(ids)))
        masks.extend([masks[-1]] * (BATCH_SIZE - len(masks)))
        with self.torch.inference_mode():
            vectors = self.models[width](self.torch.tensor(ids, dtype=self.torch.int64),
                                 self.torch.tensor(masks, dtype=self.torch.int64))
        values = vectors.detach().cpu().numpy()[:len(texts)]
        return {'vectors': cast(list[list[float]], values.tolist()), 'prompt_tokens': sum(lengths)}


class TritonPythonModel(TextBackend):
    """Reuse request validation and response splitting with a NeuronX encoder."""

    def initialize(self, args: dict[str, str]) -> None:
        """Load one model replica on the core assigned to this Triton worker."""
        directory = Path('/opt/embeddingserver')
        profile = ModelConfiguration.model_validate_json((directory / 'profile.json').read_text(
            encoding='utf-8'))
        configuration = json.loads(args['model_config'])
        advertised = json.loads(configuration['parameters']['embedding_configuration']['string_value'])
        if advertised != profile.model_dump() or int(configuration['max_batch_size']) != BATCH_SIZE:
            raise ValueError('Triton configuration differs from the compiled Inf2 profile')
        if args.get('model_instance_kind') != 'CPU':
            raise ValueError('The Neuron Python adapter must use a KIND_CPU Triton instance')
        instance_name = args.get('model_instance_name', '')
        assignments = {f'embedding_{core}': str(core) for core in range(CORE_COUNT)}
        if instance_name not in assignments:
            raise ValueError(f'Unexpected Inf2 model instance: {instance_name!r}')
        # Each Python backend instance is a separate process. Reserve its core before loading.
        os.environ['NEURON_RT_VISIBLE_CORES'] = assignments[instance_name]
        self.pb = importlib.import_module('triton_python_backend_utils')
        self.max_batch_size = BATCH_SIZE
        self.dimensions = DIMENSIONS
        self.encoder = Inf2Encoder(directory, profile)
