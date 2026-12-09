"""Validate standalone tokenization and package a bucketed Inf2 TorchScript model."""

import argparse
import gc
import importlib.metadata
import json
from pathlib import Path
import shutil
import time
from typing import TypedDict

import numpy as np
import torch
import torch_neuronx
from sentence_transformers import SentenceTransformer
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from buckets import BATCH_SIZE, SEQUENCE_LENGTHS, get_bucket_kernel

REVISION = '914f7f89142e33e77833254d9c9b90c3cef7303b'
SNAPSHOT = Path('/models/models--google--embeddinggemma-2/snapshots') / REVISION
OUTPUT = Path('/output')


class TokenizerResult(TypedDict):
    revision: str
    cases: int
    comparisons: int
    status: str


class CompilationResult(TypedDict):
    revision: str
    batch_size: int
    sequence_lengths: list[int]
    bucketing: str
    dimensions: int
    dtype: str
    cpu_reference_max_difference: float
    compile_seconds: float
    artifact_bytes: int
    status: str
    versions: dict[str, str]


class EmbeddingWrapper(torch.nn.Module):
    """Capture pooling, dimension selection and normalization in the compiled graph."""

    def __init__(self, model: SentenceTransformer) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        features = self.model({'input_ids': input_ids, 'attention_mask': attention_mask})
        return torch.nn.functional.normalize(features['sentence_embedding'][:, :256], p=2, dim=1)


def validate_tokenizer() -> None:
    """Compare IDs and masks against Transformers for mixed lengths and special tokens."""
    reference = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    standalone = Tokenizer.from_file(str(SNAPSHOT / 'tokenizer.json'))
    samples = ['', 'Bonjour', 'général de Gaulle pendant la guerre',
        'Été, Noël, cœur, œuvre : l’histoire française.', '  espaces\t et\nretours  ',
        '日本語 العربية 😀', '<bos> texte <eos> <pad>', 'e\u0301cole et école',
        'query: recherche historique', 'title: none | text: Une description.',
        'Une phrase très longue. ' * 500, '0123456789 https://exemple.fr/test?a=1']
    comparisons = 0
    for length in (64, *SEQUENCE_LENGTHS):
        standalone.enable_truncation(max_length=length)
        standalone.enable_padding(length=length, direction='right',
            pad_id=reference.pad_token_id, pad_token=reference.pad_token)
        for special in (False, True):
            expected = reference(samples, padding='max_length', truncation=True,
                max_length=length, add_special_tokens=special)
            actual = standalone.encode_batch(samples, add_special_tokens=special)
            for index, encoding in enumerate(actual):
                if encoding.ids != expected['input_ids'][index]:
                    raise AssertionError(f'Token IDs differ: case {index}, length {length}, special={special}')
                if encoding.attention_mask != expected['attention_mask'][index]:
                    raise AssertionError(f'Attention mask differs: case {index}, length {length}, special={special}')
                comparisons += 1
    result: TokenizerResult = {'revision': REVISION, 'cases': len(samples),
        'comparisons': comparisons, 'status': 'identical_ids_and_masks'}
    (OUTPUT / 'tokenizer-result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    destination = OUTPUT / 'tokenizer'
    destination.mkdir(exist_ok=True)
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        shutil.copyfile(SNAPSHOT / name, destination / name)


def load_wrapper() -> tuple[EmbeddingWrapper, dict[torch.Tensor, int]]:
    """Build the same pinned encoder for each native Neuron compilation bucket."""
    model = SentenceTransformer(str(SNAPSHOT), local_files_only=True, device='cpu',
        config_kwargs={'vision_config': None, 'audio_config': None},
        model_kwargs={'dtype': torch.float32, 'attn_implementation': 'eager'})
    model.eval()
    return EmbeddingWrapper(model).eval(), {}


def validate_bucket_kernel(pad_id: int) -> None:
    """Check scripted shape selection, masks, boundary rejection and token preservation."""
    kernel = get_bucket_kernel()
    for length, size, index in ((1, 384, 0), (383, 384, 0), (384, 384, 0),
                                (385, 1024, 1), (1023, 1024, 1), (1024, 1024, 1)):
        ids = torch.arange(length).repeat(4, 1)
        masks = torch.ones_like(ids)
        padded, selected = kernel([ids, masks], pad_id)
        assert int(selected.item()) == index
        assert tuple(padded[0].shape) == (4, size)
        assert torch.equal(padded[0][:, :length], ids)
        assert torch.all(padded[0][:, length:] == pad_id)
        assert torch.equal(padded[1][:, :length], masks)
        assert torch.all(padded[1][:, length:] == 0)
    for shape in ((4, 0), (4, 1025), (3, 384)):
        try:
            kernel([torch.zeros(shape, dtype=torch.int64)] * 2, pad_id)
        except torch.jit.Error:
            pass
        else:
            raise AssertionError(f'Bucket kernel accepted unsupported shape {shape}')


def compile_model() -> None:
    """Cross-compile 384/1024 buckets into one native AWS model on a CPU host."""
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    wrapper, _ = load_wrapper()
    model = wrapper.model
    pad_id = model.tokenizer.pad_token_id
    validate_bucket_kernel(pad_id)
    texts = ['title: none | text: Le général de Gaulle pendant la guerre.',
        'title: Histoire | text: La Résistance et les événements de juin 1940.',
        'title: Sciences | text: Une émission sur les découvertes scientifiques.',
        'title: Archives | text: ' + 'Les témoins racontent leurs souvenirs de la guerre. ' * 20]
    examples: list[tuple[torch.Tensor, torch.Tensor]] = []
    difference = 0.0
    for length in SEQUENCE_LENGTHS:
        tokens = model.tokenizer(texts, padding='max_length', max_length=length,
            truncation=False, return_tensors='pt')
        inputs = (tokens['input_ids'], tokens['attention_mask'])
        if inputs[0].shape != (BATCH_SIZE, length):
            raise ValueError('Reference texts exceed the compilation shape')
        examples.append(inputs)
        with torch.inference_mode():
            actual = wrapper(*inputs).numpy()
            expected = model.encode(texts, prompt='', truncate_dim=256,
                normalize_embeddings=True, show_progress_bar=False)
        difference = max(difference, float(np.max(np.abs(actual - expected))))
        if difference > 1e-5 or actual.shape != (BATCH_SIZE, 256) or not np.isfinite(actual).all():
            raise AssertionError('CPU wrapper differs from the reference encoder')
    del wrapper, model
    gc.collect()
    print(f'CPU reference max difference: {difference}; compiling native buckets', flush=True)
    started = time.monotonic()
    configuration = torch_neuronx.BucketModelConfig(get_bucket_kernel,
        bucket_kernel_constant_args=(pad_id,))
    # The pinned AWS implementation uses CPU HLO tracing internally for every bucket.
    compiled = torch_neuronx.bucket_model_trace(load_wrapper, examples, configuration,
        compiler_workdir=str(OUTPUT / 'compiler'),
        compiler_args=['--auto-cast', 'none', '--target', 'inf2',
                       '--model-type', 'transformer', '--optlevel', '1'])
    artifact = OUTPUT / 'model.pt'
    compiled.save(str(artifact))
    result: CompilationResult = {'revision': REVISION, 'batch_size': BATCH_SIZE,
        'sequence_lengths': SEQUENCE_LENGTHS, 'bucketing': 'torch_neuronx.bucket_model_trace',
        'dimensions': 256, 'dtype': 'float32', 'cpu_reference_max_difference': difference,
        'compile_seconds': time.monotonic() - started,
        'artifact_bytes': artifact.stat().st_size,
        'status': 'torchscript_saved_not_hardware_validated',
        'versions': {name: importlib.metadata.version(name) for name in (
            'torch', 'torch-neuronx', 'neuronx-cc', 'transformers',
            'sentence-transformers', 'tokenizers')}}
    (OUTPUT / 'compilation-result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


def main() -> None:
    """Run tokenizer parity first; compile only when explicitly requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile', action='store_true')
    arguments = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    validate_tokenizer()
    if arguments.compile:
        compile_model()


if __name__ == '__main__':
    main()
