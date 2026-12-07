"""Offline CPU inference, independent of HTTP and pipeline state."""

import importlib
import logging
from pathlib import Path
from typing import Protocol, TypedDict, cast

from embeddingserver.settings import Settings


class EncodedBatch(TypedDict):
    vectors: list[list[float]]
    prompt_tokens: int


class InputTooLong(ValueError):
    """A caller supplied text exceeding the configured model token limit."""


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> EncodedBatch:
        """Encode already formatted texts without prefixing or truncating them."""
        ...


def cached_snapshot(settings: Settings) -> Path:
    """Locate the pinned local Hub revision; never download or mutate the cache."""
    configuration = settings.model
    repository = settings.cache / ('models--' + configuration.model_id.replace('/', '--'))
    snapshot = repository / 'snapshots' / configuration.revision
    if not snapshot.is_dir() or not snapshot.resolve().is_relative_to(repository.resolve()):
        raise ValueError(f'Model is not cached. Run hf download {configuration.model_id} '
                         f'--revision {configuration.revision}')
    required = ('config.json', 'tokenizer.json', 'modules.json')
    if not all((snapshot / name).is_file() for name in required):
        raise ValueError('Model snapshot is incomplete; run hf download again')
    if not ((snapshot / 'model.safetensors').is_file() or
            (snapshot / 'model.safetensors.index.json').is_file()):
        raise ValueError('Model snapshot is missing safetensors weights')
    return snapshot


class SentenceEncoder:
    """Load one text encoder in FP32 on CPU for the lifetime of the process."""

    def __init__(self, settings: Settings) -> None:
        snapshot = cached_snapshot(settings)
        torch = importlib.import_module('torch')
        sentence = importlib.import_module('sentence_transformers')
        torch.set_num_threads(settings.threads)
        torch.set_num_interop_threads(1)
        config_kwargs = ({'vision_config': None, 'audio_config': None}
                         if settings.model.model_id == 'google/embeddinggemma-2' else {})
        logging.getLogger(__name__).info('Loading %s on CPU, revision %s',
            settings.model.model_id, settings.model.revision)
        self.model = sentence.SentenceTransformer(str(snapshot), device='cpu',
            local_files_only=True, config_kwargs=config_kwargs,
            model_kwargs={'dtype': torch.float32})
        self.model.max_seq_length = settings.model.max_tokens
        self.settings = settings

    def validate_inputs(self, texts: list[str]) -> list[int]:
        """Reject overlength texts and return their token counts without truncation."""
        token_ids = self.model.tokenizer(texts, truncation=False)['input_ids']
        lengths = [len(tokens) for tokens in token_ids]
        for index, length in enumerate(lengths):
            if length > self.settings.model.max_tokens:
                raise InputTooLong(f'input[{index}] has {length} tokens; '
                                  f'the limit is {self.settings.model.max_tokens}')
        return lengths

    def encode(self, texts: list[str]) -> EncodedBatch:
        """Check every input before inference; return normalized truncated vectors."""
        lengths = self.validate_inputs(texts)
        vectors = self.model.encode(texts, batch_size=self.settings.batch_size,
            prompt='', truncate_dim=self.settings.model.dimensions,
            normalize_embeddings=True, show_progress_bar=False)
        return {'vectors': cast(list[list[float]], vectors.tolist()),
                'prompt_tokens': sum(lengths)}


def load_encoder(settings: Settings) -> Encoder:
    """Construct the CPU encoder only during application startup."""
    return SentenceEncoder(settings)
