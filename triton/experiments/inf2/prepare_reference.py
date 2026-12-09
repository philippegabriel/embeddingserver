"""Freeze CPU vectors for representative short texts and exact bucket boundaries."""

import argparse
import json
from pathlib import Path
from typing import TypedDict, cast

import torch
from sentence_transformers import SentenceTransformer
from tokenizers import Tokenizer

from compile_probe import SNAPSHOT
from validate_serving import Reference


class ShortReference(TypedDict):
    texts: list[str]


def boundary_text(tokenizer: Tokenizer, length: int) -> str:
    """Create an exact-length stress input; this is not a representative podcast."""
    prefix = 'title: none | text:'
    base = len(tokenizer.encode(prefix).ids)
    text = prefix + ' histoire' * (length - base)
    if len(tokenizer.encode(text).ids) != length:
        raise AssertionError('Boundary fixture no longer tokenizes to the requested length')
    return text


def main() -> None:
    """Encode frozen real short texts and synthetic length boundaries on CPU only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--short-reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    torch.set_num_threads(4)
    short = cast(ShortReference, json.loads(arguments.short_reference.read_text()))['texts']
    tokenizer = Tokenizer.from_file(str(SNAPSHOT / 'tokenizer.json'))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    texts = short + [boundary_text(tokenizer, length) for length in (383, 384, 385, 512, 949, 1024)]
    model = SentenceTransformer(str(SNAPSHOT), local_files_only=True, device='cpu',
        config_kwargs={'vision_config': None, 'audio_config': None},
        model_kwargs={'dtype': torch.float32, 'attn_implementation': 'eager'})
    vectors = model.encode(texts, prompt='', batch_size=4, truncate_dim=256,
        normalize_embeddings=True, show_progress_bar=False)
    result: Reference = {'texts': texts, 'vectors': vectors.tolist(),
        'tokens': [len(value.ids) for value in tokenizer.encode_batch(texts)],
        'short_count': len(short), 'overlength': boundary_text(tokenizer, 1025)}
    arguments.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'tokens': result['tokens'], 'short_count': len(short)}), flush=True)


if __name__ == '__main__':
    main()
