"""Validate independent compiler outputs and assemble the serving image payload."""

import argparse
import json
from pathlib import Path
import shutil
from typing import TypedDict, cast

from embeddingserver.settings import load_settings
from embeddingserver_triton.inf2 import BATCH_SIZE, DIMENSIONS, SEQUENCE_LENGTHS, CompilationMetadata


class CompilerResult(TypedDict):
    revision: str
    batch_size: int
    sequence_length: int
    dimensions: int
    dtype: str
    compiler_args: list[str]
    artifact_bytes: int
    status: str


class AssembledMetadata(CompilationMetadata):
    compilations: dict[str, CompilerResult]


def assemble(source: Path, destination: Path) -> None:
    """Reject mismatched shapes, revisions or flags before copying two model files."""
    profile = load_settings().model.model_copy(update={'max_tokens': max(SEQUENCE_LENGTHS)})
    destination.mkdir(parents=True, exist_ok=True)
    results: dict[str, CompilerResult] = {}
    for length in SEQUENCE_LENGTHS:
        directory = source / str(length)
        result = cast(CompilerResult, json.loads((directory / 'compilation-result.json').read_text()))
        artifact = directory / 'model.pt'
        arguments = ['--auto-cast', 'none', '--target', 'inf2',
                     '--model-type', 'transformer', '--optlevel', '2']
        if (result['revision'] != profile.revision or result['batch_size'] != BATCH_SIZE
                or result['sequence_length'] != length or result['compiler_args'] != arguments
                or result['dimensions'] != profile.dimensions or result['dtype'] != profile.precision
                or result['status'] != 'torchscript_saved_not_hardware_validated'
                or artifact.stat().st_size != result['artifact_bytes']):
            raise ValueError(f'Incompatible standalone compiler output: {length}')
        results[str(length)] = result
    for filename in ('tokenizer.json', 'tokenizer_config.json'):
        files = [source / str(length) / 'tokenizer' / filename for length in SEQUENCE_LENGTHS]
        if files[0].read_bytes() != files[1].read_bytes():
            raise ValueError(f'Compiled models use different tokenizers: {filename}')
    for length in SEQUENCE_LENGTHS:
        shutil.copyfile(source / str(length) / 'model.pt', destination / f'model-{length}.pt')
    shutil.copytree(source / '384/tokenizer', destination / 'tokenizer', dirs_exist_ok=True)
    metadata: AssembledMetadata = {'revision': profile.revision, 'batch_size': BATCH_SIZE,
        'sequence_lengths': SEQUENCE_LENGTHS, 'bucketing': 'independent',
        'dimensions': DIMENSIONS, 'dtype': profile.precision,
        'status': 'torchscript_saved_not_hardware_validated', 'compilations': results}
    (destination / 'compilation-result.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (destination / 'profile.json').write_text(profile.model_dump_json(indent=2) + '\n')


def main() -> None:
    """Assemble artifacts downloaded from the current workflow's two compile jobs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    assemble(args.source, args.destination)


if __name__ == '__main__':
    main()
