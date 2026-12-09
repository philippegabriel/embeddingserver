"""Compile one fixed sequence length at O2 without native bucket overhead."""

import argparse
import json
from pathlib import Path
import time
from typing import TypedDict

import numpy as np
import torch
import torch_neuronx

from compile_probe import OUTPUT, REVISION, load_wrapper, validate_tokenizer


class CompilationResult(TypedDict):
    revision: str
    batch_size: int
    sequence_length: int
    dimensions: int
    dtype: str
    compiler_args: list[str]
    cpu_reference_max_difference: float
    compile_seconds: float
    artifact_bytes: int
    memory_peak_bytes: int
    status: str


def main() -> None:
    """Check the CPU wrapper, trace one shape at O2, and save compilation evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-length", type=int, choices=(384, 1024), required=True)
    length = parser.parse_args().sequence_length
    OUTPUT.mkdir(exist_ok=True)
    validate_tokenizer()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    wrapper, _ = load_wrapper()
    texts = ['title: none | text: ' + 'Une émission sur la Résistance. ' * count
             for count in (1, 5, 10, 20)]
    tokens = wrapper.model.tokenizer(texts, padding='max_length', max_length=length,
        truncation=False, return_tensors='pt')
    inputs = (tokens['input_ids'], tokens['attention_mask'])
    assert inputs[0].shape == inputs[1].shape == (4, length)
    with torch.inference_mode():
        actual = wrapper(*inputs).numpy()
        expected = wrapper.model.encode(texts, prompt='', truncate_dim=256,
            normalize_embeddings=True, show_progress_bar=False)
    difference = float(np.max(np.abs(actual - expected)))
    assert difference <= 1e-5 and actual.shape == (4, 256) and np.isfinite(actual).all()
    arguments = ['--auto-cast', 'none', '--target', 'inf2',
                 '--model-type', 'transformer', '--optlevel', '2']
    print(f'CPU reference difference: {difference}; compiling standalone {length} O2', flush=True)
    started = time.monotonic()
    compiled = torch_neuronx.trace(wrapper, inputs, cpu_backend=True,
        compiler_workdir=str(OUTPUT / 'compiler'), compiler_args=arguments,
        inline_weights_to_neff=False)
    artifact = OUTPUT / 'model.pt'
    compiled.save(str(artifact))
    result: CompilationResult = {
        'revision': REVISION, 'batch_size': 4, 'sequence_length': length,
        'dimensions': 256, 'dtype': 'float32',
        'compiler_args': arguments, 'cpu_reference_max_difference': difference,
        'compile_seconds': time.monotonic() - started,
        'artifact_bytes': artifact.stat().st_size,
        'memory_peak_bytes': int(Path('/sys/fs/cgroup/memory.peak').read_text()),
        'status': 'torchscript_saved_not_hardware_validated',
    }
    (OUTPUT / 'compilation-result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
