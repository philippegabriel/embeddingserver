# Inf2 tokenizer and TorchScript packaging — P50, 9 December 2026

## Result

The P50 successfully cross-compiled and saved an Inf2 TorchScript model without
Neuron hardware. This completes the local tokenizer/parity and artifact-packaging
experiment. It does not validate execution on Inf2 or Triton serving.

- Model: `google/embeddinggemma-2`, revision
  `914f7f89142e33e77833254d9c9b90c3cef7303b`.
- Fixed shape: batch 4, sequence length 384; output shape 4 x 256.
- Text-only FP32 computation, `--auto-cast none --target inf2`.
- Existing SentenceTransformers pooling, first-256 selection and L2 normalization
  are included in the compiled computation.
- CPU wrapper/reference maximum coordinate difference: 1.4901161193847656e-7.
- Compilation plus TorchScript saving: 199.385 seconds.
- Saved artifact: `embedding-inf2-b4-s384.pt`, 564,141,352 bytes (538.01 MiB).
- Compiler container: four CPUs, 16 GiB memory limit, no additional swap,
  networking disabled, no GPU or Neuron devices mapped. It exited successfully.
  The limit is not a measured minimum or total peak-memory figure.

## Tokenizer validation

The standalone `tokenizers` package (0.23.3) loaded the pinned `tokenizer.json`.
It produced identical token IDs and attention masks to Transformers for 48
comparisons: 12 inputs, lengths 64/384, special tokens enabled/disabled.
Inputs cover empty strings, French accents, combining characters, non-Latin text,
emoji, whitespace, explicit special tokens, document/query formatting and long
text requiring truncation. Padding uses the pinned pad token/ID and right padding.

A separate Python process loaded and used the saved tokenizer with neither
`transformers` nor `sentence_transformers` imported. Those packages were still
installed in the compiler image; an image that excludes them has not yet been
built. Matching this test set does not prove every possible input is equivalent.
The reference test deliberately exercises truncation; production long-input
handling remains to be decided and must not silently discard content.

## Software and artifact checks

- PyTorch 2.9.1+cpu.
- torch-neuronx 2.9.0.2.15.32035+de43f57c.
- neuronx-cc 2.26.6360.0+6f180f47.
- Transformers 5.20.2; SentenceTransformers 6.1.0.
- `torch_neuronx.trace(..., cpu_backend=True)`, followed by `.save(...)`.
- Archive inspection confirms TorchScript code, data and constants entries,
  including the Neuron wrapper. This is a structural check, not hardware loading
  or inference validation.
- Required project-root `uv run --locked --group test pyright`: passed.
- Explicit Pyright check of the experiment using compiler-library types: passed.

Pyright ran in the compiler container because the P50 had no host `uv`. Its
lightweight project virtual environment does not contain model dependencies, so
checking the experiment required a separate configuration pointing to the
compiler image's installed libraries. An initial Node launch needed `libatomic1`;
that userspace library was added to the test image. Both final checks report zero
errors. Existing application Python source and dependency locks were unchanged.

## Files and remaining work

Source on P50: `triton/experiments/inf2/compile_probe.py` and `Dockerfile`.
Evidence on P50: `triton/benchmarks/inf2-p50-20261209/`, including tokenizer,
compilation and container-state records, logs, CPU reference vectors and the
compiled artifact. Tokenizer files are in its `tokenizer/` directory.
The compiler Dockerfile currently uses a separately downloaded public
`neuron-runtime.deb` in its build context; that package and the generated model
are build artifacts, not source files to commit.

Next: package the tokenizer and compiled TorchScript into a Triton Python-backend
serving image with PyTorch/torch-neuronx and the Neuron runtime, following NVIDIA's
Inf2 integration. Then validate numerical agreement, input routing, partial
batches and throughput on Inf2. Fixed shape 4 x 384 is an experiment, not the full
server input contract. No AWS instance was launched, runtime image published,
workflow added, or commit made. The completed compiler container was removed;
its image and output were retained on the P50.
