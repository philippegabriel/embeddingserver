# Python changes

After every set of edits to Python files, run from the project root:

```bash
uv run --locked --group test pyright
```

Resolve reported errors before declaring the work complete. If the check cannot
run, report the blocker and do not claim type checking passed.

Use `TypedDict` for dictionaries with known fields and the `type` keyword for
other type aliases. Annotate new or modified functions. Write comments and
docstrings in English. Keep code simple and explicit.

Use `uv sync --locked --group test` for API tests and type checking. Add
`--group model` only when running real inference; API contract tests must not
require model downloads, PyTorch or a GPU. Use `uv run --locked --group test
python -m unittest discover -s tests` for shared tests. Also run the same
command with `-s cpu/tests` and `-s triton/tests` for each server.

Keep serving code, deployment files and tests under `cpu/` or `triton/`. Only
shared model loading and configuration belong under `src/embeddingserver/`.
Use one root uv project and lockfile; Hatchling packages the three source roots.

# Service boundaries

This server only performs embedding inference. It must not depend on RadioFrance,
Airflow, PostgreSQL or pipeline state. Inputs are already formatted; do not add
query/document prefixes. Preserve the existing HTTP prototype for comparison. The separately deployed
Triton prototype uses NVIDIA's inference protocol; document both contracts. Container/process lifecycle is managed outside the API.
