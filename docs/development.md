# Development

[Programmatic usage and configuration examples](../examples/localize_ufish_prior.md).

## Unit and integration tests

Requirements: Python >=3.12 and the project's development environment.

```bash
uv sync --locked --group test-cpu
uv run --locked --no-sync pytest -m "(unit or integration) and not gpu"
```

GPU integration tests require a real CUDA device:

```bash
uv sync --locked --extra gpu --extra example --group test-cpu
uv run --locked --no-sync pytest -m "(unit or integration) and gpu"
```

## Package builds

```bash
uv build
```

Native wheel builds are defined in [the CUDA workflow](../.github/workflows/gpu.yml)
and use the SDK declared in `build_support/pyproject.toml`.

## Documentation

```bash
uv sync --locked --group docs
uv run --locked --no-sync sphinx-build -b html docs docs/_build/html
```
