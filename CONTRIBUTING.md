# Contributing to Hotpath

Contributions, benchmark datasets, framework integrations, and bug reports are welcome!

## Local Development Setup

```bash
git clone https://github.com/rsd-darshan/hotpath.git
cd hotpath
pip install -e ".[dev]"
```

Optional PEFT LoRA dependencies:
```bash
pip install -e ".[lora]"
```

## Running Verification

```bash
# Lint & tests
ruff check --select F hotpath tests benchmarks examples scripts
pytest tests/ -v

# Preflight health check
python -m hotpath.cli doctor

# Reproducible benchmarks
python benchmarks/run_benchmark.py
python benchmarks/run_real_dataset_benchmark.py
python benchmarks/stress_test.py
```

## Pull Request Guidelines

- Keep specialist cartridges physically isolated and strictly compatible with `torch.load(..., weights_only=True)`.
- Include unit/integration tests in `tests/test_hotpath.py` for new endpoints, routing guardrails, or security controls.
- Never commit fabricated benchmark results — every number cited in docs must come from a reproducible script under `benchmarks/`.
