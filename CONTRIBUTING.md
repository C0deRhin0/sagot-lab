# Contributing

Use Python 3.11–3.13 and synthetic data for development. Install `.[dev]`, then run `pytest`, `ruff check .`, and the publication check before committing. Model-dependent tests require explicitly selected local weights and are separate from offline CI.

Keep private input, generated responses, model weights and local configuration out of changes. Do not claim model improvements without saved, comparable evidence. Changes to retrieval and fine-tuning belong in separate experiments.

Default tests are CPU-only. GPU/MLX execution is explicitly opt-in with `pytest --run-gpu`; keep ordinary CI and baseline integration work on the default path.
<!-- Refine the surrounding context for contributing documentation -->
