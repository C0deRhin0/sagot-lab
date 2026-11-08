# SagotLab

A local experiment toolkit for adapting language-model support behavior with **QLoRA**, while retrieval supplies changeable facts. Targets **Apple M2 / 16 GB unified memory**, using MLX-LM and a separate STAIR-inspired retrieval research track. An optional Ollama integration preserves historical baseline experiments.

**Status:** completed local research pilot with mixed results. On 30 frozen, agent-reviewed questions, base + BM25 passed 13/30; QLoRA + BM25 and QLoRA + learned ToC each passed 18/30. The small B/F difference is not statistically significant. Both local comparison apps serve the selected artifacts; remaining answer failures are documented. See [the results and presentation brief](docs/PRESENTATION_BRIEF.md) and [current status](STATUS.md).

Before changing the implementation or adding training material, read [the repository agent instructions](AGENTS.md) and [the required update workflow](docs/EXPERIMENTS.md#repeatable-workflow-for-additional-training-material). They record the previous failures and the checks required before another full run.

| Mode | Generator | Retrieval |
|---|---|---|
| A | Base | Off |
| B | Base | Configured flat retrieval |
| C | Adapted | Off |
| D | Adapted | Configured flat retrieval |
| E | Base | STAIR research arm |
| F | Adapted | STAIR research arm |

## Quick start

Run from this directory. Python 3.11–3.13 is supported; development uses 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
qlora-support doctor
qlora-support prepare --raw examples/synthetic --output data/demo
qlora-support chat --config configs/demo.yaml --mode B --query 'How can I export notes?'
qlora-support evaluate --config configs/demo.yaml --output reports/experiment_runs/demo001
qlora-support serve --config configs/demo.yaml
```

Open **http://127.0.0.1:8765**. The synthetic backend needs no model download and is explicitly labeled in every answer. It verifies plumbing, not AI quality. Choose a new output directory when repeating preparation or evaluation; existing runs are never overwritten.

## Local comparison applications

Two independent local applications are available under [`apps/`](apps/README.md): a **Baseline model + simple RAG** interface and a **QLoRA model + learned STAIR retrieval** research interface. They run on separate loopback ports and use no cloud model/API. The adapted interface remains marked experimental because measured answer and retrieval failures remain.

## STAIR retrieval research

The project now includes a versioned heading/ToC index, a structural lexical control, and a separate local learned-retriever training/inference path. **The structural control is not a trained STAIR model.** Read [the research and implementation notes](docs/STAIR_RESEARCH.md) for the distinction, six-cell experiment, and runnable structured fixture commands. [Hardware profiles](docs/HARDWARE.md) cover the M2 memory budget and separate adapters.

## Real experiments

1. The current candidate uses Qwen3-4B-Instruct-2507 for both baseline and adapted generators, with the pinned artifact in `configs/models/qwen3-4b-instruct.yaml`. The controlled baseline is flat BM25 on the same corpus and runtime. Historical original-app comparisons are separate: see [the baseline integration guide](docs/BASELINE_INTEGRATION.md).
2. Follow [the data contract](docs/DATA_CONTRACT.md) and [experiment procedure](docs/EXPERIMENTS.md). A Freshdesk XML ticket export can be converted into review-gated Dataset B candidates with [the local Freshdesk importer](docs/FRESHDESK_IMPORT.md); it does not replace approved knowledge or policy inputs.
   For owner-supplied PDF/XLSX FAQ sources, use the local [ground-truth normalizer](docs/GROUND_TRUTH_NORMALIZATION.md). It preserves Tagalog/Taglish text and creates a source-linked private bundle.
3. Copy `configs/local.example.yaml` to `configs/local.yaml` and supply your reviewed local corpus, model and adapter paths. Keep the base artifact, prompt, decoding and corpus fixed across comparison arms.
4. Install `python -m pip install -e '.[train]'` on Apple Silicon. Current recipes are `configs/training/qwen-support.example.yaml` and `qwen-retriever.example.yaml`; run them through `scripts/train.py` and `scripts/train_stair.py` with reviewed gates. These launch the explicit objective in `scripts/train_mlx.py`; invoking the upstream CLI directly would bypass that objective.
5. Measure A/B before training, run the gated smoke launcher, validate adapter generation, then evaluate C/D. Separately train/validate the retrieval adapter and evaluate E/F on the same frozen benchmark.

The synthetic demo uses a lexical fixture retriever. The frozen-original integration reuses the reviewed app prompt/retrieval in an isolated worker; configure its source/corpus gates before reporting baseline comparisons. Ollama and MLX runtime differences must be recorded.

## Verified Qwen template

The pinned MLX conversion contains a thinking-style completion template. This experiment uses the matching official non-thinking Instruct template. Download its pinned `tokenizer_config.json` from the revision in `configs/models/qwen3-4b-instruct.yaml`, then prepare a separate local artifact:

```bash
python scripts/prepare_qwen_artifact.py --source models/qwen3_4b_base --upstream-config data/upstream/tokenizer_config.json --output models/qwen3_4b_instruct_verified
```

The script validates file hashes and leaves the original model intact. Training also verifies that the first supervised tokens are the supplied answer, with no template-inserted reasoning block. See [the repair audit](docs/REPAIR_AUDIT.md).

## Repository layout

```text
src/qlora_support/   preparation, local inference, ToC/STAIR retrieval, evaluation, CLI and demo
configs/            portable examples and conservative MLX smoke configuration
examples/synthetic/ fictional data, reviewed solely as integration fixtures
scripts/            training gate and publication checks
app/                integration guidance for an existing application
tests/              integrity, privacy boundaries and integration tests
docs/               data contracts and experiment protocol
```

`data/`, `models/`, `reports/`, `existing_app/`, local configs, logs and secrets are ignored. Public examples live separately from private runtime inputs. `.gitignore` does not protect files already tracked or make publishing automatically safe.

## Verification

```bash
python -m pytest  # CPU-only by default; GPU tests require --run-gpu
ruff check .
python scripts/check_publication.py
```

Publication checks need an initialized Git repository and inspect tracked/staged paths and content. No commit, push, or model upload is part of these commands.

See [security limitations](SECURITY_NOTES.md), [data card](DATA_CARD.md), [model card](MODEL_CARD.md), and [resume status](STATUS.md). Pinned direct dependencies are in `pyproject.toml`; `requirements-macos-arm64.lock` records the tested training environment. Use the lock only on the matching platform/Python version; other platforms should resolve the portable base dependencies.

## Technical references

MLX-LM applies QLoRA when LoRA training uses a quantized base; this is its MLX implementation, not a claim of bitsandbytes NF4 equivalence. See [MLX-LM fine-tuning documentation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md), [configuration example](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/examples/lora_config.yaml), and [Ollama chat API](https://docs.ollama.com/api/chat).

Model and dataset licenses remain attached to their sources. No rights to third-party weights or datasets are granted by this scaffold. The project software is available under the [MIT License](LICENSE); model and dataset licenses are separate.
<!-- Align local documentation for project documentation -->
