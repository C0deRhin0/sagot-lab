# Frozen baseline integration

This document preserves the historical original-application integration, whose answer model family was **Llama 3.2 3B Instruct**. The final controlled six-cell experiment instead uses the same Qwen3-4B-Instruct-2507 base and flat BM25 control across relevant arms; its results must not be presented as measurements of the original application. `configs/models/llama32-3b.yaml` pins the selected [MLX 4-bit counterpart](https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct-4bit). An Ollama Q4_K_M baseline and an MLX quantization are different runtime artifacts; validate tokenizer, chat template and provenance before attributing improvements solely to the adapter.

## Portable interface

Copy `configs/baseline.example.yaml` to an ignored local YAML. It configures:

- An explicit `/api/generate` backend using the baseline's system/user prompt and generation options.
- A reviewed Python source file containing `SYSTEM` and `build_prompt`, bound to a SHA-256 hash. The loader extracts just those definitions without importing the application. Treat that source as trusted code, not user input; this is not a sandbox.
- A source snapshot manifest and an isolated interpreter for original retrieval. The worker calls the original retriever rather than approximating its fusion/scoring implementation.
- A local embedding snapshot, CPU device, offline loading and a loopback-only Qdrant endpoint.
- A reviewed dedicated collection and mapping from returned filenames to approved document IDs. Unknown filenames and text absent from the approved source snapshot fail explicitly.

The private binding and original prompt never belong in public configuration. The generic integration code contains no organization-specific prompt. No existing corpus is automatically approved or indexed.

## Preserve the experiment

Record original code/dependency versions, Qdrant image/collection configuration and source hashes. The source snapshot alone does not freeze the database. Build an isolated original-style index from the same approved corpus used for structure-aware retrieval. Keep source filename mappings unambiguous.

The inspection-derived baseline uses 384-dimensional BGE-small embeddings, 800-character chunks with 150-character overlap, dense + normalized hashed term-frequency sparse search, native RRF fusion, top 10, and a rounded-score threshold of 0.2. The original code remains the authority for these settings. The sparse implementation must not be described as BM25 without evidence of matching weighting/index behavior.

The worker bypasses the application's answer cache. Offline loading, CPU embedding, subprocess initialization and non-streaming response collection differ from the original interactive route; record them in latency comparisons. Unspecified Ollama options remain unspecified instead of quietly changing seed/top-p/output limits. Capture those runtime defaults before the final controlled comparison.

A frozen original prompt can intentionally abstain whenever no context is present. Interpret no-RAG results in that light. Changing to a support-policy prompt is a separate, versioned experiment requiring all six cells to use the same prompt. It is not an unnoticed improvement to the baseline.

For matching SFT formatting:

```bash
qlora-support prepare --raw data/raw --output data/prepared/run001 --prompt-config configs/local.yaml
```

The corpus/review gate must be completed before calling the original retriever. The production config cannot run until approved inputs, model artifacts and local services are ready. The synthetic demo remains independent.

## CPU-only verification

Plain `pytest` skips hardware execution tests. `pytest --run-gpu` explicitly opts into tests that execute MLX/Metal; it is not required for baseline integration development. Metadata inspection, hash verification and prompt/transport tests require no model loading. Do not start the original app's launcher merely to inspect settings: it starts services and may install dependencies.
