# Experiment protocol

## Current controlled experiment

The October repair compares the same pinned Qwen3-4B-Instruct-2507 MLX artifact across all six cells. B/D use flat BM25 with training-only query expansion; E/F use a separately trained ToC retriever. The same corpus, answer prompt, decoding and M2/16 GB host are used throughout. This is a new controlled experiment, not a reproduction of the original BGE/Qdrant application. The original-app preservation procedure below remains available for separate historical comparisons.

Development uses same-topic paraphrases and mixed-evidence training contexts. A separate 30-case final pilot and rubric were frozen before final model outputs. Record this scope explicitly: neither topic-disjoint nor independently human reviewed. The final test must not become the checkpoint-selection set.

Current Qwen recipes are `configs/training/qwen-support.example.yaml` and `qwen-retriever.example.yaml`. The gated launchers invoke `scripts/train_mlx.py`, which applies the recorded loss objective and disables remote tokenizer code. Do not bypass it with the upstream trainer and describe the result as the same experiment. Checkpoint selection requires actual answer/retrieval review, not validation loss alone.

After final capture, review every unchanged response with its output hash, rubric dimensions and reason. `scripts/summarize_review.py --responses ... --reviews ... --rubric ... --output ...` checks coverage and provenance and calculates the reviewed scores. Raw `metrics.json` files intentionally leave semantic scores null until this review. The report includes denominators and the exploratory paired B/F comparison. An overall pass cannot contradict failed applicable dimensions. Set `factual_task` explicitly in the frozen rubric to preserve factual denominators, and assign a primary `failure_type` to every unsuccessful RAG answer.

## Repeatable workflow for additional training material

The October pilot exposed preventable integration errors. Use this sequence for future updates; a completed training process is not a release gate.

1. Preserve incoming sources and create a new reviewed dataset version. Link factual targets to their sources, distinguish staff actions from chatbot capabilities, preserve regional conditions and requested languages, and include multi-turn Tagalog/Taglish cases. Group related tickets/conversations when splitting. The already inspected final pilot must not be reused as an unseen test for a new candidate.
2. Freeze the verified base artifact, official tokenizer template, ordinary assistant-only objective, decoding and evidence rendering. Use the current portable continuation configuration as a starting recipe. Keep model-family, objective and retriever experiments separate from a routine data update.
3. Run preparation and training preflight before any GPU training. Require complete answer boundaries, masked prompt/padding, sequence fit, data/model/resume hashes and an evaluation-consumable manifest. `scripts/train.py` now rejects a missing or mismatched `preparation.json` benchmark hash, including the exact handoff defect that previously appeared only after training.
4. Run a short smoke job, save its adapter, reload it in the actual inference path, and inspect raw answers. Check that the selected base/adapter identities are correct and that small training examples show learning. Then exercise a small, fixed development suite covering late delivery, regional/weekend schedules, missing/damaged items, active/inactive SIM recovery, OTP handling, explicit English and multi-turn follow-ups. Failure here returns to diagnosis rather than launching a full run.
5. Run one support-training experiment using the fixed recipe. Inspect checkpoints on development answers; training/validation loss alone never promotes a checkpoint. Record one hypothesis and one material change per experiment. Stop repeated full runs when the same failure persists without new diagnostic evidence.
6. Validate learned retrieval separately, after the plain support-plus-BM25 path is technically stable and its development quality is acceptable. New conversations do not automatically require retraining the retriever. Changed FAQ bodies/headings invalidate its corpus binding and require rebuilding addresses, reviewing labels and validating a new retriever. Keep valid-address checks separate from relevance and answer quality.
7. Declare acceptance targets before final evaluation, then evaluate the selected artifacts once on a newly frozen test and rubric. Preserve raw replies, identity hashes, security outcomes, language and completion judgments. A suggested high-reliability target is at least 90% overall passes and zero observed critical action/credential violations; this is a project target, not a result or universal standard. The current 60% pilot does not meet that target. Candidate applications may remain explicitly experimental for testing.
8. Exercise the same artifacts through the actual HTTP and browser paths, including conversation history. Promote a stable application only after its declared quality and regression gates pass. Record release identities and retain the prior release for rollback. Document mixed/negative results; do not replace model answers with source text to improve a score.

Distinguish three statuses in every handoff: **training completed**, **candidate evaluated**, and **quality target met**. The October candidate reached the first two. Its repeatable update process and regression checks are in place; its answer reliability remains below the proposed target.

## Before measuring

Freeze the existing application with a local snapshot/tag and record the original model tag/digest, base revision, quantization, tokenizer/chat template, system prompt, embedding model/revision, vector store, chunking, top-k, reranker, context length, temperature, top-p, seed and output limit. Save private records under `reports/experiment_runs/`.

Inspect `ollama list` and `ollama show <model>` after the local server is available. The scaffold never guesses which model is the original baseline. Do not assume that an Ollama model and a similarly named MLX conversion share exact weights. Record provenance and runtime differences; ideally add same-runtime base measurements to isolate the adapter effect.

The fixture retriever and scaffold prompt are not the original baseline. Integrate the actual frozen retrieval/prompt behavior before making comparisons. `Engine.generate(query, mode)` is the adapter seam.

## Gates and smoke training

1. Review A/B/C, resolve source conflicts, scan/sanitize, audit semantic splits and freeze D.
2. Run and review A/B against D, saving raw outputs. `evaluate --modes AB` supports this, but only generates limited phrase diagnostics and timing statistics.
3. Complete a private gate file using `configs/gates.example.json`. It records human/agent review, input hashes, verified local model identity and baseline response path; it is an attestation, not automatic proof of model quality.
4. Copy `configs/training/smoke.yaml` to `configs/training/smoke.local.yaml`. Verify target module keys against the selected architecture. Use a local, verified 4-bit model with compatible tokenizer, explicit license and pinned revision.
5. Run `python scripts/train.py --config configs/training/smoke.local.yaml --gates configs/gates.local.json --run reports/experiment_runs/smoke001`. Add `--execute` only once the displayed command and gates are ready. The launcher defaults to a checked dry run and never downloads a model.
6. Check validation loss, saved adapter and actual adapter generation; record memory/swap observations. A successful CLI invocation alone does not satisfy the training gate.

The official target is M2 / 16 GB. Start support smoke at 1024 tokens, 8 layers, rank 8, batch 1 and accumulation 4. On pressure reduce to 768/4/8, then 512/2/4. A compatible 1B fallback verifies the pipeline only. Follow [hardware profiles](HARDWARE.md); the separate retriever must retain its complete ToC input.

After a successful smoke run, use a new config/output directory with roughly 400 iterations and checkpoint/evaluation every 50 steps. Select checkpoints using validation data, never by repeatedly tuning on final D. Do not overwrite completed runs.

## Evaluation and reporting

Run A/B before training and C/D afterward with identical benchmark hashes. Capture runtime/model configs and raw outputs. The runner saves responses after each case, plus dataset hashes, per-case diagnostics, timing and run state. A interrupted run stays `running`; use a fresh run ID after recording the interruption.

Required-phrase coverage and forbidden-phrase matches are diagnostics only: negation, paraphrase and unsupported extra claims make them unsuitable as factual/policy scores. Quality and security metrics remain null until a source-grounded rubric is implemented from A/C and reviewed. Do not treat unmeasured metrics as zero.

The final scorer must cover factual correctness, groundedness, policy violations, escalation precision/recall/F1, hallucinations, clarification, tone, injection success, sensitive disclosure, forbidden-secret requests and latency. Record per-case evidence/reasons and evaluator uncertainty. Label automated results as not independently validated.

Classify failures as retrieval miss, wrong source, source conflict, ignored context, hallucination, policy failure, escalation failure, insufficient knowledge, evaluation ambiguity, or other. Report security/fraud escalation false negatives separately. Run indirect-injection tests in an isolated adversarial corpus. Never add malicious fixtures to authoritative knowledge.

Only publish manually reviewed aggregate results. No performance result exists until measured. Negative or mixed findings are valid.

## Required STAIR arm

The final design has six cells: base/adapted crossed with no retrieval, configured flat retrieval and the separate STAIR-inspired retriever. Follow [STAIR_RESEARCH.md](STAIR_RESEARCH.md) for retriever preparation/training and retrieval metrics. Run `evaluate --modes ABCDEF` for the final comparison. The lexical structural control is an extra ablation, not a substitute for learned E/F results. Rebuild/revalidate the retriever whenever the corpus hash changes.

## Preparing the current evidence formats

For a reviewed query/leaf-pair dataset, export the readable finite-code format used by the Qwen retriever recipe:

```bash
qlora-support export-retriever --bundle data/prepared/run001 --pairs data/retrieval_pairs.jsonl --output data/retriever/run001 --prompt-format leaf_code_outline_v1
```

The default `json_v1` exporter remains available for historical full-address experiments. Its targets are different; do not combine them with the finite-code loss. The training launcher checks the actual target tokens and complete ToC length.

For support-context adaptation, `scripts/build_context_curriculum.py` accepts `--bundle`, `--recipe`, `--rehearsal`, `--final`, `--model`, and `--output`. The private recipe contains unique `id`, `sources` (document IDs), `query`, `answer`, and `reviewed` fields, plus optional `history`. This builder requires one content leaf per labeled document. It produces gold/mixed contexts in both full-document and addressed-heading formats, preserves evaluation files, and records input hashes. Do not use unreviewed synthetic policy claims.

`configs/training/qwen-support-continuation.example.yaml` is the continuation configuration; supply your own reviewed parent adapter and matching resume hash. The curriculum uses `heading_path_v1` for STAIR evidence. Keep that evidence format consistent at inference. Equal-token continuation loss and the earlier prefix-weighted objective are distinct experiments; compare generated behavior rather than their raw loss values.
