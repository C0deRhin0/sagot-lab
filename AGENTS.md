# Required implementation workflow

Read [STATUS.md](STATUS.md), the [repeatable update workflow](docs/EXPERIMENTS.md#repeatable-workflow-for-additional-training-material), and the [process postmortem](docs/REPAIR_AUDIT.md#october-14-process-postmortem) before a new training implementation or data update. Read the relevant sections, not every historical log.

## Lessons that must govern changes

- Prove a small end-to-end QLoRA path before adding learned retrieval or other research components. Use the existing gated launchers and ordinary assistant-only supervision for routine updates. A model-family swap, custom loss, retrieval change or decoding change requires a separate recorded hypothesis and experiment.
- A model conversion's tokenizer template is not automatically correct. Verify the actual completed assistant target, its first supervised tokens, prompt/padding masking and full sequence length against the official model format. Generation-prefix equality alone missed the previous reasoning-marker defect.
- Model caches must include base identity, adapter identity and adapter-weight hash. Test switching base/adapted modes and changed adapter bytes. Record the weights actually loaded for each captured response.
- Preserve raw generated replies. Never replace answers with evidence or canned text when measuring fine-tuning. Record stop reasons and show cutoff notices in the interface.
- Validate preparation-to-evaluation compatibility before training. A missing preparation hash previously blocked evaluation after training finished. The training launcher must reject absent or mismatched evaluation manifests.
- Staff workflow scripts are not proof the chatbot performed an action. Training targets must preserve regional conditions, uncertainty and capability limits. Include natural Tagalog/Taglish, explicit English and multi-turn follow-ups; ticket count alone does not establish usable training coverage.
- Low loss, valid ToC addresses, successful weight loading and a working webpage are distinct from correct support answers. Judge real answers and actual conversations.

## Required order for future updates

1. Preserve supplied sources; create a new reviewed, source-linked dataset version. Group related conversations for splits. Keep the already inspected final pilot out of any claim of unseen evaluation.
2. Freeze the verified base/template, standard training objective, prompt, evidence format and decoding. For a routine data update, reuse the proven recipe rather than redesigning the pipeline.
3. Run the training launcher's dry run and complete boundary/hash/manifest checks. Set a bounded smoke-run size and expected resource cost before GPU work.
4. Run the short smoke job, save the adapter, reload it through the real inference path and inspect raw answers. Check learning on a few training examples and behavior on a fixed development suite, including delivery schedules, shortages/damage, recovery, OTP handling, language requests and follow-ups. Diagnose failures here before a full run.
5. Train one controlled support candidate. Change one material variable per hypothesis; select checkpoints using development answer quality, never the final test. Repeated full runs require new evidence explaining the prior failure.
6. Evaluate learned retrieval separately after support plus ordinary retrieval is established. If FAQ content/headings change, rebuild the corpus-bound index/labels and validate a compatible retriever. Additional conversations alone do not automatically require retriever training.
7. Declare quality/critical-error thresholds before final evaluation. Freeze new final cases and a rubric; capture and review every actual output under controlled conditions. Record denominators, uncertainty and failed cases. Do not force STAIR or QLoRA to win.
8. Test the selected artifacts through the actual HTTP and browser paths. Verify loaded hashes, unchanged full reply text, history and references; separately judge semantic quality. Promote a stable application only after its declared gates pass, retaining the prior release for rollback. An experimental testing app must be described as experimental.

## Time, process and reporting discipline

- Poll a confirmed live process/session while waiting. A status file alone does not prove a job is running. Verify termination before recovery; never duplicate a run because observation timed out.
- Recover only missing work when provenance and the saved prefix can be verified. Log the interruption and any changed runtime conditions. Keep previous artifacts intact.
- Keep progress updates brief and evidence-based. State what passed, what failed and the next diagnostic; do not substitute repeated status messages for work.
- Report **training completed**, **candidate evaluated**, and **quality target met** separately. The current 60% pilot has not met the proposed 90% reliability target. Never describe completed reports as resolution of known model errors.

## Verification and privacy

Relevant regression coverage lives in `tests/test_completion_boundary.py`, `tests/test_model_identity.py`, `tests/test_context_curriculum.py`, `tests/test_training_gate.py`, `tests/test_web_app.py` and `tests/test_review_summary.py`. Run checks appropriate to implementation changes. Documentation-only edits do not require GPU work or another benchmark.

Public text describes a portable QLoRA/retrieval experiment. Keep owner identity, raw support data, runtime configs, weights and detailed outputs in ignored/private locations. Run `scripts/check_publication.py` before publication-related handoffs. Do not publish or push merely because a local experiment finished.
<!-- Capture a cleanup item for project documentation -->
