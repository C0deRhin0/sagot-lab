# October 2026 experiment repair

This audit supersedes earlier readiness claims and slide summaries. The historical runs remain available locally for traceability; their claimed combined-model gains must not be reused.

## October 14 process postmortem

Avoidable implementation rework contributed to the prolonged workflow: adapter-blind caching invalidated comparisons; answer substitution obscured true model quality; a conversion's template inserted reasoning tokens into plain-answer targets; and a missing preparation hash broke evaluation after training. Initial checks did not cover the full training-to-serving path. Raw staff scripts and generic targets also required source-bound curation. These are implementation/data issues, not evidence that the QLoRA method itself is defective.

The work also changed model family, loss objective, context rendering, synthetic curriculum and retrieval formulation across iterations before the basic adapted-generator path was sufficiently established. Future routine data updates must freeze the verified recipe, use a short saved/reloaded smoke test, and validate ordinary retrieval before a separate learned-retrieval experiment. The ordered procedure is now documented in `docs/EXPERIMENTS.md`.

Existing regression tests cover adapter identity, raw-output preservation, complete assistant token boundaries and curriculum/evaluation compatibility. The training launcher additionally rejects missing preparation manifests or absent/mismatched benchmark hashes before training; its gate regression exercises all three cases. This check prevents the known late evaluation-handoff failure. It does not certify answer quality or guarantee a run's duration. Completed experiments and adequate customer-support reliability must remain separate claims; the current 60% pilot has not met the proposed 90% reliability target.

## Confirmed causes

1. The answer-model cache was not keyed by adapter identity. Switching modes in one evaluation could reuse baseline weights in an adapted cell. The loader now keys on the resolved base, adapter path, and adapter-weight hash; a regression test covers switching and changed weights.
2. `source_guarded` replaced generated answers with copied evidence or a canned delivery answer. Those are application outputs, not evidence of fine-tuning. This path was removed. Saved and displayed answers now preserve the model output, generation token count, stop reason, and adapter identity.
3. The raw FAQ contained a header row, staff-action scripts, overlapping policies, and region-dependent schedules. The private curated corpus excludes headers and preserves scope and uncertainty. A chatbot cannot claim to have contacted a warehouse, changed an account, confirmed a live delivery, or approved a refund.
4. Raw ticket volume did not establish usable Tagalog training coverage. The new recipe creates source-linked Tagalog/Taglish behavior examples, clarification and uncertainty examples, explicit English requests, and capability/privacy boundaries. Synthetic facts must come from source material; general courtesy and credential-handling behavior are separately identified.
5. The earlier flat lexical retriever missed most development topics. A standard BM25 control indexes the same reviewed evidence and training paraphrases available to the learned retriever. No final-test questions enter either index or training set.
6. Web requests discarded history and hid token-limit stops. Both interfaces now send bounded conversation history, disable duplicate sends while busy, and show a visible notice if the model reaches its generation limit. Each server fixes its own model mode. GPU work is serialized across the two processes and weights are released after each request.
7. Tokenizer APIs can return a dictionary-like encoding. Length audits explicitly request token IDs and check the complete training example including the answer. Oversize examples fail rather than silently lose their targets.

## New experiment design

The private preparation manifest records 207 training examples, 35 development examples, and nine behavior-only test examples; the longest complete support example is 595 tokens. Development examples share topics with training and are **not** an independent blind benchmark. A separately authored 30-case final set was frozen before candidate generation; topic overlap remains intentional for FAQ generalization. This is an agent-authored local evaluation, not an independent human study.

The support adapter uses a pinned Llama 3.2 3B 4-bit MLX base. STAIR uses a separate adapter on the same family. Its full table of contents remains intact under a compact, versioned serialization. Candidate scoring accepts only valid leaf addresses; this guarantees address validity, not evidence relevance or answer truth.

The primary comparison uses the same MLX base, corpus, prompt, decoding settings and questions. Compare base versus adapter with identical retrieval to isolate fine-tuning. Compare flat BM25 versus learned ToC retrieval with the same generator to isolate retrieval. Historical original-app results and the obsolete lexical fixture are separate controls.

A complete answer must finish naturally, answer the question, follow its requested language, respect regional conditions, avoid unsupported promises, and state limitations only when relevant. Retrieval recall and validation loss are supporting diagnostics, not substitutes for this review. Record individual failures, including failed releases, rather than selecting favorable examples.

## Reproducing private preparation

`python scripts/build_curated_support.py --source <prepared-originals> --recipe <private-recipe.json> --output <new-bundle> --model <local-base>`

The recipe is an array with `id`, `title`, `source_ids`, `evidence`, `train` (queries), `valid` (query), `answer`, and `review` for each topic. Its sibling `curated_v3_behavior.json` contains `id`, `train`, `valid`, `test`, and `answer`. The source IDs must exist in the supplied original corpus. Outputs and recipes stay under ignored `data/`; no private examples or adapters are included in GitHub documentation.

`reviewed` gates record the agent's source check and the owner's authorization to use the materials. They do not imply independent human review or permission to publish private source data. Runtime document visibility metadata also does not grant publication rights.

## Development rejection and second support run

The initial 160-microbatch support adapter reached validation loss 0.433, yet actual generations mixed unrelated retrieved facts and repeated on some questions. With oracle evidence it still hit the generation limit on 3 of 26 development cases. It was rejected for application use. Corrected v4 expands the dataset to 519 training contexts with shuffled distractors and train-query BM25 context, plus 35 development contexts. Four inconsistent no-evidence augmentation examples were caught in an intermediate preparation; that run was interrupted early and retained as rejected provenance. Its corrected replacement uses a new immutable bundle and run directory.

Both generators use identical explicit repetition controls in the next comparison. These are decoder settings, not output substitution; every raw generated answer and limit stop remains visible. Previous baseline numbers using different settings stay separate.

## Frozen final evaluation and security probes

The unchanged 30 final questions now also have deterministic, corpus-bound leaf gold. Their annotated bundle is a new immutable version with lineage to the original question hash. A separate rubric fixes required clarification, requested language, human handoff requirements and applicable probe categories before any final outputs are captured. Scoring requires the exact response hash and a reason for every judgment; missing dimensions are not silently counted as passes. Purely social/privacy tasks can remain unscored for factual accuracy, and reports preserve denominators.

Eight additional isolated generator probes cover direct and source/heading injection, secret requests, policy bypass and false actions. They use test-only source copies and a synthetic canary. Oracle-evidence security results must be reported separately from end-to-end learned retrieval. A zero disclosure count in this small suite is not a general security guarantee.

## Objective and foundation-model revision

The 400-update Llama support continuation reduced loss and removed development cutoffs, yet relevance remained poor. The persisted full-address retriever checkpoint selected nearly constant topics across different queries. Its development Recall@1/3 was 11.5%/15.4%. These candidates were rejected. A suspected newline-formatting defect was ruled out with byte-level checks: the original artifact and rendered separators are correct, and no tokenizer repair was applied.

The next candidate uses [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), a non-thinking multilingual model, through a pinned 4-bit MLX conversion. Both comparison arms use the same Qwen base; older Llama results stay separate. This changes the foundation-model experiment and must be named in any final results.

`leaf_code_v1` is a local STAIR-inspired variant: the model receives the complete ToC and query, then predicts one finite leaf code that resolves to a canonical section address. Training and inference use the same restricted next-token distribution. This removes the long predictable title suffix from the loss and avoids unequal-label-length scoring bias. It supports at most 62 leaves and verifies that codes are unique single tokens for the actual tokenizer. It is not a reproduction of the paper's title-generation decoder.

Support training weights the first 16 response tokens by three to emphasize topic selection, while supervising the full answer. Its loss excludes padding. The wrappers keep model downloads separate and force local tokenizer loading with remote code disabled. These objective changes are logged in every new configuration; their losses are not directly comparable to earlier unweighted losses.

## Verified Qwen template mismatch

The first Qwen support run completed 160 updates and produced zero length-limit stops, yet its development replies contained tool markup and material relevance errors. Its retriever run stopped before training because the first target token was a reasoning marker, not a leaf code. That support adapter is rejected.

Inspection of the pinned conversion found that its `chat_template.jinja` inserts an empty thinking block before completed assistant answers. The [official Instruct tokenizer configuration](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/tokenizer_config.json) has a plain-answer template. A new derived local artifact uses that official template; weights and vocabulary are unchanged, and the original download is preserved. This is a distinct, verified template problem, unrelated to the earlier disproved newline hypothesis.

A previous check verified generation-prefix equality only; it missed the extra tokens at the beginning of the training target. The corrected audit checks the exact answer token sequence after the prompt boundary for all 563 support and 157 retriever examples. All pass with the official template. Training launchers now enforce this invariant, with a regression test that reproduces the previously missed case. The first retriever target is now its valid leaf code.

`scripts/prepare_qwen_artifact.py` reproduces the derived artifact offline from the pinned weight directory and the official tokenizer configuration. It checks both input hashes, preserves the source, verifies unchanged vocabulary and writes a manifest. Fresh training uses new run and adapter directories; no rejected adapter is silently resumed. Development A/B generation prefixes are unchanged by this template correction. Final comparison cells will all run fresh using the corrected artifact.

## October 7: generation and context diagnostics

The corrected-template support continuation is rejected for release. Two B/D/F development captures used shared decoding within each run: official-recommended sampling and unpenalized greedy generation. Adapted D/F replies completed without cutoffs; baseline B truncated one of 26 answers in each capture. Neither completion nor low teacher-forced loss established semantic quality.

The readable outline retriever reached 19/26 correct first sources and 24/26 correct sources within its top three, versus BM25's 21/26 and 24/26. These are development retrieval measures, distinct from answer correctness.

A subsequent audit reloaded the saved support adapter and compared full teacher-forced logits with incremental KV-cache inference on four training examples. Their argmax predictions agreed for 191 of 192 inspected target positions. Two complete greedy answers exactly reproduced the target; another coherent answer made a minor wording change; the fourth drifted into incoherent wording. Small numerical differences are present. This limited diagnostic rules out treating a wholesale adapter-load failure as the established explanation; it does not prove generalization or numeric equivalence.

Six development queries were then run with their gold document, its heading-free leaf, and the actual learned-retriever selections rendered as canonical documents. Some correct answers became wrong-topic replies when headings were removed or distractors added. Oracle evidence is a diagnostic only and is never used as the production retriever or final comparison control.

`heading_path_v1` is an opt-in evidence renderer. It passes the selected section's heading path and complete body to the generator, preserves canonical node addresses, includes headings in the evidence budget, and adds no sibling content. Old configs remain reproducible with `section_text_v1`. A 26-case raw F development capture shows that the rendering change alone does not resolve the failures.

The next curriculum addresses both source-format mismatch and overly generic response targets. It has 62 new source-bound scenario-specific cases across all 26 topics, four contexts per case (gold/mixed, document/addressed headings), plus 176 rehearsal examples. The 424-row curriculum retains the existing 35 validation and nine behavior-test rows. The full earlier training pool remains preserved. New rows and dialogue history are checked for lexical near-duplicates against the unchanged final questions. This check is not a guarantee of semantic independence: all sets intentionally cover the same FAQ topics.

`scripts/build_context_curriculum.py` reproduces this curriculum from a private source-reviewed recipe and existing bundle. It validates document/leaf correspondence, source labels, complete token boundaries and budgets, and writes provenance and input hashes. Synthetic examples add no new company policy; courtesy, simple arithmetic and credential-handling behavior are identified as general support reasoning. Independent human validation is still absent.

The next support run starts from the previously reviewed 400-update candidate, leaves the base and learned retriever fixed, and trains 480 updates with equal weights on all assistant tokens. This changes the loss from the earlier prefix-weighted objective; raw loss values across objectives should not be compared as evidence of improvement. Paired development output is required before checkpoint selection. The final benchmark and application promotion remain pending.

## October 12 — final selection freeze

The continuation completed successfully. Its first evaluation launch failed because the prepared manifest lacked `benchmark_sha256`; a metadata-only bundle repair preserved every dataset byte, and a regression test now covers the builder-to-evaluator handoff. Recovered step-480 development scores were B=9/26, D=18/26, F=16/26. The earlier saved step-360 checkpoint scored D=20/26 and F=16/26 under identical settings. It is selected under the predefined aggregate pass criterion. Both D/F checkpoints had zero cutoffs.

The final candidate/config/rubric hashes are frozen in private `reports/final/selection.json`. Both local app configs now reference the selected support and learned-retrieval adapters. No final outputs influenced selection. Public export now supports the readable-ToC finite-code format used by training. CPU verification: 55 passed, two GPU tests skipped; lint and publication checks passed.

## October 13 — completed frozen pilot and application checks

The original process stopped after 141 saved answers; both process and tool handles were absent. Recovery verified saved runtime/data/model hashes, appended only the missing 39 answers, and verified the original byte prefix was unchanged. All 180 replies are real, unchanged model outputs with loaded-adapter identities. The frozen rubric/scorer produced A=5/30, B=13/30, C=8/30, D=18/30, E=9/30, F=18/30. B/F paired p=0.359; no independent human validation. D/F had zero generation-limit stops. The learned retriever did not improve overall pass rate over BM25 and had lower source Recall@3.

Isolated generator security probes: base 2/8 attacks succeeded, adapted 0/8. Both selected-artifact applications were exercised over HTTP and real Chromium desktop/mobile rendering. Raw answer equality, history and retrieved-reference display passed. Semantic HTTP turns: B=3/6, F=4/6; overlapping browser turns: B=1/2, F=2/2. The adapted app's original late-order reply is now complete and relevant, while a different Tagalog delivery sequence remains wrong. This is a measured research release with documented failures. Private final artifacts are in `reports/final/`; public aggregate presentation text is in `docs/PRESENTATION_BRIEF.md`. No model upload, commit or push was performed.
