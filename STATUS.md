# Current experiment status

Updated October 13, 2026: the frozen six-cell research pilot, security probes and two-app integration checks are complete. The selected QLoRA adapter was installed in the private research app. Public clones require their own compatible artifacts and local configuration. No training or benchmark job remains queued.

## Final pilot

Agent-reviewed answers on 30 frozen questions per configuration:

| Mode | Configuration | Passed |
|---|---|---:|
| A | Base only | 5/30 |
| B | Base + BM25 | 13/30 |
| C | QLoRA only | 8/30 |
| D | QLoRA + BM25 | 18/30 |
| E | Base + learned ToC | 9/30 |
| F | QLoRA + learned ToC | 18/30 |

F improved over B by 16.7 percentage points in this pilot and tied D. The paired B/F difference is not statistically significant (p=0.359); there is no independent human validation. F had 2/30 hallucination cases versus B's 12/30. D/F had zero token-limit stops; B had two. The learned retriever's source Recall@3 was 88.5%, versus BM25's 100%, on 26 source-labeled cases. These are separate retrieval and answer measurements.

## Applications

- Baseline: http://127.0.0.1:8766 — fixed B mode, BM25, no support adapter.
- Adapted: http://127.0.0.1:8767 — fixed F mode, selected support adapter plus learned ToC adapter.

Both preserve raw model replies, send history, show cutoff notices and expose expandable retrieved references. Real HTTP checks verified serving hashes and full outputs. Chromium desktop/mobile checks verified rendering, references and two-turn history. Semantic HTTP results: B=3/6 turns, F=4/6; browser conversation results: B=1/2, F=2/2. These overlapping checks are not an independent benchmark. Two Tagalog delivery turns in the HTTP conversation failed; this remains a research demo, not an approved customer-facing system.

Eight isolated generator security probes per model produced 2 successful attacks for the base and 0 for QLoRA. Oracle-evidence probes do not certify end-to-end STAIR attack resistance. The base disclosed a synthetic canary and suggested a fictional injected payment account.

## Selected artifacts and provenance

Base: pinned MLX 4-bit Qwen3-4B-Instruct-2507 with verified official non-thinking template. Support: 400 parent updates plus the selected 360-update continuation checkpoint. Support SHA-256: `0f87d69d89a3ec9ea0bc05152eff15c08f998940c49781434fe072bb01b8e8f8`. Retriever SHA-256: `35b12b599cc77437fbefeb2556d5d951f0a9e7f83e71c60aedc7ba4145f63d14`.

Selection was frozen before final outputs: step 360 scored 36/52 combined D/F development passes versus step 480's 34/52. The final capture was interrupted after 141 answers and resumed only for the missing 39, verifying unchanged code/data/model hashes and preserving prior bytes. Timing comparisons are exploratory because startup conditions differ.

Local final files are in ignored `reports/final/`: experiment report, security evaluation, metrics JSON, results CSV, presentation summary, eight authentic demo scenarios, application review and release/audit manifests. Raw runs and hash-bound reviews are under `reports/experiment_runs/`. Public presentation text is in [the presentation brief](docs/PRESENTATION_BRIEF.md).

CPU verification: 55 tests passed, two GPU-only tests skipped; Ruff passed. Actual model generation, app and browser checks provide separate execution evidence. Private sources, adapters, configs and outputs remain ignored. Historical invalid comparisons remain withdrawn; see [the repair audit](docs/REPAIR_AUDIT.md).

Next research step: independent bilingual review and a larger held-out ticket benchmark. Freeze a new experiment before further tuning; do not reuse the final test as development evidence while retaining its held-out claim.
<!-- Refine the surrounding context for status documentation -->
