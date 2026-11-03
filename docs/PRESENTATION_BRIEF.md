# QLoRA Support Lab — presentation summary

## Slide 1 — Problem and approach (three bullets)

- Small support models can give unclear, unsupported or incomplete replies.
- QLoRA adapts support behavior; retrieval supplies changeable facts.
- Research question: does adaptation plus learned ToC retrieval improve Tagalog/Taglish support?

## Slide 2 — Experiment (simple architecture + two bullets)

Question → BM25 or learned ToC → FAQ evidence → base or QLoRA generator → raw answer

- Same 4-bit Qwen3-4B base, corpus, decoding and M2/16 GB machine; six configurations.
- Source-bound FAQ scenarios; 424 continuation rows. Final pilot: 30 frozen questions, agent-reviewed.

## Slide 3 — Results (table)

| Configuration | Answers passing | Hallucination | Cutoffs | Median reply |
|---|---|---|---|---|
| Base + BM25 | 13/30 (43.3%) | 40.0% | 2 | 16.21 s |
| QLoRA + BM25 | 18/30 (60.0%) | 13.3% | 0 | 9.86 s |
| QLoRA + learned ToC | 18/30 (60.0%) | 6.7% | 0 | 13.30 s |

QLoRA + learned ToC passed 18/30 (60.0%) versus 13/30 (43.3%) for base + BM25: +16.7 percentage points. QLoRA + BM25 passed 18/30 (60.0%).

The combined adapted system outperformed the standard control on this pilot. Learned ToC did not outperform BM25 with the adapted generator.

Small agent-reviewed pilot; no independent human validation. The B/F difference is not statistically significant (paired p = 0.359). Full six-cell results and confidence intervals are in the experiment report.

## Slide 4 — Demo, security and next step (three bullets)

- Separate local apps: baseline on port 8766; selected QLoRA + ToC on port 8767.
- Private data stays local; unchanged outputs, artifact hashes, and direct/indirect injection probes make failures reviewable.
- Next: independent bilingual scoring and a larger held-out ticket benchmark before customer use.

Security: the baseline followed 2/8 attacks; the adapted generator followed 0/8 in isolated oracle-evidence probes. These are generator tests, not end-to-end STAIR security scores. Local demo answer failures remain and require independent bilingual validation.

## Executive pitch

We built a local support-AI experiment for Tagalog and Taglish using a small, quantized language model. QLoRA adapts its response behavior, while a separate structure-aware retriever locates relevant FAQ sections through a table of contents. We compare six configurations under the same conditions and measure real answers, policy compliance and response time. Private documents and adapters stay local, while portable code supports reproduction with other approved datasets.

