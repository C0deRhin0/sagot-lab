# Data card

Public data: fictional NoteDesk integration fixtures, authored solely for this repository. No real conversations or organizational policies are included. Fixtures are too small for meaningful model training or quality measurement.

Purpose: verify the public data contract, provenance checks, grouped splits, JSONL formatting and repeatable evaluation capture. `synthetic: true` is carried into the preparation manifest.

Real experiment data card: create a private version under `reports/` after ingestion, including provenance/approval, licensing, date/version, counts, categories, escalation distribution, tokenizer-specific length distribution, redaction findings, exclusions, duplicate rate, group/split counts and independent benchmark hash. The preparation manifest supplies only counts, assignments, hashes and stated limitations; the remaining analysis is pending actual data/model selection.

No synthetic fixture is an approved real-world policy. No raw dataset or training artifact should be published by default.

The structured NoteDesk fixture adds heading-based sections, corpus-bound gold leaf labels and six independent retrieval-supervision contract examples (2/2/2). Those examples are separate from support SFT and the final fixture questions. They are too small to train or validate a useful retriever. Real data cards must additionally record structure extraction coverage, leaf counts/lengths, address versions, corpus hash, query-group splits and retrieval-label review.

## Private October experiment

Private preparation uses supplied FAQ snapshots to author traceable Tagalog/Taglish synthetic responses and explicit behavior examples. Freshdesk exports remain private; raw staff replies are not automatically trusted as policy or chatbot behavior. The initial curated preparation contained 207 training rows. The latest scenario-specific curriculum contains 424 training, 35 development and nine behavior-only test rows, with a separate unchanged 30-case final evaluation. Its 62 new authored cases produce 248 document/section contexts; 176 earlier examples provide rehearsal. The 424 rows are not 424 independent source conversations. Earlier full training pools remain preserved privately. Development shares FAQ topics and is not a blind source-disjoint test. All labels are agent-authored/checked, not independently human-validated. See [the repair audit](docs/REPAIR_AUDIT.md) for exclusions and provenance. No private data is distributed with this card.
<!-- Document the next adjustment for data card documentation -->
