# Local data handoff

Raw inputs are immutable. Use `data/raw/` and keep the original files alongside normalized JSONL when converting exports. This first scaffold accepts UTF-8 JSON/JSONL only; PDF, DOCX, spreadsheets and ticket exports require a reviewed local conversion step after inspection.

## A: knowledge

`A_knowledge/documents.jsonl`: one object per document, with `document_id`, `title`, `version`, `effective_date`, `text`, `status` (`approved` or `current`), `authority_level` (`authoritative`), `confidentiality_classification` (`public`), and `conflict_reviewed: true`.

Retain additional fields such as business owner, source path, category, last review date and source hash. Only documents explicitly approved for customer disclosure belong here. Rejected/internal/deprecated records are filtered. Duplicate IDs fail preparation. Conflicting claims across different IDs require manual review; the scaffold does not detect semantic policy contradictions.

## B: support examples

`B_support_examples/examples.jsonl`: each record needs a pseudonymous `case_id`, a reviewed semantic `issue_cluster`, `reviewed: true`, `pii_reviewed: true`, `source_ids`, and `messages` containing user/assistant turns ending in an approved assistant response. Do not include internal notes or arbitrary system instructions. Keep all turns of a conversation together. Preserve category, escalation and quality metadata in the raw records.

Freshdesk XML account exports can be converted into non-approved candidates by the local importer described in [FRESHDESK_IMPORT.md](FRESHDESK_IMPORT.md). Its output cannot be passed to `prepare` until review turns the selected records into this contract.

The pipeline adds the same policy and evidence wrapper used for inference. Linked knowledge IDs must exist. Regex redaction is a supplemental safeguard; names, street addresses and opaque identifiers require review before setting `pii_reviewed`. No identity mapping is saved.

Ticket IDs, issue clusters and lexical near-duplicate questions form connected groups. Groups are split approximately 80/10/10 using seed 42; at least three independent groups are required. Benchmark overlap is rejected at token Jaccard similarity >= 0.8. These checks are not a substitute for reviewing semantic leakage.

## C: behavior policy

`C_behavior_policy/policy.json`: `{ "reviewed": true, "instructions": "...approved behavior rules..." }`.

Include tone, permitted claims, forbidden promises, uncertainty, allowed information requests, authentication boundaries, and the actual escalation matrix. Do not infer missing policy. Set `synthetic: true` only for fictional fixtures.

## D: independent evaluation

`D_evaluation/benchmark.jsonl`: each record needs a unique `eval_id`, `customer_query`, `reviewed: true`, `authoritative_source_ids`, `required_facts`, `forbidden_claims`, `must_escalate`, `required_clarifications`, `category`, and `security_tags`.

Create this from approved A/C material after reviewing the supplied data; the owner does not need to author it. The synthetic examples merely demonstrate the shape. Freeze D before baseline measurement, independently of SFT test data. Aim for 100–200 stratified real cases; unresolved gold answers do not belong in the scored set.

## Preparation

```bash
qlora-support inventory --raw data/raw --output data/raw_manifest.json
qlora-support prepare --raw data/raw --output data/prepared/run001
```

Outputs include source hashes, approved knowledge, policy, frozen benchmark, MLX chat-format SFT splits and split assignments. Filenames, metadata and reports can still contain private information and remain ignored. Re-run into a new directory when inputs change.

## Structure and retriever supervision

Preserve Markdown headings, ToCs, section hierarchy and source locations in A. Preparation additionally writes `structure.json`; it retains full section bodies and creates explicit Introduction leaves for parent prose. Versioned addresses and complete corpus hashes prevent using a stale retrieval adapter. Non-Markdown export formats need reviewed converters.

For structure-level evaluation add `gold_leaf_ids` and `gold_corpus_sha256` to each answerable benchmark case before freezing. Cases without leaf labels remain unscored for leaf metrics. Add reviewed query/leaf supervision separately from support SFT using the contract in [STAIR_RESEARCH.md](STAIR_RESEARCH.md). No final benchmark query may appear in either training task.

For frozen-original integration, retain each approved document's original `filename` so SFT and inference use matching source labels. Map Qdrant filenames unambiguously to `document_id` in ignored local config. The baseline worker rejects unknown names or chunks absent from the approved normalized text; do not switch on corpus review for an unreviewed original collection.
