# Freshdesk ticket import

`qlora-support import-freshdesk` converts a local Freshdesk XML account-export ZIP into **review candidates** for Dataset B. It is designed for a private, ignored working directory; it does not upload, extract, or track the source archive.

```bash
qlora-support import-freshdesk \
  --archive data/raw/B_support_examples/freshdesk_account_export.zip \
  --output data/sanitized/freshdesk_run001
```

The importer streams `Tickets*.xml` directly from the archive and writes:

- `candidates.jsonl`: sanitized candidate conversations, each with `reviewed: false` and `pii_reviewed: false`.
- `review_queue.csv`: ticket identifiers and review fields, without conversation text, for reviewers who can inspect the original ticket in Freshdesk.
- `import_summary.json`: source hash, counts, channels, categories, filtering reasons, and known limitations.

It accepts only resolved or closed, non-spam, non-deleted tickets that end with a public agent response. Private notes are omitted. Attachment content and HTML are not retained; URLs are replaced. Common identifiers and the requester name are redacted before candidates are written.

This filtering does not make the material training-ready. A reviewer must inspect the original public conversation and set `support_approved`, `policy_current`, `pii_reviewed`, and the intended SFT or evaluation eligibility. Do not use a candidate merely because it is resolved, public, or redacted.

An account export containing tickets is Dataset B only. Retrieve approved, customer-disclosable solution articles or policy documents separately for Dataset A, and obtain the approved behavior and escalation policy for Dataset C. Ticket histories do not establish either source of truth.
