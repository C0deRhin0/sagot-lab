# Normalizing owner-supplied ground truth

The local normalizer converts an FAQ PDF, FAQ workbook, and the Freshdesk candidate file into the four project inputs. It runs locally and writes only to ignored `data/` paths.

```bash
python -m pip install -e '.[ingest]'
python scripts/normalize_company_ground_truth.py \
  --pdf data/raw/A_knowledge/faq.pdf \
  --xlsx data/raw/A_knowledge/faq.xlsx \
  --ticket-candidates data/sanitized/freshdesk_run001/candidates.jsonl \
  --output data/raw \
  --owner-approved
qlora-support prepare --raw data/raw --output data/prepared/run001
```

The `--owner-approved` switch is deliberate: it records that the owner has authorized the supplied sources and the selected ticket subset for the local research bundle. It does not establish that every operational fact will remain current. The generated policy requires the assistant to use Filipino or Taglish when appropriate, retrieve facts from the corpus, and escalate rather than guess whenever location, timing, account status, delivery state, eligibility, or a source conflict matters.

The normalizer preserves source-language text and metadata, omits the known hard-coded credential example in the supplied spreadsheet, excludes contact details from the PDF’s contact page, and produces source-linked benchmark cases. For each answerable FAQ case it also derives one `gold_leaf_ids` address for the document’s `Source response` leaf and pins it to the resulting corpus hash. It stops if that source layout becomes ambiguous. Inspect generated knowledge and benchmark records before any new training run when the operational policy changes.
