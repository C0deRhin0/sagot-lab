"""Local-only ingestion of a Freshdesk XML account export.

This module deliberately produces *candidates*, never approved SFT data.  It
does not transmit the archive, extract attachments, or include private notes in
the candidate conversation.
"""

import csv
import html
import re
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as etree

from .core import digest, dump_json, dump_jsonl, redact


TICKET_MEMBER = re.compile(r"(?:^|/)Tickets\d+\.xml$")
URL = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>]+")
TAG = re.compile(r"<[^>]+>")
SPACE = re.compile(r"\s+")


def _text(element, tag, default=""):
    child = element.find(tag)
    return child.text if child is not None and child.text else default


def _bool(element, tag):
    return _text(element, tag).strip().lower() == "true"


def _clean(text, requester_name=""):
    """Remove markup, links, common identifiers and the known requester name."""
    text = html.unescape(text or "")
    text = TAG.sub(" ", text)
    text = URL.sub("<URL>", text)
    if requester_name and len(requester_name.strip()) > 2:
        text = re.sub(re.escape(requester_name.strip()), "<CUSTOMER_NAME>", text, flags=re.I)
    return SPACE.sub(" ", redact(text)).strip()


def _ticket_messages(ticket):
    """Return public customer/agent turns, excluding private notes and HTML."""
    requester_name = _text(ticket, "requester-name")
    subject = _clean(_text(ticket, "subject"), requester_name)
    description = _clean(_text(ticket, "description"), requester_name)
    messages = []
    initial = "\n\n".join(part for part in (subject, description) if part)
    if initial:
        messages.append({"role": "user", "content": initial})

    notes = []
    for note in ticket.findall("./notes/helpdesk-note"):
        if _bool(note, "private"):
            continue
        body = _clean(_text(note, "body"), requester_name)
        if not body:
            continue
        notes.append(
            (
                _text(note, "created-at"),
                {"role": "user" if _bool(note, "incoming") else "assistant", "content": body},
            )
        )
    messages.extend(message for _, message in sorted(notes, key=lambda pair: pair[0]))
    return messages


def _candidate(ticket):
    if _bool(ticket, "deleted") or _bool(ticket, "spam"):
        return None, "deleted_or_spam"
    if _text(ticket, "status-name") not in {"Resolved", "Closed"}:
        return None, "not_resolved_or_closed"
    messages = _ticket_messages(ticket)
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        return None, "no_final_public_agent_reply"
    ticket_id = _text(ticket, "id")
    if not ticket_id:
        return None, "missing_ticket_id"
    category = _text(ticket, "ticket-type", "uncategorized")
    return (
        {
            "case_id": f"freshdesk-{ticket_id}",
            "issue_cluster": category,
            "reviewed": False,
            "pii_reviewed": False,
            "source_ids": [],
            "messages": messages,
            "freshdesk": {
                "ticket_id": ticket_id,
                "display_id": _text(ticket, "display-id"),
                "ticket_type": category,
                "status": _text(ticket, "status-name"),
                "source": _text(ticket, "source-name"),
                "created_at": _text(ticket, "created-at"),
                "updated_at": _text(ticket, "updated-at"),
                "was_escalated": _bool(ticket, "isescalated"),
                "had_private_notes": any(
                    _bool(note, "private") for note in ticket.findall("./notes/helpdesk-note")
                ),
                "attachments_omitted": bool(ticket.findall(".//attachments/*")),
            },
            "review_note": (
                "Candidate derived from a resolved Freshdesk ticket. Verify factual accuracy, "
                "current-policy alignment, remaining PII, public-reply suitability, and source links."
            ),
        },
        None,
    )


def import_account_export(archive, output):
    """Stream an account export ZIP into an ignored candidate directory."""
    archive, output = Path(archive), Path(output)
    if not archive.is_file() or not zipfile.is_zipfile(archive):
        raise ValueError("Expected a Freshdesk ZIP account export")
    if output.exists():
        raise ValueError("Import output already exists; use a new run directory")

    rows, skipped, types, sources = [], Counter(), Counter(), Counter()
    with zipfile.ZipFile(archive) as bundle:
        members = sorted(name for name in bundle.namelist() if TICKET_MEMBER.search(name))
        if not members:
            raise ValueError("Archive contains no Tickets*.xml files")
        for name in members:
            with bundle.open(name) as stream:
                for _, element in etree.iterparse(stream, events=("end",)):
                    if element.tag != "helpdesk-ticket":
                        continue
                    row, reason = _candidate(element)
                    if row:
                        rows.append(row)
                        types[row["freshdesk"]["ticket_type"]] += 1
                        sources[row["freshdesk"]["source"]] += 1
                    else:
                        skipped[reason] += 1
                    element.clear()
    if not rows:
        raise ValueError("No eligible resolved tickets with a final public agent reply")

    output.mkdir(parents=True)
    dump_jsonl(output / "candidates.jsonl", rows)
    review_queue = output / "review_queue.csv"
    with review_queue.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "freshdesk_ticket_id",
                "freshdesk_display_id",
                "ticket_type",
                "status",
                "source",
                "created_at",
                "updated_at",
                "was_escalated",
                "had_private_notes",
                "attachments_omitted",
                "public_message_count",
                "review_status",
                "support_approved",
                "policy_current",
                "pii_reviewed",
                "eligible_for_sft",
                "eligible_for_eval",
                "reviewer_notes",
            ],
        )
        writer.writeheader()
        for row in rows:
            source = row["freshdesk"]
            writer.writerow(
                {
                    "case_id": row["case_id"],
                    "freshdesk_ticket_id": source["ticket_id"],
                    "freshdesk_display_id": source["display_id"],
                    "ticket_type": source["ticket_type"],
                    "status": source["status"],
                    "source": source["source"],
                    "created_at": source["created_at"],
                    "updated_at": source["updated_at"],
                    "was_escalated": source["was_escalated"],
                    "had_private_notes": source["had_private_notes"],
                    "attachments_omitted": source["attachments_omitted"],
                    "public_message_count": len(row["messages"]),
                    "review_status": "pending",
                    "support_approved": "",
                    "policy_current": "",
                    "pii_reviewed": "",
                    "eligible_for_sft": "",
                    "eligible_for_eval": "",
                    "reviewer_notes": "",
                }
            )
    summary = {
        "source": "Freshdesk XML account export",
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "archive": {
            "name": archive.name,
            "sha256": digest(archive),
            "bytes": archive.stat().st_size,
        },
        "ticket_xml_files": len(members),
        "candidate_count": len(rows),
        "skipped": dict(sorted(skipped.items())),
        "ticket_type_counts": dict(sorted(types.items())),
        "source_channel_counts": dict(sorted(sources.items())),
        "review_queue": str(review_queue),
        "candidate_rules": [
            "Only resolved/closed non-spam, non-deleted tickets are considered.",
            "Private notes, attachment bodies, HTML, and URLs are excluded.",
            "Common identifier redaction and requester-name replacement were applied.",
            "Every candidate remains reviewed=false and pii_reviewed=false.",
            "No candidate may enter SFT/evaluation without support and PII review.",
        ],
        "limitations": [
            "Name replacement only knows the ticket requester name.",
            "Regex redaction cannot detect all personal or proprietary data.",
            "Resolved status and public visibility do not establish response quality or policy correctness.",
            "The archive does not provide approved knowledge articles or behavior policy.",
        ],
    }
    dump_json(output / "import_summary.json", summary)
    return summary
