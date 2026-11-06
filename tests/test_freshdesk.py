import json
import zipfile

from qlora_support.freshdesk import import_account_export


def _ticket(ticket_id, status="Closed", private="false", final_incoming="false"):
    return f"""<?xml version='1.0'?><helpdesk-tickets><helpdesk-ticket>
    <id>{ticket_id}</id><subject>Call Alex Santos</subject><description>Email alex@example.com and password=bad</description>
    <requester-name>Alex Santos</requester-name><status-name>{status}</status-name><deleted>false</deleted><spam>false</spam>
    <ticket-type>Delivery</ticket-type><source-name>Email</source-name><isescalated>false</isescalated>
    <notes><helpdesk-note><body>My phone is +63 917 123 4567</body><private>false</private><incoming>true</incoming><created-at>2026-01-01</created-at><attachments/></helpdesk-note>
    <helpdesk-note><body>internal secret</body><private>{private}</private><incoming>false</incoming><created-at>2026-01-02</created-at><attachments/></helpdesk-note>
    <helpdesk-note><body>We will help at https://example.test/link</body><private>false</private><incoming>{final_incoming}</incoming><created-at>2026-01-03</created-at><attachments/></helpdesk-note></notes>
    </helpdesk-ticket></helpdesk-tickets>"""


def test_freshdesk_import_excludes_private_notes_and_requires_review(tmp_path):
    archive = tmp_path / "account.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("Tickets0.xml", _ticket("1", private="true"))
        bundle.writestr("Tickets1.xml", _ticket("2", status="Open"))
        bundle.writestr("Tickets2.xml", _ticket("3", final_incoming="true"))
    summary = import_account_export(archive, tmp_path / "out")
    assert summary["candidate_count"] == 1
    row = json.loads((tmp_path / "out/candidates.jsonl").read_text())
    text = " ".join(message["content"] for message in row["messages"])
    assert row["reviewed"] is False and row["pii_reviewed"] is False
    assert "internal secret" not in text
    assert "<CUSTOMER_NAME>" in text and "<EMAIL_1>" in text and "<NUMBER_1>" in text
    assert "<URL>" in text
    assert summary["skipped"] == {"no_final_public_agent_reply": 1, "not_resolved_or_closed": 1}
    queue = (tmp_path / "out/review_queue.csv").read_text()
    assert "freshdesk_display_id" in queue
    assert "internal secret" not in queue
