"""Capture real, multi-turn application replies and verify serving adapter identities.

Start the two loopback applications first. Cases are private JSONL records with
case_id and turns (a list of user messages). This checks deployment integrity;
semantic quality still requires review of the recorded replies.
"""

import argparse
import json
from pathlib import Path
import urllib.request

from qlora_support.core import digest, dump_json, now, load_jsonl


def request(port, path, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        body,
        {"Content-Type": "application/json"} if body else {},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=600) as response:
        return json.load(response)


def capture(cases_path, output, baseline_port, adapted_port):
    if output.exists():
        raise ValueError("Use a new application-check output directory")
    cases = load_jsonl(cases_path)
    ids = [c.get("case_id") for c in cases]
    if not cases or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Nonempty cases with unique IDs are required")
    if any(
        not isinstance(c.get("turns"), list)
        or not c["turns"]
        or any(not isinstance(t, str) or not t.strip() for t in c["turns"])
        for c in cases
    ):
        raise ValueError("Each case needs nonempty user turns")
    health = {m: request(p, "/health") for m, p in [("B", baseline_port), ("F", adapted_port)]}
    if (
        health["B"].get("mode") != "B"
        or health["B"].get("adapter_sha256") is not None
        or health["B"].get("retriever") != "bm25"
        or health["F"].get("mode") != "F"
        or health["F"].get("retriever") != "stair"
        or not health["F"].get("adapter_sha256")
        or not health["F"].get("retriever_adapter_sha256")
    ):
        raise ValueError("Applications are not the intended baseline/learned-adapted pair")
    output.mkdir(parents=True)
    dump_json(output / "health.json", health)
    dump_json(output / "state.json", {"status": "running", "started_at": now()})
    dump_json(output / "cases_manifest.json", {"sha256": digest(cases_path), "cases": len(cases)})
    with (output / "responses.jsonl").open("x") as stream:
        for mode, port in [("B", baseline_port), ("F", adapted_port)]:
            for case in cases:
                history = []
                for turn, query in enumerate(case["turns"], 1):
                    result = request(port, "/chat", {"query": query, "history": history[-8:]})
                    identity = result.get("model_identity") or []
                    if (
                        result.get("mode") != mode
                        or result.get("synthetic") is not False
                        or result.get("response_text") != result.get("raw_response_text")
                        or not result.get("response_text")
                        or len(identity) != 3
                        or identity[2] != health[mode]["adapter_sha256"]
                    ):
                        raise ValueError("Application reply fails loaded-model/output integrity check")
                    stream.write(json.dumps({
                        "case_id": case["case_id"], "turn": turn, "query": query,
                        "input_history": history[-8:], **result,
                    }, ensure_ascii=False) + "\n")
                    stream.flush()
                    history.extend([
                        {"role": "user", "content": query},
                        {"role": "assistant", "content": result["response_text"]},
                    ])
    dump_json(output / "state.json", {
        "status": "captured_unreviewed", "completed_at": now(),
        "note": "Identity checks passed; answer quality needs semantic review.",
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline-port", type=int, default=8766)
    p.add_argument("--adapted-port", type=int, default=8767)
    a = p.parse_args()
    capture(a.cases, a.output, a.baseline_port, a.adapted_port)
