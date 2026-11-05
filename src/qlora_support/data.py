"""Prepare explicitly reviewed JSONL inputs without changing the originals."""

import json
import random
from pathlib import Path
from .core import (
    digest,
    dump_json,
    dump_jsonl,
    inventory,
    load_jsonl,
    messages,
    redact,
    scan,
    tokens,
    trusted_documents,
)


def similar(a, b):
    a, b = tokens(a), tokens(b)
    return len(a & b) / max(1, len(a | b)) >= 0.8


def prepare(raw, output, seed=42, prompt_config=None):
    raw, output = Path(raw), Path(output)
    from .baseline import FrozenPrompt

    frozen_prompt = FrozenPrompt(prompt_config) if prompt_config else None
    if output.exists():
        raise ValueError("Output already exists; use a new preparation directory")
    manifest = inventory(raw)
    policy = json.loads((raw / "C_behavior_policy/policy.json").read_text())
    if policy.get("reviewed") is not True or not policy.get("instructions"):
        raise ValueError("Behavior policy must be explicitly reviewed")
    docs = trusted_documents(load_jsonl(raw / "A_knowledge/documents.jsonl"))
    if scan(policy["instructions"]) or any(scan(d["text"]) for d in docs):
        raise ValueError("Sensitive-pattern findings in policy/knowledge require review")
    rows = load_jsonl(raw / "B_support_examples/examples.jsonl")
    benchmark = load_jsonl(raw / "D_evaluation/benchmark.jsonl")
    if not rows or not benchmark:
        raise ValueError("Support examples and separate benchmark are required")
    doc_ids = {d["document_id"] for d in docs}
    eval_ids = set()
    for case in benchmark:
        if not case.get("eval_id") or case["eval_id"] in eval_ids:
            raise ValueError("Benchmark IDs must be nonempty and unique")
        eval_ids.add(case["eval_id"])
        if not case.get("customer_query") or case.get("reviewed") is not True:
            raise ValueError("Benchmark needs reviewed, source-derived cases")
        if not set(case.get("authoritative_source_ids", [])) <= doc_ids:
            raise ValueError("Benchmark references unknown authoritative sources")
        if scan(json.dumps(case)):
            raise ValueError("Benchmark has sensitive-pattern findings")
    # Connected components preserve ticket, issue cluster, and lexical near duplicates.
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    sanitized = []
    for i, row in enumerate(rows):
        if (
            row.get("reviewed") is not True
            or row.get("pii_reviewed") is not True
            or not all(row.get(k) for k in ("case_id", "issue_cluster", "messages"))
        ):
            raise ValueError("Each example needs case/cluster IDs and explicit content/PII review")
        chat = row["messages"]
        if (
            len(chat) < 2
            or chat[0].get("role") != "user"
            or chat[-1].get("role") != "assistant"
            or not any(m.get("role") == "user" for m in chat)
            or any(
                m.get("role") not in ("user", "assistant")
                or not isinstance(m.get("content"), str)
                or not m["content"]
                for m in chat
            )
        ):
            raise ValueError(
                "Examples must contain user/assistant chat ending in an assistant reply"
            )
        text = " ".join(m["content"] for m in chat if m["role"] == "user")
        if any(similar(text, c["customer_query"]) for c in benchmark):
            raise ValueError("Training/benchmark lexical overlap; revise held-out groups")
        for j in range(i):
            other = rows[j]
            if (
                row["case_id"] == other["case_id"]
                or row["issue_cluster"] == other["issue_cluster"]
                or similar(
                    text, " ".join(m["content"] for m in other["messages"] if m["role"] == "user")
                )
            ):
                parent[find(i)] = find(j)
        context = row.get("source_ids", [])
        if not set(context) <= doc_ids:
            raise ValueError("Training example references unknown source IDs")
        source_rows = [d for d in docs if d["document_id"] in context]
        clean = [{"role": m["role"], "content": redact(m["content"])} for m in chat]
        first = next(i for i, m in enumerate(clean) if m["role"] == "user")
        built = (
            frozen_prompt.messages(clean[first]["content"], source_rows)
            if frozen_prompt
            else messages(clean[first]["content"], policy["instructions"], source_rows)
        )
        clean[first] = built[1]
        sanitized.append({"messages": [built[0]] + clean})
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(find(i), []).append(i)
    keys = sorted(groups)
    if len(keys) < 3:
        raise ValueError("At least three independent case/issue groups are needed")
    random.Random(seed).shuffle(keys)
    n_valid = max(1, round(len(keys) * 0.1))
    n_test = max(1, round(len(keys) * 0.1))
    assignments = {
        k: ("valid" if i < n_valid else "test" if i < n_valid + n_test else "train")
        for i, k in enumerate(keys)
    }
    from .structure import build_index

    structure = build_index(docs)
    output.mkdir(parents=True)
    (output / "sft").mkdir()
    counts = {}
    for split in ("train", "valid", "test"):
        selected = [sanitized[i] for i in range(len(rows)) if assignments[find(i)] == split]
        dump_jsonl(output / "sft" / f"{split}.jsonl", selected)
        counts[split] = len(selected)
    dump_json(output / "raw_manifest.json", manifest)
    dump_json(output / "structure.json", structure)
    dump_jsonl(output / "knowledge.jsonl", docs)
    dump_jsonl(output / "benchmark.jsonl", benchmark)
    dump_json(output / "policy.json", policy)
    dump_json(
        output / "preparation.json",
        {
            "seed": seed,
            "prompt_variant": "frozen_original" if frozen_prompt else "support_scaffold",
            "prompt_sha256": frozen_prompt.sha256 if frozen_prompt else None,
            "counts": counts,
            "groups": len(groups),
            "benchmark_sha256": digest(output / "benchmark.jsonl"),
            "synthetic": policy.get("synthetic", False),
            "limitations": [
                "Regex cannot detect all PII; human review required",
                "Lexical duplicate checks do not detect all semantic overlap",
            ],
            "assignments": [
                {"case_id": r["case_id"], "split": assignments[find(i)]} for i, r in enumerate(rows)
            ],
        },
    )
    return counts
