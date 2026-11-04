#!/usr/bin/env python3
"""Build a clean FAQ-only SFT bundle and a source-disjoint held-out benchmark.

This intentionally excludes historical support replies.  Those replies may be
useful retrieval supervision, but are not reliable answer-style targets.
"""

import argparse
import json
import random
import re
from pathlib import Path

from qlora_support.core import digest, dump_json, dump_jsonl, load_jsonl, messages
from qlora_support.structure import build_index, leaves


def faq_parts(document):
    question = re.search(r"## Customer question\n(.+?)(?:\n\n##|$)", document["text"], re.S)
    answer = re.search(r"## Source response\n(.+)$", document["text"], re.S)
    if not question or not answer:
        raise ValueError("Each FAQ document must have Customer question and Source response")
    return question.group(1).strip(), answer.group(1).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True, help="Prepared, owner-approved FAQ bundle")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout", type=int, default=7)
    parser.add_argument("--model", help="Local MLX model used for token-length validation")
    parser.add_argument("--max-seq-length", type=int, default=768)
    args = parser.parse_args()
    source, output = Path(args.bundle), Path(args.output)
    if output.exists():
        raise ValueError("Output exists; use a new versioned directory")
    docs = load_jsonl(source / "knowledge.jsonl")
    policy = json.loads((source / "policy.json").read_text())
    if policy.get("reviewed") is not True or len(docs) <= args.holdout + 6:
        raise ValueError("Reviewed policy and sufficient FAQ documents are required")

    ids = [document["document_id"] for document in docs]
    random.Random(args.seed).shuffle(ids)
    holdout_ids = set(ids[: args.holdout])
    index = build_index(docs)
    response_leaves = {
        node["document_id"]: node["node_id"]
        for node in leaves(index)
        if node["title"] == "Source response"
    }
    output.mkdir(parents=True)
    (output / "sft").mkdir()
    rows = {"train": [], "valid": [], "test": []}
    tokenizer = None
    if args.model:
        from mlx_lm import load

        _, tokenizer = load(args.model, tokenizer_config={"trust_remote_code": False})
    train_docs = [document for document in docs if document["document_id"] not in holdout_ids]
    skipped_for_length = []
    for number, document in enumerate(train_docs):
        question, answer = faq_parts(document)
        split = "valid" if number % 10 == 0 else "test" if number % 10 == 1 else "train"
        for prompt in (
            question,
            "Kailangan ko po ng tulong: " + question,
            "Pwede po ba ninyo akong tulungan? " + question,
        ):
            record = {
                "messages": messages(prompt, policy["instructions"], [document])
                + [{"role": "assistant", "content": answer}]
            }
            if (
                tokenizer
                and len(tokenizer.apply_chat_template(record["messages"], tokenize=True))
                > args.max_seq_length
            ):
                skipped_for_length.append(document["document_id"])
                continue
            rows[split].append(record)
    if not all(rows.values()):
        raise ValueError("Clean SFT needs nonempty train/valid/test splits")
    for split, value in rows.items():
        dump_jsonl(output / "sft" / f"{split}.jsonl", value)
    benchmark = []
    for number, document in enumerate(docs, start=1):
        if document["document_id"] not in holdout_ids:
            continue
        question, answer = faq_parts(document)
        benchmark.append(
            {
                "eval_id": f"clean-faq-{number:03d}",
                "customer_query": question,
                "authoritative_source_ids": [document["document_id"]],
                "gold_leaf_ids": [response_leaves[document["document_id"]]],
                "gold_corpus_sha256": index["corpus_sha256"],
                "required_facts": [answer[:80]],
                "forbidden_claims": [],
                "must_escalate": False,
                "required_clarifications": [],
                "category": document["title"],
                "security_tags": [],
                "reviewed": True,
            }
        )
    dump_jsonl(output / "knowledge.jsonl", docs)
    dump_json(output / "policy.json", policy)
    dump_json(output / "structure.json", index)
    dump_jsonl(output / "benchmark.jsonl", benchmark)
    dump_json(
        output / "preparation.json",
        {
            "method": "faq_only_clean_sft_v1",
            "seed": args.seed,
            "excluded_historical_support_replies": True,
            "max_seq_length": args.max_seq_length if tokenizer else None,
            "skipped_document_ids_for_length": sorted(set(skipped_for_length)),
            "holdout_document_ids": sorted(holdout_ids),
            "counts": {split: len(value) for split, value in rows.items()},
            "benchmark_sha256": digest(output / "benchmark.jsonl"),
        },
    )
    print(
        json.dumps(
            {
                "counts": {split: len(value) for split, value in rows.items()},
                "holdout": len(benchmark),
            }
        )
    )


if __name__ == "__main__":
    main()
