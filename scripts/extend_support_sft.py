"""Add reviewed, source-bound language and dialogue examples to an immutable bundle."""

import argparse
import json
import random
import shutil
from pathlib import Path

from qlora_support.core import digest, dump_json, dump_jsonl, load_jsonl, messages
from qlora_support.data import similar
from qlora_support.lexical import bm25
from qlora_support.training import validate_completion


def extend(bundle, supplement, final, model, output):
    if output.exists():
        raise ValueError("Use a new immutable bundle directory")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    docs = load_jsonl(bundle / "knowledge.jsonl")
    lookup = {d["document_id"]: d for d in docs}
    policy = json.loads((bundle / "policy.json").read_text())["instructions"]
    recipe = json.loads(supplement.read_text())
    final_questions = [r["customer_query"] for r in load_jsonl(final)]
    train = load_jsonl(bundle / "sft/train.jsonl")
    audit = []
    rng = random.Random(20261005)
    seen = set()
    for row in recipe:
        if row["id"] in seen or row.get("reviewed") is not True:
            raise ValueError("Supplement needs unique IDs and explicit source review")
        seen.add(row["id"])
        if any(similar(row["query"], q) for q in final_questions):
            raise ValueError("Supplement overlaps the frozen final questions: " + row["id"])
        gold = [lookup[i] for i in row["sources"]]
        history = row.get("history", [])
        if len(history) > 8 or any(m.get("role") not in ("user", "assistant") for m in history):
            raise ValueError("Invalid conversation history")
        query = "\n".join([m["content"] for m in history if m["role"] == "user"] + [row["query"]])
        distractors = [d for d in bm25(query, docs, len(docs)) if d["document_id"] not in row["sources"]]
        for context_kind in ("gold", "mixed"):
            evidence = gold.copy()
            if context_kind == "mixed":
                evidence += distractors[:max(0, 3 - len(gold))]
                rng.shuffle(evidence)
            scaffold = messages(row["query"], policy, evidence)
            chat = [scaffold[0], *history, scaffold[1], {"role": "assistant", "content": row["answer"]}]
            ids, _ = validate_completion(tokenizer, chat)
            if len(ids) > 1024:
                raise ValueError("Complete supplement exceeds token budget: " + row["id"])
            train.append({"messages": chat})
            audit.append({
                "id": row["id"], "context": context_kind, "tokens": len(ids),
                "source_ids": row["sources"], "original_source_ids": sorted({
                    source for doc in gold for source in doc.get("source_ids", [])
                }), "synthetic": True, "review": "agent source review; no independent human review",
            })
    shutil.copytree(bundle, output)
    dump_jsonl(output / "sft/train.jsonl", train)
    dump_jsonl(output / "supplement_provenance.jsonl", audit)
    manifest = json.loads((output / "preparation.json").read_text())
    manifest.update({
        "method": "source_bound_language_dialogue_extension",
        "source_bundle": str(bundle),
        "source_train_sha256": digest(bundle / "sft/train.jsonl"),
        "seed": 20261005,
        "review": "Agent-authored source-bound language/dialogue supplement; not independently human reviewed.",
        "parent_preparation_sha256": digest(bundle / "preparation.json"),
        "supplement_sha256": digest(supplement),
        "final_benchmark_excluded_sha256": digest(final),
        "counts": {s: len(load_jsonl(output / "sft" / (s + ".jsonl"))) for s in ("train", "valid", "test")},
        "supplement_examples": len(audit),
        "supplement_max_tokens": max(r["tokens"] for r in audit),
        "max_tokens": max(
            len(validate_completion(tokenizer, row["messages"])[0])
            for split in ("train", "valid", "test")
            for row in load_jsonl(output / "sft" / (split + ".jsonl"))
        ),
        "note": "Corpus, policy, development and final questions unchanged. Supplement extends only training.",
    })
    dump_json(output / "preparation.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "supplement", "final", "model", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    extend(args.bundle, args.supplement, args.final, args.model, args.output)
