"""Build source-bound supervision using document and addressed-section evidence."""

import argparse
import json
import random
import shutil
from pathlib import Path

from qlora_support.core import digest, dump_json, dump_jsonl, load_jsonl, messages
from qlora_support.data import similar
from qlora_support.lexical import bm25
from qlora_support.structure import build_index, evidence, leaves
from qlora_support.training import validate_completion


def build(bundle, recipe_path, rehearsal_path, final_path, model, output):
    if output.exists():
        raise ValueError("Use a new output directory")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    docs = load_jsonl(bundle / "knowledge.jsonl")
    lookup = {d["document_id"]: d for d in docs}
    index = build_index(docs)
    nodes = {}
    for node in leaves(index):
        nodes.setdefault(node["document_id"], []).append(node)
    if any(len(value) != 1 for value in nodes.values()):
        raise ValueError("This document-labeled curriculum requires one content leaf per document")
    policy = json.loads((bundle / "policy.json").read_text())["instructions"]
    recipe = json.loads(recipe_path.read_text())
    final = load_jsonl(final_path)
    final_questions = [r["customer_query"] for r in final]
    train = load_jsonl(rehearsal_path)
    for row in train:
        validate_completion(tokenizer, row["messages"])
    provenance, seen = [], set()
    rng = random.Random(20261007)
    for row in recipe:
        if row["id"] in seen or row.get("reviewed") is not True:
            raise ValueError("Unique IDs and explicit source review are required")
        seen.add(row["id"])
        if not row["sources"] or not set(row["sources"]) <= lookup.keys():
            raise ValueError("Every answer must reference existing source documents")
        history = row.get("history", [])
        if len(history) > 8 or any(m.get("role") not in ("user", "assistant") for m in history):
            raise ValueError("Invalid history")
        queries = [m["content"] for m in history if m["role"] == "user"] + [row["query"]]
        if any(similar(q, held) for q in queries for held in final_questions):
            raise ValueError("Supplement overlaps final questions: " + row["id"])
        gold = [lookup[s] for s in row["sources"]]
        distractors = [d for d in bm25("\n".join(queries), docs, len(docs))
                       if d["document_id"] not in row["sources"]]
        for context in ("gold", "mixed"):
            selected = gold.copy()
            if context == "mixed":
                selected += distractors[:max(0, 3 - len(gold))]
                rng.shuffle(selected)
            for style in ("document", "heading_path_v1"):
                sources = selected
                if style == "heading_path_v1":
                    ranked = [(0.0, nodes[d["document_id"]][0]) for d in selected]
                    sources = evidence(ranked, len(ranked), 12000, style)
                scaffold = messages(row["query"], policy, sources)
                chat = [scaffold[0], *history, scaffold[1],
                        {"role": "assistant", "content": row["answer"]}]
                tokens, _ = validate_completion(tokenizer, chat)
                if len(tokens) > 1024:
                    raise ValueError("Complete example exceeds token budget: " + row["id"])
                train.append({"messages": chat})
                provenance.append({
                    "recipe_id": row["id"], "train_index": len(train) - 1,
                    "context": context, "evidence_format": style,
                    "authoritative_source_ids": row["sources"],
                    "retrieved_source_ids": [d["document_id"] for d in sources],
                    "original_source_ids": sorted({s for d in gold for s in d["source_ids"]}),
                    "tokens": len(tokens), "synthetic": True,
                    "review": "Agent source check; not independent human validation",
                })
    max_tokens = max(len(validate_completion(tokenizer, r["messages"])[0]) for r in train)
    if max_tokens > 1024:
        raise ValueError("Rehearsal exceeds token budget")
    shutil.copytree(bundle, output)
    dump_jsonl(output / "sft/train.jsonl", train)
    dump_jsonl(output / "context_provenance.jsonl", provenance)
    manifest = {
        "method": "source_bound_context_curriculum_v1", "seed": 20261007,
        "source_bundle": str(bundle), "source_preparation_sha256": digest(bundle / "preparation.json"),
        "rehearsal_sha256": digest(rehearsal_path), "recipe_sha256": digest(recipe_path),
        "corpus_sha256": index["corpus_sha256"], "final_questions_sha256": digest(final_path),
        "benchmark_sha256": digest(bundle / "benchmark.jsonl"),
        "rehearsal_count": len(train) - len(provenance), "new_contexts": len(provenance),
        "new_authored_cases": len(recipe), "max_tokens": max_tokens,
        "counts": {s: len(load_jsonl(output / "sft" / (s + ".jsonl")))
                   for s in ("train", "valid", "test")},
        "note": "Rehearsal plus new source-bound cases; existing full training pool is preserved in parent. "
                "No new policy facts. Corpus, validation, behavior test and benchmark unchanged. "
                "This preparation does not claim independent human review.",
    }
    dump_json(output / "preparation.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "recipe", "rehearsal", "final", "model", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.bundle, args.recipe, args.rehearsal, args.final,
                           args.model, args.output), indent=2))
