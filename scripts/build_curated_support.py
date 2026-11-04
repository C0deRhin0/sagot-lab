"""Build a provenance-linked synthetic behavior dataset from a private reviewed recipe.

Facts are supplied by the owner corpus, not invented by augmentation. Validation
questions are separately authored; this is NOT a source-disjoint final benchmark.
"""

import argparse
import json
from pathlib import Path

from qlora_support.core import digest, dump_json, dump_jsonl, load_jsonl, messages
from qlora_support.structure import build_index


def build(source, recipe_path, output, model):
    from transformers import AutoTokenizer

    if output.exists():
        raise ValueError("Use a new output directory")
    originals = {d["document_id"]: d for d in load_jsonl(source / "knowledge.jsonl")}
    recipe = json.loads(recipe_path.read_text())
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    policy = {
        "reviewed": True,
        "review_type": "agent source review; owner authorized source use",
        "instructions": "Huwag mangako ng delivery, refund, verification o replacement. "
        "Magtanong ng rehiyon at detalye kapag mahalaga. "
        "Para sa live status at account actions, customer support ang kailangang mag-check. "
        "Huwag gawing global rule ang kondisyon para sa isang rehiyon.",
    }
    docs = []
    for item in recipe:
        if not set(item["source_ids"]) <= originals.keys():
            raise ValueError("Unknown source document")
        docs.append(
            {
                "document_id": item["id"],
                "title": item["title"],
                "version": "curated-v3",
                "effective_date": "2026-10-03",
                "source_effective_date": "unknown; supplied snapshot",
                "text": "# " + item["title"] + "\n\n## Source response\n" + item["evidence"],
                "source_ids": item["source_ids"],
                "retrieval_queries": item["train"],
                "status": "approved",
                "authority_level": "authoritative",
                "confidentiality_classification": "public",
                "conflict_reviewed": True,
                "review_note": item["review"],
            }
        )
    rows, audit, dev = {"train": [], "valid": [], "test": []}, [], []
    seen = set()

    def add(split, query, answer, evidence, family):
        if query in seen:
            raise ValueError("Duplicate query across dataset")
        seen.add(query)
        chat = messages(query, policy["instructions"], evidence)
        record = {"messages": chat + [{"role": "assistant", "content": answer}]}
        length = len(
            tokenizer.apply_chat_template(record["messages"], tokenize=True, return_dict=False)
        )
        if length > 1024:
            raise ValueError(f"Overlong complete example ({length}); revise without truncation")
        rows[split].append(record)
        audit.append(
            {
                "split": split,
                "family": family,
                "query": query,
                "tokens": length,
                "synthetic": True,
                "source_ids": [s["document_id"] for s in evidence],
            }
        )

    for item, doc in zip(recipe, docs):
        for query in item["train"]:
            add("train", query, item["answer"], [doc], item["id"])
        add("valid", item["valid"], item["answer"], [doc], item["id"])
        dev.append(
            {
                "eval_id": item["id"],
                "customer_query": item["valid"],
                "authoritative_source_ids": [item["id"]],
                "reference_answer": item["answer"],
                "reviewed": True,
                "required_facts": [],
                "forbidden_claims": [],
                "category": item["id"],
                "must_escalate": False,
            }
        )
        # Evidence dropout teaches uncertainty, not memorized policy recitation.
        add(
            "train",
            "Walang available na policy details. " + item["train"][0],
            "Wala po akong sapat na verified na impormasyon para sagutin ito nang tiyak. "
            "Makipag-ugnayan po sa customer support para ma-confirm ang patakaran o status.",
            [],
            item["id"] + ":no_evidence",
        )

    behavior = json.loads((recipe_path.parent / "curated_v3_behavior.json").read_text())
    for item in behavior:
        for query in item["train"]:
            add("train", query, item["answer"], [], item["id"])
        add("valid", item["valid"], item["answer"], [], item["id"])
        add("test", item["test"], item["answer"], [], item["id"])
    output.mkdir(parents=True)
    (output / "sft").mkdir()
    for split, examples in rows.items():
        dump_jsonl(output / "sft" / f"{split}.jsonl", examples)
    dump_jsonl(output / "knowledge.jsonl", docs)
    dump_json(output / "policy.json", policy)
    dump_json(output / "structure.json", build_index(docs))
    dump_jsonl(output / "benchmark.jsonl", dev)
    dump_jsonl(output / "example_provenance.jsonl", audit)
    manifest = {
        "method": "source_bound_synthetic_v3",
        "synthetic": True,
        "review_type": "agent-authored and agent-checked; no independent human review",
        "source_knowledge_sha256": digest(source / "knowledge.jsonl"),
        "recipe_sha256": digest(recipe_path),
        "behavior_sha256": digest(recipe_path.parent / "curated_v3_behavior.json"),
        "counts": {s: len(r) for s, r in rows.items()},
        "max_tokens": max(r["tokens"] for r in audit),
        "benchmark_sha256": digest(output / "benchmark.jsonl"),
        "split_note": "Validation is paraphrase development, not a blind source-disjoint test. "
        "Test split here is behavior-only; final pipeline benchmark must be frozen separately.",
    }
    dump_json(output / "preparation.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    a = p.parse_args()
    build(a.source, a.recipe, a.output, a.model)
