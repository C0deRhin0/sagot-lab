"""Build compact complete-ToC supervision from the same reviewed source recipe."""

import argparse
import json
from pathlib import Path

from qlora_support.core import digest, dump_json, dump_jsonl, load_jsonl
from qlora_support.data import similar
from qlora_support.structure import build_index, leaves, retrieval_label, retrieval_messages


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "recipe", "final-benchmark", "model", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--prompt-format", default="compact_v3", choices=[
        "compact_v3", "leaf_code_v1", "leaf_code_outline_v1"
    ])
    a = p.parse_args()
    if a.output.exists():
        raise ValueError("Use a new dataset directory")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(a.model), local_files_only=True)
    index = build_index(load_jsonl(a.bundle / "knowledge.jsonl"))
    recipe = json.loads(a.recipe.read_text())
    final = load_jsonl(a.final_benchmark)
    splits = {k: [] for k in ("train", "valid", "test")}
    provenance = []
    lengths = []
    for item in recipe:
        nodes = [n for n in leaves(index) if n["document_id"] == item["id"]]
        if len(nodes) != 1:
            raise ValueError("Recipe needs exactly one content leaf per topic")
        for split, queries in [
            ("train", item["train"][:-1]),
            ("valid", [item["valid"]]),
            ("test", item["train"][-1:]),
        ]:
            for query in queries:
                if any(similar(query, c["customer_query"]) for c in final):
                    raise ValueError("Supervision overlaps the frozen final questions")
                row = {
                    "messages": retrieval_messages(query, index, a.prompt_format)
                    + [
                        {
                            "role": "assistant",
                            "content": retrieval_label(nodes[0], index, a.prompt_format),
                        }
                    ]
                }
                length = len(
                    tokenizer.apply_chat_template(row["messages"], tokenize=True, return_dict=False)
                )
                if length > 2048:
                    raise ValueError("Complete retriever example too long")
                lengths.append(length)
                splits[split].append(row)
                provenance.append(
                    {
                        "split": split,
                        "query": query,
                        "document_id": item["id"],
                        "leaf_id": nodes[0]["node_id"],
                        "source_ids": item["source_ids"],
                    }
                )
    a.output.mkdir(parents=True)
    for split, rows in splits.items():
        dump_jsonl(a.output / (split + ".jsonl"), rows)
    dump_json(a.output / "structure.json", index)
    dump_jsonl(a.output / "provenance.jsonl", provenance)
    manifest = {
        "method": "stair_local_adaptation",
        "prompt_format": a.prompt_format,
        "corpus_sha256": index["corpus_sha256"],
        "benchmark_sha256": digest(a.bundle / "benchmark.jsonl"),
        "final_benchmark_excluded_sha256": digest(a.final_benchmark),
        "recipe_sha256": digest(a.recipe),
        "counts": {s: len(r) for s, r in splits.items()},
        "max_length": max(lengths),
        "split_hashes": {s + ".jsonl": digest(a.output / (s + ".jsonl")) for s in splits},
        "review": "Agent-derived labels. Same-topic development. Retriever test phrases occur in support SFT and BM25 query expansion, so only the separately frozen final set supports pipeline testing.",
    }
    dump_json(a.output / "retriever_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
