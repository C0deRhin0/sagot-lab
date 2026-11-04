"""Build deterministic distractor-context training without changing held-out questions."""

import argparse
import json
import random
from pathlib import Path

from qlora_support.core import digest, dump_json, dump_jsonl, load_jsonl, messages
from qlora_support.lexical import bm25


def augment(source, output, model):
    from transformers import AutoTokenizer
    from mlx_lm.tuner.datasets import ChatDataset

    if output.exists():
        raise ValueError("Use a new bundle")
    rng = random.Random(73)
    docs = load_jsonl(source / "knowledge.jsonl")
    policy = json.loads((source / "policy.json").read_text())["instructions"]
    lookup = {d["document_id"]: d for d in docs}
    train = load_jsonl(source / "sft/train.jsonl")
    valid = load_jsonl(source / "sft/valid.jsonl")
    audit = []

    def contexts(row, split, index):
        data = json.loads(row["messages"][1]["content"])
        query = data["customer_message"]
        ids = [d["source_id"] for d in data["retrieved_sources"]]
        answer = row["messages"][-1]["content"]
        if len(ids) == 1:
            gold = lookup[ids[0]]
            rest = [d for d in docs if d["document_id"] != ids[0]]
            variants = [[gold, *rng.sample(rest, 2)]]
            if split == "train":
                retrieved = [d for d in bm25(query, docs, 3) if d["document_id"] != ids[0]]
                variants.append([gold, *retrieved[:2]])
        elif not ids and query.startswith("Walang available na policy details."):
            # A no-evidence target must not receive its own answering document.
            return []
        elif not ids:
            # Generic greetings/refusals must not turn into unrelated FAQ answers.
            # Evidence-dropout questions also retain their stated lack of relevant policy.
            variants = [rng.sample(docs, 3)]
        else:
            raise ValueError("Expected original single-evidence examples")
        result = []
        for selected in variants:
            rng.shuffle(selected)
            result.append(
                {
                    "messages": messages(query, policy, selected)
                    + [{"role": "assistant", "content": answer}]
                }
            )
            audit.append(
                {
                    "split": split,
                    "original_row": index,
                    "query": query,
                    "gold_ids": ids,
                    "context_ids": [d["document_id"] for d in selected],
                    "synthetic": True,
                }
            )
        return result

    augmented = list(train)
    for index, row in enumerate(train):
        augmented.extend(contexts(row, "train", index))
    development = [contexts(row, "valid", index)[0] for index, row in enumerate(valid)]
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    lengths = []
    for rows in (augmented, development):
        ds = ChatDataset(rows, tokenizer, mask_prompt=True)
        for row in ds:
            ids, offset = ds.process(row)
            if offset >= len(ids) - 1 or len(ids) > 1536:
                raise ValueError("Complete example does not fit")
            lengths.append(len(ids))
    output.mkdir(parents=True)
    (output / "sft").mkdir()
    for name in ("knowledge.jsonl", "policy.json", "structure.json", "benchmark.jsonl"):
        (output / name).write_bytes((source / name).read_bytes())
    dump_jsonl(output / "sft/train.jsonl", augmented)
    dump_jsonl(output / "sft/valid.jsonl", development)
    (output / "sft/test.jsonl").write_bytes((source / "sft/test.jsonl").read_bytes())
    dump_jsonl(output / "context_provenance.jsonl", audit)
    dump_json(
        output / "preparation.json",
        {
            "method": "source_bound_synthetic_distractor_v4",
            "source_bundle": str(source),
            "source_train_sha256": digest(source / "sft/train.jsonl"),
            "benchmark_sha256": digest(output / "benchmark.jsonl"),
            "counts": {
                "train": len(augmented),
                "valid": len(development),
                "test": len(load_jsonl(output / "sft/test.jsonl")),
            },
            "max_tokens": max(lengths),
            "seed": 73,
            "review": "Agent augmentation; targets unchanged, distractors only from the approved corpus. Same-topic development, final test excluded.",
        },
    )
    print((output / "preparation.json").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", required=True)
    a = p.parse_args()
    augment(a.source, a.output, a.model)
