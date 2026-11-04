"""Capture full learned rankings on explicitly selected development/test questions."""

import argparse
import json
import time
from pathlib import Path

import yaml
from qlora_support.core import digest, dump_json, load_jsonl
from qlora_support.evaluation import retrieval_metrics
from qlora_support.runtime import Engine
from qlora_support.stair import LearnedRetriever


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    cases = load_jsonl(args.cases)
    out = Path(args.output)
    if out.exists():
        raise ValueError("Use a new output directory")
    out.mkdir(parents=True)
    engine = Engine(config)
    retriever = LearnedRetriever(config["structured_retrieval"], engine.index)
    dump_json(
        out / "manifest.json",
        {
            "cases_sha256": digest(args.cases),
            "config": config,
            "adapter_sha256": digest(
                Path(config["structured_retrieval"]["adapter"]) / "adapters.safetensors"
            ),
            "corpus_sha256": engine.index["corpus_sha256"],
            "implementation_sha256": digest(
                Path(__file__).parent.parent / "src/qlora_support/stair.py"
            ),
        },
    )
    results = []
    with (out / "rankings.jsonl").open("x") as f:
        for case in cases:
            start = time.perf_counter()
            ranks = retriever.rank(case["customer_query"])
            ids = [node["document_id"] for _, node in ranks]
            row = {
                "eval_id": case["eval_id"],
                "ranked_ids": ids,
                "scores": [score for score, _ in ranks],
                "metrics": retrieval_metrics(ids, case.get("authoritative_source_ids")),
                "latency_ms": (time.perf_counter() - start) * 1000,
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            results.append(row)
            print(case["eval_id"], ids[:3], flush=True)
    measured = [r["metrics"] for r in results if r["metrics"]]
    dump_json(
        out / "metrics.json",
        {k: sum(r[k] for r in measured) / len(measured) for k in measured[0]} if measured else {},
    )


if __name__ == "__main__":
    main()
