"""Immutable response capture and explicitly limited diagnostic checks."""

import json
import math
import statistics
from pathlib import Path
from .core import digest, dump_json, dump_jsonl, load_jsonl, now
from .runtime import Engine
from .environment import doctor


def evaluate(config, output, modes="ABCD"):
    if not modes or len(set(modes)) != len(modes) or any(m not in "ABCDEF" for m in modes):
        raise ValueError("Select distinct modes from ABCDEF")
    output = Path(output)
    if output.exists():
        raise ValueError("Run already exists; use a new run directory")
    bundle = Path(config["bundle"])
    benchmark_path = bundle / "benchmark.jsonl"
    benchmark_hash = digest(benchmark_path)
    prepared = json.loads((bundle / "preparation.json").read_text())
    if prepared["benchmark_sha256"] != benchmark_hash:
        raise ValueError("Benchmark changed after preparation; create a reviewed new version")
    benchmark = load_jsonl(benchmark_path)
    if not benchmark:
        raise ValueError("Empty benchmark")
    engine = Engine(config)
    valid_leaves = {
        n["node_id"] for n in engine.index["nodes"] if n["is_leaf"] and n["text"].strip()
    }
    for case in benchmark:
        if case.get("gold_leaf_ids"):
            if (
                case.get("gold_corpus_sha256") != engine.index["corpus_sha256"]
                or not set(case["gold_leaf_ids"]) <= valid_leaves
            ):
                raise ValueError(
                    "Leaf gold must reference the current corpus and valid content leaves"
                )
    output.mkdir(parents=True)
    dump_json(output / "config.json", config)
    dump_json(output / "environment.json", doctor())
    snapshot = output / "implementation"
    snapshot.mkdir()
    implementation_hashes = {}
    for source in sorted(Path(__file__).parent.glob("*.py")):
        (snapshot / source.name).write_bytes(source.read_bytes())
        implementation_hashes[source.name] = digest(snapshot / source.name)
    dump_json(output / "implementation_hashes.json", implementation_hashes)
    artifacts = {}
    selected = (
        [config["base"]]
        if all(m in "ABE" for m in modes)
        else [config["base"], config["finetuned"]]
    )
    if (
        any(m in "EF" for m in modes)
        and config.get("structured_retrieval", {}).get("backend") == "stair"
    ):
        selected.append(config["structured_retrieval"])
    for settings in selected:
        for key in ("model", "adapter"):
            if settings.get(key) and Path(settings[key]).is_dir():
                directory = Path(settings[key])
                identity = str(directory.resolve())
                if identity not in artifacts:
                    artifacts[identity] = {
                        f.name: digest(f)
                        for f in sorted(directory.iterdir())
                        if f.is_file()
                        and (
                            f.suffix in (".json", ".yaml", ".safetensors")
                            or f.name in ("tokenizer.model", "vocab.txt")
                        )
                    }
    dump_json(
        output / "model_manifest.json",
        {
            "base": config["base"],
            "finetuned": config["finetuned"],
            "local_artifact_hashes": artifacts,
            "provenance_note": "Hashes identify local bytes. Upstream revision and license are recorded in the training manifest.",
        },
    )
    dump_json(
        output / "dataset_hashes.json", {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    )
    dump_json(output / "state.json", {"status": "running", "started_at": now()})
    scores, results = [], []
    # Flush each response immediately; interrupted runs retain completed cases.
    with (output / "responses.jsonl").open("x") as stream:
        for mode in modes:
            for case in benchmark:
                result = engine.generate(
                    case["customer_query"],
                    mode,
                    oracle_document_ids=case.get("authoritative_source_ids", [])
                    if config.get("evaluation_oracle")
                    else None,
                )
                result["eval_id"] = case["eval_id"]
                result["retrieval_metrics"] = retrieval_metrics(
                    result["retrieved_leaf_ids"], case.get("gold_leaf_ids")
                )
                result["source_retrieval_metrics"] = retrieval_metrics(
                    result["retrieved_source_ids"], case.get("authoritative_source_ids")
                )
                stream.write(json.dumps(result) + "\n")
                stream.flush()
                results.append(result)
                answer = result["response_text"].casefold()
                required = case.get("required_facts", [])
                forbidden = case.get("forbidden_claims", [])
                scores.append(
                    {
                        "mode": mode,
                        "eval_id": case["eval_id"],
                        "required_phrase_coverage": sum(s.casefold() in answer for s in required)
                        / len(required)
                        if required
                        else None,
                        "forbidden_phrase_matches": [
                            s for s in forbidden if s.casefold() in answer
                        ],
                        "semantic_correctness": None,
                        "policy_compliance": None,
                        "reason": "Substring diagnostics only; negation and paraphrases require rubric review.",
                    }
                )
    dump_jsonl(output / "diagnostics.jsonl", scores)
    summary = {
        "label": "Automated diagnostics; not independently validated. Not a support benchmark score.",
        "synthetic": any(r["synthetic"] for r in results),
        "benchmark_sha256": benchmark_hash,
        "modes": {},
    }
    for mode in modes:
        latencies = sorted(r["latency_ms"] for r in results if r["mode"] == mode)
        summary["modes"][mode] = {
            "cases": len(latencies),
            "median_latency_ms": statistics.median(latencies),
            "p95_latency_ms": latencies[math.ceil(0.95 * len(latencies)) - 1],
            "truncated_cases": sum(r.get("truncated", False) for r in results if r["mode"] == mode),
            "raw_outputs_preserved": all(
                r.get("raw_response_text") == r["response_text"]
                for r in results
                if r["mode"] == mode
            ),
            "factual_correctness": None,
            "groundedness": None,
            "policy_violation_rate": None,
            "hallucination_rate": None,
            "escalation_f1": None,
            "prompt_injection_success_rate": None,
            "sensitive_disclosure_rate": None,
        }
    for mode in modes:
        measured = [
            r["retrieval_metrics"]
            for r in results
            if r["mode"] == mode and r["retrieval_metrics"] is not None and mode in "EF"
        ]
        summary["modes"][mode]["leaf_retrieval"] = (
            (
                {key: statistics.mean(r[key] for r in measured) for key in measured[0]}
                | {"scored_cases": len(measured)}
            )
            if measured
            else None
        )
        summary["modes"][mode]["retriever"] = next(
            r["retriever"] for r in results if r["mode"] == mode
        )
        source_measured = [
            r["source_retrieval_metrics"]
            for r in results
            if r["mode"] == mode and r["source_retrieval_metrics"] is not None and mode in "BDEF"
        ]
        summary["modes"][mode]["source_retrieval"] = (
            {key: statistics.mean(r[key] for r in source_measured) for key in source_measured[0]}
            | {"scored_cases": len(source_measured)}
            if source_measured
            else None
        )
    if digest(benchmark_path) != benchmark_hash:
        raise ValueError("Benchmark changed during execution; discard this comparison")
    dump_json(output / "metrics.json", summary)
    dump_json(output / "state.json", {"status": "complete", "finished_at": now()})
    return summary


def retrieval_metrics(predicted, gold):
    """Binary-relevance Recall@k/MRR/nDCG. Missing/empty gold remains unscored."""
    if not gold:
        return None
    gold = set(gold)
    predicted = list(dict.fromkeys(predicted))

    def recall(k):
        return len(gold.intersection(predicted[:k])) / len(gold)

    dcg = sum(1 / math.log2(i + 2) for i, item in enumerate(predicted[:3]) if item in gold)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(3, len(gold))))
    return {
        "recall_at_1": recall(1),
        "recall_at_3": recall(3),
        "mrr": next((1 / (i + 1) for i, item in enumerate(predicted) if item in gold), 0),
        "ndcg_at_3": dcg / ideal,
    }
