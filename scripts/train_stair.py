"""Gated local training for the separate STAIR retriever adapter."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml
from qlora_support.core import digest, dump_json, load_jsonl
from qlora_support.environment import doctor
from qlora_support.runtime import offline
from qlora_support.structure import build_index
from qlora_support.training import validate_completion


def validate(config, gates, bundle):
    for key in (
        "data_reviewed",
        "semantic_leakage_reviewed",
        "model_license_reviewed",
        "corpus_ingestion_approved",
        "baseline_reviewed",
    ):
        if gates.get(key) is not True:
            raise ValueError("Retriever readiness review is incomplete: " + key)
    if not gates.get("base_model_id") or not gates.get("base_revision"):
        raise ValueError("Verified retriever base identity/revision required")
    model, data = Path(config["model"]), Path(config["data"])
    if digest(model / "config.json") != gates.get("model_config_sha256"):
        raise ValueError("Model configuration hash mismatch")
    if json.loads((model / "config.json").read_text()).get("quantization", {}).get("bits") != 4:
        raise ValueError("A local 4-bit MLX model is required")
    if not list(model.glob("*.safetensors")):
        raise ValueError("Model weights missing")
    manifest = json.loads((data / "retriever_manifest.json").read_text())
    current = build_index(load_jsonl(bundle / "knowledge.jsonl"))
    if manifest["corpus_sha256"] != current["corpus_sha256"]:
        raise ValueError("Retriever supervision references a stale corpus")
    if digest(bundle / "benchmark.jsonl") != manifest["benchmark_sha256"]:
        raise ValueError("Benchmark changed after retriever preparation")
    for split in ("train", "valid", "test"):
        name = split + ".jsonl"
        if digest(data / name) != manifest["split_hashes"][name] or not load_jsonl(data / name):
            raise ValueError("Retrieval split empty or changed")
    baseline_path = Path(gates["baseline_responses"])
    baseline = load_jsonl(baseline_path)
    ids = {r["eval_id"] for r in load_jsonl(bundle / "benchmark.jsonl")}
    for mode in "AB":
        rows = [r for r in baseline if r["mode"] == mode]
        if (
            len(rows) != len(ids)
            or {r["eval_id"] for r in rows} != ids
            or any(r.get("synthetic", True) for r in rows)
        ):
            raise ValueError("Complete measured A/B baseline required before retriever training")
    hashes = json.loads((baseline_path.parent / "dataset_hashes.json").read_text())
    if hashes.get("benchmark.jsonl") != manifest["benchmark_sha256"]:
        raise ValueError("Baseline benchmark does not match")
    if config.get("report_to") or config.get("trust_remote_code") or config.get("hf_dataset"):
        raise ValueError("External tracking, code and dataset loading are disabled")
    if config.get("fine_tune_type") != "lora" or config.get("train") is not True:
        raise ValueError("Expected supervised LoRA on a quantized base")
    if Path(config["adapter_path"]).exists():
        raise ValueError("Adapter output already exists")
    return manifest


def check_lengths(config):
    # Never silently truncate the complete ToC or the gold leaf completion.
    offline()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config["model"], local_files_only=True, trust_remote_code=False
    )
    for split in ("train", "valid", "test"):
        for row in load_jsonl(Path(config["data"]) / (split + ".jsonl")):
            ids, _ = validate_completion(tokenizer, row["messages"])
            if len(ids) > config["max_seq_length"]:
                raise ValueError(
                    "Retriever training example exceeds token limit; partition/review ToC before training"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "gates", "bundle", "run"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    gates = json.loads(Path(args.gates).read_text())
    manifest = validate(config, gates, Path(args.bundle))
    check_lengths(config)
    run = Path(args.run)
    if run.exists():
        raise ValueError("Run output already exists")
    command = [
        sys.executable,
        str(Path(__file__).with_name("train_mlx.py")),
        "--config",
        args.config,
    ]
    print("Validated local retriever command:", " ".join(command))
    if not args.execute:
        return
    offline()
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(config))
    dump_json(run / "gates.json", gates)
    dump_json(run / "environment.json", doctor())
    dump_json(run / "retriever_manifest.json", manifest)
    dump_json(
        run / "model_manifest.json",
        {
            "base_model_id": gates["base_model_id"],
            "base_revision": gates["base_revision"],
            "hashes": {f.name: digest(f) for f in Path(config["model"]).iterdir() if f.is_file()},
        },
    )
    dump_json(run / "state.json", {"status": "running"})
    with (run / "stdout.log").open("x") as stdout, (run / "stderr.log").open("x") as stderr:
        result = subprocess.run(command, stdout=stdout, stderr=stderr, env=os.environ.copy())
    adapter = Path(config["adapter_path"])
    completed = result.returncode == 0 and (adapter / "adapters.safetensors").is_file()
    if completed:
        dump_json(adapter / "retriever_manifest.json", manifest)
    dump_json(
        run / "state.json",
        {
            "status": "trained_unvalidated" if completed else "failed",
            "exit_code": result.returncode,
        },
    )
    raise SystemExit(0 if completed else 1)


if __name__ == "__main__":
    main()
