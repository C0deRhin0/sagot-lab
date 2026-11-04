"""Validate local training inputs and attestations, then optionally launch MLX."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml
from qlora_support.core import digest, dump_json, load_jsonl
from qlora_support.cli import doctor
from qlora_support.runtime import offline
from qlora_support.training import validate_completion


def validate(config, gates):
    for key in (
        "data_reviewed",
        "semantic_leakage_reviewed",
        "policy_reviewed",
        "baseline_reviewed",
        "model_license_reviewed",
    ):
        if gates.get(key) is not True:
            raise ValueError(f"Missing readiness attestation: {key}")
    if not gates.get("base_model_id") or not gates.get("base_revision"):
        raise ValueError("Verified base model identity/revision required")
    model = Path(config["model"])
    model_config = model / "config.json"
    if not model.is_dir() or not model_config.is_file():
        raise ValueError("Local model is missing")
    if digest(model_config) != gates["model_config_sha256"]:
        raise ValueError("Model config changed since verification")
    quant = json.loads(model_config.read_text()).get("quantization", {})
    if quant.get("bits") != 4:
        raise ValueError("Expected verified 4-bit MLX base for this QLoRA experiment")
    if not list(model.glob("*.safetensors")):
        raise ValueError("Local model weights missing")
    if config.get("resume_adapter_file"):
        if digest(config["resume_adapter_file"]) != gates.get("resume_adapter_sha256"):
            raise ValueError("Resume adapter is missing a matching reviewed hash")
    data = Path(config["data"])
    for name, expected in gates["sft_hashes"].items():
        if name not in ("train.jsonl", "valid.jsonl", "test.jsonl"):
            raise ValueError("Unexpected split name")
        if digest(data / name) != expected or not load_jsonl(data / name):
            raise ValueError("SFT split missing, empty, or changed")
    if set(gates["sft_hashes"]) != {"train.jsonl", "valid.jsonl", "test.jsonl"}:
        raise ValueError("All three split hashes required")
    benchmark_hash = digest(data.parent / "benchmark.jsonl")
    if benchmark_hash != gates["benchmark_sha256"]:
        raise ValueError("Frozen benchmark hash differs")
    preparation_path = data.parent / "preparation.json"
    if not preparation_path.is_file():
        raise ValueError("Prepared evaluation manifest is missing")
    preparation = json.loads(preparation_path.read_text())
    if preparation.get("benchmark_sha256") != benchmark_hash:
        raise ValueError("Prepared evaluation manifest does not bind the frozen benchmark")
    baseline = load_jsonl(gates["baseline_responses"])
    expected_ids = {c["eval_id"] for c in load_jsonl(data.parent / "benchmark.jsonl")}
    for mode in ("A", "B"):
        rows = [r for r in baseline if r["mode"] == mode]
        if (
            len(rows) != len(expected_ids)
            or {r["eval_id"] for r in rows} != expected_ids
            or any(r.get("synthetic", True) for r in rows)
        ):
            raise ValueError("Complete non-synthetic A/B outputs are required")
    hashes = json.loads(
        (Path(gates["baseline_responses"]).parent / "dataset_hashes.json").read_text()
    )
    if hashes.get("benchmark.jsonl") != gates["benchmark_sha256"]:
        raise ValueError("Baseline used a different benchmark")
    if config.get("report_to") or config.get("trust_remote_code") or config.get("hf_dataset"):
        raise ValueError("Remote code/data/tracking are disabled")
    if config.get("fine_tune_type") != "lora" or config.get("train") is not True:
        raise ValueError("Expected supervised LoRA training")
    if Path(config["adapter_path"]).exists():
        raise ValueError("Adapter output exists; use a new path")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--gates", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    gates = json.loads(Path(args.gates).read_text())
    validate(config, gates)
    from transformers import AutoTokenizer
    from mlx_lm.tuner.datasets import ChatDataset

    tokenizer = AutoTokenizer.from_pretrained(config["model"], local_files_only=True)
    for split in ("train", "valid", "test"):
        dataset = ChatDataset(
            load_jsonl(Path(config["data"]) / (split + ".jsonl")), tokenizer, mask_prompt=True
        )
        for record in dataset:
            ids, offset = dataset.process(record)
            verified = validate_completion(tokenizer, record["messages"])
            if (ids, offset) != verified:
                raise ValueError("Trainer masking differs from verified completion boundary")
            if len(ids) > config["max_seq_length"] or offset >= len(ids) - 1:
                raise ValueError("Complete supervised example does not fit; truncation forbidden")
    run = Path(args.run)
    if run.exists():
        raise ValueError("Run directory already exists")
    command = [
        sys.executable,
        str(Path(__file__).with_name("train_mlx.py")),
        "--config",
        args.config,
    ]
    print("Validated command:", " ".join(command))
    if not args.execute:
        return
    offline()
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(config))
    dump_json(run / "gates.json", gates)
    dump_json(run / "environment.json", doctor())
    dump_json(
        run / "model_manifest.json",
        {
            "base_model_id": gates["base_model_id"],
            "base_revision": gates["base_revision"],
            "files": {f.name: digest(f) for f in Path(config["model"]).iterdir() if f.is_file()},
        },
    )
    dump_json(run / "state.json", {"status": "running"})
    with (run / "stdout.log").open("x") as stdout, (run / "stderr.log").open("x") as stderr:
        try:
            result = subprocess.run(command, stdout=stdout, stderr=stderr, env=os.environ.copy())
        except KeyboardInterrupt:
            dump_json(
                run / "state.json", {"status": "interrupted", "adapter_generation_validated": False}
            )
            raise
    dump_json(
        run / "state.json",
        {
            "status": "training_finished" if result.returncode == 0 else "failed",
            "exit_code": result.returncode,
            "adapter_generation_validated": False,
        },
    )
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
