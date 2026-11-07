import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location(
    "train_launcher", Path(__file__).resolve().parents[1] / "scripts/train.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_training_cannot_start_without_review_gates():
    with pytest.raises(ValueError, match="attestation"):
        module.validate({}, {})


def test_complete_training_gate_detects_changed_data_and_mock_baseline(tmp_path):
    import json
    from qlora_support.core import digest, dump_json, dump_jsonl
    from qlora_support.data import prepare

    root = Path(__file__).resolve().parents[1]
    bundle = tmp_path / "bundle"
    prepare(root / "examples/synthetic", bundle)
    model = tmp_path / "model"
    model.mkdir()
    dump_json(model / "config.json", {"quantization": {"bits": 4}})
    # This test checks the launcher gate only; these bytes are not model weights.
    (model / "test.safetensors").write_bytes(b"fixture-only")
    run = tmp_path / "baseline"
    run.mkdir()
    ids = [
        json.loads(line)["eval_id"]
        for line in (bundle / "benchmark.jsonl").read_text().splitlines()
    ]
    responses = [
        {"eval_id": eval_id, "mode": mode, "synthetic": False} for mode in "AB" for eval_id in ids
    ]
    dump_jsonl(run / "responses.jsonl", responses)
    dump_json(run / "dataset_hashes.json", {"benchmark.jsonl": digest(bundle / "benchmark.jsonl")})
    gates = {
        key: True
        for key in (
            "data_reviewed",
            "semantic_leakage_reviewed",
            "policy_reviewed",
            "baseline_reviewed",
            "model_license_reviewed",
        )
    }
    gates.update(
        base_model_id="test-only",
        base_revision="test-revision",
        model_config_sha256=digest(model / "config.json"),
        baseline_responses=str(run / "responses.jsonl"),
        benchmark_sha256=digest(bundle / "benchmark.jsonl"),
        sft_hashes={
            f"{s}.jsonl": digest(bundle / "sft" / f"{s}.jsonl") for s in ("train", "valid", "test")
        },
    )
    config = {
        "model": str(model),
        "data": str(bundle / "sft"),
        "adapter_path": str(tmp_path / "adapter"),
        "train": True,
        "fine_tune_type": "lora",
    }
    module.validate(config, gates)
    # A previous run trained successfully before evaluation failed on a missing
    # manifest hash. Reject the broken handoff before launching any training.
    preparation_path = bundle / "preparation.json"
    original_preparation = preparation_path.read_bytes()
    for preparation in ({}, {"benchmark_sha256": "wrong-hash"}):
        dump_json(preparation_path, preparation)
        with pytest.raises(ValueError, match="evaluation manifest"):
            module.validate(config, gates)
    preparation_path.unlink()
    with pytest.raises(ValueError, match="evaluation manifest"):
        module.validate(config, gates)
    preparation_path.write_bytes(original_preparation)
    module.validate(config, gates)
    with pytest.raises(ValueError, match="tracking"):
        module.validate(dict(config, report_to="wandb"), gates)
    responses[0]["synthetic"] = True
    dump_jsonl(run / "responses.jsonl", responses)
    with pytest.raises(ValueError, match="non-synthetic"):
        module.validate(config, gates)
    (bundle / "sft/train.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="changed"):
        module.validate(config, gates)
