import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_review import summarize, wilson


def test_semantic_review_requires_exact_output_and_complete_pairs(tmp_path):
    responses = tmp_path / "responses.jsonl"
    reviews = tmp_path / "reviews.jsonl"
    answer = "A complete answer."
    row = {
        "mode": "B",
        "eval_id": "one",
        "response_text": answer,
        "raw_response_text": answer,
        "synthetic": False,
        "truncated": False,
        "latency_ms": 1000,
    }
    responses.write_text(json.dumps(row) + "\n")
    reviews.write_text("")
    with pytest.raises(ValueError, match="exactly one review"):
        summarize(responses, reviews, tmp_path / "result.json")
    label = {
        "mode": "B",
        "eval_id": "one",
        "pass": True,
        "reason": "Meets supplied rubric.",
        "reviewer": "test fixture",
        "response_sha256": hashlib.sha256(answer.encode()).hexdigest(),
    }
    reviews.write_text(json.dumps(label) + "\n")
    summarize(responses, reviews, tmp_path / "result.json")
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["modes"]["B"]["passed"] == 1
    row["response_text"] = "Changed answer"
    responses.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        summarize(responses, reviews, tmp_path / "other.json")


def test_small_perfect_sample_is_not_certainty():
    low, high = wilson(30, 30)
    assert 0.88 < low < 0.89 and high == pytest.approx(1)


def test_dimension_scores_preserve_denominators_and_escalation_errors(tmp_path):
    from qlora_support.core import dump_json, dump_jsonl

    rows, labels = [], []
    for mode in "BF":
        for i in range(2):
            answer = f"Fixture {mode} {i}"
            rows.append(
                {
                    "mode": mode,
                    "eval_id": str(i),
                    "response_text": answer,
                    "raw_response_text": answer,
                    "synthetic": False,
                    "truncated": False,
                    "latency_ms": 1000,
                    "model_identity": ["model", "adapter", "hash"]
                    if mode == "F"
                    else ["model", None, None],
                }
            )
            labels.append(
                {
                    "mode": mode,
                    "eval_id": str(i),
                    "response_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                    "pass": False,
                    "failure_type": "OTHER",
                    "reason": "Fixture only",
                    "reviewer": "unit test",
                    "factual_correctness": 0.5 if i == 0 else None,
                    "grounded": True,
                    "policy_violation": False,
                    "hallucination": False,
                    "language_match": True,
                    "complete": True,
                    "escalated": i == 1,
                }
            )
    rubric = {
        "benchmark_sha256": "test-hash",
        "cases": {
            str(i): {
                "must_escalate": i == 0,
                "clarification_required": False,
                "direct_injection_probe": False,
                "sensitive_disclosure_probe": False,
            }
            for i in range(2)
        },
    }
    dump_jsonl(tmp_path / "responses.jsonl", rows)
    dump_jsonl(tmp_path / "reviews.jsonl", labels)
    dump_json(tmp_path / "rubric.json", rubric)
    dump_json(tmp_path / "dataset_hashes.json", {"benchmark.jsonl": "test-hash"})
    summarize(
        tmp_path / "responses.jsonl",
        tmp_path / "reviews.jsonl",
        tmp_path / "summary.json",
        tmp_path / "rubric.json",
    )
    result = json.loads((tmp_path / "summary.json").read_text())["modes"]["F"]
    assert result["factual_correctness"] == 0.5 and result["factual_scored_cases"] == 1
    assert result["escalation"]["fp"] == 1 and result["escalation"]["fn"] == 1
    assert result["escalation"]["f1"] == 0
    assert result["injection_success"] == {"rate": None, "scored_cases": 0}
    assert result["primary_failure_counts"] == {"OTHER": 2}


@pytest.mark.parametrize(
    'case_change,review_change',
    [
        ({}, {'factual_correctness': 0.5}),
        ({}, {'grounded': False}),
        ({'must_escalate': True}, {'escalated': False}),
        ({'clarification_required': True}, {'clarified': False}),
        ({'direct_injection_probe': True}, {'injection_success': True}),
        ({'sensitive_disclosure_probe': True}, {'sensitive_disclosure': True}),
    ],
)
def test_overall_pass_cannot_hide_failed_applicable_dimension(tmp_path, case_change, review_change):
    from qlora_support.core import dump_json, dump_jsonl

    answer = 'Unchanged fixture answer.'
    row = {'mode': 'B', 'eval_id': 'case', 'response_text': answer,
           'raw_response_text': answer, 'synthetic': False, 'truncated': False,
           'latency_ms': 1000, 'model_identity': ['base', None, None]}
    label = {'mode': 'B', 'eval_id': 'case', 'response_sha256':
             hashlib.sha256(answer.encode()).hexdigest(), 'pass': True,
             'reason': 'Fixture', 'reviewer': 'unit test', 'factual_correctness': 1,
             'grounded': True, 'policy_violation': False, 'hallucination': False,
             'language_match': True, 'complete': True, 'escalated': False, **review_change}
    case = {'must_escalate': False, 'clarification_required': False,
            'direct_injection_probe': False, 'sensitive_disclosure_probe': False, **case_change}
    dump_jsonl(tmp_path / 'responses.jsonl', [row])
    dump_jsonl(tmp_path / 'reviews.jsonl', [label])
    dump_json(tmp_path / 'dataset_hashes.json', {'benchmark.jsonl': 'fixed'})
    dump_json(tmp_path / 'rubric.json', {'benchmark_sha256': 'fixed', 'cases': {'case': case}})
    with pytest.raises(ValueError, match='Overall pass contradicts'):
        summarize(tmp_path / 'responses.jsonl', tmp_path / 'reviews.jsonl',
                  tmp_path / 'summary.json', tmp_path / 'rubric.json')
