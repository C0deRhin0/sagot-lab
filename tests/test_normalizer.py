import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from normalize_company_ground_truth import benchmark_leaf_labels, document


def test_normalized_faq_has_one_source_response_leaf():
    records = [document("faq-1", "Topic", "Customer question", "Source response", "source.pdf")]

    corpus_sha256, labels = benchmark_leaf_labels(records)

    assert len(corpus_sha256) == 64
    assert len(labels["faq-1"]) == 1
    assert labels["faq-1"][0].endswith("/h3")
