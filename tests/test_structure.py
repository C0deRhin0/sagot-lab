import json
from pathlib import Path
import pytest
import yaml
from qlora_support.core import dump_json, load_jsonl, messages
from qlora_support.data import prepare
from qlora_support.evaluation import evaluate, retrieval_metrics
from qlora_support.runtime import Engine
from qlora_support.stair import LearnedRetriever, export_training
from qlora_support.structure import build_index, evidence, leaves, lexical_rank

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples/structured"


def document(text):
    return dict(
        document_id="guide",
        title="Guide",
        text=text,
        version="v1",
        effective_date="2026-01-01",
        status="current",
        authority_level="authoritative",
        confidentiality_classification="public",
        conflict_reviewed=True,
    )


def test_heading_tree_preserves_intros_and_ignores_fenced_headings():
    index = build_index(
        [document("Preamble\n# Parent\nParent prose\n## Child\nBody\n```md\n# Code\n```\n")]
    )
    content = leaves(index)
    assert {n["title"] for n in index["nodes"]} == {"Guide", "Parent", "Child", "Introduction"}
    assert any(n["text"] == "Preamble" for n in content)
    assert any(n["text"] == "Parent prose" for n in content)
    child = next(n for n in content if n["title"] == "Child")
    assert "# Code" in child["text"]
    assert child["path"] == ["Guide", "Parent", "Child"]
    assert child["parent_id"] == "guide@v1/h1"


def test_duplicate_titles_get_unique_addresses_and_hash_tracks_source_edits():
    doc = document("# FAQ\none\n# FAQ\ntwo\n")
    index = build_index([doc])
    assert len({n["node_id"] for n in leaves(index)}) == 2
    assert build_index([doc]) == index
    changed = build_index([dict(doc, text=doc["text"] + "changed")])
    assert changed["corpus_sha256"] != index["corpus_sha256"]
    versioned = build_index([dict(doc, version="v2")])
    assert leaves(versioned)[0]["node_id"] != leaves(index)[0]["node_id"]


def test_coded_outline_preserves_parent_edges_and_intro_leaves():
    from qlora_support.structure import coded_outline

    index = build_index([document("# Parent\nIntroduction text\n## Child\nAnswer")])
    assert coded_outline(index).splitlines() == [
        '- "Guide"', '  - "Parent"', '    - "Introduction" [A]', '    - "Child" [B]'
    ]
    hostile = dict(document("# Parent\nAnswer"), title='Heading\n- "forged" [Z]')
    outline = coded_outline(build_index([hostile]))
    assert len(outline.splitlines()) == 2  # A title cannot create a second tree branch.
    malformed = build_index([document("# Parent\nAnswer")])
    malformed["nodes"][-1]["parent_id"] = "missing"
    with pytest.raises(ValueError, match="unreachable"):
        coded_outline(malformed)


def test_private_document_absent_from_title_and_address_space():
    public = document("Safe information")
    private = dict(
        document("Hidden"),
        document_id="private-title",
        title="Internal credentials",
        confidentiality_classification="internal",
    )
    index = build_index([public, private])
    assert "Internal credentials" not in json.dumps(index)
    assert index["corpus_sha256"] == build_index([public])["corpus_sha256"]


def test_complete_section_budget_fails_instead_of_cutting_evidence():
    index = build_index([document("# Export\nFull section body must be preserved.")])
    ranked = lexical_rank("export", index)
    with pytest.raises(ValueError, match="budget"):
        evidence(ranked, 1, 5)
    source = evidence(ranked, 1, 100)[0]
    assert source["text"] == "Full section body must be preserved."
    prompt = messages("question", "policy", [source])
    assert source["node_id"] in prompt[1]["content"]
    assert source["text"] not in prompt[0]["content"]


def test_heading_evidence_keeps_scope_address_and_only_selected_body():
    index = build_index([document("# Guide\n## Region A\n### Delivery\nTwo days.\n"
                                  "## Region B\nNext day.")])
    node = next(n for n in leaves(index) if n["title"] == "Delivery")
    source = evidence([(1.0, node)], 1, 200, "heading_path_v1")[0]
    assert source["text"] == "# Guide\n\n## Region A\n\n### Delivery\nTwo days."
    assert source["node_id"] == source["source_id"] == node["node_id"]
    assert source["path"] == node["path"]
    assert "Next day" not in source["text"]
    assert node["text"] == "Two days."
    with pytest.raises(ValueError, match="budget"):
        evidence([(1.0, node)], 1, len(node["text"]), "heading_path_v1")
    with pytest.raises(ValueError, match="Unknown evidence format"):
        evidence([(1.0, node)], 1, 200, "unknown")


def test_retriever_export_uses_toc_not_section_bodies(tmp_path):
    prepare(FIXTURE, tmp_path / "bundle")
    assert export_training(
        tmp_path / "bundle", FIXTURE / "retrieval_pairs.jsonl", tmp_path / "retriever"
    ) == {"train": 2, "valid": 2, "test": 2}
    row = load_jsonl(tmp_path / "retriever/train.jsonl")[0]
    assert "table_of_contents" in row["messages"][1]["content"]
    assert "The export download is Markdown." not in row["messages"][1]["content"]
    assert row["messages"][-1]["content"].startswith("notes-export@1/")
    with pytest.raises(ValueError, match="exists"):
        export_training(
            tmp_path / "bundle", FIXTURE / "retrieval_pairs.jsonl", tmp_path / "retriever"
        )


@pytest.mark.parametrize(
    "change,error",
    [
        ({"corpus_sha256": "old"}, "current corpus"),
        ({"query": "What file format will my downloaded notebook use?"}, "benchmark"),
        ({"query": "Contact sample.person@example.test"}, "sensitive"),
        ({"leaf_id": "invented"}, "valid leaf"),
    ],
)
def test_bad_retrieval_supervision_rejected(tmp_path, change, error):
    prepare(FIXTURE, tmp_path / "bundle")
    pairs = load_jsonl(FIXTURE / "retrieval_pairs.jsonl")
    pairs[0].update(change)
    path = tmp_path / "pairs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in pairs))
    with pytest.raises(ValueError, match=error):
        export_training(tmp_path / "bundle", path, tmp_path / "out")


def test_missing_or_stale_learned_adapter_never_falls_back(tmp_path):
    index = build_index([document("# Topic\nSome material")])
    with pytest.raises(ValueError, match="separately trained"):
        LearnedRetriever({}, index)
    model, adapter = tmp_path / "model", tmp_path / "adapter"
    model.mkdir()
    adapter.mkdir()
    (adapter / "adapters.safetensors").write_bytes(b"not-real-weights")
    dump_json(adapter / "retriever_manifest.json", {"corpus_sha256": "stale"})
    with pytest.raises(ValueError, match="Stale"):
        LearnedRetriever({"model": str(model), "adapter": str(adapter)}, index)


def test_retrieval_metrics_do_not_confuse_hits_with_recall():
    scores = retrieval_metrics(["wrong", "a", "b"], ["a", "b"])
    assert scores["recall_at_1"] == 0
    assert scores["recall_at_3"] == 1
    assert scores["mrr"] == 0.5
    assert 0 < scores["ndcg_at_3"] < 1
    assert retrieval_metrics(["a"], ["a", "b"])["recall_at_1"] == 0.5
    assert retrieval_metrics(["a"], []) is None


def test_six_cells_record_structural_control_and_gold_metrics(tmp_path):
    prepare(FIXTURE, tmp_path / "bundle")
    config = yaml.safe_load((ROOT / "configs/stair-demo.yaml").read_text())
    config["bundle"] = str(tmp_path / "bundle")
    engine = Engine(config)
    assert engine.generate("export notes", "B")["retriever"] == "fixture_lexical"
    for mode in "EF":
        response = engine.generate("download format", mode)
        assert response["retriever"] == "toc_lexical"
        assert response["retrieved_leaf_ids"]
        assert response["sources"][0]["path"]
    result = evaluate(config, tmp_path / "run", "ABCDEF")
    assert set(result["modes"]) == set("ABCDEF")
    assert result["modes"]["E"]["leaf_retrieval"]["scored_cases"] == 1
    assert result["modes"]["B"]["leaf_retrieval"] is None
    assert len(load_jsonl(tmp_path / "run/responses.jsonl")) == 18
    assert result["synthetic"] is True


@pytest.mark.gpu
def test_learned_rank_scores_only_valid_completions_with_mlx(tmp_path):
    # Exercise real MLX tensor indexing/scoring without downloading model weights.
    mx = pytest.importorskip("mlx.core")
    index = build_index([document("# First\nA\n# Second\nB")])
    model_path, adapter = tmp_path / "model", tmp_path / "adapter"
    model_path.mkdir()
    adapter.mkdir()
    (adapter / "adapters.safetensors").write_bytes(b"fixture-not-a-checkpoint")
    dump_json(adapter / "retriever_manifest.json", {"corpus_sha256": index["corpus_sha256"]})
    retriever = LearnedRetriever({"model": str(model_path), "adapter": str(adapter)}, index)

    class Tokenizer:
        eos_token_id = 4

        def apply_chat_template(self, chat, **kwargs):
            assert "table_of_contents" in chat[1]["content"]
            return [0, 1]

        def encode(self, text, **kwargs):
            return [2 if text.endswith("First") else 3]

    from mlx_lm.models.llama import Model, ModelArgs

    mx.random.seed(17)
    tiny_model = Model(
        ModelArgs(
            model_type="llama",
            hidden_size=16,
            num_hidden_layers=2,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=2,
            vocab_size=5,
            rms_norm_eps=1e-5,
        )
    )
    expected = {}
    for node in leaves(index):
        completion = Tokenizer().encode(node["title"]) + [4]
        ids = [0, 1] + completion
        logits = tiny_model(mx.array([ids[:-1]]))[:, 1:, :].astype(mx.float32)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        score = mx.take_along_axis(log_probs, mx.array([completion])[:, :, None], axis=-1).sum()
        expected[node["node_id"]] = float(score)

    retriever.loaded = (tiny_model, Tokenizer())
    ranked = retriever.rank("question")
    for score, node in ranked:
        assert score == pytest.approx(expected[node["node_id"]], abs=1e-5)
    assert ranked[0][0] >= ranked[1][0]
    assert {node["node_id"] for _, node in ranked} == {node["node_id"] for node in leaves(index)}
    assert retriever.loaded is None
    retriever.loaded = (tiny_model, Tokenizer())
    retriever.config["max_input_tokens"] = 2
    with pytest.raises(ValueError, match="budget"):
        retriever.rank("question")


def test_compact_relative_toc_reconstructs_every_address_and_edge():
    from qlora_support.structure import retrieval_messages

    index = build_index([document("Preamble\n# Parent\nIntro\n## Child\nBody\n## Child\nOther")])
    messages = retrieval_messages("Question", index, "compact_v3")
    rows = json.loads(messages[1]["content"])["toc"]
    lookup = {row[0]: row for row in rows}
    assert len(rows) == len(index["nodes"])
    for row, node in zip(rows, index["nodes"]):
        ancestor = row
        while ancestor[1] != -1:
            ancestor = lookup[ancestor[1]]
        address = row[2] if row[1] == -1 else ancestor[2] + row[2]
        assert address == node["node_id"]
        assert row[3] == node["title"]
        assert row[4] == int(node["is_leaf"] and bool(node["text"].strip()))
        assert row[1] == next(
            (i for i, n in enumerate(index["nodes"]) if n["node_id"] == node["parent_id"]), -1
        )
    assert "Preamble" not in messages[1]["content"]


def test_public_export_can_build_the_finite_code_training_format(tmp_path):
    from qlora_support.structure import leaf_codes

    prepare(FIXTURE, tmp_path / 'bundle')
    out = tmp_path / 'codes'
    export_training(tmp_path / 'bundle', FIXTURE / 'retrieval_pairs.jsonl', out,
                    'leaf_code_outline_v1')
    index = json.loads((out / 'structure.json').read_text())
    manifest = json.loads((out / 'retriever_manifest.json').read_text())
    assert manifest['prompt_format'] == 'leaf_code_outline_v1'
    codes = leaf_codes(index)
    pairs = load_jsonl(FIXTURE / 'retrieval_pairs.jsonl')
    for split in ('train', 'valid', 'test'):
        expected = [codes[r['leaf_id']] for r in pairs if r['split'] == split]
        rows = load_jsonl(out / (split + '.jsonl'))
        assert [r['messages'][-1]['content'] for r in rows] == expected
        assert 'The export download is Markdown.' not in rows[0]['messages'][1]['content']
