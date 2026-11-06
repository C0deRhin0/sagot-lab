import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import yaml
from qlora_support.baseline import FrozenPrompt, original_retrieve
from qlora_support.core import digest, dump_json
from qlora_support.data import prepare
from qlora_support.runtime import Engine

ROOT = Path(__file__).resolve().parents[1]


def prompt_config(tmp_path):
    source = tmp_path / "prompt.py"
    # Unrelated imports and top-level statements must never run during extraction.
    source.write_text(
        'import nonexistent_service\nraise RuntimeError("must not execute")\n'
        'SYSTEM = "Fixture knowledge assistant"\n'
        "def build_prompt(question: str, chunks: list[dict]) -> str:\n"
        '    if not chunks:\n        return "No evidence: " + question\n'
        '    return question + " from " + chunks[0]["filename"] + ": " + chunks[0]["text"]\n'
    )
    return {"backend": "frozen_python", "path": str(source), "sha256": digest(source)}


def test_frozen_prompt_keeps_original_no_context_branch_and_checks_hash(tmp_path):
    config = prompt_config(tmp_path)
    prompt = FrozenPrompt(config)
    assert prompt.messages("test", [])[1]["content"] == "No evidence: test"
    result = prompt.messages("test", [{"document_id": "d", "title": "Guide", "text": "Evidence"}])
    assert result[1]["content"] == "test from Guide: Evidence"
    Path(config["path"]).write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        FrozenPrompt(config)


def test_prepare_uses_same_frozen_prompt_as_inference(tmp_path):
    prompt = prompt_config(tmp_path)
    prepare(ROOT / "examples/synthetic", tmp_path / "bundle", prompt_config=prompt)
    manifest = json.loads((tmp_path / "bundle/preparation.json").read_text())
    assert manifest["prompt_sha256"] == prompt["sha256"]
    config = yaml.safe_load((ROOT / "configs/demo.yaml").read_text())
    config.update(bundle=str(tmp_path / "bundle"), prompt=prompt)
    response = Engine(config).generate("question", "A")
    assert response["prompt_variant"] == "frozen_original"
    for line in (tmp_path / "bundle/sft/train.jsonl").read_text().splitlines():
        assert json.loads(line)["messages"][0]["content"] == "Fixture knowledge assistant"


def test_private_collection_is_not_queried_without_review(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Worker must not run before corpus approval")

    monkeypatch.setattr("qlora_support.baseline.subprocess.run", unexpected)
    with pytest.raises(ValueError, match="Review"):
        original_retrieve("query", {"corpus_reviewed": False}, [])


def test_original_retrieval_preserves_scores_and_rejects_unapproved_sources(tmp_path, monkeypatch):
    source = tmp_path / "snapshot"
    source.mkdir()
    module = source / "config.py"
    module.write_text("VALUE = 1\n")
    manifest = tmp_path / "manifest.json"
    dump_json(manifest, {"files": {"config.py": {"sha256": digest(module)}}})
    config = {
        "corpus_reviewed": True,
        "source_root": str(source),
        "manifest": str(manifest),
        "source_map": {"guide.md": "guide"},
        "collection_name": "reviewed",
        "embedding_path": str(tmp_path / "embedding"),
        "python": "python",
    }
    chunk = {
        "filename": "guide.md",
        "page": 1,
        "text": "Approved content",
        "score": 0.321,
        "confidence": 40,
    }

    def worker(*args, **kwargs):
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        return SimpleNamespace(returncode=0, stdout=json.dumps([chunk]))

    monkeypatch.setattr("qlora_support.baseline.subprocess.run", worker)
    docs = [{"document_id": "guide", "text": "Approved content with additional details"}]
    result = original_retrieve("question", config, docs)
    assert result[0]["score"] == 0.321 and result[0]["confidence"] == 40
    chunk["text"] = "Different unapproved text"
    with pytest.raises(ValueError, match="differs"):
        original_retrieve("question", config, docs)
    chunk["filename"] = "unapproved.md"
    with pytest.raises(ValueError, match="outside"):
        original_retrieve("question", config, docs)


def test_generate_api_preserves_legacy_options_and_prompt(tmp_path, monkeypatch):
    prepare(ROOT / "examples/synthetic", tmp_path / "bundle")
    config = yaml.safe_load((ROOT / "configs/demo.yaml").read_text())
    config.update(
        bundle=str(tmp_path / "bundle"),
        prompt=prompt_config(tmp_path),
        base={
            "backend": "ollama_generate",
            "model": "fixture-model",
            "options": {"temperature": 0.1, "num_ctx": 4096},
        },
    )

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b'{"response":"saved answer"}'

    class Opener:
        def open(self, request, timeout):
            assert request.full_url == "http://127.0.0.1:11434/api/generate"
            body = json.loads(request.data)
            assert body["prompt"] == "No evidence: question"
            assert body["system"] == "Fixture knowledge assistant"
            assert body["options"] == {"temperature": 0.1, "num_ctx": 4096}
            assert body["stream"] is False
            return Response()

    monkeypatch.setattr("qlora_support.runtime.urllib.request.build_opener", lambda *a: Opener())
    assert Engine(config).generate("question", "A")["response_text"] == "saved answer"


def test_worker_forces_cpu_and_offline_without_running_a_model(tmp_path, monkeypatch):
    import sys
    from qlora_support.baseline_worker import run

    embedding = tmp_path / "embedding"
    embedding.mkdir()
    calls = []
    encoder_module = SimpleNamespace(SentenceTransformer=lambda *a, **k: calls.append((a, k)))
    config_module = SimpleNamespace()

    def fake_retrieve(query):
        encoder_module.SentenceTransformer(config_module.EMBEDDING_MODEL)
        return [{"text": query}]

    monkeypatch.setitem(sys.modules, "config", config_module)
    monkeypatch.setitem(sys.modules, "sentence_transformers", encoder_module)
    monkeypatch.setitem(sys.modules, "retrieval", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "retrieval.qdrant_retriever", SimpleNamespace(retrieve=fake_retrieve)
    )
    monkeypatch.setattr(sys, "path", list(sys.path))
    request = {
        "qdrant_url": "http://127.0.0.1:6333",
        "embedding_path": str(embedding),
        "source_root": str(tmp_path),
        "collection_name": "fixture",
        "query": "question",
    }
    assert run(request) == [{"text": "question"}]
    assert calls[0][1] == {"device": "cpu", "local_files_only": True}
    assert config_module.COLLECTION_NAME == "fixture"
    with pytest.raises(ValueError, match="loopback"):
        run(dict(request, qdrant_url="https://external.invalid"))
