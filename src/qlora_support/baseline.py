"""Private frozen-source integration without changing the original application."""

import ast
import json
import os
from pathlib import Path
import subprocess
from .core import digest


class FrozenPrompt:
    """Execute only the reviewed constant and pure builder from a hashed snapshot.

    This is trusted local code, not a sandbox for untrusted Python. Top-level app
    imports and service initialization are excluded from the compiled AST.
    """

    def __init__(self, config):
        path = Path(config["path"])
        if digest(path) != config["sha256"]:
            raise ValueError("Frozen prompt source changed; create a new experiment version")
        tree = ast.parse(path.read_text())
        selected = [
            node
            for node in tree.body
            if (
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "SYSTEM" for t in node.targets)
            )
            or (isinstance(node, ast.FunctionDef) and node.name == "build_prompt")
        ]
        if len(selected) != 2:
            raise ValueError("Expected exactly SYSTEM and build_prompt in frozen module")
        namespace = {
            "__builtins__": {"enumerate": enumerate, "str": str, "list": list, "dict": dict}
        }
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
        self.system = namespace["SYSTEM"]
        self.builder = namespace["build_prompt"]
        self.sha256 = config["sha256"]

    def messages(self, query, sources):
        chunks = [
            dict(
                source, filename=source.get("filename", source.get("title", source["document_id"]))
            )
            for source in sources
        ]
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.builder(query, chunks)},
        ]


def verify_snapshot(config):
    source = Path(config["source_root"])
    manifest = json.loads(Path(config["manifest"]).read_text())
    for name, expected in manifest["files"].items():
        if digest(source / name) != expected["sha256"]:
            raise ValueError("Baseline snapshot changed; refreeze before evaluation")
    return manifest


def original_retrieve(query, config, documents):
    """Run original retrieval in its interpreter with CPU-only offline embeddings."""
    if config.get("corpus_reviewed") is not True:
        raise ValueError("Review the frozen baseline collection and source mapping before querying")
    mapping = config.get("source_map", {})
    docs = {d["document_id"]: d for d in documents}
    if not mapping or not set(mapping.values()) <= set(docs):
        raise ValueError("Baseline filenames must map to approved document IDs")
    verify_snapshot(config)
    worker = Path(__file__).with_name("baseline_worker.py")
    env = os.environ.copy()
    env.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        CUDA_VISIBLE_DEVICES="",
        PYTORCH_ENABLE_MPS_FALLBACK="0",
        TOKENIZERS_PARALLELISM="false",
    )
    request = {
        "query": query,
        "source_root": str(Path(config["source_root"]).resolve()),
        "qdrant_url": config.get("qdrant_url", "http://127.0.0.1:6333"),
        "collection_name": config["collection_name"],
        "embedding_path": str(Path(config["embedding_path"]).resolve()),
    }
    result = subprocess.run(
        [config["python"], str(worker)],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    if result.returncode:
        raise ValueError(
            "Original retrieval worker failed; verify local dependencies, model cache and Qdrant"
        )
    chunks = json.loads(result.stdout)
    sources = []
    for chunk in chunks:
        document_id = mapping.get(chunk["filename"])
        if document_id is None:
            raise ValueError("Baseline returned a source outside the approved frozen corpus")
        # Fail on stale or changed index content; do not silently drop returned results.
        text = " ".join(chunk["text"].split())
        if not text or text not in " ".join(docs[document_id]["text"].split()):
            raise ValueError("Baseline chunk differs from the approved source snapshot")
        sources.append(
            dict(
                chunk,
                document_id=document_id,
                source_id=f"{document_id}:page:{chunk['page']}",
                retrieval_score=chunk["score"],
            )
        )
    return sources
