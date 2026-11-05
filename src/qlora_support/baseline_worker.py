"""Standalone worker; imports the frozen baseline only inside its own interpreter."""

import contextlib
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlparse


def run(request):
    endpoint = urlparse(request["qdrant_url"])
    if (
        endpoint.scheme != "http"
        or endpoint.hostname != "127.0.0.1"
        or endpoint.username
        or endpoint.password
        or endpoint.path not in ("", "/")
        or endpoint.query
        or endpoint.fragment
    ):
        raise ValueError("Baseline Qdrant endpoint must be plain loopback HTTP")
    embedding = Path(request["embedding_path"])
    if not embedding.is_dir():
        raise ValueError("Reviewed local embedding snapshot is missing")
    os.environ.update(
        QDRANT_URL=request["qdrant_url"],
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        CUDA_VISIBLE_DEVICES="",
    )
    sys.path.insert(0, str(Path(request["source_root"]) / "backend"))
    import config

    config.QDRANT_URL = request["qdrant_url"]
    config.COLLECTION_NAME = request["collection_name"]
    config.EMBEDDING_MODEL = str(embedding)
    # Preserve the original encoder/normalization/query and fusion behavior.
    # Only device and offline-loading location differ; record them as run metadata.
    import sentence_transformers

    original = sentence_transformers.SentenceTransformer

    def cpu_encoder(*args, **kwargs):
        kwargs.update(device="cpu", local_files_only=True)
        return original(*args, **kwargs)

    sentence_transformers.SentenceTransformer = cpu_encoder
    from retrieval.qdrant_retriever import retrieve

    return retrieve(request["query"])


if __name__ == "__main__":
    try:
        request = json.load(sys.stdin)
        # Keep third-party progress/status output away from the JSON protocol.
        with contextlib.redirect_stdout(sys.stderr):
            response = run(request)
        print(json.dumps(response))
    except Exception:
        print("Local baseline retrieval unavailable", file=sys.stderr)
        raise SystemExit(1) from None
