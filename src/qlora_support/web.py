"""Small loopback-only web host shared by the local comparison applications."""

import json
import fcntl
import gc
import os
import tempfile
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .runtime import Engine
from .core import digest


@contextmanager
def local_inference_lock():
    """Serialize GPU work across the two local servers on shared memory."""
    path = Path(tempfile.gettempdir()) / f"qlora-support-{os.getuid()}.lock"
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def release_models(engine):
    engine.loaded = None
    engine.loaded_identity = None
    if engine.stair:
        engine.stair.loaded = None
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except ImportError:
        pass


def serve_application(config, port, static_root):
    """Serve one local model application and its isolated static interface."""
    engine = Engine(config)
    page = (Path(static_root) / "index.html").read_text(encoding="utf-8")
    method = config.get("structured_retrieval", {}).get("backend", "none")
    label = (
        "QLoRA + learned STAIR adaptation" if method == "stair" else "QLoRA + structural control"
    )
    page = page.replace("{{adapted_label}}", label).encode("utf-8")
    authority = f"127.0.0.1:{port}"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def allowed(self):
            return self.headers.get("Host") == authority and self.headers.get("Origin") in (
                None,
                "http://" + authority,
            )

        def do_GET(self):
            if not self.allowed():
                return self.send(403, b'{"error":"Forbidden host/origin"}')
            if self.path == "/health":
                mode = config.get("application_mode")
                backend = config.get("base" if mode in ("A", "B", "E") else "finetuned", {})
                adapter = backend.get("adapter")
                adapter_file = Path(adapter) / "adapters.safetensors" if adapter else None
                retriever_adapter = config.get("structured_retrieval", {}).get("adapter")
                retriever_file = (
                    Path(retriever_adapter) / "adapters.safetensors" if retriever_adapter else None
                )
                return self.send(
                    200,
                    json.dumps(
                        {
                            "mode": mode,
                            "retriever": config.get("baseline_retrieval", {}).get("backend")
                            if mode == "B"
                            else method,
                            "adapted": bool(adapter),
                            "adapter_sha256": digest(adapter_file)
                            if adapter_file and adapter_file.is_file()
                            else None,
                            "retriever_adapter_sha256": digest(retriever_file)
                            if method == "stair" and retriever_file and retriever_file.is_file()
                            else None,
                            "max_tokens": config.get("max_tokens"),
                            "response_strategy": "model_generated",
                        }
                    ).encode(),
                )
            if self.path != "/":
                return self.send(404, b'{"error":"Not found"}')
            self.send(200, page, "text/html; charset=utf-8")

        def do_POST(self):
            if not self.allowed() or self.path != "/chat":
                return self.send(403, b'{"error":"Forbidden request"}')
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 20_000 or self.headers.get("Content-Type") != "application/json":
                    return self.send(400, b'{"error":"Invalid request"}')
                request = json.loads(self.rfile.read(size))
                mode = config.get("application_mode", request.get("mode"))
                with local_inference_lock():
                    try:
                        result = engine.generate(request["query"], mode, request.get("history"))
                    finally:
                        release_models(engine)
                self.send(200, json.dumps(result).encode("utf-8"))
            except Exception:
                self.send(400, b'{"error":"Local model or configuration is unavailable"}')

    print(f"Local application: http://{authority}", flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
