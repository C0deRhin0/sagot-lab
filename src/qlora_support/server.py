"""Loopback-only demo with no file serving, query logging, or automatic actions."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from .runtime import Engine

HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>QLoRA Support Lab</title>
<style>body{font:17px system-ui;max-width:850px;margin:50px auto;padding:20px;background:#f6f8fc;color:#142337}textarea{width:100%;height:100px}button,select{padding:10px;margin:12px 0}pre{white-space:pre-wrap;background:white;padding:20px;border:1px solid #ddd}</style>
<h1>QLoRA Support Lab</h1><p>Local retrieval and adaptation comparison. Synthetic backends are labeled. No account actions are performed.</p>
<label for="query">Support question</label><textarea id="query">How can I export notes?</textarea>
<label for="mode">Experiment mode</label> <select id="mode"><option value="A">A · Base</option><option value="B" selected>B · Base + RAG</option><option value="C">C · Adapter</option><option value="D">D · Adapter + RAG</option><option value="E">E · Base + structural retrieval</option><option value="F">F · Adapter + structural retrieval</option></select>
<button id="run">Generate</button><pre id="result" aria-live="polite">Ready.</pre>
<script>document.getElementById('run').onclick=async()=>{const button=document.getElementById('run');const output=document.getElementById('result');button.disabled=true;output.textContent='Generating...';try{const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:document.getElementById('query').value,mode:document.getElementById('mode').value})});output.textContent=JSON.stringify(await r.json(),null,2)}catch(e){output.textContent='Local service unavailable.'}finally{button.disabled=false}};</script></html>""".encode(
    "utf-8"
)


def serve(config, port):
    engine = Engine(config)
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
                "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'",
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
            if self.path != "/":
                return self.send(404, b'{"error":"Not found"}')
            self.send(200, HTML, "text/html; charset=utf-8")

        def do_POST(self):
            if not self.allowed():
                return self.send(403, b'{"error":"Forbidden host/origin"}')
            if self.path != "/chat":
                return self.send(404, b'{"error":"Not found"}')
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= 20000:
                    return self.send(413, b'{"error":"Invalid request size"}')
                if self.headers.get("Content-Type") != "application/json":
                    return self.send(415, b'{"error":"JSON required"}')
                data = json.loads(self.rfile.read(n))
                result = engine.generate(data["query"], data["mode"])
                self.send(200, json.dumps(result).encode())
            except Exception:
                self.send(400, b'{"error":"Invalid request or unconfigured local backend"}')

    print(f"Local demo: http://{authority}", flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
