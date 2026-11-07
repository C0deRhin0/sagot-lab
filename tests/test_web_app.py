import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

import yaml
from qlora_support.data import prepare

ROOT = Path(__file__).resolve().parents[1]


def test_separate_app_pins_mode_and_serves_history_client(tmp_path):
    prepare(ROOT / "examples/synthetic", tmp_path / "bundle")
    config = yaml.safe_load((ROOT / "configs/demo.yaml").read_text())
    config["bundle"] = str(tmp_path / "bundle")
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(config))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    process = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "apps/baseline_rag/run.py"),
            "--config",
            str(config_file),
            "--port",
            str(port),
        ],
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                with opener.open(url + "/health", timeout=0.3) as response:
                    health = json.load(response)
                break
            except OSError:
                time.sleep(0.05)
        else:
            raise AssertionError("Separate app did not start")
        assert health["mode"] == "B"
        with opener.open(url) as response:
            html = response.read().decode()
            assert "history:history.slice(-8)" in html and "j.truncated" in html
        request = urllib.request.Request(
            url + "/chat",
            data=json.dumps(
                {
                    "query": "export notes",
                    "mode": "F",
                    "history": [{"role": "user", "content": "Hello"}],
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(request) as response:
            result = json.load(response)
        assert result["mode"] == "B" and result["synthetic"]
    finally:
        process.terminate()
        process.wait(timeout=5)
