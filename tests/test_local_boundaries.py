import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import pytest
import yaml
from qlora_support.data import prepare

ROOT = Path(__file__).resolve().parents[1]


def test_publication_checks_staged_credentials_and_ignored_paths(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text((ROOT / ".gitignore").read_text())
    for name in (
        "data/raw/ticket.json",
        "models/base/config.json",
        "configs/local.yaml",
        ".env",
        "reports/responses.jsonl",
        "existing_app/settings.json",
    ):
        assert subprocess.run(["git", "check-ignore", "-q", name], cwd=tmp_path).returncode == 0
    public = tmp_path / "public.txt"
    public.write_text("gh" + "p_" + "a" * 24)
    subprocess.run(["git", "add", "public.txt"], cwd=tmp_path, check=True)
    public.write_text("The working tree was cleaned, but the staged blob was not.")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_publication.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "credential pattern" in result.stdout
    assert "a" * 24 not in result.stdout


def test_demo_serves_only_expected_host_and_routes(tmp_path):
    prepare(ROOT / "examples/synthetic", tmp_path / "bundle")
    config = yaml.safe_load((ROOT / "configs/demo.yaml").read_text())
    config["bundle"] = str(tmp_path / "bundle")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    process = subprocess.Popen(
        [
            str(Path(sys.executable).parent / "qlora-support"),
            "serve",
            "--config",
            str(config_path),
            "--port",
            str(port),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                with opener.open(url, timeout=0.2) as response:
                    assert b"QLoRA Support Lab" in response.read()
                break
            except (OSError, urllib.error.URLError):
                time.sleep(0.03)
        else:
            pytest.fail("Demo failed to start")
        request = urllib.request.Request(
            url + "/chat",
            json.dumps({"query": "export notes", "mode": "D"}).encode(),
            {"Content-Type": "application/json", "Origin": url},
        )
        with opener.open(request) as response:
            body = json.load(response)
            assert body["synthetic"] and body["sources"]
            assert response.headers["Cache-Control"] == "no-store"
        for request in (
            urllib.request.Request(url, headers={"Host": "attacker.invalid"}),
            urllib.request.Request(url, headers={"Origin": "https://attacker.invalid"}),
        ):
            with pytest.raises(urllib.error.HTTPError) as exc:
                opener.open(request)
            assert exc.value.code == 403
        with pytest.raises(urllib.error.HTTPError) as exc:
            opener.open(url + "/data/raw/ticket.json")
        assert exc.value.code == 404
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_public_model_pins_allowed_without_allowing_private_weights(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    configs = tmp_path / 'configs/models'
    configs.mkdir(parents=True)
    (configs / 'candidate.yaml').write_text('model: public/example\nrevision: pinned\n')
    command = [sys.executable, str(ROOT / 'scripts/check_publication.py')]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0
    (configs / 'adapter.safetensors').write_bytes(b'fixture')
    private = tmp_path / 'models'
    private.mkdir()
    (private / 'config.json').write_text('{}')
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1
    assert 'configs/models/adapter.safetensors: private path' in result.stdout
    assert 'models/config.json: private path' in result.stdout
    assert 'candidate.yaml: private path' not in result.stdout
