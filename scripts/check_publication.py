"""Check tracked paths and staged text without printing potential secret values."""

from pathlib import Path
import subprocess
import sys
from qlora_support.core import scan


def main():
    proc = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        capture_output=True,
        check=True,
    )
    bad = []
    for raw in proc.stdout.split(b"\0"):
        if not raw:
            continue
        name = raw.decode()
        p = Path(name)
        private_parts = set(p.parts) & {
            "data", "models", "reports", "private", "secrets", "existing_app", "logs"
        }
        # Public model pins are configuration metadata, not downloaded weights.
        if (
            p.parts[:2] == ("configs", "models")
            and len(p.parts) == 3
            and p.suffix in (".yaml", ".yml", ".json")
        ):
            private_parts.discard("models")
        if (
            private_parts
            or (p.name.startswith(".env") and p.name != ".env.example")
            or ".local." in p.name
            or p.name in ("local.yaml", "local.json")
            or p.suffix in (".safetensors", ".gguf", ".pem", ".key")
            or "DOMAIN_ADAPTIVE_CUSTOMER_SUPPORT_AI_IMPLEMENTATION_PLAN" in p.name
        ):
            bad.append((name, "private path"))
        contents = []
        if p.is_file():
            contents.append(p.read_bytes())
        # Inspect index too, even if working-tree content has since been cleaned.
        staged = subprocess.run(["git", "show", ":" + name], capture_output=True)
        if staged.returncode == 0:
            contents.append(staged.stdout)
        for content in contents:
            text = content.decode("utf-8", errors="replace")
            findings = scan(text)
            if any(k in findings for k in ("PRIVATE_KEY", "TOKEN")):
                bad.append((name, "credential pattern"))
    for name, reason in sorted(set(bad)):
        print(f"BLOCKED: {name}: {reason}")
    print(f"Publication check: {len(set(bad))} findings. Review staged diff independently.")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
