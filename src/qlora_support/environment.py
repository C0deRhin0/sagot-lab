"""Environment metadata without importing model runtimes."""

import importlib.metadata
import platform
import shutil
import subprocess


def doctor():
    versions = {}
    for name in (
        "mlx",
        "mlx-lm",
        "mlx-metal",
        "transformers",
        "tokenizers",
        "huggingface-hub",
        "numpy",
        "safetensors",
        "PyYAML",
        "qlora-support-lab",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    info = {
        "python": platform.python_version(),
        "system": platform.system(),
        "release": platform.release(),
        "architecture": platform.machine(),
        "disk_free_bytes": shutil.disk_usage(".").free,
        "packages": versions,
        "ollama_installed": shutil.which("ollama") is not None,
    }

    if platform.system() == "Darwin":
        info["macos"] = platform.mac_ver()[0]
        for field, command in (
            ("memory_bytes", ["sysctl", "-n", "hw.memsize"]),
            ("chip", ["sysctl", "-n", "machdep.cpu.brand_string"]),
        ):
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode == 0:
                info[field] = result.stdout.strip()
    return info
