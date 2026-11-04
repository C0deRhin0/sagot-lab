"""Pair pinned MLX weights with the matching official non-thinking chat template.

The input tokenizer configuration is downloaded from the pinned official Qwen
revision by the operator. This script is offline, preserves the source folder,
and writes a derived artifact with hashes. It does not download model weights.
"""

import argparse
import json
import shutil
from pathlib import Path

from qlora_support.core import digest, dump_json, now
from qlora_support.training import validate_completion

WEIGHT_SHA = "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f"
TOKENIZER_SHA = "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3"
TEMPLATE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def prepare(source, upstream_config, output):
    if output.exists():
        raise ValueError("Use a new artifact directory; existing weights are never overwritten")
    if digest(source / "model.safetensors") != WEIGHT_SHA:
        raise ValueError("Source weights differ from the pinned MLX artifact")
    if digest(upstream_config) != TOKENIZER_SHA:
        raise ValueError("Official tokenizer configuration does not match the pinned revision")
    official = json.loads(upstream_config.read_text())
    template = official["chat_template"]
    shutil.copytree(source, output)
    (output / "chat_template.jinja").write_text(template)
    config = json.loads((output / "tokenizer_config.json").read_text())
    config["chat_template"] = template
    dump_json(output / "tokenizer_config.json", config)

    from transformers import AutoTokenizer

    original = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    corrected = AutoTokenizer.from_pretrained(output, local_files_only=True, trust_remote_code=False)
    if original.get_vocab() != corrected.get_vocab():
        raise ValueError("Vocabulary changed while preparing the template")
    for answer in ("V", "Magandang araw po!", "I can help with your question."):
        validate_completion(corrected, [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": answer},
        ])
    dump_json(output / "artifact_manifest.json", {
        "created_at": now(),
        "weight_repo": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        "weight_revision": "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b",
        "template_repo": "Qwen/Qwen3-4B-Instruct-2507",
        "template_revision": TEMPLATE_REVISION,
        "upstream_tokenizer_config_sha256": digest(upstream_config),
        "template_sha256": digest(output / "chat_template.jinja"),
        "weights_sha256": digest(output / "model.safetensors"),
        "change": "Use the matching official Instruct template; weights and vocabulary unchanged.",
    })
    print("Verified derived artifact:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "upstream-config", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.upstream_config, args.output)
