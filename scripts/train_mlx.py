"""Pinned MLX trainer with explicit token objective and local tokenizer loading."""

import argparse
from functools import partial
import json
from pathlib import Path

import yaml
from qlora_support.core import load_jsonl
from qlora_support.runtime import offline
from qlora_support.structure import leaf_codes
from qlora_support.training import assistant_loss, leaf_code_loss


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", required=True)
    args, _ = parser.parse_known_args()
    config = yaml.safe_load(Path(args.config).read_text())
    offline()
    import mlx_lm.lora as cli
    from transformers import AutoTokenizer
    from mlx_lm.tuner.datasets import ChatDataset

    mode = config.get("loss_mode", "assistant_only_v1")
    if mode == "leaf_code_v1":
        data = Path(config["data"])
        manifest = json.loads((data / "retriever_manifest.json").read_text())
        if manifest["prompt_format"] not in ("leaf_code_v1", "leaf_code_outline_v1"):
            raise ValueError("Code objective requires code prompts")
        index = json.loads((data / "structure.json").read_text())
        t = AutoTokenizer.from_pretrained(
            config["model"], local_files_only=True, trust_remote_code=False
        )
        ids = [t.encode(code, add_special_tokens=False) for code in leaf_codes(index).values()]
        if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) != len(ids):
            raise ValueError("Codes are not unique single tokens")
        allowed = [i[0] for i in ids]
        for split in ("train", "valid", "test"):
            rows = load_jsonl(data / (split + ".jsonl"))
            dataset = ChatDataset(rows, t, mask_prompt=True)
            for row in rows:
                full, offset = dataset.process(row)
                if full[offset] not in allowed:
                    raise ValueError("First target is not a valid code")
        objective = partial(leaf_code_loss, code_token_ids=allowed)
    elif mode in ("assistant_only_v1", "prefix_weighted_v1"):
        objective = partial(
            assistant_loss, prefix_weight=3.0 if mode == "prefix_weighted_v1" else 1.0
        )
    else:
        raise ValueError("Unknown supervised objective")
    original_load = cli.load

    def local_load(*args, **kwargs):
        kwargs["tokenizer_config"] = dict(
            kwargs.get("tokenizer_config") or {}, trust_remote_code=False, local_files_only=True
        )
        return original_load(*args, **kwargs)

    cli.load = local_load
    cli.train = partial(cli.train, loss=objective)
    print("Objective:", mode, "; remote tokenizer code disabled", flush=True)
    cli.main()


if __name__ == "__main__":
    main()
