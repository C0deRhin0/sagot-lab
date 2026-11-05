import argparse
import json
import sys
from pathlib import Path
import yaml
from .core import dump_json, inventory
from .data import prepare
from .evaluation import evaluate
from .runtime import Engine
from .environment import doctor


def main():
    parser = argparse.ArgumentParser(description="Local QLoRA + RAG experiment lab")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("doctor")
    d.add_argument("--output")
    p = sub.add_parser("prepare")
    p.add_argument("--raw", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt-config", help="Config containing the reviewed frozen prompt")
    i = sub.add_parser("inventory")
    i.add_argument("--raw", required=True)
    i.add_argument("--output", required=True)
    for name in ("chat", "evaluate", "serve"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/demo.yaml")
        if name == "chat":
            p.add_argument("--mode", choices=list("ABCDEF"), default="B")
            p.add_argument("--query", required=True)
        elif name == "evaluate":
            p.add_argument("--output", required=True)
            p.add_argument("--modes", default="ABCD")
        else:
            p.add_argument("--port", type=int, default=8765)
    st = sub.add_parser("export-retriever")
    st.add_argument("--bundle", required=True)
    st.add_argument("--pairs", required=True)
    st.add_argument("--output", required=True)
    st.add_argument("--prompt-format", default="json_v1", choices=(
        "json_v1", "compact_v3", "leaf_code_v1", "leaf_code_outline_v1"
    ))
    freshdesk = sub.add_parser("import-freshdesk")
    freshdesk.add_argument("--archive", required=True)
    freshdesk.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            result = doctor()
            if args.output:
                dump_json(args.output, result)
        elif args.command == "inventory":
            result = inventory(args.raw)
            dump_json(args.output, result)
        elif args.command == "export-retriever":
            from .stair import export_training

            result = export_training(args.bundle, args.pairs, args.output, args.prompt_format)
        elif args.command == "import-freshdesk":
            from .freshdesk import import_account_export

            result = import_account_export(args.archive, args.output)
        elif args.command == "prepare":
            prompt = (
                yaml.safe_load(Path(args.prompt_config).read_text())["prompt"]
                if args.prompt_config
                else None
            )
            result = prepare(args.raw, args.output, args.seed, prompt_config=prompt)
        else:
            config = yaml.safe_load(Path(args.config).read_text())
            if args.command == "chat":
                result = Engine(config).generate(args.query, args.mode)
            elif args.command == "evaluate":
                result = evaluate(config, args.output, args.modes)
            else:
                from .server import serve

                serve(config, args.port)
                return
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        # Avoid printing raw inputs or backend response bodies.
        print(
            f"Command failed ({type(exc).__name__}). Check inputs/configuration and local services.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
