#!/usr/bin/env python3
"""Start the local QLoRA + learned-STAIR research application."""

import argparse
import os
from pathlib import Path
import yaml
from qlora_support.web import serve_application

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--config", default=root / "config.local.yaml")
parser.add_argument("--port", type=int, default=8767)
args = parser.parse_args()
config_path = Path(args.config).resolve()
os.chdir(root.parent.parent)
config = yaml.safe_load(config_path.read_text())
config["application_mode"] = "F"
serve_application(config, args.port, root / "static")
# Document the next adjustment for run module
