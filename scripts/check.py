"""Check the portable checkout, MobileGym services, and optionally CUDA training."""

import argparse
import importlib
import json
import os
from pathlib import Path
import ssl
import subprocess
import sys
from urllib.request import HTTPSHandler, ProxyHandler, build_opener


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-only", action="store_true", help="check the phones without running a CUDA kernel")
    args = parser.parse_args()
    project = Path(os.environ["MOBILEGYM_PROJECT_ROOT"])
    gym = Path(os.environ["MOBILEGYM_REPO"])
    for path in (
        gym / "dist/index.html",
        Path(os.environ["MOBILEGYM_RL_TASK_FILE"]),
        Path(os.environ["MOBILEGYM_DATA_TARBALL"]),
    ):
        if not path.is_file():
            raise ValueError(f"Missing {path}. Run ./cua.sh setup.")
    for module in ("pandas", "pyarrow", "playwright.async_api", "fastapi", "envserver.client"):
        importlib.import_module(module)

    opener = build_opener(ProxyHandler({}), HTTPSHandler(context=ssl._create_unverified_context()))
    with opener.open(f"{os.environ['MOBILEGYM_ENV_URL']}/cdn/themes/manifest.json", timeout=5) as response:
        json.load(response)
    capacity = 0
    for url in os.environ["MOBILEGYM_ENVSERVER_URL"].split(","):
        with opener.open(f"{url}/v1/pool", timeout=5) as response:
            pool = json.load(response)
            if not pool.get("chinese_glyphs"):
                raise ValueError(f"Chinese rendering has not passed the browser check at {url}. Restart the phone pools.")
            capacity += pool["max_sessions"]
    print(f"MobileGym gateway and phone pools ready ({capacity} total session slots)", flush=True)
    if args.env_only:
        return

    model = Path(os.environ["MODEL_DIR"]) / "Qwen3.5-9B"
    for name in ("config.json", "model.safetensors.index.json"):
        if not (model / name).is_file():
            raise ValueError(f"Missing model file {model / name}. Set MODEL_DIR in .cua-env.")
    index = json.loads((model / "model.safetensors.index.json").read_text())
    missing = sorted(name for name in set(index["weight_map"].values()) if not (model / name).is_file())
    if missing:
        raise ValueError(f"Missing model shards under {model}: {', '.join(missing)}")

    import torch
    needed = int(os.environ.get("NUM_GPUS", "8"))
    if needed < 4 or needed % 4:
        raise ValueError("The Qwen3.5 configuration uses TP4 training; set NUM_GPUS to a multiple of 4")
    per_node = int(os.environ.get("NUM_GPUS_PER_NODE", str(needed)))
    visible = torch.cuda.device_count()
    if visible < per_node:
        raise ValueError(f"Preflight needs {per_node} visible GPUs on this node, found {visible}")
    for module in ("ray", "tensorboard"):
        importlib.import_module(module)
    if os.environ.get("USE_CLEARML") == "1":
        importlib.import_module("clearml")
    subprocess.run(
        [sys.executable, str(project / "relax_plugin/scripts/check-training-runtime.py")],
        check=True,
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        sys.exit(f"Preflight failed: {error}")
