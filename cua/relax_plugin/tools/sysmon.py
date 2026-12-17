"""Sidecar sampler for the training run: GPU, CPU and phone-pool utilisation (stdlib only).

    python3 sysmon.py --out $RUN_DIR/metrics/system.jsonl --envserver-urls $MOBILEGYM_ENVSERVER_URL [--interval 15]

One JSON line per sample:
  ts (unix s), gpu_util / gpu_mem_gb (per GPU, nvidia-smi), cpu_util (0-1 over the interval, /proc/stat),
  load1, mem_gb (container cgroup memory; the OOM limit is 1,800 GB), pool_alive / pool_busy / pool_creating / pool_capacity (summed over envserver shards),
  pool_shards_down. Runs until killed; a failed probe leaves its fields null instead of stopping.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path


def gpu_sample() -> tuple[list[float] | None, list[float] | None, list[str] | None]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,uuid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None, None
    rows = [line.split(",") for line in out.strip().splitlines()]
    return (
        [float(row[0]) for row in rows],
        [round(float(row[1]) / 1024, 3) for row in rows],
        [row[2].strip() for row in rows],
    )


def cpu_times() -> tuple[int, int]:
    fields = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    idle = fields[3] + fields[4]  # idle + iowait
    return sum(fields), idle


def container_memory():
    """Cgroup charge and working set (charge minus inactive file pages), in GiB."""
    root = Path("/sys/fs/cgroup")
    groups = {}
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, name = line.split(":", 2)
        for controller in controllers.split(","):
            groups[controller] = name.lstrip("/")
    for controller, mount, usage, inactive in (
        ("", root, "memory.current", "inactive_file"),
        ("memory", root / "memory", "memory.usage_in_bytes", "total_inactive_file"),
    ):
        if controller not in groups:
            continue
        for directory in (mount / groups[controller], mount):
            try:
                charge = int((directory / usage).read_text())
            except (OSError, ValueError):
                continue
            result = {"mem_gb": round(charge / 2**30, 1)}
            try:
                stats = dict(line.split() for line in (directory / "memory.stat").read_text().splitlines())
                result["mem_ws_gb"] = round(max(0, charge - int(stats[inactive])) / 2**30, 1)
            except (OSError, KeyError, ValueError):
                pass
            return result
    return {"mem_gb": None}


def pool_sample(urls: list[str]) -> dict:
    totals = {"pool_alive": 0, "pool_busy": 0, "pool_creating": 0, "pool_capacity": 0, "pool_shards_down": 0}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for url in urls:
        try:
            with opener.open(f"{url}/v1/pool", timeout=10) as response:
                pool = json.loads(response.read())
        except Exception:  # noqa: BLE001 - a down shard is a datum, not a crash
            totals["pool_shards_down"] += 1
            continue
        totals["pool_alive"] += pool["alive"]
        totals["pool_busy"] += pool["busy"]
        totals["pool_creating"] += pool["creating"]
        totals["pool_capacity"] += pool["max_sessions"]
    return totals if urls else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--envserver-urls", default=os.environ.get("MOBILEGYM_ENVSERVER_URL", ""))
    parser.add_argument("--interval", type=float, default=15.0)
    args = parser.parse_args()

    urls = [url for url in args.envserver_urls.split(",") if url]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    previous = cpu_times()
    while True:
        time.sleep(args.interval)
        total, idle = cpu_times()
        cpu_util = 1 - (idle - previous[1]) / max(1, total - previous[0])
        previous = (total, idle)
        gpu_util, gpu_mem, gpu_ids = gpu_sample()
        row = {
            "ts": round(time.time(), 1),
            "gpu_util": gpu_util,
            "gpu_mem_gb": gpu_mem,
            "gpu_ids": gpu_ids,
            "host": os.uname().nodename,
            "cpu_util": round(cpu_util, 3),
            "load1": os.getloadavg()[0],
            **container_memory(),
            **pool_sample(urls),
        }
        with open(args.out, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
