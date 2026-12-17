"""Watch a submitted Ray run and deliver incidents to its originating Codex conversation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.request import ProxyHandler, build_opener
from uuid import NAMESPACE_URL, uuid5

from websockets.sync.client import unix_connect


def conversation(thread, message=None, event_id=None):
    socket = json.loads(subprocess.check_output(
        ["codex", "app-server", "daemon", "version"], timeout=10
    ))["socketPath"]
    with unix_connect(socket, open_timeout=5, close_timeout=2) as ws:
        serial = 0

        def request(method, params):
            nonlocal serial
            serial += 1
            ws.send(json.dumps({"id": serial, "method": method, "params": params}))
            while True:
                reply = json.loads(ws.recv(timeout=15))
                if reply.get("id") == serial:
                    if "error" in reply:
                        raise RuntimeError(str(reply["error"]))
                    return reply["result"]

        request("initialize", {"clientInfo": {"name": "mobilegym-run-monitor", "version": "1"}})
        ws.send(json.dumps({"method": "initialized"}))
        data = request("thread/read", {"threadId": thread, "includeTurns": False})
        if data["thread"]["id"] != thread:
            raise ValueError("Unexpected destination thread")
        if message:
            request("thread/resume", {"threadId": thread, "excludeTurns": True})
            request("turn/start", {
                "threadId": thread, "turnTrigger": "automation", "clientUserMessageId": event_id,
                "input": [{"type": "text", "text": message}],
            })


def evaluation_complete(run):
    config = json.loads((run / "launch-config.json").read_text())
    datasets = json.loads((run / "eval-config.json").read_text())["eval"]["datasets"]
    count = len(json.loads((run / "task_ids.json").read_text())["task_ids"])
    expected = {(d["name"], step) for d in datasets
                for step in range(config["eval_interval"], config["steps"] + 1, config["eval_interval"])}
    path = run / "metrics/heldout-eval.jsonl"
    completed = set()
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            observations = row["observed_per_task"]
            if len(observations) == count and all(n == config["eval_samples"] for n in observations.values()):
                completed.add((row["dataset"], row["completed_updates"]))
    return expected.issubset(completed)


def watch(run, thread):
    job_file = run / "ray_job_id"
    job = job_file.read_text().strip()
    endpoint = (run / "ray_address").read_text().strip() + "/api/jobs/" + job
    opener = build_opener(ProxyHandler({}))
    output = run / "metrics/watch.json"
    paths = [job_file, run / "rollouts", run / "groups.jsonl", run / "metrics/heldout-eval.jsonl"]
    last_issue, unavailable_since = None, None
    if output.exists():
        last_issue = json.loads(output.read_text()).get("notified")
    while True:
        now = time.time()
        latest = max(path.stat().st_mtime for path in paths if path.exists())
        idle = max(0, int(now - latest))
        issue = None
        try:
            with opener.open(endpoint, timeout=10) as response:
                status = json.load(response)["status"]
            unavailable_since = None
        except (OSError, ValueError):
            status = "UNREACHABLE"
            unavailable_since = unavailable_since or now
        if status in {"FAILED", "STOPPED"}:
            issue = f"Ray 作业状态为 {status}"
        elif status == "SUCCEEDED" and not evaluation_complete(run):
            issue = "Ray 已结束，预期的分模式评测记录尚不完整"
        elif status == "UNREACHABLE" and now - unavailable_since >= 300:
            issue = "连续 5 分钟无法连接 Ray 查询作业"
        elif status in {"RUNNING", "PENDING"} and idle >= 1200:
            issue = "连续 20 分钟没有新轨迹、训练组或评测结果"

        if issue and last_issue != issue:
            message = (f"【MobileGym 实验监控自动提醒】{run.name}：{issue}。"
                       f"最近进度距本次检查 {idle // 60} 分钟。请在本对话通知用户，并核查运行日志。")
            event = str(uuid5(NAMESPACE_URL, f"{thread}/{job}/{issue}/{latest}"))
            conversation(thread, message, event)
            last_issue = issue
        elif not issue and status != "UNREACHABLE":
            last_issue = None
        state = {"checked_at": now, "ray": status, "progress_age_s": idle, "notified": last_issue}
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False) + "\n")
        tmp.replace(output)
        if status in {"FAILED", "STOPPED", "SUCCEEDED"}:
            return
        time.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--check-destination", action="store_true")
    args = parser.parse_args()
    run, thread = args.run_dir.resolve(), os.environ["CODEX_THREAD_ID"]
    if args.check_destination:
        conversation(thread)
    else:
        while True:
            try:
                watch(run, thread)
                break
            except Exception as error:
                # A transient filesystem or delivery failure must not disarm notifications.
                print(f"Watch retry: {type(error).__name__}: {error}", flush=True)
                time.sleep(30)
