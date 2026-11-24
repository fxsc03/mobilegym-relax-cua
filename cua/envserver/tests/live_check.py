"""Live envserver check against a running server (default http://127.0.0.1:4190).

    python3 envserver/tests/live_check.py [--url ...]
1. om2rl.rl_0004 (notes): app tool from the home screen -> TOOL_NOT_AVAILABLE; open_app notes;
   notes__create_note with the required title/body; verify -> reward 1, clean.
2. gui_only session: tools list is empty and an app tool call is refused.
3. lease: a session with lease_s=8 and no traffic is reaped within ~15 s (polled via the read-only listing).
"""

from __future__ import annotations

import argparse
import asyncio
import time

import httpx


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:4190")
    args = parser.parse_args()
    async with httpx.AsyncClient(base_url=args.url, timeout=120, trust_env=False) as http:
        async def post(path, payload=None):
            response = await http.post(path, json=payload or {})
            response.raise_for_status()
            return response.json()

        t0 = time.monotonic()
        created = await post("/v1/sessions", {"task_id": "om2rl.rl_0004", "tool_config": "hybrid"})
        sid = created["sid"]
        print(f"create {time.monotonic() - t0:.1f}s app={created['obs']['current_app']!r} tools={len(created['obs']['tools'])} "
              f"instruction={created['task']['instruction'][:30]}")
        early = await post(f"/v1/sessions/{sid}/step", {"call": {"name": "notes__create_note", "arguments": {"title": "x"}}})
        print("tool on home ->", early["feedback"]["ok"], early["feedback"].get("error", {}).get("code"))
        opened = await post(f"/v1/sessions/{sid}/step", {"call": {"name": "mobile_use", "arguments": {"action": "open_app", "app": "笔记"}}})
        print("open_app ->", opened["feedback"]["ok"], "app", opened["obs"]["current_app"], "tools", [t["name"] for t in opened["obs"]["tools"]][:4])
        made = await post(f"/v1/sessions/{sid}/step", {"call": {"name": "notes__create_note",
                                                              "arguments": {"title": "开题三个问题", "content": "失败案例、数据来源、基线"}}})
        print("create_note ->", made["feedback"]["ok"])
        verdict = await post(f"/v1/sessions/{sid}/verify")
        print("verify ->", {k: verdict[k] for k in ("reward", "clean", "progress", "steps", "tool_calls")})
        assert verdict["reward"] == 1.0, verdict
        await http.delete(f"/v1/sessions/{sid}")

        gui = await post("/v1/sessions", {"task_id": "om2rl.rl_0004", "tool_config": "gui_only"})
        refused = await post(f"/v1/sessions/{gui['sid']}/step", {"call": {"name": "notes__create_note", "arguments": {}}})
        print("gui_only tools", len(gui["obs"]["tools"]), "app tool ->", refused["feedback"]["ok"], refused["feedback"]["error"]["code"])
        await http.delete(f"/v1/sessions/{gui['sid']}")

        leased = await post("/v1/sessions", {"task_id": "native.HTV6Case01", "tool_config": "hybrid", "lease_s": 8})
        t0 = time.monotonic()
        while time.monotonic() - t0 < 30:
            await asyncio.sleep(1)
            alive = {row["sid"] for row in (await http.get("/v1/sessions")).json()["sessions"]}  # read-only, no renewal
            if leased["sid"] not in alive:
                break
        print(f"lease: own session reaped after {time.monotonic() - t0:.0f}s ->", (await http.get("/v1/pool")).json())
        assert leased["sid"] not in alive
        assert (await http.post(f"/v1/sessions/{leased['sid']}/verify", json={})).status_code == 404

if __name__ == "__main__":
    asyncio.run(main())
