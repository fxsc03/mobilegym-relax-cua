"""MobileGym++ envserver: a phone pool behind HTTP, one phone per session, with leases.

    PYTHONPATH=/opt/mgpp-src:$S/taskdb:$S python3 -m envserver.server --port 4190 [--browsers 8] [--max-sessions 300]

A session = one fresh browser context (``MobileGymEnv``) on one of ``--browsers`` shared Chromium
processes, set up for one task (OM2 RL ``om2rl.rl_XXXX`` via taskdb/om2rl.py, or any bench_env
task id such as ``native.HTV6Case01``). Step semantics are bench_env's ``HybridAgentRuntime``
(the bench215 runner): ``mobile_use`` goes through ``_execute_mobile_use``, an app tool must be
exposed by the foreground app both before and after the model turn, otherwise the feedback is
``TOOL_NOT_AVAILABLE`` / ``STALE_TOOL_CONTEXT``. Verification is the task's own ``evaluate``.

Every request on a session renews its lease; a reaper closes sessions idle longer than their
``lease_s`` (default 90 s; clients heartbeat every 20 s), so a killed client leaves no phone behind for longer than that.

API (JSON):
  POST   /v1/sessions                 {task_id, tool_config, session_id?, lease_s?} -> {sid, task, obs}
  POST   /v1/sessions/{sid}/step      {call: {name, arguments}}                    -> {feedback, done, obs}
  POST   /v1/sessions/{sid}/observe                                                -> {obs}
  POST   /v1/sessions/{sid}/verify    {answer?}                                    -> {reward, success, clean, progress, checks, warnings, judge_error}
  POST   /v1/sessions/{sid}/heartbeat                                              -> {lease_expires_in}
  DELETE /v1/sessions/{sid}
  GET    /v1/sessions                                                              -> live sessions (does not renew leases)
  GET    /v1/pool                                                                  -> pool statistics
obs = {screenshot_b64, route, current_app, tools, ui_effect?}; ``tools`` is the foreground app's
App Tool definitions in hybrid mode and [] in gui_only.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import os
import time
import traceback
import uuid
import zlib
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from bench_env.env.mobile_gym import MobileGymEnv
from bench_env.hybrid_agent.mobile_use import MOBILE_USE_NAME
from bench_env.hybrid_agent.modes import GUI_ONLY_MODE, HYBRID_MODE, validate_interaction_mode
from bench_env.hybrid_agent.runtime import HybridAgentRuntime
from bench_env.hybrid_agent.types import FunctionCall
from bench_env.hybrid_benchmark.runner import HybridBenchmarkConfig, _configured_env_url
from bench_env.task.judge import JudgeInput

from . import turn_state

MOBILE_ACTIONS_WITH_UI = {"click", "double_tap", "long_press", "type", "swipe", "drag", "system_button", "open_app"}


@dataclass
class Session:
    sid: str
    task_id: str
    tool_config: str
    env: MobileGymEnv
    task: Any
    runtime: HybridAgentRuntime
    lease_s: float
    created_at: float = field(default_factory=time.monotonic)
    touched_at: float = field(default_factory=time.monotonic)
    init_obs: Any = None
    steps: int = 0
    tool_calls: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    context_app: str = ""
    context_tools: list[dict[str, Any]] = field(default_factory=list)
    turn_paths: dict[str, list[str]] = field(default_factory=dict)

    def touch(self) -> None:
        self.touched_at = time.monotonic()


class CreateRequest(BaseModel):
    task_id: str
    tool_config: str = HYBRID_MODE
    session_id: str | None = None
    lease_s: float | None = None
    turn_credit: bool = False


class StepRequest(BaseModel):
    call: dict[str, Any]


class VerifyRequest(BaseModel):
    answer: str | None = None
    repair_evidence: bool = False
    include_failed_evidence: bool = False


def make_task(task_id: str) -> tuple[Any, str]:
    """Return (task, page URL) for an om2rl.* or bench_env task id."""

    if task_id.startswith("om2rl."):
        from om2rl import env_url_for, load_records, make_task as make_rl_task

        record = load_records()[task_id.split(".", 1)[1]]
        return make_rl_task(record), env_url_for(record, POOL.env_url)
    from bench_env.task.registry import TaskRegistry

    config = HybridBenchmarkConfig(env_url=POOL.env_url, model_base_url="", model_name="", suite=task_id.split(".", 1)[0])
    seed = os.environ.get("MOBILEGYM_OFFICIAL_TASK_SEED")
    params = {} if not seed else {"_seed": (int(seed) ^ zlib.crc32(f"{task_id}:0".encode())) & 0xFFFFFFFF}
    return TaskRegistry().create_task(task_id, **params), _configured_env_url(config)


class Pool:
    def __init__(self) -> None:
        self.env_url = "https://127.0.0.1:4180"
        self.n_browsers = 8
        self.max_sessions = 300
        self.default_lease_s = 90.0
        self.sessions: dict[str, Session] = {}
        self.creating = 0
        self.stats = {"created": 0, "closed": 0, "reaped": 0, "create_failed": 0, "steps": 0}
        self._pw = None
        self.chinese_glyphs = False
        self._browsers: list[Any] = []
        self._next_browser = 0
        self._reaper: asyncio.Task | None = None

    async def start(self) -> None:
        from playwright.async_api import async_playwright

        self._pw = await async_playwright().start()
        launch = MobileGymEnv.get_launch_args(True, None, "chromium")
        runtime = os.environ.get("MOBILEGYM_RUNTIME")
        if runtime:
            fontconfig = Path(runtime) / "phone-fonts/fonts.conf"
            if fontconfig.is_file():
                launch["env"] = {**os.environ, "FONTCONFIG_FILE": str(fontconfig.resolve())}
        self._browsers = [await self._pw.chromium.launch(**launch) for _ in range(self.n_browsers)]
        # A missing glyph still has a width. Compare what Chromium actually paints.
        page = await self._browsers[0].new_page()
        try:
            self.chinese_glyphs = await page.evaluate("""() => {
                const canvas = document.createElement('canvas');
                canvas.width = canvas.height = 64;
                const ctx = canvas.getContext('2d');
                ctx.font = '36px sans-serif';
                const glyphs = Array.from('中文微信', ch => {
                    ctx.clearRect(0, 0, 64, 64);
                    ctx.fillText(ch, 4, 46);
                    return canvas.toDataURL();
                });
                return new Set(glyphs).size === glyphs.length;
            }""")
        finally:
            await page.close()
        if not self.chinese_glyphs:
            await self.stop()
            raise RuntimeError("Chromium rendered duplicate Chinese glyphs. Check the phone pool's fonts.conf.")
        self._reaper = asyncio.create_task(self._reap_forever())

    async def stop(self) -> None:
        if self._reaper:
            self._reaper.cancel()
        await asyncio.gather(*(self.close(sid, reason="shutdown") for sid in list(self.sessions)), return_exceptions=True)
        for browser in self._browsers:
            try:
                await browser.close()
            except Exception:  # noqa: BLE001
                pass
        if self._pw:
            await self._pw.stop()

    def _browser(self) -> Any:
        browser = self._browsers[self._next_browser % len(self._browsers)]
        self._next_browser += 1
        return browser

    async def create(self, request: CreateRequest) -> Session:
        if len(self.sessions) + self.creating >= self.max_sessions:
            raise HTTPException(status_code=429, detail=f"pool full ({self.max_sessions} sessions)")
        tool_config = validate_interaction_mode(request.tool_config)
        sid = request.session_id or uuid.uuid4().hex
        if sid in self.sessions:
            raise HTTPException(status_code=409, detail=f"session {sid} exists")
        self.creating += 1
        env = None
        try:
            task, url = make_task(request.task_id)
            env = MobileGymEnv(url=url, browser=self._browser(), headless=True, verbose=False,
                               viewport_size=(360, 800), physical_size=(1080, 2400), device_scale_factor=3)
            await env.start()
            obs = await task.setup(env)
            obs = replace(obs, state=await env.get_state(required_apps=list(task.apps) or None))
            session = Session(
                sid=sid, task_id=request.task_id, tool_config=tool_config, env=env, task=task,
                runtime=HybridAgentRuntime(env, agent=None, interaction_mode=tool_config),
                lease_s=float(request.lease_s or self.default_lease_s), init_obs=obs,
            )
            self.sessions[sid] = session
            self.stats["created"] += 1
            return session
        except HTTPException:
            raise
        except Exception as error:  # noqa: BLE001
            self.stats["create_failed"] += 1
            if env is not None:
                await env.close()
            raise HTTPException(status_code=500, detail=f"setup failed: {type(error).__name__}: {error}") from error
        finally:
            self.creating -= 1

    def get(self, sid: str) -> Session:
        session = self.sessions.get(sid)
        if session is None:
            raise HTTPException(status_code=404, detail=f"no session {sid}")
        session.touch()
        return session

    async def close(self, sid: str, reason: str = "closed") -> bool:
        session = self.sessions.pop(sid, None)
        if session is None:
            return False
        self.stats["reaped" if reason == "lease" else "closed"] += 1
        try:
            session.task.teardown(session.env)
        except Exception:  # noqa: BLE001
            pass
        await session.env.close()
        return True

    async def _reap_forever(self) -> None:
        while True:
            await asyncio.sleep(5)
            now = time.monotonic()
            for sid, session in list(self.sessions.items()):
                if now - session.touched_at > session.lease_s and not session.lock.locked():
                    await self.close(sid, reason="lease")


POOL = Pool()


async def observe(session: Session) -> dict[str, Any]:
    """Screenshot + foreground tool context, computed the way HybridAgentRuntime does per step."""

    obs = await session.env.get_observation()
    tools_client = session.runtime.browser_tools
    if session.tool_config == GUI_ONLY_MODE:
        app, tools = await tools_client.resolve_foreground_app(obs.current_app), []
    else:
        context = await tools_client.discover_tools(obs.current_app)
        app, tools = context.app, context.tools
    session.context_app, session.context_tools = app, tools
    screenshot = obs.screenshot_base64 or base64.b64encode(obs.get_screenshot_bytes()).decode()
    return {"screenshot_b64": screenshot, "route": obs.route, "current_app": app, "tools": tools}


async def execute(session: Session, call: FunctionCall) -> tuple[dict[str, Any], bool, str]:
    runtime = session.runtime
    if call.name == MOBILE_USE_NAME:
        feedback, _obs, done = await runtime._execute_mobile_use(call)
        action = str(call.arguments.get("action") or "").lower()
        return feedback.to_dict(), bool(done), "navigation" if action in MOBILE_ACTIONS_WITH_UI else "none"
    definitions = {str(item.get("name")): item for item in session.context_tools if isinstance(item, dict)}
    definition = definitions.get(call.name)
    if session.tool_config == GUI_ONLY_MODE or definition is None:
        feedback = runtime._local_error(
            call.name, "TOOL_NOT_AVAILABLE",
            f"{call.name} is not exposed by the foreground app {session.context_app or '<none>'}",
        )
        return feedback.to_dict(), False, "none"
    obs = await session.env.get_observation()
    actual = await runtime.browser_tools.discover_tools(obs.current_app)
    names = {str(item.get("name")) for item in actual.tools if isinstance(item, dict)}
    if actual.app != session.context_app or call.name not in names:
        feedback = runtime._local_error(
            call.name, "STALE_TOOL_CONTEXT",
            f"foreground tool context changed from {session.context_app or '<system>'} to {actual.app or '<system>'}",
        )
    else:
        feedback = await runtime._execute_app_tool(call)
        session.tool_calls += 1
    ui_effect = str(((definition or {}).get("annotations") or {}).get("uiEffect") or "none")
    return feedback.to_dict(), False, ui_effect


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await POOL.start()
    try:
        yield
    finally:
        await POOL.stop()


app = FastAPI(lifespan=lifespan)


@app.post("/v1/sessions")
async def create_session(request: CreateRequest) -> dict[str, Any]:
    session = await POOL.create(request)
    async with session.lock:
        obs = await observe(session)
    task = session.task
    credit_context = {}
    if request.turn_credit and session.task_id.startswith("om2rl."):
        paths = turn_state.paths_for(task)
        if paths:
            try:
                credit_context = {"turn_credit": turn_state.context(task, session.init_obs.state, paths)}
                session.turn_paths = paths
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                turn_state.LOG.warning("Unable to prepare turn credit for %s: %s", session.task_id, error)
    return {
        "sid": session.sid,
        "task": {"task_id": session.task_id, "instruction": task.description, "apps": list(task.apps),
                 "max_steps": int(task.max_steps or 45), "tool_config": session.tool_config,
                 "instance_seed": getattr(task, "_seed", None)},
        "obs": obs,
        "lease_s": session.lease_s,
        **credit_context,
    }


@app.post("/v1/sessions/{sid}/step")
async def step(sid: str, request: StepRequest) -> dict[str, Any]:
    session = POOL.get(sid)
    call = FunctionCall(name=str(request.call.get("name") or ""), arguments=dict(request.call.get("arguments") or {}))
    async with session.lock:
        before = await turn_state.capture(session.env, session.turn_paths) if session.turn_paths else None
        try:
            feedback, done, ui_effect = await execute(session, call)
        except Exception as error:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"step failed: {type(error).__name__}: {error}\n{traceback.format_exc()[-800:]}") from error
        session.steps += 1
        POOL.stats["steps"] += 1
        obs = await observe(session)
        after = await turn_state.capture(session.env, session.turn_paths) if before is not None else None
    session.touch()
    return {"feedback": feedback, "done": done, "obs": {**obs, "ui_effect": ui_effect},
            "agent_answer": getattr(session.env, "agent_answer", None),
            **({"turn_changes": turn_state.changes(before, after)} if after is not None else {})}


@app.post("/v1/sessions/{sid}/observe")
async def observe_session(sid: str) -> dict[str, Any]:
    session = POOL.get(sid)
    async with session.lock:
        return {"obs": await observe(session)}


@app.post("/v1/sessions/{sid}/verify")
async def verify(sid: str, request: VerifyRequest) -> dict[str, Any]:
    session = POOL.get(sid)
    async with session.lock:
        final = await session.env.get_observation()
        final = replace(final, state=await session.env.get_state(required_apps=list(session.task.apps) or None))
        answer = request.answer if request.answer is not None else getattr(session.env, "agent_answer", None)
        judge = session.task.evaluate(JudgeInput(init_obs=session.init_obs, last_obs=final, answer=answer))
        proof = {}
        if (request.repair_evidence and session.task_id.startswith("om2rl.")
                and not judge.judge_error and (judge.success or request.include_failed_evidence)):
            from mobilegym_agent.repair import evidence
            proof["repair_evidence"] = evidence(session.task, session.tool_config, session.init_obs, final, answer, judge)
    session.touch()
    return {
        "reward": 1.0 if judge.success else 0.0,
        "success": bool(judge.success),
        "clean": bool(judge.clean),
        "progress": judge.progress,
        "checks": judge.issues,
        "warnings": judge.warnings,
        "judge_error": getattr(judge, "judge_error", None),
        "steps": session.steps,
        "tool_calls": session.tool_calls,
        **proof,
    }


@app.post("/v1/sessions/{sid}/heartbeat")
async def heartbeat(sid: str) -> dict[str, Any]:
    session = POOL.get(sid)
    return {"lease_expires_in": session.lease_s}


@app.delete("/v1/sessions/{sid}")
async def delete_session(sid: str) -> dict[str, Any]:
    return {"closed": await POOL.close(sid)}


@app.get("/v1/sessions")
async def list_sessions() -> dict[str, Any]:
    now = time.monotonic()
    return {
        "sessions": [
            {"sid": session.sid, "task_id": session.task_id, "tool_config": session.tool_config, "steps": session.steps,
             "idle_s": round(now - session.touched_at, 1), "lease_s": session.lease_s, "busy": session.lock.locked()}
            for session in POOL.sessions.values()
        ]
    }


@app.get("/v1/pool")
async def pool_stats() -> dict[str, Any]:
    now = time.monotonic()
    try:
        import psutil

        rss_gb = round(sum(proc.memory_info().rss for proc in [psutil.Process(), *psutil.Process().children(recursive=True)]) / 2**30, 2)
    except Exception:  # noqa: BLE001
        rss_gb = None
    sessions = POOL.sessions
    return {
        "alive": len(sessions),
        "creating": POOL.creating,
        "official_task_seed": os.environ.get("MOBILEGYM_OFFICIAL_TASK_SEED"),
        "chinese_glyphs": POOL.chinese_glyphs,
        "busy": sum(session.lock.locked() for session in sessions.values()),
        "max_sessions": POOL.max_sessions,
        "browsers": len(POOL._browsers),
        "oldest_idle_s": round(max((now - session.touched_at for session in sessions.values()), default=0.0), 1),
        "rss_gb": rss_gb,
        **POOL.stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4190)
    parser.add_argument("--env-url", default=os.environ.get("MOBILEGYM_ENV_URL", "https://127.0.0.1:4180"))
    parser.add_argument("--browsers", type=int, default=8)
    parser.add_argument("--max-sessions", type=int, default=300)
    parser.add_argument("--lease-s", type=float, default=90.0)
    args = parser.parse_args()
    POOL.env_url, POOL.n_browsers, POOL.max_sessions, POOL.default_lease_s = (
        args.env_url, args.browsers, args.max_sessions, args.lease_s,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
