"""Client for envserver + a remote episode loop equivalent to bench_env's HybridAgentRuntime.run.

    async with EnvClient(url, task_id, tool_config, session_id=...) as episode:
        result = await run_remote_episode(episode, agent, max_steps, recorder)
        verdict = await episode.verify(result.agent_answer)

The loop body mirrors ``bench_env/hybrid_agent/runtime.py:HybridAgentRuntime.run`` line for line;
only env.step / tool discovery / app-tool calls go over HTTP. A heartbeat keeps the lease alive
while the model is thinking.
"""

from __future__ import annotations

import asyncio
import base64
import time
import zlib
from typing import Any

import httpx

from bench_env.env.base import Observation
from bench_env.hybrid_agent.mobile_use import MOBILE_USE_NAME
from bench_env.hybrid_agent.types import HybridRunResult, HybridStepRecord, StepFeedback
from bench_env.hybrid_agent.xml_protocol import ToolCallParseError


class EnvServerError(RuntimeError):
    pass


class _PoolFull(EnvServerError):
    pass


def to_observation(payload: dict[str, Any]) -> Observation:
    return Observation(screenshot_bytes=base64.b64decode(payload["screenshot_b64"]), route=dict(payload.get("route") or {}))


def to_feedback(payload: dict[str, Any]) -> StepFeedback:
    ok = bool(payload.get("ok"))
    return StepFeedback(str(payload.get("call_id") or ""), str(payload.get("name") or ""), ok,
                        payload.get("output") if ok else payload.get("error"))


def _shard_order(base_urls: str, key: str) -> list[str]:
    urls = [url.strip().rstrip("/") for url in base_urls.split(",") if url.strip()]
    first = zlib.crc32(key.encode()) % len(urls)
    return urls[first:] + urls[:first]


def pick_shard(base_urls: str, key: str) -> str:
    return _shard_order(base_urls, key)[0]


class EnvClient:
    def __init__(self, base_url: str, task_id: str, tool_config: str, *, session_id: str | None = None,
                 lease_s: float = 90.0, heartbeat_s: float = 20.0, timeout_s: float = 300.0,
                 turn_credit: bool = False):
        self._shards = _shard_order(base_url, session_id or task_id)
        self.base_url = self._shards[0]
        self.task_id, self.tool_config, self.session_id = task_id, tool_config, session_id
        self.lease_s, self.heartbeat_s = lease_s, heartbeat_s
        self._http = httpx.AsyncClient(timeout=timeout_s, trust_env=False)
        self._heartbeat: asyncio.Task | None = None
        self.sid: str | None = None
        self.task: dict[str, Any] = {}
        self.turn_credit = turn_credit
        self.turn_context: dict[str, Any] | None = None
        self.obs: dict[str, Any] = {}
        self.agent_answer: str | None = None

    async def _post(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        response = await self._http.post(f"{self.base_url}{path}", json=payload or {})
        if path == "/v1/sessions" and response.status_code == 429:
            raise _PoolFull(f"{path}: HTTP 429: {response.text[:500]}")
        if response.status_code != 200:
            raise EnvServerError(f"{path}: HTTP {response.status_code}: {response.text[:500]}")
        return response.json()

    async def _create_session(self):
        payload = {"task_id": self.task_id, "tool_config": self.tool_config,
                   "session_id": self.session_id, "lease_s": self.lease_s}
        if self.turn_credit:
            payload["turn_credit"] = True
        # A 429 is returned before allocation. A transport error could follow a
        # successful create, so only an explicit capacity refusal is retried.
        for delay in (0, 1, 2, 4, 8, 16):
            if delay:
                await asyncio.sleep(delay)
            for url in self._shards:
                self.base_url = url
                try:
                    return await self._post("/v1/sessions", payload)
                except _PoolFull as error:
                    last_full = error
        raise last_full

    async def __aenter__(self) -> "EnvClient":
        try:
            created = await self._create_session()
        except BaseException:
            await self._http.aclose()
            raise
        self.sid, self.task, self.obs = created["sid"], created["task"], created["obs"]
        self.turn_context = created.get("turn_credit")
        self._heartbeat = asyncio.create_task(self._beat())
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._heartbeat:
            self._heartbeat.cancel()
        try:
            if self.sid:
                await self._http.delete(f"{self.base_url}/v1/sessions/{self.sid}")
        except httpx.HTTPError:
            pass  # the lease reaper closes it
        await self._http.aclose()

    async def _beat(self) -> None:
        while True:
            await asyncio.sleep(self.heartbeat_s)
            try:
                await self._post(f"/v1/sessions/{self.sid}/heartbeat")
            except (EnvServerError, httpx.HTTPError):
                pass

    async def step(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = await self._post(f"/v1/sessions/{self.sid}/step", {"call": {"name": name, "arguments": arguments}})
        self.obs = result["obs"]
        self.agent_answer = result.get("agent_answer")
        return result

    async def verify(self, answer: str | None = None, *, repair_evidence: bool = False,
                     include_failed_evidence: bool = False) -> dict[str, Any]:
        return await self._post(f"/v1/sessions/{self.sid}/verify", {
            "answer": answer, "repair_evidence": repair_evidence, "include_failed_evidence": include_failed_evidence,
        })


async def run_remote_episode(episode: EnvClient, agent: Any, max_steps: int, recorder: Any = None,
                             interaction_mode: str = "hybrid", *, on_step=None) -> HybridRunResult:
    """HybridAgentRuntime.run with the env behind envserver (same order of tool discovery and feedback)."""

    agent.reset(episode.task["instruction"])
    payload = episode.obs
    obs = to_observation(payload)
    feedback: StepFeedback | None = None
    trace: list[HybridStepRecord] = []
    stop_reason = "MAX_STEPS"
    local_calls = 0

    for step in range(1, max_steps + 1):
        current_app = payload.get("current_app") or ""
        definitions = list(payload.get("tools") or [])
        available_names = [MOBILE_USE_NAME, *[str(item.get("name")) for item in definitions if item.get("name")]]
        before_obs, route_before, started_at = obs, dict(obs.route), time.time()
        try:
            parsed = await asyncio.to_thread(agent.act, obs, definitions, feedback, current_app, interaction_mode)
        except ToolCallParseError as error:
            local_calls += 1
            feedback = StepFeedback(f"hybrid_call_{local_calls}", "protocol", False,
                                    {"code": "INVALID_TOOL_CALL", "message": str(error)})
            record = HybridStepRecord(step=step, current_app=current_app, available_tools=available_names,
                                      response=agent.last_response, feedback=feedback, route_before=route_before,
                                      route_after=route_before, started_at=started_at, finished_at=time.time())
            trace.append(record)
            if recorder:
                recorder.record_step(record, before_obs, obs, agent.last_messages)
            continue

        call = parsed.call
        result = await episode.step(call.name, call.arguments)
        feedback = to_feedback(result["feedback"])
        payload = result["obs"]
        obs = to_observation(payload)
        record = HybridStepRecord(step=step, current_app=current_app, available_tools=available_names,
                                  response=parsed.raw_response, call=call, feedback=feedback,
                                  ui_effect=str(payload.get("ui_effect") or "none"), route_before=route_before,
                                  route_after=dict(obs.route), started_at=started_at, finished_at=time.time())
        trace.append(record)
        if on_step is not None:
            on_step(record, result)
        if recorder:
            recorder.record_step(record, before_obs, obs, agent.last_messages)
        if result["done"]:
            reason = (feedback.result or {}).get("stop_reason") if isinstance(feedback.result, dict) else None
            stop_reason = str(getattr(reason, "value", reason) or "TERMINATED")
            break

    run = HybridRunResult(trace=trace, stop_reason=stop_reason, task=episode.task["instruction"],
                          interaction_mode=interaction_mode, agent_answer=episode.agent_answer, agent_message=None)
    if recorder:
        recorder.finish(run)
    return run
