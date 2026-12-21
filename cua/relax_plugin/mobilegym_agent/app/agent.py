"""MobileGym++ session driver for Relax agentic rollout.

One process per Relax-managed session (see Relax examples/osworld_agentic/app/agent.py,
which this mirrors). The episode loop is bench_env's own ``HybridAgentRuntime`` +
``Qwen35SessionAgent`` (the bench215 ``qwen35_session`` protocol); only the LLM client is
swapped for one that talks to ``RELAX_BASE_URL`` and records every committed turn.

Output (``RELAX_OUTPUT_JSON``) is explicit JSONL export, one record per exported turn:
the screenshot collapse (last_n) makes the history non-linear, so Relax's implicit export
cannot be used. Records that are a strict prefix of the next turn's state are dropped so
each model response is trained exactly once (docs/relax_integration.md §J): before the first
collapse the turns share one lineage (one export holding several replies), after it every
turn is its own export.

With RELAX_VCS=1, the shared Relax VisualContext owns screenshot pruning and
exports committed segment leaves. Upstream last_n collapse is disabled; model_io
still archives every actual request/reply.

Run outside Relax for debugging:
    python -m app.agent --input-json in.json --output-json out.jsonl
with OPENAI_BASE_URL / OPENAI_API_KEY pointing at any OpenAI-compatible endpoint.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import os
import shutil
import signal
import tarfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench_env.hybrid_agent.artifacts import HybridArtifactRecorder
from bench_env.hybrid_agent.modes import HYBRID_MODE
from bench_env.hybrid_agent.qwen35_session import COLLAPSED_SCREENSHOT_TEXT, Qwen35SessionAgent
from bench_env.hybrid_agent.runtime import HybridAgentRuntime
from bench_env.hybrid_benchmark.runner import HybridBenchmarkConfig, _create_env
from bench_env.llm import LLMClient
from bench_env.task.judge import JudgeInput
from bench_env.task.registry import TaskRegistry


IM_END = "<|im_end|>"


class RelaxLLMClient(LLMClient):
    """LLMClient that records each committed turn in the exact form Relax stored it.

    Relax runs without reasoning/tool parsers, so the assistant message it commits is
    ``{"role": "assistant", "content": <decoded generation>}``, ending with ``<|im_end|>``
    when generation stopped on EOS. The agent keeps that exact text in its history, so while
    no screenshot is collapsed each request extends the previous committed state and Relax
    reuses the generated tokens (one lineage, no re-render). Once a request contains a
    collapsed screenshot it no longer matches any committed state and Relax renders it from
    the root with the chat template; the trailing ``<|im_end|>`` is then stripped from the
    assistant turns so the template does not emit it twice. Export records always hold the
    request exactly as sent plus the reply exactly as returned.
    """

    def __init__(self, *, turn_credit: bool = False, **kwargs: Any):
        super().__init__(**kwargs)
        self.turn_credit = turn_credit
        self.turn_records: list[dict[str, Any]] = []
        self.model_request_s = 0.0
        self.visual_context = None
        self._vcs_turn = None
        if os.environ.get("RELAX_VCS"):
            from relax.utils.visual_context import VisualContext

            self.visual_context = VisualContext.from_env()

    def _send_chat(self, *, messages, args):
        return super().chat(messages=messages, args=args)

    def chat(self, *, messages: list[dict[str, Any]], args: dict[str, Any] | None = None):
        args = args or {}
        if self.turn_credit:
            args = {**args, "stream": False,
                    "extra_body": {**(args.get("extra_body") or {}), "relax_return_request_id": True}}
        if self.visual_context is not None:
            turn = sum(message.get("role") == "assistant" for message in messages)
            if turn != self._vcs_turn:
                self.visual_context.begin_turn(turn)
                self._vcs_turn = turn
            payload = self.visual_context.prepare({
                "messages": messages,
                "tools": args.get("tools") or [],
                "chat_template_kwargs": (args.get("extra_body") or {}).get("chat_template_kwargs") or {},
            })
            messages = payload["messages"]
            if self.turn_records and not _is_prefix(self.turn_records[-1], payload):
                # A new segment is rendered from the root. The template supplies
                # historical EOS markers; keep the baseline Qwen rendering rule.
                messages = [_strip_im_end(message) for message in messages]
        elif _has_collapsed_screenshot(messages):
            messages = [_strip_im_end(message) for message in messages]
        started = time.monotonic()
        try:
            result = self._send_chat(messages=messages, args=args)
        finally:
            self.model_request_s += time.monotonic() - started
        finish_reason = None
        if isinstance(result.raw, dict):
            finish_reason = (result.raw.get("choices") or [{}])[0].get("finish_reason")
        self.turn_records.append(
            {
                "messages": [*copy.deepcopy(messages), {"role": "assistant", "content": result.content}],
                "tools": copy.deepcopy(args.get("tools") or []),
                "chat_template_kwargs": copy.deepcopy(
                    (args.get("extra_body") or {}).get("chat_template_kwargs") or {}
                ),
                "finish_reason": finish_reason,
                **({"relax_request_id": result.raw.get("relax_request_id")}
                   if self.turn_credit and isinstance(result.raw, dict) else {}),
            }
        )
        if self.visual_context is not None:
            raw = result.raw if isinstance(result.raw, dict) else {}
            message = (raw.get("choices") or [{}])[0].get("message") or {}
            # Keep the exact canonical response, including native tools/reasoning.
            self.turn_records[-1]["messages"][-1] = {
                "role": "assistant", "content": message.get("content", result.content),
                # The SDK includes optional null fields; upstream and Forest
                # omit them. Keep the same shape so VCS can extend the lineage.
                **{key: copy.deepcopy(message[key]) for key in ("reasoning_content", "tool_calls") if message.get(key)},
            }
            self.visual_context.commit(self.turn_records[-1], raw.get("usage") or {})
        return result


def _has_collapsed_screenshot(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("text") == COLLAPSED_SCREENSHOT_TEXT for part in content
        ):
            return True
    return False


def _strip_im_end(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    if message.get("role") == "assistant" and isinstance(content, str) and content.endswith(IM_END):
        return {**message, "content": content[: -len(IM_END)]}
    return message


def _is_prefix(record: dict[str, Any], successor: dict[str, Any]) -> bool:
    """True if ``successor``'s state extends ``record``'s, i.e. they share one lineage."""

    if record["tools"] != successor["tools"] or record["chat_template_kwargs"] != successor["chat_template_kwargs"]:
        return False
    messages = record["messages"]
    return successor["messages"][: len(messages)] == messages


def leaf_records(records: list[dict[str, Any]]) -> list[int]:
    """Indices of records whose state no later turn extends (the Forest leaves)."""

    return [
        index
        for index, record in enumerate(records)
        if index + 1 >= len(records) or not _is_prefix(record, records[index + 1])
    ]


def _session_env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _task_metadata(session_input: dict[str, Any]) -> dict[str, Any]:
    metadata = dict(session_input.get("metadata") or {})
    if not metadata.get("task_id"):
        raise ValueError("session input metadata has no task_id; was the parquet built by make_task_parquet.py?")
    return metadata


def _record_run(summary: dict[str, Any], run_result: Any) -> None:
    calls = [record.call.name for record in run_result.trace if record.call is not None]
    summary.update(
        stop_reason=run_result.stop_reason,
        steps=len(run_result.trace),
        tool_calls=sum(name != "mobile_use" for name in calls),
        parse_failures=sum(record.call is None for record in run_result.trace),
        over_4000_char_turns=sum(len(record.response or "") > 4000 for record in run_result.trace),
    )


def _record_model_error(summary: dict[str, Any], error: BaseException) -> None:
    text = f"{type(error).__name__}: {error}"
    summary["stop_reason"] = (
        "context_length_exceeded" if "context_length_exceeded" in text or "context length" in text.lower() else "model_error"
    )
    summary["last_error"] = text[:2000]


def _record_verdict(summary: dict[str, Any], success: bool, progress: Any, judge_error: Any) -> None:
    if judge_error:
        summary["env_error"] = "verify_failed"
        summary["last_error"] = str(judge_error)[:2000]
    else:
        summary["reward"] = 1.0 if success else 0.0
        summary["progress"] = progress


def _make_task(task_id: str) -> Any:
    if task_id.startswith("om2rl."):
        from om2rl import task_from_id  # taskdb/ on PYTHONPATH

        return task_from_id(task_id)
    return TaskRegistry().create_task(task_id)


def _episode_max_steps(task_budget: int, step_cap: int, eval_budget: int | None) -> int:
    if eval_budget is not None:
        return eval_budget
    override = int(_session_env("MOBILEGYM_TASK_MAX_STEPS", "0") or 0)
    if _session_env("RELAX_ROLLOUT_MODE") == "train" and override > 0:
        task_budget = override
    return min(task_budget, step_cap) if step_cap > 0 else task_budget


async def _local_episode(task_id, tool_config, agent, step_cap, episode_dir, summary, timings, *,
                         eval_budget: int | None = None, eval_state: Path | None = None) -> None:
    """In-process phone (no envserver): the smoke-run path."""

    task = _make_task(task_id)
    if task_id.startswith("om2rl."):
        from om2rl import env_url_for

        url = env_url_for(task.record, _session_env("MOBILEGYM_ENV_URL", "https://127.0.0.1:4180"))
        config = HybridBenchmarkConfig(env_url=url, model_base_url="", model_name="", suite="om2rl", headless=True, quiet=True)
    else:
        config = HybridBenchmarkConfig(env_url=_session_env("MOBILEGYM_ENV_URL", "https://127.0.0.1:4180"),
                                       model_base_url="", model_name="", suite=task_id.split(".", 1)[0], headless=True, quiet=True)
    env = _create_env(config, worker_id=0)
    try:
        phase = time.monotonic()
        await env.start()
        initial_obs = await task.setup(env)
        initial_obs = replace(initial_obs, state=await env.get_state(required_apps=list(task.apps)))
        timings["setup_s"] = time.monotonic() - phase
        max_steps = _episode_max_steps(int(task.max_steps or 45), step_cap, eval_budget)
        summary["max_steps"] = max_steps
        runtime = HybridAgentRuntime(env, agent, recorder=HybridArtifactRecorder(episode_dir), interaction_mode=tool_config)
        phase = time.monotonic()
        run_result = None
        try:
            run_result = await runtime.run(task.description, max_steps=max_steps, initial_observation=initial_obs)
            _record_run(summary, run_result)
        except Exception as error:  # noqa: BLE001 - model/transport errors end the episode, verify still runs
            _record_model_error(summary, error)
        timings["episode_s"] = time.monotonic() - phase
        phase = time.monotonic()
        final_obs = await env.get_observation()
        final_obs = replace(final_obs, state=await env.get_state(required_apps=list(task.apps)))
        answer = None if run_result is None else run_result.agent_answer
        judge = task.evaluate(JudgeInput(init_obs=initial_obs, last_obs=final_obs, answer=answer))
        timings["verify_s"] = time.monotonic() - phase
        _record_verdict(summary, judge.success, judge.progress, judge.judge_error)
        summary["clean"] = judge.clean
        if eval_state is not None and not judge.judge_error:
            from mobilegym_agent.heldout_astra import write_state
            from mobilegym_agent.repair import evidence
            try:
                write_state(eval_state, evidence(task, tool_config, initial_obs, final_obs, answer, judge))
            except Exception as error:
                summary["eval_state_error"] = str(error)
    finally:
        try:
            task.teardown(env)
        except Exception:  # noqa: BLE001
            pass
        await env.close()


async def _remote_episode(
    task_id, tool_config, agent, step_cap, episode_dir, summary, timings, *,
    url, session_id, eval_budget: int | None = None, eval_state: Path | None = None,
) -> None:
    """Phone leased from envserver (docs/relax_integration.md §H)."""

    from envserver.client import EnvClient, EnvServerError, run_remote_episode

    phase = time.monotonic()
    turn_credit = getattr(getattr(agent, "llm", None), "turn_credit", False)
    use_llm_turn_credit = turn_credit and _session_env("MOBILEGYM_TURN_CREDIT") == "1"
    use_milestone_credit = turn_credit and _session_env("MOBILEGYM_MILESTONE_CREDIT") == "1"
    client_options = {"turn_credit": True} if turn_credit else {}
    async with EnvClient(url, task_id, tool_config, session_id=session_id, **client_options) as episode:
        timings["setup_s"] = time.monotonic() - phase
        if eval_budget is not None:
            summary["eval_instance_seed"] = episode.task.get("instance_seed")
            summary["eval_instruction_sha256"] = hashlib.sha256(episode.task["instruction"].encode()).hexdigest()
        max_steps = _episode_max_steps(int(episode.task["max_steps"]), step_cap, eval_budget)
        summary["max_steps"] = max_steps
        phase = time.monotonic()
        run_result = None
        collector = None
        milestone_collector = None
        if use_llm_turn_credit and episode.turn_context is not None:
            from mobilegym_agent.turn_credit import TurnRecorder

            collector = TurnRecorder(episode.task["instruction"], episode.turn_context)
        if use_milestone_credit:
            from mobilegym_agent.milestone_credit import MilestoneRecorder

            milestone_collector = MilestoneRecorder(task_id, episode.task.get("apps") or ())

        def collect_turn(record, result):
            try:
                latest = agent.llm.turn_records[-1]
                req_id = latest.get("relax_request_id")
                if collector is not None:
                    collector.record(record, result, req_id)
                if milestone_collector is not None:
                    milestone_collector.record(record, result, req_id)
            except (IndexError, KeyError, TypeError, ValueError) as error:
                summary["turn_credit_error"] = str(error)[:400]

        try:
            recorder = HybridArtifactRecorder(episode_dir)
            run_result = await run_remote_episode(
                episode, agent, max_steps, recorder, tool_config,
                **({"on_step": collect_turn} if (collector is not None or milestone_collector is not None) else {}),
            )
            _record_run(summary, run_result)
        except EnvServerError:
            raise  # report environment errors separately from model failures
        except Exception as error:  # noqa: BLE001
            _record_model_error(summary, error)
        timings["episode_s"] = time.monotonic() - phase
        phase = time.monotonic()
        collect = _session_env("MOBILEGYM_REPAIR") == "1" and _session_env("RELAX_ROLLOUT_MODE") == "train"
        all_outcomes = collect and _session_env("MOBILEGYM_GOAL_AUDIT") == "1"
        answer = None if run_result is None else run_result.agent_answer
        try:
            verdict = await episode.verify(answer, repair_evidence=collect or eval_state is not None,
                                           include_failed_evidence=all_outcomes or eval_state is not None)
        except EnvServerError as error:
            if eval_state is None:
                raise
            summary["eval_state_error"] = str(error)
            verdict = await episode.verify(answer)
        if collect and "repair_evidence" in verdict:
            import base64
            target = Path(_session_env("MOBILEGYM_RUN_DIR")) / "repair/evidence" / f"{session_id}.json.gz"
            target.parent.mkdir(parents=True, exist_ok=True)
            staged = target.with_suffix(f".{os.getpid()}.tmp")
            staged.write_bytes(base64.b64decode(verdict["repair_evidence"], validate=True))
            staged.replace(target)
        timings["verify_s"] = time.monotonic() - phase
        _record_verdict(summary, verdict["success"], verdict["progress"], verdict["judge_error"])
        summary["clean"] = verdict["clean"]
        if collector is not None and run_result is not None:
            try:
                collector.write(Path(_session_env("MOBILEGYM_RUN_DIR")) / "turn_credit/evidence" / f"{session_id}.json")
                summary["turn_credit_events"] = len(collector.events)
            except OSError as error:
                summary["turn_credit_error"] = str(error)[:400]
        if milestone_collector is not None and run_result is not None:
            try:
                milestone_collector.finalize(run_result.trace, agent.llm.turn_records)
                summary["milestone_credit_steps"] = milestone_collector.write(
                    Path(_session_env("MOBILEGYM_RUN_DIR")) / "milestone_credit/evidence" / f"{session_id}.json"
                )
            except OSError as error:
                summary["milestone_credit_error"] = str(error)[:400]
        if eval_state is not None and not verdict["judge_error"]:
            from mobilegym_agent.heldout_astra import write_state
            try:
                write_state(eval_state, verdict["repair_evidence"])
            except (KeyError, OSError, ValueError) as error:
                summary["eval_state_error"] = str(error)


async def run_session(metadata: dict[str, Any], workdir: Path, session_id: str) -> dict[str, Any]:
    task_id = str(metadata["task_id"])
    tool_config = str(metadata.get("tool_config") or HYBRID_MODE)
    evaluation_only = metadata.get("evaluation_only", False)
    official_eval = evaluation_only and metadata.get("official_mobilegym", False)
    step_cap = 0 if evaluation_only else int(_session_env("MOBILEGYM_MAX_STEPS", "0") or 0)
    eval_budget = int(metadata["max_steps"]) if official_eval else None
    envserver_url = _session_env("MOBILEGYM_ENVSERVER_URL")

    llm = RelaxLLMClient(
        turn_credit=(
            _session_env("MOBILEGYM_TURN_CREDIT") == "1"
            or _session_env("MOBILEGYM_MILESTONE_CREDIT") == "1"
        )
        and not evaluation_only
        and _session_env("RELAX_ROLLOUT_MODE") == "train",
        base_url=os.environ["OPENAI_BASE_URL"],
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        model=_session_env("OPENAI_MODEL", "model"),
        timeout_s=36000.0,
        total_timeout_s=0,
    )
    agent = Qwen35SessionAgent(
        llm,
        # VCS owns screenshot pruning; keep the upstream source history intact.
        last_n=(2**31 - 1) if llm.visual_context is not None else int(_session_env("MOBILEGYM_LAST_N", "3")),
        enable_thinking=_session_env("MOBILEGYM_THINKING", "true") == "true",
        tool_call_mode="native",
        max_tokens=int(_session_env("MOBILEGYM_MAX_TOKENS", "4096")),
        verbose=False,
        interaction_mode=tool_config,
        model_name=_session_env("MOBILEGYM_MODEL_TAG", "Qwen3.5-9B"),
    )

    started = time.monotonic()
    timings = {"setup_s": 0.0, "episode_s": 0.0, "verify_s": 0.0}
    summary: dict[str, Any] = {
        "task_id": task_id,
        "tool_config": tool_config,
        "reward": None,
        "env_error": None,
        "stop_reason": None,
        "steps": 0,
        "tool_calls": 0,
        "parse_failures": 0,
        "start_mode": "original",
        "group_id": _session_env("RELAX_GROUP_ID"),
    }
    episode_dir = workdir / "episode"
    eval_state = None
    if evaluation_only and summary["group_id"].startswith("eval:heldout128:") and _session_env("MOBILEGYM_RUN_DIR"):
        from mobilegym_agent.heldout_astra import BUNDLE_NAME, state_path
        run_dir = Path(_session_env("MOBILEGYM_RUN_DIR"))
        if (run_dir / BUNDLE_NAME).is_file():
            eval_state = state_path(run_dir, session_id)
    try:
        if envserver_url:
            await _remote_episode(task_id, tool_config, agent, step_cap, episode_dir, summary, timings,
                                  url=envserver_url, session_id=session_id, eval_budget=eval_budget, eval_state=eval_state)
        else:
            await _local_episode(task_id, tool_config, agent, step_cap, episode_dir, summary, timings,
                                 eval_budget=eval_budget, eval_state=eval_state)
    except Exception as error:  # noqa: BLE001
        summary["env_error"] = "env_failed"
        summary["stop_reason"] = summary["stop_reason"] or "env_error"
        summary["last_error"] = f"{type(error).__name__}: {error}"[:2000]

    if official_eval and summary["reward"] is not None:
        summary["reward"] = float(bool(summary["reward"]) and summary.get("clean", False)
                                  and summary["stop_reason"] == "COMPLETE")

    summary.update(
        model_calls=len(llm.turn_records),
        model_request_s=round(llm.model_request_s, 3),
        wallclock_s=round(time.monotonic() - started, 3),
        **{key: round(value, 3) for key, value in timings.items()},
    )
    result = {"summary": summary, "turn_records": llm.turn_records, "episode_dir": episode_dir}
    if llm.visual_context is not None:
        llm.visual_context.finish(summary["stop_reason"] or "episode_end")
        summary.update(context_mode="vcs", **llm.visual_context.metrics())
        result["segment_records"] = llm.visual_context.records
    return result


def write_trajectory(result: dict[str, Any], workdir: Path, run_dir: Path | None, session_id: str) -> str | None:
    """Pack the episode artifacts + exact model I/O into one tar; return its run-relative path."""

    if run_dir is None:
        return None
    summary = result["summary"]
    episode_dir: Path = result["episode_dir"]
    episode_dir.mkdir(parents=True, exist_ok=True)
    (episode_dir / "model_io.jsonl").write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in result["turn_records"]),
        encoding="utf-8",
    )
    (episode_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    local_tar = workdir / f"{session_id}.tar"
    with tarfile.open(local_tar, "w") as handle:
        handle.add(episode_dir, arcname=session_id)
    relative = Path("traj") / summary["task_id"] / f"{session_id}.tar"
    target = run_dir / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local_tar, target)
    return str(relative)


def build_export(result: dict[str, Any], session_id: str, mode: str) -> list[dict[str, Any]]:
    summary = result["summary"]
    records = result.get("segment_records", result["turn_records"])
    indices = list(range(len(records))) if "segment_records" in result else leaf_records(records)
    if mode == "eval" and indices:
        # Eval counts each export as a sample; keep one representative context.
        indices = indices[-1:]
    outcome = summary["reward"]
    reward = 0.0 if outcome is None else float(outcome)
    exports = []
    for position, index in enumerate(indices):
        record = records[index]
        exports.append(
            {
                "name": f"turn_{index:03d}",
                "messages": record["messages"],
                "tools": record["tools"],
                "chat_template_kwargs": record["chat_template_kwargs"],
                "metadata": {
                    "task_id": summary["task_id"],
                    "session_id": session_id,
                    "turn_index": index,
                    "outcome": outcome,
                    "env_error": summary["env_error"],
                    "agent_turns": summary["steps"],
                    "rollout_mode": mode,
                    **{key: summary[key] for key in ("start_mode", "group_id", "eval_instance_seed",
                                                     "eval_instruction_sha256") if key in summary},
                    **({"vcs_segment": record["vcs_segment"]} if "vcs_segment" in record else {}),
                },
                **({"reward": reward} if position == 0 else {}),
            }
        )
    return exports


def main() -> None:
    parser = argparse.ArgumentParser(description="MobileGym++ Relax session driver")
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    session_input = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    session_id = _session_env("RELAX_SESSION_ID", f"local-{os.getpid()}")
    mode = _session_env("RELAX_ROLLOUT_MODE", "train")
    workdir = Path(_session_env("RELAX_SESSION_IO_DIR") or Path(args.output_json).parent) / "mobilegym"
    workdir.mkdir(parents=True, exist_ok=True)
    run_dir_value = _session_env("MOBILEGYM_RUN_DIR")
    run_dir = Path(run_dir_value) if run_dir_value else None

    metadata: dict[str, Any] = {}
    try:
        metadata = _task_metadata(session_input)
        loop = asyncio.new_event_loop()
        main_task = loop.create_task(run_session(metadata, workdir, session_id))
        loop.add_signal_handler(signal.SIGTERM, main_task.cancel)
        result = loop.run_until_complete(main_task)
        loop.close()
    except BaseException as error:  # noqa: BLE001 - never exit non-zero: Relax would drop the whole group
        result = {
            "summary": {
                "task_id": str(metadata.get("task_id") or ""),
                "tool_config": str(metadata.get("tool_config") or HYBRID_MODE),
                "reward": None,
                "env_error": "agent_crash",
                "stop_reason": "agent_crash",
                "steps": 0,
                "tool_calls": 0,
                "last_error": f"{type(error).__name__}: {error}"[:2000],
            },
            "turn_records": [],
            "episode_dir": workdir / "episode",
        }

    summary = result["summary"]
    thinking = "on" if _session_env("MOBILEGYM_THINKING", "true") == "true" else "off"
    try:
        trajectory_ref = write_trajectory(result, workdir, run_dir, session_id)
    except OSError as error:
        trajectory_ref = None
        summary["last_error"] = f"trajectory write failed: {error}"
    row = {
        "run_id": _session_env("MOBILEGYM_RUN_ID"),
        "model": f"{_session_env('MOBILEGYM_MODEL_TAG', 'Qwen3.5-9B')}@thinking={thinking}",
        "task_id": summary["task_id"],
        "tool_config": summary["tool_config"],
        "reward": summary["reward"],
        "env_error": summary["env_error"],
        "steps": summary["steps"],
        "tool_calls": summary["tool_calls"],
        "trajectory_ref": trajectory_ref,
        "mode": mode,
        "group_id": _session_env("RELAX_GROUP_ID"),
        "session_id": session_id,
        **{key: value for key, value in summary.items() if key not in {"task_id", "tool_config", "reward", "env_error", "steps", "tool_calls"}},
        "finished_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    if run_dir is not None:
        from mobilegym_agent.rollout_records import atomic_json

        atomic_json(run_dir / "rollouts" / f"{session_id}.json", row)

    exports = build_export(result, session_id, mode)
    output = Path(args.output_json)
    try:
        if exports:
            output.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in exports), encoding="utf-8")
        else:
            # No committed model turn: nothing to train on; Relax drops this session.
            output.write_text(json.dumps({"metadata": {"env_error": summary["env_error"], "outcome": None}}), encoding="utf-8")
    except FileNotFoundError:
        pass  # Relax already discarded the session directory.


if __name__ == "__main__":
    main()
