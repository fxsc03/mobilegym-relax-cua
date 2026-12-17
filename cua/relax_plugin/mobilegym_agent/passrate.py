"""M1 task sampling and trajectory-level DAPO filtering."""

import json
import os
import random
from pathlib import Path

from relax.engine.filters.base_types import DynamicFilterOutput
from relax.engine.rollout.data_source import RolloutDataSource
from mobilegym_agent.rollout_records import atomic_json, read_rollout_row


def group_decision(rewards, expected):
    if len(rewards) != expected or any(r not in (0, 1) for r in rewards):
        return DynamicFilterOutput(False, "incomplete")
    if min(rewards) == max(rewards):
        return DynamicFilterOutput(False, f"zero_std_{float(rewards[0]):.1f}")
    return DynamicFilterOutput(True)


def filter_group(args, samples):
    rewards = {}
    for sample in samples:
        meta = sample.metadata
        sid = meta["session_id"]
        value = None if meta.get("env_error") else meta["outcome"]
        if sid in rewards and rewards[sid] != value:
            raise ValueError(f"Inconsistent outcomes across exports for {sid}")
        rewards[sid] = value
    return group_decision(list(rewards.values()), args.n_samples_per_prompt)


class PassrateDataSource(RolloutDataSource):
    def __init__(self, args):
        super().__init__(args)
        self.prompts = {s.metadata["task_id"]: s for s in self.dataset.samples}
        if len(self.prompts) != len(self.dataset) or len(self.prompts) < args.rollout_batch_size:
            raise ValueError("M1 requires distinct task IDs and at least one update's worth of tasks")
        self.run = Path(os.environ["MOBILEGYM_RUN_DIR"])
        self.journal = self.run / "passrate/groups"
        self.journal.mkdir(parents=True, exist_ok=True)

    def get_samples(self, num_samples):
        # The parent saves/restores metadata and the monotonically increasing draw index.
        estimates = self.metadata.setdefault("ema", {})
        pending = self.metadata.setdefault("pending", {})
        excluded = {item["task_id"] for item in pending.values()}
        excluded.update(self.metadata.get("accepted", []))
        prompts = []
        for offset in range(num_samples):
            index = self.sample_group_index + offset
            rng = random.Random(f"{self.args.rollout_seed}/{index}")
            eligible = [tid for tid, p in sorted(estimates.items()) if 0.15 <= p <= 0.75 and tid not in excluded]
            priority = rng.random() < 0.70 and bool(eligible)
            pool = eligible if priority else [tid for tid in self.prompts if tid not in excluded]
            tid = rng.choice(pool)
            pending[index] = {"task_id": tid, "branch": "priority" if priority else "explore",
                              "ema_at_draw": estimates.get(tid), "priority_pool_size": len(eligible)}
            excluded.add(tid)
            prompts.append(self.prompts[tid])
        return self._expand_prompt_groups(prompts)

    def load(self, rollout_id=None):
        super().load(rollout_id)
        if os.environ.get("MOBILEGYM_GROUP_REPAIR") == "1":
            for tid, patch in self.metadata.get("verifier_patches", {}).items():
                atomic_json(self.run / "repair/patches" / (tid + ".json"), patch)

    def finish_synchronous_draws(self, rollout_id):
        """Release canceled surplus draws after every producer has stopped."""
        self.metadata["pending"] = {}
        self.metadata["accepted"] = []

    def record_group_result(self, rollout_id, draw_index, group_id, session_ids, kept):
        path = self.journal / f"{rollout_id:05d}-{draw_index:08d}.json"
        pending = self.metadata["pending"]
        if draw_index not in pending and path.is_file():
            return json.loads(path.read_text())["accepted"]
        draw = pending[draw_index]
        tid = draw["task_id"]
        rewards = []
        for sid in session_ids:
            row_path = self.run / "rollouts" / f"{sid}.json"
            value = None
            row = read_rollout_row(row_path)
            if row is not None:
                if row["task_id"] != tid or row["group_id"] != group_id or row["mode"] != "train":
                    raise ValueError(f"Session identity mismatch in {row_path}")
                value = None if row.get("env_error") else row["reward"]
            rewards.append(value)
        size = self.args.n_samples_per_prompt
        new_version = False
        audit_fields = {}
        if os.environ.get("MOBILEGYM_GROUP_REPAIR") == "1":
            from mobilegym_agent.group_repair import group_key
            key = group_key(session_ids)
            audit_path = self.run / "repair/groups" / (key + ".json")
            audit_fields["raw_rewards"] = list(rewards)
            if audit_path.exists():
                audit = json.loads(audit_path.read_bytes())
                if audit["task_id"] != tid or len(set(session_ids)) != len(session_ids):
                    raise ValueError(f"Invalid repair audit for {group_id}")
                by_id = dict(zip(audit["session_ids"], zip(audit["raw_rewards"], audit["rewards"], strict=True), strict=True))
                for i, sid in enumerate(session_ids):
                    raw, corrected = by_id[sid]
                    if rewards[i] is not None and raw != rewards[i]:
                        raise ValueError(f"Incorrect original score in repair audit for {sid}")
                    rewards[i] = corrected if rewards[i] is not None else None
                patch = audit["patch"]
                versions = self.metadata.setdefault("verifier_patches", {})
                if (patch["version"] or "grounded_snapshot" in patch) and versions.get(tid) != patch:
                    previous = versions.get(tid, {})
                    versions[tid] = patch
                    new_version = patch["version"] != previous.get("version", 0)
                audit_fields.update(repair_group=key, verifier_version=patch["version"], flips=audit["flips"])
            else:
                if kept:
                    raise RuntimeError(f"Accepted group {group_id} has no verifier audit")
                rewards = [None] * len(session_ids)
        check = group_decision(rewards, size)
        if check.reason == "incomplete":
            kept = False
        if kept and not check.keep:
            raise RuntimeError(f"Admitted group {group_id} has homogeneous outcomes")
        strict_window = (
            (getattr(self.args, "over_sampling_batch_size", None) or self.args.rollout_batch_size)
            > self.args.rollout_batch_size
            and not any(getattr(self.args, name, False) for name in (
                "agentic_prelaunch", "partial_rollout", "fully_async", "use_dynamic_global_batch_size",
            ))
        )
        surplus = kept and strict_window and len(self.metadata.get("accepted", [])) >= self.args.rollout_batch_size
        if surplus:
            kept = False
        valid = [v for v in rewards if v in (0, 1)]
        estimates = self.metadata["ema"]
        old = estimates.get(tid, 0.5)
        new = old
        if valid:
            decay = 0.7 ** (len(valid) / size)
            passrate = sum(valid) / len(valid)
            new = passrate if new_version else decay * old + (1 - decay) * passrate
        reason = "mixed" if kept else check.reason or "unusable_export"
        record = {**draw, **audit_fields, "rollout_id": rollout_id, "draw_index": draw_index, "group_id": group_id,
                  "session_ids": session_ids, "rewards": rewards, "accepted": kept,
                  "reason": "surplus" if surplus else reason,
                  "ema_before": old, "ema_after": new}
        staged = path.with_suffix(".tmp")
        staged.write_text(json.dumps(record) + "\n")
        staged.replace(path)
        if valid:
            estimates[tid] = new
        if kept:
            accepted = self.metadata.setdefault("accepted", [])
            accepted.append(tid)
            if not strict_window and len(accepted) == self.args.rollout_batch_size:
                accepted.clear()
        del pending[draw_index]
        return kept
