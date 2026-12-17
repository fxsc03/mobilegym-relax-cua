import json
from types import SimpleNamespace

import pytest
from mobilegym_agent.passrate import PassrateDataSource, filter_group
from mobilegym_agent.rollout_records import atomic_json, read_rollout_row
from relax.utils.types import Sample


def test_filter_counts_sessions_and_rejects_partial_groups():
    args = SimpleNamespace(n_samples_per_prompt=2)
    zero = Sample(metadata={"session_id": "a", "outcome": 0})
    one = Sample(metadata={"session_id": "b", "outcome": 1})
    assert filter_group(args, [zero, zero, one]).keep
    assert filter_group(args, [zero, zero]).reason == "incomplete"
    one.metadata["outcome"] = 0
    assert filter_group(args, [zero, one]).reason == "zero_std_0.0"
    one.metadata["env_error"] = "timeout"
    assert filter_group(args, [zero, one]).reason == "incomplete"


def test_filtered_groups_update_ema_and_missing_scores_keep_prior(tmp_path):
    source = PassrateDataSource.__new__(PassrateDataSource)
    source.args = SimpleNamespace(n_samples_per_prompt=8, rollout_batch_size=8)
    source.run = tmp_path
    source.journal = tmp_path / "journal"
    source.journal.mkdir()
    rows = tmp_path / "rollouts"
    rows.mkdir()
    task = "task1"
    source.metadata = {"ema": {}, "pending": {}}
    ids = [str(i) for i in range(8)]
    for draw, valid in enumerate((8, 4, 0)):
        group = f"group{draw}"
        source.metadata["pending"][draw] = {"task_id": task}
        for i, sid in enumerate(ids):
            (rows / f"{sid}.json").write_text(json.dumps({
                "task_id": task, "group_id": group, "mode": "train",
                "reward": 1, "env_error": None if i < valid else "timeout",
            }))
        source.record_group_result(0, draw, group, ids, False)
        source.record_group_result(0, draw, group, ids, False)
    records = [json.loads(p.read_text()) for p in sorted(source.journal.glob("*.json"))]
    assert records[0]["ema_after"] == pytest.approx(0.65)
    assert records[1]["ema_after"] == pytest.approx(1 - 0.35 * 0.7 ** 0.5)
    assert records[2]["ema_after"] == records[1]["ema_after"]
    assert not source.metadata["pending"]


def test_priority_samples_only_observed_tasks_and_excludes_inflight():
    source = PassrateDataSource.__new__(PassrateDataSource)
    source.args = SimpleNamespace(n_samples_per_prompt=8, rollout_seed=17)
    source.prompts = {t: Sample(metadata={"task_id": t}) for t in ("new", "medium", "easy", "accepted")}
    source.metadata = {"ema": {"medium": 0.5, "easy": 0.90}, "accepted": ["accepted"]}
    branches = set()
    for index in range(50):
        source.sample_group_index = index
        source.sample_index = 0
        source.metadata["pending"] = {}
        groups = source.get_samples(2)
        ids = [g[0].metadata["task_id"] for g in groups]
        assert len(set(ids)) == 2 and "accepted" not in ids
        for pending in source.metadata["pending"].values():
            branches.add(pending["branch"])
            if pending["branch"] == "priority":
                assert pending["task_id"] == "medium"
    assert branches == {"priority", "explore"}


def test_interrupted_result_drops_only_its_group(tmp_path):
    source = PassrateDataSource.__new__(PassrateDataSource)
    source.args = SimpleNamespace(n_samples_per_prompt=2, rollout_batch_size=8)
    source.run = tmp_path
    source.journal = tmp_path / "groups"
    source.journal.mkdir()
    source.metadata = {"ema": {}, "pending": {i: {"task_id": "task"} for i in (0, 1)}}
    directory = tmp_path / "rollouts"
    row = {"task_id": "task", "group_id": "first", "mode": "train", "reward": 1}
    atomic_json(directory / "a.json", row)
    (directory / "b.json").write_bytes(b"")
    assert source.record_group_result(142, 0, "first", ["a", "b"], True) is False
    assert source.record_group_result(142, 0, "first", ["a", "b"], True) is False
    first = json.loads((source.journal / "00142-00000000.json").read_bytes())
    assert first["reason"] == "incomplete" and first["rewards"] == [1, None]
    assert first["ema_after"] == pytest.approx(1 - 0.5 * 0.7 ** 0.5)
    atomic_json(directory / "c.json", {**row, "group_id": "second"})
    atomic_json(directory / "d.json", {**row, "group_id": "second", "reward": 0})
    assert source.record_group_result(142, 1, "second", ["c", "d"], True) is True
    assert source.metadata["accepted"] == ["task"]


def test_failed_write_preserves_published_row(tmp_path):
    path = tmp_path / "session.json"
    atomic_json(path, {"reward": 1})
    with pytest.raises(TypeError):
        atomic_json(path, {"reward": object()})
    assert read_rollout_row(path) == {"reward": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_surplus_and_canceled_candidates_do_not_enter_the_next_update(tmp_path):
    source = PassrateDataSource.__new__(PassrateDataSource)
    source.args = SimpleNamespace(n_samples_per_prompt=8, rollout_batch_size=8, over_sampling_batch_size=10)
    source.run = tmp_path
    source.journal = tmp_path / "groups"
    source.journal.mkdir()
    source.metadata = {"ema": {}, "pending": {i: {"task_id": f"t{i}"} for i in range(10)}}
    for i in range(9):
        ids = [f"{i}-{j}" for j in range(8)]
        for j, sid in enumerate(ids):
            atomic_json(tmp_path / "rollouts" / (sid + ".json"),
                        {"task_id": f"t{i}", "group_id": str(i), "mode": "train", "reward": int(j > 0)})
        assert source.record_group_result(36, i, str(i), ids, True) is (i < 8)
    assert len(source.metadata["accepted"]) == 8
    assert list(source.metadata["pending"]) == [9]
    assert json.loads((source.journal / "00036-00000008.json").read_text())["reason"] == "surplus"
    source.finish_synchronous_draws(36)
    assert not source.metadata["accepted"] and not source.metadata["pending"]
    assert set(source.metadata["ema"]) == {f"t{i}" for i in range(9)}
