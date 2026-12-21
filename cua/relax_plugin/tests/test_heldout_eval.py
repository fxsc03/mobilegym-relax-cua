import json
import gzip
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from mobilegym_agent.heldout_eval import log_eval_rollout_data, summarize

ROOT = Path(__file__).resolve().parents[1]
IDS = [f'om2rl.rl_{index:04}' for index in range(10)]


@pytest.fixture
def eval_config(tmp_path):
    (tmp_path / 'task_ids.json').write_text(json.dumps({'task_ids': IDS}))
    config = tmp_path / 'eval-config.json'
    config.write_text('{}')
    return config


def sample(task_id, index, **metadata):
    return SimpleNamespace(metadata={'task_id': task_id, 'session_id': f'{task_id}-{index}',
                                     'start_mode': 'original', **metadata})


def eval_args(environment):
    process = subprocess.run(['bash', '-c',
        'set -euo pipefail\nsource "$1"\nprintf "%s\\0" "${MOBILEGYM_EVAL_ARGS[@]}"',
        'eval-args', str(ROOT / 'scripts/mobilegym-eval-args.sh')],
        capture_output=True, env=environment)
    return process, [x.decode() for x in process.stdout.split(b'\0') if x]


def test_launch_eval_is_opt_in_and_defaults_to_ten_updates(eval_config):
    environment = {k: v for k, v in os.environ.items() if not k.startswith('MOBILEGYM_EVAL_')}
    process, arguments = eval_args(environment)
    assert process.returncode == 0 and arguments == []
    process, arguments = eval_args({**environment, 'MOBILEGYM_EVAL_CONFIG': str(eval_config)})
    assert process.returncode == 0
    assert arguments[arguments.index('--eval-interval') + 1] == '10'
    assert arguments[arguments.index('--n-samples-per-eval-prompt') + 1] == '5'
    assert '--custom-eval-rollout-log-function-path' in arguments
    for enabled in [False, True]:
        current_environment = dict(environment)
        if enabled:
            current_environment['MOBILEGYM_EVAL_CONFIG'] = str(eval_config)
        flags = subprocess.check_output(['bash', '-c',
            'source "$1"\nprintf "%s" "${MOBILEGYM_EVAL_START_ARGS[@]}"',
            'eval-start', str(ROOT / 'scripts/mobilegym-eval-args.sh')],
            env=current_environment, text=True)
        assert ('--skip-eval-before-train' in flags) is not enabled
    for interval in ['0', '-1', '1.5']:
        process, _ = eval_args({**environment, 'MOBILEGYM_EVAL_CONFIG': str(eval_config),
                               'MOBILEGYM_EVAL_INTERVAL': interval})
        assert process.returncode != 0


def test_missing_and_failed_episodes_use_fixed_fifty_denominator():
    payload = {'samples': [sample(IDS[0], i) for i in range(5)], 'rewards': [1, 1, 0, 0, None]}
    record = summarize('heldout', payload, IDS)
    metrics = record['metrics']
    assert metrics['eval/heldout/heldout_acc'] == pytest.approx(2 / 50)
    assert metrics['eval/heldout/missing_episodes'] == 45
    assert metrics['eval/heldout/error_rate'] == pytest.approx(46 / 50)
    assert record['per_task_success_rate'][IDS[0]] == 2 / 5


def test_official_eval_runs_one_episode_per_task_after_ten_updates(tmp_path, monkeypatch):
    task_ids = [f'mobilegym.task_{index:03}' for index in range(256)]
    config = tmp_path / 'eval-config.json'
    config.write_text('{}')
    (tmp_path / 'task_ids.json').write_text(json.dumps({'task_ids': task_ids}))
    monkeypatch.setenv('MOBILEGYM_RUN_DIR', str(tmp_path))
    process, arguments = eval_args({
        **{k: v for k, v in os.environ.items() if not k.startswith('MOBILEGYM_EVAL_')},
        'MOBILEGYM_EVAL_CONFIG': str(config), 'MOBILEGYM_EVAL_SAMPLES': '1',
        'MOBILEGYM_EVAL_BEFORE_TRAIN': '0',
    })
    assert process.returncode == 0
    assert arguments[arguments.index('--eval-interval') + 1] == '10'
    assert arguments[arguments.index('--n-samples-per-eval-prompt') + 1] == '1'

    dataset = SimpleNamespace(name='mobilegym_test256', n_samples_per_eval_prompt=1)
    args = SimpleNamespace(eval_config=str(config), eval_datasets=[dataset], skip_eval_before_train=True)
    metrics = {}
    payload = {'samples': [sample(task_ids[0], 0)], 'rewards': [1]}
    log_eval_rollout_data(9, args, {dataset.name: payload}, metrics)
    assert metrics[f'eval/{dataset.name}/expected_episodes'] == 256
    assert metrics[f'eval/{dataset.name}/heldout_acc'] == pytest.approx(1 / 256)
    assert metrics['eval/step'] == 10
    record = json.loads((tmp_path / 'metrics/heldout-eval.jsonl').read_text())
    assert record['completed_updates'] == 10


def test_resume_starts_are_rejected():
    payload = {'samples': [sample(IDS[0], 0, start_mode='resume', resume_id='cut')], 'rewards': [1]}
    with pytest.raises(ValueError, match='original starts'):
        summarize('heldout', payload, IDS)


@pytest.mark.parametrize('rollout_id, completed_updates', [(0, 0), (9, 10), (19, 20)])
def test_eval_callback_records_completed_updates_and_keeps_standard_logging(
        tmp_path, monkeypatch, eval_config, rollout_id, completed_updates):
    payload = {'samples': [sample(task_id, i) for task_id in IDS for i in range(5)],
               'rewards': [int(i < 3) for task_id in IDS for i in range(5)]}
    dataset = SimpleNamespace(name='mobilegym_heldout10_v1', n_samples_per_eval_prompt=5)
    args = SimpleNamespace(eval_config=str(eval_config), eval_datasets=[dataset])
    metrics = {'eval/cache': .1}
    monkeypatch.setenv('MOBILEGYM_RUN_DIR', str(tmp_path))
    assert log_eval_rollout_data(rollout_id, args, {dataset.name: payload}, metrics) is False
    assert metrics[f'eval/{dataset.name}/heldout_acc'] == pytest.approx(.6)
    assert metrics['eval/cache'] == .1
    record = json.loads((tmp_path / 'metrics/heldout-eval.jsonl').read_text())
    assert record['completed_updates'] == completed_updates
    assert record['metrics'][f'eval/{dataset.name}/observed_episodes'] == 50


def test_baseline_and_first_update_have_distinct_labels_when_interval_is_one(tmp_path, monkeypatch, eval_config):
    payload = {'samples': [], 'rewards': []}
    dataset = SimpleNamespace(name='mobilegym_heldout10_v1', n_samples_per_eval_prompt=5)
    args = SimpleNamespace(eval_config=str(eval_config), eval_datasets=[dataset], skip_eval_before_train=False)
    monkeypatch.setenv('MOBILEGYM_RUN_DIR', str(tmp_path))
    log_eval_rollout_data(0, args, {dataset.name: payload}, {})
    log_eval_rollout_data(0, args, {dataset.name: payload}, {})
    records = [json.loads(line) for line in (tmp_path / 'metrics/heldout-eval.jsonl').read_text().splitlines()]
    assert [record['completed_updates'] for record in records] == [0, 1]


def test_clearml_eval_chart_compares_astra_and_original_on_the_same_iteration(tmp_path, monkeypatch):
    from mobilegym_agent.clearml_baseline import ScalarProfile

    monkeypatch.setenv('MOBILEGYM_RUN_DIR', str(tmp_path))
    profile = ScalarProfile(SimpleNamespace(rollout_batch_size=8, n_samples_per_prompt=8))
    original = {'eval/heldout128': 71 / 128}
    assert list(profile(original, 24)) == [('eval/heldout128', 71 / 128, 24)]
    for astra in (67 / 128, 0.0):
        values = {**original, 'eval/heldout128/astra_heldout_acc': astra}
        assert sorted(profile(values, 24)) == [
            ('eval/heldout128', 71 / 128, 24), ('eval/heldout128_astra', astra, 24)]


def test_astra_replays_original_failures_and_keeps_deferred_out_of_paired_rate(tmp_path, monkeypatch):
    from mobilegym_agent import heldout_astra as astra

    ids = IDS[:5]
    (tmp_path / astra.BUNDLE_NAME).write_bytes(b'test')
    versions = {tid: {'oracle_eligible': i != 2} for i, tid in enumerate(ids)}
    monkeypatch.setattr(astra, '_versions', lambda data, task_ids: versions)
    monkeypatch.setattr(astra, 'score_state', lambda ev, *args: ev['candidate'])
    samples = [sample(tid, 0) for tid in ids[:3]] + [sample(ids[3], 0, env_error='setup')]
    payload = {'samples': samples, 'rewards': [1, 0, 1, 0]}
    for s, candidate in zip(samples[:3], (0, 1, None)):
        path = astra.state_path(tmp_path, s.metadata['session_id'])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(json.dumps({'candidate': candidate}).encode()))
    result = astra.compare(tmp_path, ids, payload, 1)
    assert result['original_passed'] == 2 and result['astra_pass_rate_with_fallback'] == 2 / 5
    assert result['astra_paired_pass_rate'] == result['original_paired_pass_rate'] == 1 / 4
    assert result['missing'] == 1 and result['episodes'][2]['status'] == 'original_fallback'
    assert result['episodes'][3]['status'] == 'env_error'
    astra.state_path(tmp_path, samples[0].metadata['session_id']).unlink()
    result = astra.compare(tmp_path, ids, payload, 1)
    assert result['scoring_errors'][0]['task_id'] == ids[0]
    assert 'astra_pass_rate_with_fallback' not in result


def test_astra_outbox_only_exposes_new_outgoing_text_to_its_recipient():
    from mobilegym_agent.heldout_astra import _with_outbox

    def snapshot(messages):
        return {'apps': {'wechat': {'user': {'wxid': 'me'}, 'chats': [{'id': 'peer', 'messages': messages}]}}}

    def msg(mid, sender, text):
        return {'id': mid, 'senderId': sender, 'type': 'text', 'content': text}

    old = msg('1', 'me', 'same')
    ev = {'before': snapshot([old]), 'after': snapshot([old, msg('2', 'peer', 'incoming'), msg('3', 'me', 'same')])}
    projected = _with_outbox(ev)
    assert projected['before']['apps']['outbox'] == []
    assert projected['after']['apps']['outbox'] == [{'id': 'peer', 'content': 'same'}]
    assert 'outbox' not in ev['after']['apps']
