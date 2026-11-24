"""Fixed-denominator held-out metrics for the existing Relax eval callback."""
import json
import os
from pathlib import Path


def summarize(dataset_name, payload, task_ids, samples_per_task=5):
    samples = payload['samples']
    rewards = payload['rewards']
    if len(samples) != len(rewards):
        raise ValueError('Evaluation samples and rewards have different lengths')
    counts = {task_id: 0 for task_id in task_ids}
    successes = {task_id: 0.0 for task_id in task_ids}
    errors = 0
    sessions = set()
    for sample, reward in zip(samples, rewards):
        metadata = sample.metadata
        task_id = metadata['task_id']
        if task_id not in counts:
            raise ValueError(f'Unexpected held-out task: {task_id}')
        if metadata.get('resume_id') or metadata.get('start_mode', 'original') != 'original':
            raise ValueError('Held-out evaluation requires original starts')
        session_id = metadata.get('session_id')
        if session_id and session_id in sessions:
            raise ValueError(f'Duplicate evaluation session: {session_id}')
        if session_id:
            sessions.add(session_id)
        counts[task_id] += 1
        if counts[task_id] > samples_per_task:
            raise ValueError(f'Too many evaluation samples for {task_id}')
        if reward not in (0, 1, None):
            raise ValueError(f'Expected binary verifier reward, got {reward}')
        if metadata.get('env_error') or reward is None:
            errors += 1
        else:
            successes[task_id] += float(reward)
    expected = len(task_ids) * samples_per_task
    missing = expected - len(samples)
    per_task = {task_id: successes[task_id] / samples_per_task for task_id in task_ids}
    prefix = f'eval/{dataset_name}/'
    metrics = {
        prefix + 'heldout_acc': sum(per_task.values()) / len(task_ids),
        prefix + 'expected_episodes': expected,
        prefix + 'observed_episodes': len(samples),
        prefix + 'missing_episodes': missing,
        prefix + 'error_rate': (errors + missing) / expected,
    }
    metrics.update({prefix + 'task/' + task_id: score for task_id, score in per_task.items()})
    return {'dataset': dataset_name, 'per_task_success_rate': per_task,
            'observed_per_task': counts, 'metrics': metrics}


def log_eval_rollout_data(rollout_id, args, data, extra_metrics):
    config_path = Path(args.eval_config)
    task_ids = json.loads(config_path.with_name('task_ids.json').read_text())['task_ids']
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError('Held-out monitoring requires distinct task IDs')
    initial_eval = (
        rollout_id == 0
        and not getattr(args, 'skip_eval_before_train', False)
        and not getattr(args, '_mobilegym_baseline_evaluated', False)
    )
    records = []
    for dataset in args.eval_datasets:
        if dataset.n_samples_per_eval_prompt != 5:
            raise ValueError('Held-out monitoring requires 5 episodes per task')
        record = summarize(dataset.name, data[dataset.name], task_ids)
        # Startup uses id 0; regular eval uses zero-based training rollout ids.
        completed_updates = 0 if initial_eval else rollout_id + 1
        record.update(rollout_id=rollout_id, completed_updates=completed_updates)
        records.append(record)
        if extra_metrics is not None:
            extra_metrics.update(record['metrics'])
        else:
            from relax.utils import tracking_utils
            metrics = {**record['metrics'], 'eval/step': rollout_id}
            tracking_utils.log(args, metrics, step_key='eval/step')
    run_dir = os.environ.get('MOBILEGYM_RUN_DIR')
    if run_dir:
        path = Path(run_dir) / 'metrics/heldout-eval.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    if initial_eval:
        args._mobilegym_baseline_evaluated = True
    return False  # Preserve the framework's standard eval metrics and summaries.
