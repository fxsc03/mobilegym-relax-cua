#!/usr/bin/env bash
# Qwen3.5-9B MobileGym GRPO, launched by ./cua.sh train.
set -euo pipefail
plugin="$(cd -- "$(dirname -- "$0")/.." && pwd)"
source "$plugin/scripts/mobilegym-env.sh"
source "$plugin/scripts/mobilegym-eval-args.sh"
source "$RELAX/scripts/models/qwen35-9B.sh"

exec 8>"$RUN_DIR/launch.lock"
flock -n 8 || { echo "A launcher is running for $RUN_ID" >&2; exit 1; }
if [[ -e "$RUN_DIR/ray_job_id" ]]; then
    echo "This run already has a Ray job. Open ./cua.sh status $RUN_ID or prepare a new run." >&2
    exit 1
fi
num_gpus="${NUM_GPUS:-8}"
num_nodes="${NUM_NODES:-1}"
gpus_per_node="${NUM_GPUS_PER_NODE:-$num_gpus}"
train_tp="${TRAIN_TP:-4}"
rollout_tp="${ROLLOUT_TP:-2}"
export NUM_GPUS="$num_gpus" NUM_GPUS_PER_NODE="$gpus_per_node"
if ((num_nodes < 1 || train_tp < 1 || rollout_tp < 1 || gpus_per_node % train_tp || gpus_per_node % rollout_tp || num_nodes * gpus_per_node != num_gpus)); then
    echo 'Set the total GPUs to NUM_NODES × NUM_GPUS_PER_NODE. Training and sampling TP must divide GPUs per node.' >&2
    exit 1
fi
if ((ROLLOUT_BATCH % (num_gpus / train_tp))); then
    echo 'Choose a group count divisible by training data parallel size (NUM_GPUS / TRAIN_TP).' >&2
    exit 1
fi
candidate_groups="${CANDIDATE_GROUPS:-$ROLLOUT_BATCH}"
if [[ -n "${MOBILEGYM_REPAIR_GPU:-}" ]] && ((num_nodes != 1 || MOBILEGYM_REPAIR_GPU >= gpus_per_node)); then
    echo 'The shared repair GPU must belong to this single-node training job.' >&2
    exit 2
fi
if ((num_nodes > 1)); then
    : "${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the existing Ray dashboard URL}"
    if [[ "${NCCL_SOCKET_IFNAME:-}" == lo ]]; then
        echo 'Multi-node training requires a network interface that reaches the GPU workers.' >&2
        exit 1
    fi
else
    export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
fi

# Python's checkpoint writer creates a Unix-domain socket below TMPDIR on each worker.
export TMPDIR="${TMPDIR:-/tmp}"
export RAY_TMPDIR="${RAY_TMPDIR:-$CUA_WORK_DIR/ray}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export RELAX_VCS=1 RELAX_VCS_KEEP_IMAGES=1 RELAX_VCS_PRUNE_IMAGES=2
export RELAX_TRAIN_VISION_CACHE=1 RELAX_TRAIN_PREFIX_MODE=baseline
export TENSORBOARD_DIR="$RUN_DIR/tensorboard"
export MOBILEGYM_RUN_DIR="$RUN_DIR" MOBILEGYM_RUN_ID="$RUN_ID"

mkdir -p "$TMPDIR" "$RAY_TMPDIR" "$RUN_DIR"/{rollout_result,tensorboard,metrics}
"$MOBILEGYM_AGENT_PYTHON" - "$RUN_DIR/hardware-config.json" "$num_gpus" "$num_nodes" "$gpus_per_node" "$train_tp" "$rollout_tp" <<'PYCONFIG'
import json, os, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "cuda_home": os.environ.get("CUDA_HOME"),
    "num_gpus": int(sys.argv[2]), "num_nodes": int(sys.argv[3]),
    "gpus_per_node": int(sys.argv[4]), "train_tp": int(sys.argv[5]), "rollout_tp": int(sys.argv[6]),
    "recompute": os.environ.get("TRAIN_RECOMPUTE", "full"),
    "train_max_tokens_per_gpu": int(os.environ.get("TRAIN_MAX_TOKENS_PER_GPU", "49152")),
    "log_probs_max_tokens_per_gpu": int(os.environ.get("LOG_PROBS_MAX_TOKENS_PER_GPU", "65536")),
    "rollout_max_context_len": int(os.environ.get("MOBILEGYM_ROLLOUT_MAX_CONTEXT_LEN", "49152")),
    "sglang_mem_fraction": float(os.environ.get("SGLANG_MEM_FRACTION", "0.6")),
}, indent=2) + "\n")
PYCONFIG
"$MOBILEGYM_AGENT_PYTHON" "$CUA_REPO_ROOT/scripts/check.py" 8>&-

ray_address="${RAY_JOBS_ADDRESS:-http://127.0.0.1:$MOBILEGYM_RAY_PORT}"
ray_address="${ray_address%/}"
if [[ -z "${RAY_JOBS_ADDRESS:-}" ]] && ! curl --noproxy '*' -sf --max-time 3 "$ray_address/api/version" >/dev/null; then
    ray start --head --node-ip-address 127.0.0.1 --num-gpus "$num_gpus" \
        --temp-dir "$RAY_TMPDIR" --dashboard-host 127.0.0.1 --dashboard-port "$MOBILEGYM_RAY_PORT" \
        --disable-usage-stats 8>&-
fi
for ((attempt=0; attempt<60; attempt++)); do
    if curl --noproxy '*' -sf --max-time 3 "$ray_address/api/version" >/dev/null; then break; fi
    sleep 1
done
curl --noproxy '*' -fsS --max-time 5 "$ray_address/api/version" >/dev/null
if ((num_nodes > 1)); then
    MASTER_ADDR=$("$MOBILEGYM_AGENT_PYTHON" - "$ray_address" "$num_nodes" "$gpus_per_node" "$MOBILEGYM_POOL_HOST" <<'PY'
import json
import sys
from urllib.request import ProxyHandler, build_opener

url, num_nodes, gpus_per_node, pool_host = sys.argv[1:]
opener = build_opener(ProxyHandler({}))
with opener.open(f"{url}/api/v0/nodes", timeout=10) as response:
    nodes = json.load(response)["data"]["result"]["result"]
alive = [node for node in nodes if node["state"] == "ALIVE"]
gpu_nodes = sum(node["resources_total"].get("GPU", 0) >= int(gpus_per_node) for node in alive)
if gpu_nodes < int(num_nodes):
    raise SystemExit(f"Expected {num_nodes} Ray nodes with {gpus_per_node} GPUs each, found {gpu_nodes}")
control_nodes = [node for node in alive if node["resources_total"].get("CPU", 0) >= 1]
if not control_nodes:
    raise SystemExit("The MobileGym rollout manager needs a Ray node with a CPU")
control_node = max(control_nodes, key=lambda node: (node["is_head_node"], node["node_ip"] == pool_host))
print(control_node["node_ip"])
PY
    )
    export MASTER_ADDR
    printf 'MobileGym rollout control node: %s\n' "$MASTER_ADDR"
fi

model="$MODEL_DIR/Qwen3.5-9B"
checkpoint_args=(--hf-checkpoint "$model" --ref-load "$model" --megatron-to-hf-mode bridge)
if [[ -n "${MOBILEGYM_RESUME_FROM:-}" ]]; then
    checkpoint_args+=(--load "$MOBILEGYM_RESUME_FROM" --override-opt-param-scheduler)
fi
if [[ "$SAVE_CHECKPOINTS" == 1 ]]; then
    mkdir -p "$CKPT_DIR/megatron"
    checkpoint_args+=(--save "$CKPT_DIR/megatron" --save-interval "$SAVE_INTERVAL")
    if [[ "${KEEP_EVAL_CHECKPOINTS:-0}" != 1 ]]; then
        checkpoint_args+=(--max-actor-ckpt-to-keep 1)
    fi
fi

# Every sampling engine stays on one node and uses shared memory for image inputs.
cat > "$RUN_DIR/sglang-local-shm.yaml" <<YAML
sglang:
  - name: default
    num_gpus_per_engine: $rollout_tp
    engine_groups:
      - worker_type: regular
        num_gpus: $num_gpus
        overrides:
          dist_init_addr: null
YAML
training_args=(
    --advantage-estimator grpo --eps-clip 0.2 --eps-clip-high 0.28 --use-tis
    --use-kl-loss --kl-loss-coef 0.001 --kl-loss-type low_var_kl --entropy-coef 0
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98 --clip-grad 1.0
    --freeze-vision-model --empty-unused-memory-level 1 --micro-batch-size 1
    --use-dynamic-batch-size --max-tokens-per-gpu "${TRAIN_MAX_TOKENS_PER_GPU:-49152}"
    --log-probs-max-tokens-per-gpu "${LOG_PROBS_MAX_TOKENS_PER_GPU:-65536}"
    --log-probs-chunk-size "${LOG_PROBS_CHUNK_SIZE:--1}"
    --no-rope-fusion --tensor-model-parallel-size "$train_tp" --sequence-parallel --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32 --attention-backend flash
)

if [[ "${TRAIN_BALANCE_DATA:-0}" == 1 ]]; then
    training_args+=(--balance-data)
fi
case "${TRAIN_RECOMPUTE:-full}" in
    full) training_args+=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1) ;;
    none) ;;
    *) echo "TRAIN_RECOMPUTE must be full or none" >&2; exit 2 ;;
esac

prompt_data="$RUN_DIR/train.parquet"
execution_args=(--colocate)
# A Relax resource entry is [CPUs for the service, total GPUs for the role].
resource="{\"actor\": [1, $num_gpus], \"rollout\": [1, $num_gpus]}"
if [[ "$NUM_ROLLOUT" == 0 ]]; then
    if [[ -z "${MOBILEGYM_EVAL_CONFIG:-}" || "${MOBILEGYM_EVAL_BEFORE_TRAIN:-0}" != 1 ]]; then
        echo 'A zero-update run requires an initial evaluation dataset.' >&2
        exit 2
    fi
    # The manager needs a dataset for initialization even when its training loop has zero iterations.
    prompt_data=$("$MOBILEGYM_AGENT_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["eval"]["datasets"][0]["path"])' "$MOBILEGYM_EVAL_CONFIG")
    # Shared queue setup uses Megatron TP1 when there is no training actor. SGLang still uses TP2.
    training_args=()
    execution_args=(--debug-rollout-only --rollout-num-gpus "$num_gpus" --sglang-load-format safetensors)
    resource="{\"rollout\": [1, $num_gpus]}"
fi
agent_args=(
    --use-agentic-rollout
    --agent-command "bash ./run_agent_app.sh"
    --agent-cwd "$plugin/mobilegym_agent"
    --agent-env "MOBILEGYM_MAX_STEPS=$MAX_STEPS" "MOBILEGYM_TASK_MAX_STEPS=${TASK_MAX_STEPS:-0}" "MOBILEGYM_MODEL_TAG=Qwen3.5-9B" "MOBILEGYM_THINKING=true"
        "MOBILEGYM_LAST_N=3" "MOBILEGYM_MAX_TOKENS=4096" "MOBILEGYM_ENVSERVER_URL=$MOBILEGYM_ENVSERVER_URL"
        "MOBILEGYM_REPAIR=${MOBILEGYM_REPAIR:-0}" "MOBILEGYM_GOAL_AUDIT=${MOBILEGYM_GOAL_AUDIT:-0}"
        "MOBILEGYM_TURN_CREDIT=${MOBILEGYM_TURN_CREDIT:-0}" "MOBILEGYM_MILESTONE_CREDIT=${MOBILEGYM_MILESTONE_CREDIT:-0}"
    --agent-timeout 7200 --agentic-concurrency "$candidate_groups"
    --agentic-custom-advantage-path mobilegym_agent.app.advantage.compute_advantages
)
if ((candidate_groups > ROLLOUT_BATCH)) && [[ -n "${MOBILEGYM_EVAL_CONFIG:-}" ]]; then
    # Candidate oversampling is a training change. Preserve the evaluation session budget.
    eval_samples="${MOBILEGYM_EVAL_SAMPLES:-1}"
    agent_args+=(--agentic-eval-concurrency "$(((ROLLOUT_BATCH * N_SAMPLES + eval_samples - 1) / eval_samples))")
fi
if [[ "${MOBILEGYM_BENCH215:-0}" == 1 ]]; then
    [[ "$NUM_ROLLOUT" == 0 ]] || { echo 'Bench215 requires an evaluation-only run.' >&2; exit 2; }
    cat >> "$RUN_DIR/sglang-local-shm.yaml" <<'YAML'
          served_model_name: Qwen3.5-9B
          reasoning_parser: qwen3
          tool_call_parser: qwen3_coder
YAML
    agent_args=(--eval-function-path mobilegym_agent.bench215.generate_eval)
    export RELAX_EVAL_WAIT_SECONDS=14400
    MOBILEGYM_EVAL_ARGS+=(--custom-eval-rollout-log-function-path mobilegym_agent.bench215.log_eval)
fi
rollout_args=(
    --prompt-data "$prompt_data" --input-key prompt --label-key label --metadata-key extra_info
    --multimodal-keys '{}'
    "${agent_args[@]}"
    --num-rollout "$NUM_ROLLOUT" --rollout-batch-size "$ROLLOUT_BATCH" --n-samples-per-prompt "$N_SAMPLES"
    --over-sampling-batch-size "$candidate_groups"
    --global-batch-size "$((ROLLOUT_BATCH * N_SAMPLES))" --num-steps-per-rollout 1
    --seed "$SEED" --rollout-seed "$SEED"
    --rollout-max-context-len "${MOBILEGYM_ROLLOUT_MAX_CONTEXT_LEN:-49152}"
    --rollout-max-response-len 4096 --rollout-max-prompt-len 4096 --rollout-temperature 1.0
    --rollout-result-dir "$RUN_DIR/rollout_result"
    "${MOBILEGYM_EVAL_START_ARGS[@]}"
)
if [[ "${MOBILEGYM_PASSRATE_EMA:-0}" == 1 ]]; then
    rollout_args+=(--data-source-path mobilegym_agent.passrate.PassrateDataSource
        --dynamic-sampling-filter-path mobilegym_agent.passrate.filter_group)
fi
if [[ "$USE_CLEARML" == 1 && "${MOBILEGYM_CLEARML_PROFILE:-}" == train-05-dapo ]]; then
    export RELAX_CLEARML_SCALAR_HOOK=mobilegym_agent.clearml_baseline.ScalarProfile
    rollout_args+=(--custom-rollout-log-function-path mobilegym_agent.clearml_baseline.log_train)
elif [[ "${MOBILEGYM_REPAIR:-0}" == 1 ]]; then
    rollout_args+=(--custom-rollout-log-function-path mobilegym_agent.repair.log_metrics)
fi
logging_args=(--use-tensorboard --tb-project-name "$CLEARML_PROJECT" --tb-experiment-name "$RUN_ID")
if [[ "$USE_CLEARML" == 1 ]]; then logging_args+=(--use-clearml); fi
runtime_env=$("$MOBILEGYM_AGENT_PYTHON" - <<'PY'
import json
import os
import sys

names = (
    "PYTHONPATH", "PATH", "CUDA_HOME", "CUDA_PATH", "CUDACXX", "TORCHINDUCTOR_COMPILE_THREADS", "LD_LIBRARY_PATH", "LD_PRELOAD", "NCCL_SOCKET_IFNAME", "NCCL_CUMEM_ENABLE", "MASTER_ADDR",
    "TMPDIR", "RAY_TMPDIR", "FLASHINFER_WORKSPACE_BASE", "TENSORBOARD_DIR",
    "NO_PROXY", "no_proxy", "PLAYWRIGHT_BROWSERS_PATH", "MOBILEGYM_AGENT_PYTHON",
    "MOBILEGYM_PROJECT_ROOT", "MOBILEGYM_REPO", "MOBILEGYM_ENV_URL", "MOBILEGYM_RL_TASK_FILE", "MOBILEGYM_POOL_HOST",
    "MOBILEGYM_RUN_DIR", "MOBILEGYM_RUN_ID", "RELAX_VCS", "RELAX_VCS_KEEP_IMAGES", "RELAX_VCS_PRUNE_IMAGES",
    "RELAX_TRAIN_PREFIX_MODE", "RELAX_TRAIN_VISION_CACHE", "RELAX_EVAL_ON_EPOCH_BOUNDARY",
    "RELAX_EVAL_WAIT_SECONDS", "CLEARML_CONFIG_FILE", "RELAX_CLEARML_SCALAR_HOOK", "MOBILEGYM_REPAIR", "MOBILEGYM_GOAL_AUDIT", "MOBILEGYM_PASSRATE_EMA",
    "MOBILEGYM_GROUP_REPAIR", "MOBILEGYM_GROUNDED_REPAIR", "MOBILEGYM_REPAIR_GPU", "RELAX_CLEARML_RESUME_TASK_ID", "TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT", "HF_HOME", "XDG_CACHE_HOME", "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR",
    "MOBILEGYM_TURN_CREDIT", "MOBILEGYM_MILESTONE_CREDIT",
)
env = {name: os.environ[name] for name in names if os.environ.get(name)}
env.update(
    PYTHONUNBUFFERED="1", CUDA_DEVICE_MAX_CONNECTIONS="1", RAY_OVERRIDE_JOB_RUNTIME_ENV="1",
    OMP_NUM_THREADS="24", MKL_NUM_THREADS="24", NCCL_NVLS_ENABLE="0",
    RELAX_MM_PIXEL_DTYPE="bf16", RELAX_TRANSFER_BATCH_GROUPS="1", RELAX_MM_RELEASE_AFTER_TRANSFER="1",
)
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(sorted(set(env) | {"RELAX_PROPAGATE_ENV_VARS"}))
print(json.dumps({"worker_process_setup_hook": "relax.utils.logging_utils.install_asyncio_noise_filter",
                  "py_executable": sys.executable, "env_vars": env}))
PY
)

cd "$RELAX"
job_id="mobilegym-$RUN_ID-$(date +%s)"
if [[ "${MOBILEGYM_REPAIR:-0}" == 1 ]]; then
    repair_dir="$RUN_DIR/repair"
    mkdir -p "$repair_dir"
    worker_pid=""
    if [[ -s "$repair_dir/worker.pid" ]]; then worker_pid=$(<"$repair_dir/worker.pid"); fi
    if [[ -z "$worker_pid" || ! -r "/proc/$worker_pid/cmdline" ]] || ! tr '\0' '\n' < "/proc/$worker_pid/cmdline" | grep -Fq 'repair_worker.py'; then
        worker_device=()
        if [[ -n "${MOBILEGYM_REPAIR_GPU:-}" ]]; then worker_device=(--device cuda --share-rollout-gpu); fi
        CUDA_VISIBLE_DEVICES="${MOBILEGYM_REPAIR_GPU:-}" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
            "$MOBILEGYM_AGENT_PYTHON" -u "$plugin/mobilegym_agent/repair_worker.py" \
            --model "$model" --run-dir "$RUN_DIR" "${worker_device[@]}" > "$repair_dir/worker.log" 2>&1 8>&- &
        worker_pid=$!
        echo "$worker_pid" > "$repair_dir/worker.pid"
    fi
fi
printf '%s\n' "$ray_address" > "$RUN_DIR/ray_address"
ray job submit --address "$ray_address" --no-wait --submission-id "$job_id" --runtime-env-json "$runtime_env" \
    -- "$MOBILEGYM_AGENT_PYTHON" -m relax.entrypoints.train \
    --num-gpus-per-node "$gpus_per_node" --resource "$resource" \
    --max-staleness 0 --num-data-storage-units 1 "${execution_args[@]}" \
    --rollout-num-gpus-per-engine "$rollout_tp" --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION:-0.6}" --sglang-config "$RUN_DIR/sglang-local-shm.yaml" \
    "${MODEL_ARGS[@]}" "${checkpoint_args[@]}" "${rollout_args[@]}" "${training_args[@]}" \
    "${logging_args[@]}" "${MOBILEGYM_EVAL_ARGS[@]}"
printf '%s\n' "$job_id" > "$RUN_DIR/ray_job_id"

"$MOBILEGYM_AGENT_PYTHON" "$plugin/tools/sysmon.py" --out "$RUN_DIR/metrics/system.jsonl" --interval "${SYSMON_INTERVAL:-15}" \
    --envserver-urls "$MOBILEGYM_ENVSERVER_URL" > "$RUN_DIR/metrics/sysmon.log" 2>&1 8>&- &
sampler=$!
finish() {
    kill "$sampler" 2>/dev/null || true
    if [[ "${MOBILEGYM_REPAIR:-0}" == 1 && -n "${status:-}" ]] && ! grep -Eqi 'running|pending' <<< "$status"; then
        touch "$RUN_DIR/repair/STOP"
    fi
}
trap finish EXIT
ray job logs --address "$ray_address" --follow "$job_id" 2>&1 | tee "$RUN_DIR/train.log" || true
status=$(ray job status --address "$ray_address" "$job_id")
printf '%s\n' "$status"
"$MOBILEGYM_AGENT_PYTHON" "$plugin/tools/run_metrics.py" "$RUN_DIR" --pool-target "$((ROLLOUT_BATCH * N_SAMPLES))" --final \
    > "$RUN_DIR/metrics/run_metrics.log" 2>&1 || printf 'Metrics aggregation details in %s\n' "$RUN_DIR/metrics/run_metrics.log" >&2
grep -qi succeeded <<< "$status"
