#!/usr/bin/env bash
# Single-node Qwen3.5-9B MobileGym GRPO, launched by ./cua.sh train.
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
export NUM_GPUS="$num_gpus"
if ((num_gpus < 4 || num_gpus % 4 || ROLLOUT_BATCH % (num_gpus / 4))); then
    echo 'Training uses TP4; set a multiple of 4 GPUs and choose a group count divisible by data parallel size.' >&2
    exit 1
fi

export TMPDIR="${TMPDIR:-$CUA_WORK_DIR/tmp}"
export RAY_TMPDIR="${RAY_TMPDIR:-$CUA_WORK_DIR/ray}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}" NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export RELAX_VCS=1 RELAX_VCS_KEEP_IMAGES=1 RELAX_VCS_PRUNE_IMAGES=2
export RELAX_TRAIN_VISION_CACHE=1 RELAX_TRAIN_PREFIX_MODE=baseline
export TENSORBOARD_DIR="$RUN_DIR/tensorboard"
export MOBILEGYM_RUN_DIR="$RUN_DIR" MOBILEGYM_RUN_ID="$RUN_ID"

mkdir -p "$TMPDIR" "$RAY_TMPDIR" "$RUN_DIR"/{rollout_result,tensorboard,metrics}
"$MOBILEGYM_AGENT_PYTHON" "$CUA_REPO_ROOT/scripts/check.py" 8>&-

ray_address="http://127.0.0.1:$MOBILEGYM_RAY_PORT"
if ! curl --noproxy '*' -sf --max-time 3 "$ray_address/api/version" >/dev/null; then
    ray start --head --node-ip-address 127.0.0.1 --num-gpus "$num_gpus" \
        --temp-dir "$RAY_TMPDIR" --dashboard-host 127.0.0.1 --dashboard-port "$MOBILEGYM_RAY_PORT" \
        --disable-usage-stats 8>&-
fi
for ((attempt=0; attempt<60; attempt++)); do
    if curl --noproxy '*' -sf --max-time 3 "$ray_address/api/version" >/dev/null; then break; fi
    sleep 1
done
curl --noproxy '*' -fsS --max-time 5 "$ray_address/api/version" >/dev/null

model="$MODEL_DIR/Qwen3.5-9B"
checkpoint_args=(--hf-checkpoint "$model" --ref-load "$model" --megatron-to-hf-mode bridge)
if [[ "$SAVE_CHECKPOINTS" == 1 ]]; then
    mkdir -p "$CKPT_DIR/megatron"
    checkpoint_args+=(--save "$CKPT_DIR/megatron" --save-interval "$SAVE_INTERVAL" --max-actor-ckpt-to-keep 1)
fi

# Keep single-node TP2 inference on SGLang's shared-memory transport for image inputs.
cat > "$RUN_DIR/sglang-local-shm.yaml" <<YAML
sglang:
  - name: default
    num_gpus_per_engine: 2
    engine_groups:
      - worker_type: regular
        num_gpus: $num_gpus
        overrides:
          dist_init_addr: null
YAML
rollout_args=(
    --prompt-data "$RUN_DIR/train.parquet" --input-key prompt --label-key label --metadata-key extra_info
    --multimodal-keys '{}'
    --use-agentic-rollout
    --agent-command "bash ./run_agent_app.sh"
    --agent-cwd "$plugin/mobilegym_agent"
    --agent-env "MOBILEGYM_MAX_STEPS=$MAX_STEPS" "MOBILEGYM_MODEL_TAG=Qwen3.5-9B" "MOBILEGYM_THINKING=true"
        "MOBILEGYM_LAST_N=3" "MOBILEGYM_MAX_TOKENS=4096" "MOBILEGYM_ENVSERVER_URL=$MOBILEGYM_ENVSERVER_URL"
    --agent-timeout 7200 --agentic-concurrency "$ROLLOUT_BATCH"
    --agentic-custom-advantage-path mobilegym_agent.app.advantage.compute_advantages
    --num-rollout "$NUM_ROLLOUT" --rollout-batch-size "$ROLLOUT_BATCH" --n-samples-per-prompt "$N_SAMPLES"
    --global-batch-size "$((ROLLOUT_BATCH * N_SAMPLES))" --num-steps-per-rollout 1
    --seed "$SEED" --rollout-seed "$SEED"
    --rollout-max-context-len "${MOBILEGYM_ROLLOUT_MAX_CONTEXT_LEN:-49152}"
    --rollout-max-response-len 4096 --rollout-max-prompt-len 4096 --rollout-temperature 1.0
    --rollout-result-dir "$RUN_DIR/rollout_result"
    "${MOBILEGYM_EVAL_START_ARGS[@]}"
)
training_args=(
    --advantage-estimator grpo --eps-clip 0.2 --eps-clip-high 0.28 --use-tis
    --use-kl-loss --kl-loss-coef 0.001 --kl-loss-type low_var_kl --entropy-coef 0
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98 --clip-grad 1.0
    --freeze-vision-model --empty-unused-memory-level 1 --micro-batch-size 1
    --use-dynamic-batch-size --max-tokens-per-gpu "${TRAIN_MAX_TOKENS_PER_GPU:-49152}"
    --log-probs-max-tokens-per-gpu "${LOG_PROBS_MAX_TOKENS_PER_GPU:-65536}"
    --log-probs-chunk-size "${LOG_PROBS_CHUNK_SIZE:--1}"
    --no-rope-fusion --tensor-model-parallel-size 4 --sequence-parallel --pipeline-model-parallel-size 1
    --context-parallel-size 1 --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
    --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32 --attention-backend flash
)
logging_args=(--use-tensorboard --tb-project-name "$CLEARML_PROJECT" --tb-experiment-name "$RUN_ID")
if [[ "$USE_CLEARML" == 1 ]]; then logging_args+=(--use-clearml); fi
runtime_env=$("$MOBILEGYM_AGENT_PYTHON" - <<'PY'
import json
import os

names = (
    "PYTHONPATH", "PATH", "LD_LIBRARY_PATH", "NCCL_SOCKET_IFNAME", "NCCL_CUMEM_ENABLE",
    "TMPDIR", "RAY_TMPDIR", "FLASHINFER_WORKSPACE_BASE", "TENSORBOARD_DIR",
    "NO_PROXY", "no_proxy", "PLAYWRIGHT_BROWSERS_PATH", "MOBILEGYM_AGENT_PYTHON",
    "MOBILEGYM_PROJECT_ROOT", "MOBILEGYM_REPO", "MOBILEGYM_ENV_URL", "MOBILEGYM_RL_TASK_FILE",
    "MOBILEGYM_RUN_DIR", "MOBILEGYM_RUN_ID", "RELAX_VCS", "RELAX_VCS_KEEP_IMAGES", "RELAX_VCS_PRUNE_IMAGES",
    "RELAX_TRAIN_PREFIX_MODE", "RELAX_TRAIN_VISION_CACHE", "CLEARML_CONFIG_FILE",
    "TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT", "HF_HOME", "XDG_CACHE_HOME", "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR",
)
env = {name: os.environ[name] for name in names if os.environ.get(name)}
env.update(
    PYTHONUNBUFFERED="1", CUDA_DEVICE_MAX_CONNECTIONS="1", RAY_OVERRIDE_JOB_RUNTIME_ENV="1",
    OMP_NUM_THREADS="24", MKL_NUM_THREADS="24", NCCL_NVLS_ENABLE="0",
    RELAX_MM_PIXEL_DTYPE="bf16", RELAX_TRANSFER_BATCH_GROUPS="1", RELAX_MM_RELEASE_AFTER_TRANSFER="1",
)
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(sorted(set(env) | {"RELAX_PROPAGATE_ENV_VARS"}))
print(json.dumps({"worker_process_setup_hook": "relax.utils.logging_utils.install_asyncio_noise_filter",
                  "env_vars": env}))
PY
)

cd "$RELAX"
job_id="mobilegym-$RUN_ID-$(date +%s)"
printf '%s\n' "$ray_address" > "$RUN_DIR/ray_address"
ray job submit --address "$ray_address" --no-wait --submission-id "$job_id" --runtime-env-json "$runtime_env" \
    -- "$MOBILEGYM_AGENT_PYTHON" -m relax.entrypoints.train \
    --num-gpus-per-node "$num_gpus" --resource "{\"actor\": [1, $num_gpus], \"rollout\": [1, $num_gpus]}" \
    --max-staleness 0 --num-data-storage-units 1 --colocate \
    --rollout-num-gpus-per-engine 2 --sglang-mem-fraction-static 0.6 --sglang-config "$RUN_DIR/sglang-local-shm.yaml" \
    "${MODEL_ARGS[@]}" "${checkpoint_args[@]}" "${rollout_args[@]}" "${training_args[@]}" \
    "${logging_args[@]}" "${MOBILEGYM_EVAL_ARGS[@]}"
printf '%s\n' "$job_id" > "$RUN_DIR/ray_job_id"

"$MOBILEGYM_AGENT_PYTHON" "$plugin/tools/sysmon.py" --out "$RUN_DIR/metrics/system.jsonl" \
    --envserver-urls "$MOBILEGYM_ENVSERVER_URL" > "$RUN_DIR/metrics/sysmon.log" 2>&1 8>&- &
sampler=$!
finish() { kill "$sampler" 2>/dev/null || true; }
trap finish EXIT
ray job logs --address "$ray_address" --follow "$job_id" 2>&1 | tee "$RUN_DIR/train.log" || true
status=$(ray job status --address "$ray_address" "$job_id")
printf '%s\n' "$status"
"$MOBILEGYM_AGENT_PYTHON" "$plugin/tools/run_metrics.py" "$RUN_DIR" --pool-target "$((ROLLOUT_BATCH * N_SAMPLES))" --final \
    > "$RUN_DIR/metrics/run_metrics.log" 2>&1 || printf 'Metrics aggregation details in %s\n' "$RUN_DIR/metrics/run_metrics.log" >&2
grep -qi succeeded <<< "$status"
