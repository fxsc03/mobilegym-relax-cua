#!/usr/bin/env bash
# Qwen3.5-9B GRPO on one B300 node; use a separate local configuration.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUA_ENV_FILE="${CUA_ENV_FILE:-$root/.cua-env.b3008}"
[[ -f "$CUA_ENV_FILE" ]] || { echo "Create $CUA_ENV_FILE from .cua-env.b3008.example first." >&2; exit 2; }
export NUM_GPUS=8 NUM_NODES=1 NUM_GPUS_PER_NODE=8
# B300 memory allows TP2 training without activation recomputation and eight TP1 samplers.
export TRAIN_TP="${TRAIN_TP:-2}" ROLLOUT_TP="${ROLLOUT_TP:-1}"
export TRAIN_RECOMPUTE="${TRAIN_RECOMPUTE:-none}"
export TRAIN_MAX_TOKENS_PER_GPU="${TRAIN_MAX_TOKENS_PER_GPU:-32768}"
export MOBILEGYM_ROLLOUT_MAX_CONTEXT_LEN="${MOBILEGYM_ROLLOUT_MAX_CONTEXT_LEN:-$TRAIN_MAX_TOKENS_PER_GPU}"
export LOG_PROBS_MAX_TOKENS_PER_GPU="${LOG_PROBS_MAX_TOKENS_PER_GPU:-65536}"
export SGLANG_MEM_FRACTION="${SGLANG_MEM_FRACTION:-0.65}"
if [[ "${1:-}" == --smoke && $# -ge 2 ]]; then
    run="$2"; shift 2
    "$root/cua.sh" prepare "$run" --max-steps 8 "$@" \
        --steps 2 --no-eval --no-checkpoints
elif [[ $# -eq 1 && "$1" != --* ]]; then
    run="$1"
else
    echo 'Usage: scripts/train-8gpu-b300.sh RUN | --smoke RUN [prepare options]'
    exit 2
fi
exec "$root/cua.sh" train "$run"
