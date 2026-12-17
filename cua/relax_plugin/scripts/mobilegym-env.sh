#!/usr/bin/env bash
# Source from the portable checkout. Overrides are supplied by .cua-env or the caller.
_mobilegym_plugin_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export MOBILEGYM_PROJECT_ROOT="${MOBILEGYM_PROJECT_ROOT:-$(dirname "$_mobilegym_plugin_dir")}"
export CUA_REPO_ROOT="${CUA_REPO_ROOT:-$(dirname "$MOBILEGYM_PROJECT_ROOT")}"
export CUA_WORK_DIR="${CUA_WORK_DIR:-$CUA_REPO_ROOT/work}"
export MOBILEGYM_RUNTIME="${MOBILEGYM_RUNTIME:-$CUA_WORK_DIR/runtime}"
export RELAX="${RELAX:-$CUA_REPO_ROOT/Relax}"
export MEGATRON="${MEGATRON:-$CUA_REPO_ROOT/Megatron-LM}"
export MODEL_DIR="${MODEL_DIR:-$CUA_REPO_ROOT/models}"
export MOBILEGYM_REPO="${MOBILEGYM_REPO:-$MOBILEGYM_PROJECT_ROOT/MobileGym-plusplus}"
export MOBILEGYM_DATA_ROOT="${MOBILEGYM_DATA_ROOT:-$CUA_WORK_DIR/assets}"
export MOBILEGYM_DATA_TARBALL="${MOBILEGYM_DATA_TARBALL:-$MOBILEGYM_DATA_ROOT/mobilegym-data.tar.gz}"
export MOBILEGYM_RL_TASK_FILE="${MOBILEGYM_RL_TASK_FILE:-$MOBILEGYM_PROJECT_ROOT/OpenMobile-Data-v2/RL/task.jsonl}"
export MOBILEGYM_AGENT_PYTHON="${MOBILEGYM_AGENT_PYTHON:-$MOBILEGYM_RUNTIME/venv/bin/python3}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$MOBILEGYM_RUNTIME/browsers}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$MOBILEGYM_RUNTIME}"
export RUNS_DIR="${RUNS_DIR:-$CUA_WORK_DIR/runs}"
export CKPT_ROOT="${CKPT_ROOT:-$CUA_WORK_DIR/checkpoints}"
export MOBILEGYM_GATEWAY_PORT="${MOBILEGYM_GATEWAY_PORT:-4180}"
export MOBILEGYM_CDN_PORT="${MOBILEGYM_CDN_PORT:-$((MOBILEGYM_GATEWAY_PORT + 2))}"
export MOBILEGYM_POOL_PORT="${MOBILEGYM_POOL_PORT:-$((MOBILEGYM_GATEWAY_PORT + 10))}"
export MOBILEGYM_POOL_COUNT="${MOBILEGYM_POOL_COUNT:-16}"
export MOBILEGYM_POOL_HOST="${MOBILEGYM_POOL_HOST:-127.0.0.1}"
export MOBILEGYM_RAY_PORT="${MOBILEGYM_RAY_PORT:-8265}"
export MOBILEGYM_ENV_URL="${MOBILEGYM_ENV_URL:-https://127.0.0.1:$MOBILEGYM_GATEWAY_PORT}"
if [[ -z "${MOBILEGYM_ENVSERVER_URL:-}" ]]; then
    pool_urls=()
    for ((index=0; index<MOBILEGYM_POOL_COUNT; index++)); do
        pool_urls+=("http://$MOBILEGYM_POOL_HOST:$((MOBILEGYM_POOL_PORT + index))")
    done
    export MOBILEGYM_ENVSERVER_URL="$(IFS=,; printf '%s' "${pool_urls[*]}")"
    unset index pool_urls
fi
export RAY_prestart_worker_first_driver="${RAY_prestart_worker_first_driver:-0}"
export RAY_enable_worker_prestart="${RAY_enable_worker_prestart:-0}"
export USE_CLEARML="${USE_CLEARML:-0}"
export CLEARML_PROJECT="${CLEARML_PROJECT:-mobilegym-cua}"
export PATH="$(dirname "$MOBILEGYM_AGENT_PYTHON"):${MOBILEGYM_NODE_BIN_DIR:-$MOBILEGYM_RUNTIME/node/bin}:$PATH"
if [[ -n "${MOBILEGYM_PROXY:-}" ]]; then
    export https_proxy="$MOBILEGYM_PROXY" http_proxy="$MOBILEGYM_PROXY"
    export HTTPS_PROXY="$MOBILEGYM_PROXY" HTTP_PROXY="$MOBILEGYM_PROXY"
fi
if [[ "${MOBILEGYM_CUDA_COMPAT:-1}" == 1 && -d /usr/local/cuda/compat ]]; then
    export LD_LIBRARY_PATH="/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}"
fi
export PYTHONPATH="$RELAX:$MEGATRON:$_mobilegym_plugin_dir:$MOBILEGYM_REPO:$MOBILEGYM_PROJECT_ROOT/taskdb:$MOBILEGYM_PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
_mobilegym_local_ips="$(hostname -I 2>/dev/null | xargs | tr ' ' ',')" || _mobilegym_local_ips=""
export NO_PROXY="127.0.0.1,localhost,$MOBILEGYM_POOL_HOST${_mobilegym_local_ips:+,$_mobilegym_local_ips},${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
unset _mobilegym_plugin_dir _mobilegym_local_ips
