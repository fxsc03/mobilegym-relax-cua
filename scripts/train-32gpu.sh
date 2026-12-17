#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -eq 0 || "$1" == --help ]]; then
    cat <<'USAGE'
Usage: scripts/train-32gpu.sh RUN
       scripts/train-32gpu.sh --smoke RUN [prepare options]

Launch on an existing Ray cluster with four 8-GPU nodes. Configure
RAY_JOBS_ADDRESS and a worker-reachable MOBILEGYM_ENVSERVER_URL, or set
MOBILEGYM_POOL_HOST on the node running the phone pools.

--smoke prepares five updates with eight tasks per update, four episodes
per task and a twelve-action cap. Evaluation and checkpoints are disabled.
USAGE
    exit 0
fi

export NUM_GPUS=32 NUM_NODES=4 NUM_GPUS_PER_NODE=8
export USE_CLEARML="${USE_CLEARML:-1}"
export CLEARML_PROJECT="${CLEARML_PROJECT:-mobile_agent_fxs}"

if [[ "$1" == --smoke && $# -ge 2 ]]; then
    run="$2"
    shift 2
    "$root/cua.sh" prepare "$run" --groups 8 --samples 4 --max-steps 12 "$@" \
        --steps 5 --no-eval --no-checkpoints
elif [[ $# -eq 1 && "$1" != --* ]]; then
    run="$1"
else
    echo 'Run scripts/train-32gpu.sh --help for usage.' >&2
    exit 2
fi

exec "$root/cua.sh" train "$run"
