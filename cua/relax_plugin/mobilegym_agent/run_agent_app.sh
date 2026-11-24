#!/bin/bash
# One subprocess per Relax-managed session; RELAX_* values come from Relax.
# MOBILEGYM_* settings arrive via --agent-env (see scripts/run-qwen35-9B-mobilegym-smoke.sh).
set -eu
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export OPENAI_BASE_URL="${RELAX_BASE_URL%/}/v1"
export OPENAI_API_KEY="${RELAX_SESSION_ID}"
# bench_env from the local-disk checkout (JuiceFS imports are slow); app/ from this directory;
# taskdb/ (om2rl.* tasks) and envserver/ (remote phones) from the shared project root.
PROJECT_ROOT="${MOBILEGYM_PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}"
export PYTHONPATH="${SCRIPT_DIR}/..:${SCRIPT_DIR}:${MOBILEGYM_REPO:-${PROJECT_ROOT}/MobileGym-plusplus}:${PROJECT_ROOT}/taskdb:${PROJECT_ROOT}:${PYTHONPATH:-}"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}" no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export PYTHONUNBUFFERED=1

if [ -n "${MOBILEGYM_RUN_DIR:-}" ]; then
    mkdir -p "${MOBILEGYM_RUN_DIR}/agent_logs"
    exec >> "${MOBILEGYM_RUN_DIR}/agent_logs/${RELAX_SESSION_ID}.log" 2>&1
fi

exec "${MOBILEGYM_AGENT_PYTHON:-python3}" -B -m app.agent \
    --input-json "${RELAX_INPUT_JSON}" \
    --output-json "${RELAX_OUTPUT_JSON}"
