#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
config="${CUA_ENV_FILE:-$root/.cua-env}"
if [[ -f "$config" ]]; then
    set -a
    source "$config"
    set +a
fi
source "$root/cua/relax_plugin/scripts/mobilegym-env.sh"
case "${1:-help}" in
    setup) shift; exec bash "$root/scripts/setup.sh" "$@" ;;
    env-start) exec bash "$root/scripts/env.sh" start ;;
    env-stop) exec bash "$root/scripts/env.sh" stop ;;
    check) shift; exec "$MOBILEGYM_AGENT_PYTHON" "$root/scripts/check.py" "$@" ;;
    smoke-env)
        shift
        url="${MOBILEGYM_ENVSERVER_URL%%,*}"
        exec "$MOBILEGYM_AGENT_PYTHON" "$MOBILEGYM_PROJECT_ROOT/envserver/tests/live_check.py" --url "$url" "$@"
        ;;
    prepare|train|status)
        command="$1"; shift
        exec "$MOBILEGYM_AGENT_PYTHON" "$root/scripts/experiment.py" "$command" "$@"
        ;;
    help|-h|--help)
        cat <<'USAGE'
Usage: ./cua.sh <command>

  setup                          Restore data, initialize Python and build MobileGym
  env-start | env-stop           Manage the local MobileGym gateway and phone pools
  check [--env-only]             Verify dependencies and the running phone environment
  smoke-env                      Run a real phone task and check its verifier
  prepare --help                 Pin the task order and create train/heldout data
  train RUN                      Start a prepared run and follow its log
  status RUN                     Read progress, latest checkpoint and heldout scores
USAGE
        ;;
    *) echo "Unknown command $1. Run ./cua.sh help." >&2; exit 2 ;;
esac
