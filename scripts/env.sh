#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/../cua/relax_plugin/scripts/mobilegym-env.sh"
plugin="$MOBILEGYM_PROJECT_ROOT/relax_plugin"
pids="$MOBILEGYM_RUNTIME/services"
gateway="$MOBILEGYM_REPO/scripts/server/start_nginx_gateway.sh"
export NGINX_BIN="$plugin/scripts/mobilegym-nginx.sh"
export PYTHON_BIN="$MOBILEGYM_AGENT_PYTHON"

ready() {
    curl --noproxy '*' -kfsS --max-time 2 "$1" >/dev/null 2>&1
}

wait_for() {
    local url="$1" log="$2" attempt
    for ((attempt=0; attempt<180; attempt++)); do
        if ready "$url"; then return 0; fi
        sleep 1
    done
    printf 'Service did not start at %s. Log: %s\n' "$url" "$log" >&2
    return 1
}

stop_services() {
    local pidfile pid owner
    for pidfile in "$pids"/*.pid; do
        [[ -f "$pidfile" ]] || continue
        read -r pid < "$pidfile"
        if [[ "$pid" =~ ^[0-9]+$ && -r "/proc/$pid/environ" ]]; then
            owner="$(tr '\0' '\n' < "/proc/$pid/environ" | grep -Fx "CUA_SERVICE_OWNER=$pids" || true)"
            if [[ -n "$owner" ]]; then kill -- "-$pid" 2>/dev/null || true; fi
        fi
        rm -f -- "$pidfile"
    done
    if [[ -f "$MOBILEGYM_REPO/.nginx/nginx.pid" || -f "$MOBILEGYM_REPO/.api_gateway.pid" ]]; then
        bash "$gateway" stop
    fi
}

if [[ "$1" == stop ]]; then
    stop_services
    exit 0
fi

test -x "$MOBILEGYM_AGENT_PYTHON" && test -s "$MOBILEGYM_REPO/dist/index.html" && test -s "$MOBILEGYM_DATA_TARBALL" || {
    echo 'Run ./cua.sh setup before starting the phone environment.' >&2
    exit 1
}
mkdir -p "$pids"
exec 9>"$pids/control.lock"
flock 9

cdn_url="http://127.0.0.1:$MOBILEGYM_CDN_PORT/themes/manifest.json"
if ready "$MOBILEGYM_ENV_URL/" && ready "$cdn_url"; then
    all_ready=1
    IFS=, read -r -a pool_urls <<< "$MOBILEGYM_ENVSERVER_URL"
    for url in "${pool_urls[@]}"; do
        if ! health="$(curl --noproxy '*' -fsS --max-time 3 "$url/v1/pool" 2>/dev/null)"; then all_ready=0; break; fi
        if ! python3 -c 'import json,sys; sys.exit(not json.load(sys.stdin).get("chinese_glyphs"))' <<< "$health"; then
            echo "Reload the phone fonts with ./cua.sh env-stop and ./cua.sh env-start." >&2
            exit 1
        fi
    done
    if [[ "$all_ready" == 1 ]]; then
        echo "MobileGym already ready at $MOBILEGYM_ENV_URL"
        exit 0
    fi
fi

bash "$CUA_REPO_ROOT/scripts/install-phone-fonts.sh"
python3 - "$MOBILEGYM_GATEWAY_PORT" "$MOBILEGYM_CDN_PORT" "$MOBILEGYM_POOL_PORT" "$MOBILEGYM_POOL_COUNT" "$MOBILEGYM_POOL_HOST" <<'PY'
import socket
import sys

gateway, cdn, pool, shards = map(int, sys.argv[1:5])
ports = [gateway, gateway + 1, cdn, *range(pool, pool + shards)]
if min(ports) < 1024 or max(ports) > 65535 or len(set(ports)) != len(ports) or shards < 1:
    raise SystemExit("Use distinct unprivileged ports for the gateway, API, CDN and phone pools")
for port in ports:
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((sys.argv[5] if port >= pool and port < pool + shards else "127.0.0.1", port))
        except OSError as error:
            raise SystemExit(f"Port {port} is in use. Stop this environment or change the ports in .cua-env.") from error
PY
trap 'stop_services' ERR
start() {
    local name="$1"
    shift
    CUA_SERVICE_OWNER="$pids" setsid "$@" > "$pids/$name.log" 2>&1 < /dev/null 9>&- &
    echo "$!" > "$pids/$name.pid"
}
start cdn "$MOBILEGYM_AGENT_PYTHON" "$plugin/tools/mobilegym_cdn.py" "$MOBILEGYM_DATA_TARBALL" --port "$MOBILEGYM_CDN_PORT"
wait_for "$cdn_url" "$pids/cdn.log"
bash "$gateway" "$MOBILEGYM_GATEWAY_PORT" 9>&-
wait_for "$MOBILEGYM_ENV_URL/cdn/themes/manifest.json" "$MOBILEGYM_REPO/.nginx/logs"
if ! ready "$MOBILEGYM_ENV_URL/"; then
    echo "Nginx cannot serve the frontend. Check directory access and $MOBILEGYM_REPO/.nginx/logs/error.log." >&2
    stop_services
    exit 1
fi
for ((index=0; index<MOBILEGYM_POOL_COUNT; index++)); do
    port=$((MOBILEGYM_POOL_PORT + index))
    start "pool-$port" "$MOBILEGYM_AGENT_PYTHON" -m envserver.server --host "$MOBILEGYM_POOL_HOST" --port "$port" --env-url "$MOBILEGYM_ENV_URL" \
        --browsers "${MOBILEGYM_POOL_BROWSERS:-4}" --max-sessions "${MOBILEGYM_POOL_SESSIONS:-24}"
done
IFS=, read -r -a pool_urls <<< "$MOBILEGYM_ENVSERVER_URL"
for url in "${pool_urls[@]}"; do
    wait_for "$url/v1/pool" "$pids/pool-*.log"
done
printf 'MobileGym gateway %s and %s phone pools are ready\n' "$MOBILEGYM_ENV_URL" "$MOBILEGYM_POOL_COUNT"
