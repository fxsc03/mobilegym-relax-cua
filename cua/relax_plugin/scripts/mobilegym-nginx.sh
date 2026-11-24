#!/usr/bin/env bash
set -euo pipefail
previous=""
for arg in "$@"; do
    if [[ "$previous" == -c ]]; then
        python3 - "$arg" "$MOBILEGYM_CDN_PORT" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
replacement = (
    "        location /cdn/ {\n"
    f"            proxy_pass http://127.0.0.1:{int(sys.argv[2])}/;\n"
    "            access_log off;\n"
    "        }"
)
config, count = re.subn(r"        location /cdn/ \{.*?^        \}", replacement, path.read_text(), flags=re.M | re.S)
if count != 1:
    raise RuntimeError("Expected one MobileGym CDN location")
path.write_text(config)
PY
    fi
    previous="$arg"
done
exec "${REAL_NGINX:-nginx}" "$@"
