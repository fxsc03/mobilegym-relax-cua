#!/usr/bin/env bash
# Preserve the image's training stack in a dedicated MobileGym environment.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/mobilegym-env.sh"
if [ -n "${MOBILEGYM_BASE_PYTHON:-}" ]; then
    BASE_PYTHON="${MOBILEGYM_BASE_PYTHON}"
elif [ -x /opt/venv/bin/python3 ]; then
    BASE_PYTHON=/opt/venv/bin/python3
else
    BASE_PYTHON="$(command -v python3)"
fi
"${BASE_PYTHON}" -c 'import torch, ray, sglang' || {
    echo 'Set MOBILEGYM_BASE_PYTHON to the image Python containing Torch, Ray and SGLang.' >&2
    exit 1
}
mkdir -p "${MOBILEGYM_RUNTIME}"
if [ ! -x "${MOBILEGYM_AGENT_PYTHON}" ]; then
    "${BASE_PYTHON}" -m venv --system-site-packages "${MOBILEGYM_RUNTIME}/venv"
fi
# A venv created from another venv does not inherit its site-packages or .pth files.
BASE_SITE="$("${BASE_PYTHON}" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
"${MOBILEGYM_AGENT_PYTHON}" - "${BASE_SITE}" "${HERE}/.." <<'PY'
from pathlib import Path
import site
import sys

target = Path(site.getsitepackages()[0])
base = Path(sys.argv[1])
if base.resolve() != target.resolve():
    (target / '00_training_runtime.pth').write_text(
        'import site; site.addsitedir(' + repr(str(base)) + ')\n'
    )
(target / 'mobilegym_sglang_fields.pth').write_text(
    'import sys; sys.path.append(' + repr(str(Path(sys.argv[2]).resolve())) + '); '
    'from mobilegym_agent.sglang_fields_compat import install; install()\n'
)
PY
"${MOBILEGYM_AGENT_PYTHON}" -c 'import torch, ray, sglang; print("MobileGym Python ready:", torch.__version__, ray.__version__)'
