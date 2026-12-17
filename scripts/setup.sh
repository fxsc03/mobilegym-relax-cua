#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/cua/relax_plugin/scripts/mobilegym-env.sh"
if [[ "$#" != 0 ]]; then
    echo "Set setup options in .cua-env and run ./cua.sh setup." >&2
    exit 2
fi
for bin in curl rsync nginx openssl tar flock fc-list; do
    command -v "$bin" >/dev/null || { echo "Missing executable $bin. See README.md." >&2; exit 1; }
done
mkdir -p "$MOBILEGYM_RUNTIME" "$MOBILEGYM_DATA_ROOT"
bash "$root/scripts/install-phone-fonts.sh"
if [[ -n "${CUA_DATA_ARCHIVE:-}" ]]; then
    python3 "$root/scripts/install_data.py" "$CUA_DATA_ARCHIVE"
fi
if [[ ! -s "$MOBILEGYM_RL_TASK_FILE" ]]; then
    echo "Missing task data. Set CUA_DATA_ARCHIVE in .cua-env to install the data pack." >&2
    exit 1
fi

plugin="$MOBILEGYM_PROJECT_ROOT/relax_plugin"
if [[ "${CUA_USE_EXISTING_AGENT_PYTHON:-0}" == 0 ]]; then
    bash "$plugin/scripts/prepare-mobilegym-python.sh"
    "$MOBILEGYM_AGENT_PYTHON" -m pip install -r "$MOBILEGYM_REPO/bench_env/requirements.txt" \
        'starlette<1' fastapi uvicorn httpx psutil pyyaml 'pandas<3' 'numpy<2' 'pyarrow==14.0.2'
    "$MOBILEGYM_AGENT_PYTHON" -m playwright install chromium
    agent_bin_dir="$(dirname "$MOBILEGYM_AGENT_PYTHON")"
    if [[ ! -x "$agent_bin_dir/ray" ]]; then
        cat > "$agent_bin_dir/ray" <<'RAY_WRAPPER'
#!/usr/bin/env bash
exec "$(dirname -- "$0")/python3" -m ray.scripts.scripts "$@"
RAY_WRAPPER
        chmod +x "$agent_bin_dir/ray"
    fi
fi
if [[ -n "${MOBILEGYM_PREBUILT_DIST:-}" ]]; then
    test -f "$MOBILEGYM_PREBUILT_DIST/index.html"
    if [[ ! -e "$MOBILEGYM_REPO/dist" ]]; then
        ln -s "$(realpath "$MOBILEGYM_PREBUILT_DIST")" "$MOBILEGYM_REPO/dist"
    fi
elif [[ ! -s "$MOBILEGYM_REPO/dist/index.html" ]]; then
    # The original test split's reimbursement task uses these SD-card fixtures.
    photo_dir="$MOBILEGYM_REPO/public/sdcard/DCIM/Camera"
    upstream="https://raw.githubusercontent.com/Purewhiter/mobilegym/5fbd3f34be0e9780ae4b1e9d5089963ddbd05d38"
    mkdir -p "$photo_dir"
    for photo in IMG_20260417_181200.jpg IMG_20260417_181500.jpg IMG_20260417_184226.jpg \
                 IMG_20260418_091544.jpg IMG_20260418_093000.jpg IMG_20260423_191032.jpg; do
        if [[ ! -s "$photo_dir/$photo" ]]; then
            curl -fL --retry 2 "$upstream/public/sdcard/DCIM/Camera/$photo" -o "$photo_dir/$photo.part"
            mv -- "$photo_dir/$photo.part" "$photo_dir/$photo"
        fi
    done
    if ! command -v node >/dev/null || [[ "$(node -p 'parseInt(process.versions.node)')" -lt 22 ]]; then
        case "$(uname -m)" in
            x86_64) arch=x64 ;;
            aarch64) arch=arm64 ;;
            *) echo "Install Node 22 or newer for this architecture." >&2; exit 1 ;;
        esac
        archive="$MOBILEGYM_RUNTIME/node-v24.0.0.tar.xz"
        curl -fL --retry 2 "https://nodejs.org/dist/v24.0.0/node-v24.0.0-linux-$arch.tar.xz" -o "$archive"
        mkdir -p "$MOBILEGYM_RUNTIME/node"
        tar -xJf "$archive" -C "$MOBILEGYM_RUNTIME/node" --strip-components=1
    fi
    build="${MOBILEGYM_FRONTEND_BUILD_DIR:-$MOBILEGYM_RUNTIME/frontend-src}"
    mkdir -p "$build"
    if [[ "$(realpath "$build")" != "$(realpath "$MOBILEGYM_REPO")" ]]; then
        rsync -a --delete --exclude node_modules --exclude dist --exclude mobilegym-data --exclude .nginx \
            --exclude .git --exclude .api_gateway.pid "$MOBILEGYM_REPO/" "$build/"
    fi
    printf "Building MobileGym frontend. Log: %s\n" "$MOBILEGYM_RUNTIME/frontend-build.log"
    if ! (
        set -e
        cd "$build"
        PUPPETEER_SKIP_DOWNLOAD=1 npm ci --no-audit --no-fund &&
        VITE_CDN_BASE=/cdn npm run build -- --outDir "$MOBILEGYM_REPO/dist"
    ) > "$MOBILEGYM_RUNTIME/frontend-build.log" 2>&1; then
        tail -n 25 "$MOBILEGYM_RUNTIME/frontend-build.log" >&2
        exit 1
    fi
fi
if [[ ! -s "$MOBILEGYM_DATA_TARBALL" ]]; then
    mkdir -p "$(dirname "$MOBILEGYM_DATA_TARBALL")"
    curl -fL --retry 2 \
        "https://github.com/Purewhiter/mobilegym/releases/download/data-v0.1.0/mobilegym-data-v0.1.0.tar.gz" \
        -o "$MOBILEGYM_DATA_TARBALL.part"
    mv "$MOBILEGYM_DATA_TARBALL.part" "$MOBILEGYM_DATA_TARBALL"
fi
if [[ ! -L "$MOBILEGYM_REPO/dist" ]]; then chmod -R a+rX "$MOBILEGYM_REPO/dist"; fi
printf 'MobileGym build and data are ready under %s\n' "$MOBILEGYM_REPO"
