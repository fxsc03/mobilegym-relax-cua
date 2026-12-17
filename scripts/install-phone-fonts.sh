#!/usr/bin/env bash
set -euo pipefail
dest="${MOBILEGYM_RUNTIME:?}/phone-fonts"
source_url='https://raw.githubusercontent.com/google/fonts/2894aab31764f10f29c421bdfd2340d3b382d384/ofl/notosanssc'
mkdir -p "$dest"
exec 8>"$dest/install.lock"
flock 8
tmp="$(mktemp -d "$dest/.install.XXXXXX")"
trap 'rm -rf -- "$tmp"' EXIT

fetch() {
    local remote="$1" file="$2" sha="$3"
    if [[ -s "$dest/$file" ]] && (cd "$dest" && printf '%s  %s\n' "$sha" "$file" | sha256sum --check --status); then
        return
    fi
    curl --fail --location --silent --show-error --retry 2 "$source_url/$remote" -o "$tmp/$file"
    (cd "$tmp" && printf '%s  %s\n' "$sha" "$file" | sha256sum --check --status)
    mv -- "$tmp/$file" "$dest/$file"
}

fetch 'NotoSansSC%5Bwght%5D.ttf' NotoSansSC.ttf a3041811a78c361b1de50f953c805e0244951c21c5bd412f7232ef0d899af0da
fetch OFL.txt OFL.txt 1c05c68c34f9708415aada51f17e1b0092d2cea709bf4a94cd38114f9e73d7d9
cat > "$tmp/fonts.conf" <<'XML'
<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<fontconfig>
  <include>/etc/fonts/fonts.conf</include>
  <dir prefix="relative">.</dir>
</fontconfig>
XML
if ! cmp -s "$tmp/fonts.conf" "$dest/fonts.conf"; then
    mv -- "$tmp/fonts.conf" "$dest/fonts.conf"
fi
if [[ -z "$(FONTCONFIG_FILE="$dest/fonts.conf" fc-list 'Noto Sans SC:charset=4e2d 6587' -f '%{file}')" ]]; then
    echo 'Fontconfig cannot find the installed Chinese phone font.' >&2
    exit 1
fi
