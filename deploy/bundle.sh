#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$ROOT/data/pi-bundle
PY=3.11
cd "$ROOT"
mkdir -p "$OUT/wheels" "$OUT/python" "$OUT/debs"

echo "== models"
.venv/bin/python tools/fetch_models.py --group pi
.venv/bin/python tools/fetch_models.py --group npu
.venv/bin/python tools/fetch_pdfjs.py

echo "== Python $PY for aarch64 Linux"
if ! ls "$OUT"/python/cpython-$PY.*-aarch64-unknown-linux-gnu-install_only.tar.gz >/dev/null 2>&1; then
  url=$(curl -fsSL "https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest" \
    | python3 -c "
import json, re, sys
pat = re.compile(r'cpython-$PY\.\d+\+\d+-aarch64-unknown-linux-gnu-install_only\.tar\.gz$')
print(next(a['browser_download_url'] for a in json.load(sys.stdin)['assets'] if pat.search(a['name'])))")
  name=$(python3 -c "import sys, urllib.parse; print(urllib.parse.unquote(sys.argv[1]))" "${url##*/}")
  curl -fL --progress-bar -o "$OUT/python/$name" "$url"
fi
ls "$OUT"/python

echo "== resolving ibot[robot] for aarch64 Linux"
uv pip compile pyproject.toml --extra robot --python-version $PY \
  --python-platform aarch64-manylinux_2_28 --no-header --no-annotate --quiet \
  -o "$OUT/requirements.txt"

PLATFORMS=(--platform manylinux2014_aarch64 --platform linux_aarch64)
for v in 17 24 26 27 28 31 34 35; do PLATFORMS+=(--platform "manylinux_2_${v}_aarch64"); done
TARGET_FLAGS=("${PLATFORMS[@]}" --python-version $PY --implementation cp --abi cp311 --abi abi3 --abi none)

echo "== downloading wheels"
grep -v '^\s*#' "$OUT/requirements.txt" | grep -v '^\s*$' > "$OUT/requirements.lines"
printf '%s\n' hatchling editables >> "$OUT/requirements.lines"
while IFS= read -r req; do
  if ! uvx pip download --quiet --no-deps --only-binary=:all: "${TARGET_FLAGS[@]}" \
    -d "$OUT/wheels" "$req" 2>/dev/null; then
    echo "building pure wheel: $req"
    uvx pip wheel --quiet --no-deps -w "$OUT/wheels" "$req"
  fi
done < "$OUT/requirements.lines"
uvx pip download --quiet --only-binary=:all: "${TARGET_FLAGS[@]}" -d "$OUT/wheels" hatchling

bad=$(ls "$OUT/wheels" | grep -E 'macosx|win_amd64|x86_64' || true)
[[ -z $bad ]] || { echo "wheels for the wrong platform: $bad" >&2; exit 1; }

python3 - "$OUT" <<'PY'
import re, sys
from pathlib import Path
out = Path(sys.argv[1])
wheels = {w.name.split("-")[0].lower().replace("_", "-"): w.name.split("-")[1] for w in (out / "wheels").glob("*.whl")}
lines = []
for line in (out / "requirements.txt").read_text().splitlines():
    if " @ " in line:
        name = line.split(" @ ")[0].strip()
        line = f"{name}=={wheels[name.lower().replace('_', '-')]}"
    lines.append(line)
(out / "requirements.offline.txt").write_text("\n".join(lines) + "\n")
PY
rm -f "$OUT/requirements.lines"

echo "== done"
du -sh "$OUT"/* "$ROOT"/models/rkllm "$ROOT"/models/kokoro-onnx "$ROOT"/models/pdfjs 2>/dev/null
echo "send it with: deploy/deploy.sh USER@HOST --bundle"
