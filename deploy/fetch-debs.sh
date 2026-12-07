#!/usr/bin/env bash
set -euo pipefail
TARGET=${1:?usage: deploy/fetch-debs.sh USER@HOST}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$ROOT/data/pi-bundle/debs
PKGS="libportaudio2 espeak-ng i2c-tools avahi-daemon libnss-mdns"
mkdir -p "$OUT"

urls=$(ssh "$TARGET" "apt-get install --print-uris -qq $PKGS 2>/dev/null" | awk -F"'" '/^'"'"'http/{print $2}')
if [[ -z $urls ]]; then
  echo "the Pi reports nothing to download: either everything is installed or its apt lists are empty"
  ssh "$TARGET" "for p in $PKGS; do dpkg -s \$p >/dev/null 2>&1 && echo \"installed  \$p\" || echo \"MISSING    \$p\"; done"
  exit 0
fi
for url in $urls; do
  echo "fetch ${url##*/}"
  curl -fsSL -o "$OUT/${url##*/}" "$url"
done
rsync -a "$OUT/" "$TARGET:hrd2/bundle/debs/"
echo "sent $(echo "$urls" | wc -l | tr -d ' ') packages; on the Pi run: deploy/provision.sh packages"
