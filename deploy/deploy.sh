#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "usage: deploy/deploy.sh USER@HOST [--mac-host NAME] [--wifi-password PASS] [--bundle] [--no-npu] [--https] [--restart] [--force]" >&2
  exit 2
}

[[ $# -ge 1 ]] || usage
TARGET=$1; shift
MAC_HOST=$(scutil --get LocalHostName 2>/dev/null || hostname -s).local
WIFI_PASSWORD=""
RESTART=0
BUNDLE=0
NO_NPU=0
HTTPS=0
FORCE=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --mac-host) MAC_HOST=$2; shift 2 ;;
    --wifi-password) WIFI_PASSWORD=$2; shift 2 ;;
    --restart) RESTART=1; shift ;;
    --bundle) BUNDLE=1; shift ;;
    --no-npu) NO_NPU=1; shift ;;
    --https) HTTPS=1; shift ;;
    --force) FORCE=1; shift ;;
    *) usage ;;
  esac
done

ROOT=$(cd "$(dirname "$0")/.." && pwd)
REMOTE_DIR=hrd2
PHASE=$(ssh "$TARGET" "curl -s -m 2 http://127.0.0.1:8000/api/status" 2>/dev/null | sed -n 's/.*"phase":"\([a-z]*\)".*/\1/p')
if [[ -n $PHASE && $PHASE != idle && $PHASE != done && $FORCE == 0 ]]; then
  echo "an interview is in progress on the robot (phase $PHASE); deploy after it ends, or pass --force" >&2
  exit 1
fi
if [[ $HTTPS == 1 ]]; then
  bash "$ROOT/deploy/prepare-https.sh"
fi

rsync -az --delete \
  --exclude .venv --exclude models --exclude /bundle --exclude data --exclude .archived --exclude pi-backup \
  --exclude .agent --exclude mac --exclude .git --exclude __pycache__ --exclude '*.egg-info' \
  --exclude .pytest_cache --exclude .ruff_cache --exclude .DS_Store \
  --exclude config/local.toml --exclude config/robot.toml --exclude /.env \
  "$ROOT/" "$TARGET:$REMOTE_DIR/"

if [[ $BUNDLE == 1 ]]; then
  [[ -f $ROOT/data/pi-bundle/requirements.offline.txt ]] || { echo "build it first: deploy/bundle.sh" >&2; exit 1; }
  SKIP=("$ROOT/models/kokoro-onnx/kokoro-v1.0.onnx")
  EXCLUDES=(--exclude kokoro-onnx/kokoro-v1.0.onnx)
  if [[ $NO_NPU == 1 ]]; then SKIP+=("$ROOT"/models/rkllm/*.rkllm); EXCLUDES+=(--exclude '*.rkllm'); fi
  SEND_KB=$(du -sk "$ROOT/data/pi-bundle" "$ROOT/models" | awk '{s += $1} END {print s}')
  SKIP_KB=$(du -ck "${SKIP[@]}" 2>/dev/null | tail -1 | cut -f1 || true)
  read -r AVAIL_KB HAVE_KB < <(ssh "$TARGET" "echo \$(df -Pk ~ | awk 'NR == 2 {print \$4}') \$(du -sk $REMOTE_DIR/bundle $REMOTE_DIR/models 2>/dev/null | awk '{s += \$1} END {print s + 0}')")
  NEED_KB=$((SEND_KB - ${SKIP_KB:-0} - HAVE_KB + 3 * 1024 * 1024))
  if (( AVAIL_KB < NEED_KB )); then
    echo "the Pi has $((AVAIL_KB / 1024)) MB free but needs $((NEED_KB / 1024)) MB (bundle, models, venv and 2 GB to spare)" >&2
    echo "free space first (deploy/backup-pi.sh, then deploy/reclaim.sh on the Pi) or add --no-npu" >&2
    exit 1
  fi
  rsync -a --partial "$ROOT/data/pi-bundle/" "$TARGET:$REMOTE_DIR/bundle/"
  rsync -a --partial "${EXCLUDES[@]}" "$ROOT/models/" "$TARGET:$REMOTE_DIR/models/"
  echo "sent the offline bundle and models"
fi

if ! ssh "$TARGET" "test -f $REMOTE_DIR/config/local.toml"; then
  [[ -n $WIFI_PASSWORD ]] || WIFI_PASSWORD=$(python3 -c "import secrets; a='abcdefghijkmnpqrstuvwxyz23456789'; print(''.join(secrets.choice(a) for _ in range(10)))")
  [[ ${#WIFI_PASSWORD} -ge 8 && ${#WIFI_PASSWORD} -le 63 ]] || { echo "the Wi-Fi password must be 8–63 characters" >&2; exit 2; }
  python3 - "$ROOT/deploy/local.pi.toml" "$MAC_HOST" "$WIFI_PASSWORD" <<'PY' | ssh "$TARGET" "cat > $REMOTE_DIR/config/local.toml"
import json, sys
template, host, password = sys.argv[1:]
text = open(template, encoding="utf-8").read()
text = text.replace("@MAC_HOST@", json.dumps(host)[1:-1]).replace("@WIFI_PASSWORD@", json.dumps(password)[1:-1])
sys.stdout.write(text)
PY
  echo "wrote $REMOTE_DIR/config/local.toml (Mac host $MAC_HOST, hotspot password $WIFI_PASSWORD)"
fi
if ssh "$TARGET" "grep -q ':1234/v1' $REMOTE_DIR/config/local.toml"; then
  ssh "$TARGET" "sed -i 's#:1234/v1#:11435/v1#' $REMOTE_DIR/config/local.toml"
  echo "moved the robot's Mac brain URL from LM Studio (port 1234) to oMLX (port 11435)"
fi

OMLX_KEY=${OMLX_API_KEY:-$(sed -n 's/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}OMLX_API_KEY=//p' "$ROOT/.env" 2>/dev/null | tail -1 | tr -d "\"' ")}
if [[ -n $OMLX_KEY ]]; then
  printf 'OMLX_API_KEY=%s\n' "$OMLX_KEY" | ssh "$TARGET" "umask 077; cat > $REMOTE_DIR/.env"
  echo "wrote $REMOTE_DIR/.env (oMLX API key)"
else
  echo "warning: no OMLX_API_KEY in the environment or .env; the robot's Mac brain stays off" >&2
fi

if [[ $HTTPS == 1 ]]; then
  SERVER="$ROOT/data/https/server"
  FINGERPRINT=$(openssl x509 -in "$SERVER/cert.pem" -outform DER | shasum -a 256 | cut -d ' ' -f 1)
  TLS_DIR="$REMOTE_DIR/data/https"
  LEAF_DIR="data/https/$FINGERPRINT"
  ssh "$TARGET" "umask 077; mkdir -p '$REMOTE_DIR/$LEAF_DIR'"
  rsync -a "$SERVER/cert.pem" "$SERVER/key.pem" "$TARGET:$REMOTE_DIR/$LEAF_DIR/"
  ssh "$TARGET" "set -e; umask 077; tmp=\$(mktemp '$TLS_DIR/robot.XXXXXXXX'); cat > \"\$tmp\"; mv \"\$tmp\" '$TLS_DIR/robot.toml'" <<EOF
[robot]
api_tls_cert = "$LEAF_DIR/cert.pem"
api_tls_key = "$LEAF_DIR/key.pem"
site_url = "https://10.42.0.1:8000"
EOF
  echo "Companion HTTPS configured at https://10.42.0.1:8000"
fi

if [[ $RESTART == 1 ]]; then
  ssh "$TARGET" "sudo systemctl restart hrd2.service && systemctl --no-pager status hrd2.service | head -5"
fi
echo "deployed to $TARGET:$REMOTE_DIR"
