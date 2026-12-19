#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
EARS="$ROOT/mac/hrd2-ears"
VOICE="$ROOT/mac/hrd2-voice"
HOST=$(scutil --get LocalHostName).local
mkdir -p "$ROOT/data"

OMLX_KEY=${OMLX_API_KEY:-$(sed -n 's/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}OMLX_API_KEY=//p' "$ROOT/.env" 2>/dev/null | tail -1 | tr -d "\"' ")}
OMLX_MODEL=${OMLX_MODEL:-Qwen4-35B-A3B-oQ4e-mtp}
if ! curl -fsS -m 2 http://127.0.0.1:11435/health >/dev/null 2>&1; then
  echo "oMLX: not running on port 11435; launch the oMLX menu-bar app (server on 0.0.0.0:11435)" >&2
  exit 1
elif [[ -z $OMLX_KEY ]]; then
  echo "oMLX: OMLX_API_KEY is missing; copy .env.example to .env and set it to oMLX's API key" >&2
  exit 1
else
  CODE=$(curl -sS -m 5 -o "$ROOT/data/omlx-models.json" -w '%{http_code}' -K - http://127.0.0.1:11435/v1/models <<<"header = \"Authorization: Bearer $OMLX_KEY\"")
  if [[ $CODE == 401 ]]; then
    echo "oMLX: the API key in .env was rejected (HTTP 401); set OMLX_API_KEY to oMLX's API key" >&2
    exit 1
  elif grep -q "\"$OMLX_MODEL\"" "$ROOT/data/omlx-models.json"; then
    echo "oMLX: $OMLX_MODEL available (loads on first request; reloads after 10 idle minutes)"
  else
    echo "oMLX: $OMLX_MODEL is not offered (HTTP $CODE); check the model in the oMLX app" >&2
    exit 1
  fi
fi

if curl -fsS -m 2 http://127.0.0.1:8090/health >/dev/null 2>&1; then
  echo "hrd2-ears: already running"
else
  if [[ ! -x $EARS/.build/release/hrd2-ears ]]; then
    (cd "$EARS" && DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer swift build -c release)
  fi
  nohup "$EARS/.build/release/hrd2-ears" --port 8090 >"$ROOT/data/hrd2-ears.log" 2>&1 &
  for _ in $(seq 1 30); do
    curl -fsS -m 1 http://127.0.0.1:8090/health >/dev/null 2>&1 && break
    sleep 1
  done
  if curl -fsS -m 1 http://127.0.0.1:8090/health >/dev/null; then
    echo "hrd2-ears: started (log data/hrd2-ears.log)"
  else
    echo "hrd2-ears: did not start; see data/hrd2-ears.log" >&2
    exit 1
  fi
fi

if curl -fsS -m 2 http://127.0.0.1:8091/health >/dev/null 2>&1; then
  echo "hrd2-voice: already running"
else
  if [[ ! -x $VOICE/.venv/bin/python ]]; then
    uv venv --python 3.12 "$VOICE/.venv"
    uv pip install --python "$VOICE/.venv" -r "$VOICE/requirements.txt"
  fi
  (cd "$VOICE" && nohup .venv/bin/python server.py --port 8091 >"$ROOT/data/hrd2-voice.log" 2>&1 &)
  for _ in $(seq 1 300); do
    curl -fsS -m 1 http://127.0.0.1:8091/health >/dev/null 2>&1 && break
    sleep 1
  done
  if curl -fsS -m 1 http://127.0.0.1:8091/health >/dev/null; then
    echo "hrd2-voice: started (log data/hrd2-voice.log)"
  else
    echo "hrd2-voice: not ready; the robot uses Kokoro until it is (see data/hrd2-voice.log)" >&2
  fi
fi

for url in "http://$HOST:11435/health" "http://$HOST:8090/health" "http://$HOST:8091/health"; do
  if curl -fsS -m 2 "$url" >/dev/null; then echo "reachable: $url"; else echo "NOT reachable: $url" >&2; fi
done
