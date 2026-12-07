#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
EARS="$ROOT/mac/hrd2-ears"
VOICE="$ROOT/mac/hrd2-voice"
HOST=$(scutil --get LocalHostName).local
mkdir -p "$ROOT/data"

if curl -fsS -m 2 http://127.0.0.1:1234/v1/models | grep -q '"qwen/qwen4-35b-a3b"'; then
  echo "LM Studio: qwen/qwen4-35b-a3b loaded"
elif [[ -x $HOME/.lmstudio/bin/lms ]] && curl -fsS -m 2 http://127.0.0.1:1234/v1/models >/dev/null 2>&1; then
  "$HOME/.lmstudio/bin/lms" load qwen/qwen4-35b-a3b -c 131072 --parallel 2 --speculative-draft-mtp -y >/dev/null
  echo "LM Studio: loaded qwen/qwen4-35b-a3b (GGUF Q4_K_M, 128K context, 2 parallel, MTP drafting)"
else
  echo "LM Studio: start the server and load qwen/qwen4-35b-a3b (Developer tab, Serve on Local Network on)" >&2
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

for url in "http://$HOST:1234/v1/models" "http://$HOST:8090/health" "http://$HOST:8091/health"; do
  if curl -fsS -m 2 "$url" >/dev/null; then echo "reachable: $url"; else echo "NOT reachable: $url" >&2; fi
done
