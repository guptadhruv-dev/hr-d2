# Interview robot

A tabletop mock-interview robot for students preparing for job interviews.

## Run it on a laptop (no robot, no models)

Requires Python 3.11+. The core has no third-party dependencies.

```bash
PYTHONPATH=src python3 -m ibot sim
```

Robot's lines print in the terminal and you type your answers. An empty line counts as
staying silent. `/repeat /skip /pause /resume /end /reset` act as the hidden operator
buttons. Options: `--questions 3 --focus behavioural --tone formal --followups 0
--role "data analyst intern" --seed 1 --no-save`. Sessions are saved as JSON under
`data/sessions/` (text and metrics only).

```bash
PYTHONPATH=src python3 -m ibot lines   # every fixed line with its id (for pre-synthesis)
```

## Run with the real stack on a Mac

```bash
brew install uv
uv venv --python 3.11 .venv && uv pip install --python .venv -e ".[robot,dev]"
.venv/bin/python tools/fetch_models.py --group mac
.venv/bin/python tools/fetch_pdfjs.py
```

Mac services the robot uses (all stay on the Mac; `mac/start.sh` starts and checks them):

- **oMLX** (menu-bar app) serving `Qwen4-35B-A3B-oQ4e-mtp` on `0.0.0.0:11435` with an API key. Copy `.env.example` to `.env` and set `OMLX_API_KEY` (`OMLX_BASE_URL` and `OMLX_MODEL` override `config/`). `tools/check_omlx.py` checks the key, the model, streaming, the prefix cache and both reasoning settings.
- **hrd2-ears** (port 8090), a headless Parakeet Unified transcription server (Swift, `mac/hrd2-ears`).
- **hrd2-voice** (port 8091), the interviewer's voice: Qwen3-TTS 1.7B "Aiden" on MLX (`mac/hrd2-voice`, its own venv from `requirements.txt`). Without it the robot speaks with Kokoro.

```bash
mac/start.sh
.venv/bin/python -m ibot -v run --mac-local --windowed --body sim --auto-start --questions 3 --role "nursing assistant"
```

Run it from Terminal.app (it needs microphone permission); add `> data/demo/demo.log 2>&1` (after `mkdir -p data/demo`) to keep a log. `--auto-start` begins the first interview at once; start the next ones from the companion page (the robot has no keyboard, so the face only points to the phone). The role can be any job in any field. During the interview you can steer it by voice: ask to end it ("I want to end this interview"), or ask for different questions ("ask me DSA questions", "can we just chat", "back to the normal questions"). Questions you ask for replace the remaining planned ones; technical and casual turns are not scored, but the written feedback covers them. Each listening turn ends after 9 minutes at most (`speech.max_turn_s`), so oMLX never sits idle long enough to unload the model mid-interview.

Open the companion at `http://localhost:8000` on the Mac. Use it to import a PDF into the editable résumé field, choose follow-ups per question (off, 1 or 2), **Strictness** (gentle, balanced or tough) and **Enable reasoning** (off = the model answers without thinking; on = low-effort thinking), choose the answer pause length, or turn off automatic continuation and tap **Continue** after each answer. Using a phone as the microphone on the robot hotspot requires HTTPS: `deploy/deploy.sh USER@HOST --https`, then install the printed `HR-D2-Root-CA.cer` on the phone.

## Tests

```bash
.venv/bin/python -m pytest -q
.venv/bin/python tools/face_demo.py --shots /tmp/face --scale 2   # PNG of every face scene and mood
```

## Layout

```
config/default.toml     every setting (local overrides: config/local.toml, git-ignored)
content/questions/      question bank (TOML)
src/ibot/
  engine/               pure interview state machine, planner, lines, rule-based follow-ups
  analytics/            deterministic metrics and the feedback report
  bus.py, messages.py   typed asyncio event bus and the events/commands on it
  services.py, app.py   bus adapters and the composition root
  store.py              session storage (transcript + report JSON)
  sim/                  console and scripted backends (no hardware)
tests/
```

Also: `speech/` (mic, turn-taking, Parakeet, voices), `brain/` (LLM clients and prompts),
`face/`, `body/`, `api/`, `npu/` (RKLLM server for the Pi), `deploy/` (Pi scripts), `mac/`
(Mac helper servers), `tools/` (checks and the loopback test).
