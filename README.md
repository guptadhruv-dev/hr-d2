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

- **LM Studio** with `qwen/qwen4-35b-a3b` loaded and the server on port 1234 ("Serve on Local Network" for the Pi).
- **hrd2-ears** (port 8090), a headless Parakeet Unified transcription server (Swift, `mac/hrd2-ears`).
- **hrd2-voice** (port 8091), the interviewer's voice: Qwen3-TTS 1.7B "Aiden" on MLX (`mac/hrd2-voice`, its own venv from `requirements.txt`). Without it the robot speaks with Kokoro.

```bash
mac/start.sh
.venv/bin/python -m ibot -v run --mac-local --windowed --body sim --questions 3 --role "nursing assistant"
```

Run it from Terminal.app (it needs microphone permission); add `> data/demo/demo.log 2>&1` (after `mkdir -p data/demo`) to keep a log. Space starts, q quits. The role can be any job in any field.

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
