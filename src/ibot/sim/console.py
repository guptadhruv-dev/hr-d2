from __future__ import annotations

import asyncio
import sys
import threading
from collections import deque
from typing import TextIO

from ibot.analytics.report import Report
from ibot.bus import Bus
from ibot.messages import (
    Gesture,
    Listen,
    NoResponse,
    OperatorAction,
    OperatorCommand,
    Say,
    SpeechFinished,
    SpeechStarted,
    StopListening,
    UserTurnEnded,
)
from ibot.sim.scripted import simulated_answer

HELP = (
    "Type your answer and press Enter. An empty line = staying silent.\n"
    "Operator commands: /repeat /skip /pause /resume /end /reset /help"
)


class ConsoleVoice:
    def __init__(self, bus: Bus, out: TextIO = sys.stdout) -> None:
        self._bus = bus
        self._out = out
        bus.subscribe(Say, self._on_say, name="console-voice")
        bus.subscribe(Gesture, self._on_gesture, name="console-body")

    def _on_say(self, say: Say) -> None:
        self._bus.publish(SpeechStarted(say.utterance_id))
        print(f"\n  HR-D2 ▸ {say.text}", file=self._out, flush=True)
        self._bus.publish(SpeechFinished(say.utterance_id))

    def _on_gesture(self, g: Gesture) -> None:
        print(f"         [{g.name}]", file=self._out, flush=True)


class ConsoleEars:
    def __init__(self, bus: Bus, inp: TextIO | None = None, out: TextIO | None = None) -> None:
        self._bus = bus
        self._in = inp or sys.stdin
        self._out = out or sys.stdout
        self._listening = False
        self._pending: deque[str] = deque()
        self._answered = False
        self._loop = asyncio.get_running_loop()
        bus.subscribe(Listen, self._on_listen, name="console-ears")
        bus.subscribe(StopListening, self._on_stop, name="console-ears-stop")
        threading.Thread(target=self._read_lines, name="stdin", daemon=True).start()

    def _on_listen(self, _: Listen) -> None:
        self._listening = True
        self._answered = False
        print("  You  ▸ ", end="", file=self._out, flush=True)
        self._pump()

    def _on_stop(self, _: StopListening) -> None:
        self._listening = False

    def _read_lines(self) -> None:
        for line in self._in:
            self._loop.call_soon_threadsafe(self._on_line, line.rstrip("\n"))
        self._loop.call_soon_threadsafe(self._on_line, "/end")

    def _on_line(self, line: str) -> None:
        self._pending.append(line.strip())
        self._pump()

    def _pump(self) -> None:
        while self._pending and not self._answered:
            head = self._pending[0]
            if head.startswith("/"):
                self._pending.popleft()
                self._command(head[1:].lower())
            elif self._listening:
                self._pending.popleft()
                self._listening = False
                self._answered = True
                if head:
                    print(head if not self._in.isatty() else "", file=self._out)
                    self._bus.publish(UserTurnEnded(simulated_answer(head)))
                else:
                    self._bus.publish(NoResponse())
            else:
                return

    def _command(self, name: str) -> None:
        if name == "help":
            print(HELP, file=self._out)
            return
        try:
            action = OperatorAction(name)
        except ValueError:
            print(f"  unknown command /{name}; /help for the list", file=self._out)
            return
        if action is not OperatorAction.RESUME:
            self._listening = False
        self._bus.publish(OperatorCommand(action))


def format_report(report: Report) -> str:
    lines = ["", "═" * 72, "  FEEDBACK", "═" * 72, f"  {report.headline}", ""]
    if report.strengths:
        lines.append("  What went well")
        lines += [f"    + {s}" for s in report.strengths]
        lines.append("")
    if report.improvements:
        lines.append("  What to work on")
        lines += [f"    → {s}" for s in report.improvements]
        lines.append("")
    stats = [
        ("Average answer", report.avg_answer_s, "{:.0f} s"),
        ("Thinking time", report.avg_thinking_s, "{:.1f} s"),
        ("Pace", report.avg_wpm, "{:.0f} wpm"),
        ("Filler words", report.fillers_per_min, "{:.1f} / min"),
    ]
    lines += [f"  {name:<16}{fmt.format(v)}" for name, v, fmt in stats if v is not None]
    lines.append("═" * 72)
    return "\n".join(lines)
