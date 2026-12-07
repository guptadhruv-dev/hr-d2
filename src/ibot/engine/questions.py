from __future__ import annotations

import tomllib
from collections.abc import Iterable
from pathlib import Path

from ibot.models import Question, QuestionKind

BANK_FOCI = ("behavioural", "motivation", "warmup")


class QuestionBankError(ValueError):
    pass


class QuestionBank:
    def __init__(self, questions: Iterable[Question]) -> None:
        self._questions: dict[str, Question] = {}
        for q in questions:
            if q.id in self._questions:
                raise QuestionBankError(f"duplicate question id {q.id!r}")
            self._questions[q.id] = q

    @classmethod
    def load(cls, directory: Path) -> QuestionBank:
        files = sorted(directory.glob("*.toml"))
        if not files:
            raise QuestionBankError(f"no question files in {directory}")
        return cls(q for f in files for q in _load_file(f))

    def by_focus(self, focus: str) -> list[Question]:
        return [q for q in self._questions.values() if q.focus == focus]


def _load_file(path: Path) -> list[Question]:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise QuestionBankError(f"{path.name}: {e}") from None
    focus = data.get("focus")
    if focus not in BANK_FOCI:
        raise QuestionBankError(f"{path.name}: focus must be one of {BANK_FOCI}, got {focus!r}")
    kind = QuestionKind.WARMUP if focus == "warmup" else QuestionKind.MAIN
    out = []
    for i, item in enumerate(data.get("questions", [])):
        qid, text = item.get("id"), item.get("text")
        if not (isinstance(qid, str) and qid and isinstance(text, str) and text.strip()):
            raise QuestionBankError(f"{path.name}: question #{i + 1} needs a non-empty id and text")
        if extra := set(item) - {"id", "text"}:
            raise QuestionBankError(
                f"{path.name}: question {qid!r} has unknown keys {sorted(extra)}"
            )
        out.append(Question(id=qid, text=" ".join(text.split()), focus=focus, kind=kind))
    return out
