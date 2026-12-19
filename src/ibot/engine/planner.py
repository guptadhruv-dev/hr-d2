from __future__ import annotations

import random

from ibot.config import InterviewSettings
from ibot.engine.lines import CANDIDATE_PROMPT
from ibot.engine.questions import QuestionBank
from ibot.models import Plan, Question, QuestionKind

CANDIDATE_QUESTION = Question(
    id="candidate", text=CANDIDATE_PROMPT, focus="candidate", kind=QuestionKind.CANDIDATE
)


def build_plan(
    bank: QuestionBank,
    settings: InterviewSettings,
    rng: random.Random,
    tailored: tuple[str, ...] = (),
) -> Plan:
    n = settings.question_count
    match settings.focus:
        case "motivation":
            mains = _sample(bank.by_focus("motivation"), n, rng)
            if len(mains) < n:
                mains += _sample(bank.by_focus("behavioural"), n - len(mains), rng)
        case "mixed":
            n_motivation = max(1, n // 3) if n > 1 else 0
            mains = _sample(bank.by_focus("motivation"), n_motivation, rng)
            mains += _sample(bank.by_focus("behavioural"), n - len(mains), rng)
        case _:
            mains = _sample(bank.by_focus("behavioural"), n, rng)

    if tailored:
        own = [
            Question(id=f"resume-{i + 1}", text=text, focus="resume")
            for i, text in enumerate(tailored)
        ]
        keep = 0 if settings.focus == "resume" else max(0, n - max(1, n // 2))
        mains = [q for q in mains if q.focus == "motivation"][:keep] or mains[:keep]
        mains += own[: n - len(mains)]
        if len(mains) < n:
            used = {q.id for q in mains}
            spare = [q for q in bank.by_focus("behavioural") if q.id not in used]
            mains += _sample(spare, n - len(mains), rng)

    questions: list[Question] = []
    if settings.warmup and (warmups := bank.by_focus("warmup")):
        questions.append(rng.choice(warmups))
    questions += mains
    if settings.candidate_questions:
        questions.append(CANDIDATE_QUESTION)
    return Plan(tuple(_with_role(q, role_phrase(settings.role)) for q in questions))


_ROLE_NOUNS = ("role", "position", "job", "internship", "apprenticeship", "placement")


def role_phrase(role: str) -> str:
    words = [w if w.isupper() and len(w) > 1 else w.lower() for w in role.split()]
    if not words:
        return "this role"
    text = " ".join(words)
    return f"this {text}" if words[-1] in _ROLE_NOUNS else f"this {text} role"


def _sample(pool: list[Question], k: int, rng: random.Random) -> list[Question]:
    return rng.sample(pool, min(k, len(pool)))


def _with_role(q: Question, role: str) -> Question:
    if "{role}" not in q.text:
        return q
    return Question(id=q.id, text=q.text.replace("{role}", role), focus=q.focus, kind=q.kind)
