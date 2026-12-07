from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from statistics import fmean

from ibot.analytics.metrics import AnswerMetrics, answer_metrics
from ibot.config import MetricsConfig
from ibot.models import AnswerLabel, QuestionKind, Transcript

MAX_POINTS = 4


@dataclass(frozen=True, slots=True)
class TurnReport:
    question_id: str
    prompt: str
    is_followup: bool
    answer_text: str | None
    label: AnswerLabel | None
    metrics: AnswerMetrics | None


@dataclass(frozen=True, slots=True)
class Report:
    session_id: str
    questions_asked: int
    questions_answered: int
    avg_answer_s: float | None
    avg_thinking_s: float | None
    avg_wpm: float | None
    fillers_per_min: float | None
    top_filler: str | None
    headline: str
    strengths: tuple[str, ...]
    improvements: tuple[str, ...]
    turns: tuple[TurnReport, ...]
    coaching_strengths: tuple[str, ...] = ()
    coaching_improvements: tuple[str, ...] = ()


def build_report(transcript: Transcript, cfg: MetricsConfig) -> Report:
    scored = [t for t in transcript.turns if t.question.kind is QuestionKind.MAIN]
    turn_reports = tuple(
        TurnReport(
            question_id=t.question.id,
            prompt=t.prompt,
            is_followup=t.is_followup,
            answer_text=t.answer.text if t.answer else None,
            label=t.label,
            metrics=answer_metrics(t.answer, cfg.filler_words) if t.answer else None,
        )
        for t in transcript.turns
    )
    scored_reports = [
        r
        for t, r in zip(transcript.turns, turn_reports, strict=True)
        if t.question.kind is QuestionKind.MAIN
    ]
    firsts = [r.metrics for r in scored_reports if r.metrics and not r.is_followup]
    spoken = [r.metrics for r in scored_reports if r.metrics]

    asked = len({t.question.id for t in scored})
    answered = len({r.question_id for r in scored_reports if r.metrics and not r.is_followup})
    avg_len = fmean(m.duration_s for m in firsts) if firsts else None
    avg_think = fmean(m.thinking_s for m in firsts) if firsts else None
    total_s = sum(m.duration_s for m in spoken)
    rated = [m for m in spoken if m.wpm is not None]
    avg_wpm = (
        sum(m.word_count for m in rated) / sum(m.duration_s for m in rated) * 60 if rated else None
    )
    fillers = Counter[str]()
    for m in spoken:
        fillers.update(dict(m.fillers))
    fpm = sum(fillers.values()) / total_s * 60 if total_s >= 10 else None
    top_filler = fillers.most_common(1)[0][0] if fillers else None
    labels = Counter(r.label for r in scored_reports if r.label and not r.is_followup)

    strengths, improvements = _feedback(
        cfg, answered, avg_len, avg_think, avg_wpm, fpm, top_filler, labels
    )
    return Report(
        session_id=transcript.session_id,
        questions_asked=asked,
        questions_answered=answered,
        avg_answer_s=avg_len,
        avg_thinking_s=avg_think,
        avg_wpm=avg_wpm,
        fillers_per_min=fpm,
        top_filler=top_filler,
        headline=_headline(asked, answered, avg_len, avg_wpm),
        strengths=strengths,
        improvements=tuple(improvements[:MAX_POINTS]),
        turns=turn_reports,
    )


def _headline(asked: int, answered: int, avg_len: float | None, wpm: float | None) -> str:
    if not answered or avg_len is None:
        return "We didn't get to any answers this time. Try again whenever you're ready."
    s = f"You answered {answered} of {asked} questions, averaging {avg_len:.0f} seconds per answer"
    return s + (f" at {wpm:.0f} words per minute." if wpm else ".")


def _feedback(
    cfg: MetricsConfig,
    answered: int,
    avg_len: float | None,
    avg_think: float | None,
    wpm: float | None,
    fpm: float | None,
    top_filler: str | None,
    labels: Counter[AnswerLabel | None],
) -> tuple[tuple[str, ...], list[str]]:
    strengths: list[str] = []
    improve: list[str] = []
    if not answered:
        return (), []
    lo, hi = cfg.target_answer_s
    judged = sum(labels.values())

    if labels[AnswerLabel.NO_EXAMPLE]:
        improve.append(
            "Some answers stayed general. Anchor every answer in one specific situation you "
            "were actually in."
        )
    if labels[AnswerLabel.ACTION_VAGUE]:
        improve.append(
            'You often said "we". The interviewer is hiring you, so say what you personally did.'
        )
    if labels[AnswerLabel.RESULT_MISSING] >= max(1, judged // 2):
        improve.append(
            "Your answers often stopped before the outcome. End each story with the result, "
            "ideally with a number or a concrete change."
        )
    if judged and labels[AnswerLabel.GOOD] * 2 >= judged:
        strengths.append("Most of your answers gave a specific example and said how it turned out.")

    if avg_len is not None:
        if avg_len < lo:
            improve.append(
                f"Your answers were short ({avg_len:.0f} s on average). "
                f"Aim for {lo:.0f}–{hi:.0f} s: "
                "set up the situation, say what you did, and finish with the result."
            )
        elif avg_len > hi:
            improve.append(
                f"Your answers ran long ({avg_len:.0f} s on average). Lead with your main point, "
                "then give the one example that supports it best."
            )
        else:
            strengths.append(f"Your answers were a good length ({avg_len:.0f} s on average).")

    if wpm is not None:
        if wpm > cfg.fast_wpm:
            improve.append(
                f"You spoke quickly ({wpm:.0f} words per minute). Slow down a little and pause "
                "between ideas."
            )
        elif wpm < cfg.slow_wpm:
            improve.append(
                f"Your pace was slow ({wpm:.0f} words per minute). Practise your key stories "
                "aloud so they come out more fluently."
            )
        else:
            strengths.append(f"Your speaking pace was comfortable ({wpm:.0f} words per minute).")

    if fpm is not None:
        if fpm > cfg.max_fillers_per_min and top_filler:
            improve.append(
                f'You used {fpm:.1f} filler words per minute, mostly "{top_filler}". '
                "Replace them with a short silent pause."
            )
        else:
            strengths.append("You used very few filler words.")

    if avg_think is not None and avg_think > cfg.long_thinking_s:
        improve.append(
            f"You took {avg_think:.0f} s on average before starting. A short pause is fine; an "
            'opener like "One example that comes to mind is…" buys you time.'
        )
    return tuple(strengths), improve
