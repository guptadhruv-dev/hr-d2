import tempfile
import unittest
from pathlib import Path

from helpers import CONFIG, settings

from ibot.analytics.metrics import answer_metrics
from ibot.analytics.report import build_report
from ibot.models import (
    Answer,
    AnswerLabel,
    CandidateProfile,
    Question,
    QuestionKind,
    Transcript,
    Turn,
)
from ibot.store import SessionStore

FILLERS = CONFIG.metrics.filler_words
MAIN = Question("q1", "Tell me about a challenge.", "behavioural")
WARMUP = Question("w", "Tell me about yourself.", "warmup", QuestionKind.WARMUP)


def transcript(*turns: Turn) -> Transcript:
    return Transcript("t1", settings(), CandidateProfile(), turns)


def words(n: int, extra: str = "") -> str:
    return " ".join(["word"] * n) + extra


class MetricsTest(unittest.TestCase):
    def test_fillers_are_whole_words(self) -> None:
        m = answer_metrics(Answer("Um, the umbrella, uh, you, know, was humming", 0, 10), FILLERS)
        self.assertEqual(dict(m.fillers), {"um": 1, "uh": 1, "you know": 1})

    def test_rates(self) -> None:
        m = answer_metrics(Answer(words(150), 0, 60), FILLERS)
        self.assertAlmostEqual(m.wpm, 150)
        self.assertIsNone(answer_metrics(Answer("hi", 0, 1), FILLERS).wpm)


class ReportTest(unittest.TestCase):
    def test_no_answers(self) -> None:
        r = build_report(transcript(Turn(MAIN, MAIN.text, False, None)), CONFIG.metrics)
        self.assertEqual(r.questions_answered, 0)
        self.assertIn("didn't get to any answers", r.headline)
        self.assertEqual(r.improvements, ())

    def test_warmup_is_not_scored(self) -> None:
        r = build_report(
            transcript(
                Turn(WARMUP, WARMUP.text, False, Answer(words(10, " um um um um"), 0, 5)),
                Turn(MAIN, MAIN.text, False, Answer(words(200), 2, 90), AnswerLabel.GOOD),
            ),
            CONFIG.metrics,
        )
        self.assertEqual(r.questions_asked, 1)
        self.assertAlmostEqual(r.avg_answer_s, 90)
        self.assertEqual(r.fillers_per_min, 0)
        self.assertTrue(any("good length" in s for s in r.strengths))

    def test_direct_points_for_long_fast_filler_heavy_answers(self) -> None:
        text = words(600, " um" * 20)
        r = build_report(
            transcript(
                Turn(MAIN, MAIN.text, False, Answer(text, 8, 180), AnswerLabel.RESULT_MISSING)
            ),
            CONFIG.metrics,
        )
        joined = " ".join(r.improvements)
        for expected in ("outcome", "ran long", "quickly", '"um"'):
            self.assertIn(expected, joined)
        self.assertLessEqual(len(r.improvements), 4)

    def test_followup_answers_excluded_from_length(self) -> None:
        r = build_report(
            transcript(
                Turn(MAIN, MAIN.text, False, Answer(words(200), 1, 80)),
                Turn(MAIN, "And the outcome?", True, Answer(words(20), 1, 10)),
            ),
            CONFIG.metrics,
        )
        self.assertAlmostEqual(r.avg_answer_s, 80)
        self.assertEqual(r.questions_answered, 1)


class StoreTest(unittest.TestCase):
    def test_save_load_delete(self) -> None:
        t = transcript(Turn(MAIN, MAIN.text, False, Answer("I did it.", 1, 5)))
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            store.save(t, build_report(t, CONFIG.metrics))
            self.assertEqual(store.session_ids(), ["t1"])
            data = store.load("t1")
            self.assertEqual(data["transcript"]["turns"][0]["answer"]["text"], "I did it.")
            self.assertTrue(store.delete("t1"))
            self.assertEqual(store.session_ids(), [])

    def test_rejects_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            SessionStore(Path(tmp)).delete("../../etc")


if __name__ == "__main__":
    unittest.main()
