import random
import tempfile
import unittest
from pathlib import Path

from helpers import BANK, GOOD_ANSWER, settings

from ibot.engine.followups import is_repeat_request, judge_answer
from ibot.engine.lines import all_lines
from ibot.engine.planner import build_plan
from ibot.engine.questions import QuestionBank, QuestionBankError
from ibot.models import AnswerLabel, QuestionKind


def plan(seed: int = 0, **changes: object):
    return build_plan(BANK, settings(**changes), random.Random(seed))


class PlannerTest(unittest.TestCase):
    def test_shape(self) -> None:
        p = plan(question_count=4, warmup=True, candidate_questions=True)
        kinds = [q.kind for q in p.questions]
        self.assertEqual(kinds[0], QuestionKind.WARMUP)
        self.assertEqual(kinds[-1], QuestionKind.CANDIDATE)
        self.assertEqual(p.main_count, 4)
        self.assertEqual(len({q.id for q in p.questions}), len(p.questions))

    def test_mixed_starts_with_motivation(self) -> None:
        p = plan(question_count=3, focus="mixed", warmup=False, candidate_questions=False)
        self.assertEqual(
            [q.focus for q in p.questions], ["motivation", "behavioural", "behavioural"]
        )

    def test_deterministic_for_seed(self) -> None:
        self.assertEqual(plan(seed=5), plan(seed=5))

    def test_role_substitution(self) -> None:
        p = plan(focus="motivation", role="data analyst intern", question_count=5)
        texts = " ".join(q.text for q in p.questions)
        self.assertNotIn("{role}", texts)
        self.assertIn("this data analyst intern position", texts)

    def test_bank_rejects_duplicates_and_bad_focus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            q = '[[questions]]\nid = "a"\ntext = "Q?"\n'
            (d / "a.toml").write_text('focus = "behavioural"\n' + q)
            (d / "b.toml").write_text('focus = "behavioural"\n' + q)
            with self.assertRaisesRegex(QuestionBankError, "duplicate"):
                QuestionBank.load(d)
            (d / "b.toml").write_text('focus = "astrology"\n')
            with self.assertRaisesRegex(QuestionBankError, "focus"):
                QuestionBank.load(d)


class RulesTest(unittest.TestCase):
    def judge(self, text: str) -> AnswerLabel:
        return judge_answer(text, too_short_words=25)

    def test_labels(self) -> None:
        self.assertIs(self.judge("I led it."), AnswerLabel.TOO_SHORT)
        self.assertIs(self.judge(GOOD_ANSWER), AnswerLabel.GOOD)
        general = (
            "Good communication is important in any team because people need to understand "
            "the goals and the deadlines, and everyone should feel comfortable raising "
            "problems early before they become serious issues for the project overall."
        )
        self.assertIs(self.judge(general), AnswerLabel.NO_EXAMPLE)
        vague = (
            "In our capstone we had a tight deadline, so we split the work, we met every "
            "week, we reviewed each other's code and we presented to the class at the end "
            "of the semester, which we all agreed went really well for us."
        )
        self.assertIs(self.judge(vague), AnswerLabel.ACTION_VAGUE)
        no_result = (
            "When I worked at the campus library I noticed the checkout queue was very long "
            "at lunch, so I suggested a second desk and I trained two new student workers "
            "to staff it during the busiest hours of the week."
        )
        self.assertIs(self.judge(no_result), AnswerLabel.RESULT_MISSING)

    def test_repeat_requests(self) -> None:
        self.assertTrue(is_repeat_request("Sorry, could you repeat the question?"))
        self.assertTrue(is_repeat_request("Can you say that again?"))
        self.assertFalse(is_repeat_request(GOOD_ANSWER))
        self.assertFalse(
            is_repeat_request(
                "I had to repeat the experiment three times before the results finally "
                "made sense to my advisor and me."
            )
        )

    def test_line_ids_are_unique(self) -> None:
        ids = [line.id for line in all_lines()]
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()
