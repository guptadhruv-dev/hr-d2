import asyncio
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from helpers import BANK, CONFIG, GOOD_ANSWER

from ibot.app import Interviewer
from ibot.messages import DecideFollowUp, FollowUpDecided, OperatorAction, ShowMood
from ibot.models import AnswerLabel
from ibot.sim.scripted import InstantVoice, ScriptedEars
from ibot.store import SessionStore

SHORT = {"warmup": False, "candidate_questions": False}
FAST = replace(CONFIG, followups=replace(CONFIG.followups, timeout_s=0.3))


class SlowPolicy:
    async def decide(self, req: DecideFollowUp) -> FollowUpDecided:
        await asyncio.sleep(60)
        raise AssertionError("unreachable")


class ThoughtfulPolicy:
    async def decide(self, req: DecideFollowUp) -> FollowUpDecided:
        await asyncio.sleep(0.1)
        return FollowUpDecided(
            req.request_id, AnswerLabel.RESULT_MISSING, "And what was the outcome?"
        )


class EagerPolicy:
    async def decide(self, req: DecideFollowUp) -> FollowUpDecided:
        return FollowUpDecided(
            req.request_id,
            AnswerLabel.RESULT_MISSING,
            "And what was the outcome?",
            reaction="That leaves the result unclear.",
            mood="skeptical",
        )


class BrokenPolicy:
    async def decide(self, req: DecideFollowUp) -> FollowUpDecided:
        raise RuntimeError("model crashed")


class AppTest(unittest.IsolatedAsyncioTestCase):
    async def run_interview(self, script, settings=None, moods=None, **kwargs):
        app = Interviewer(FAST, bank=BANK, seed=3, **kwargs)
        if moods is not None:
            app.bus.subscribe(ShowMood, lambda m: moods.append(m.name))
        await app.start()
        voice = InstantVoice(app.bus)
        ScriptedEars(app.bus, script)
        try:
            report = await asyncio.wait_for(app.run_session(settings=settings), 5)
        finally:
            await app.stop()
        return report, voice, app

    async def test_practice_interview_with_followup_and_saved_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            report, voice, _app = await self.run_interview(
                ["Too short.", GOOD_ANSWER, GOOD_ANSWER],
                {**SHORT, "question_count": 2, "followups_per_question": 1},
                store=store,
            )
            self.assertEqual(len(store.session_ids()), 1)
        self.assertEqual(report.questions_asked, 2)
        self.assertEqual(report.questions_answered, 2)
        followup_said = any("more" in t or "detail" in t for t in voice.texts)
        self.assertTrue(followup_said, voice.texts)
        self.assertIn("nod", voice.gestures)
        labels = [t.label for t in report.turns]
        self.assertEqual(labels, [AnswerLabel.TOO_SHORT, AnswerLabel.GOOD, AnswerLabel.GOOD])

    async def test_slow_brain_times_out_and_interview_continues(self) -> None:
        with self.assertLogs("ibot.services", level="WARNING"):
            report, _, _ = await self.run_interview(
                [GOOD_ANSWER],
                {**SHORT, "question_count": 1},
                policy=SlowPolicy(),
            )
        self.assertEqual(report.questions_answered, 1)
        self.assertIsNone(report.turns[0].label)

    async def test_slow_but_timely_brain_thinks_silently(self) -> None:
        report, voice, _ = await self.run_interview(
            [GOOD_ANSWER, GOOD_ANSWER],
            {**SHORT, "question_count": 1, "followups_per_question": 1},
            policy=ThoughtfulPolicy(),
        )
        self.assertIn("And what was the outcome?", voice.texts)
        self.assertFalse(any("think" in t.lower() for t in voice.texts))
        self.assertEqual(report.questions_answered, 1)

    async def test_disallowed_followup_keeps_reaction_and_mood(self) -> None:
        moods: list[str] = []
        _, voice, _ = await self.run_interview(
            [GOOD_ANSWER],
            {**SHORT, "question_count": 1, "followups_per_question": 0},
            moods=moods,
            policy=EagerPolicy(),
        )
        self.assertIn("That leaves the result unclear.", voice.texts)
        self.assertNotIn("And what was the outcome?", voice.texts)
        self.assertEqual(moods, ["skeptical"])

    async def test_broken_brain_does_not_stop_interview(self) -> None:
        with self.assertLogs("ibot.services", level="ERROR"):
            report, _, _ = await self.run_interview(
                [GOOD_ANSWER, GOOD_ANSWER],
                {**SHORT, "question_count": 2},
                policy=BrokenPolicy(),
            )
        self.assertEqual(report.questions_answered, 2)

    async def test_operator_end_mid_interview(self) -> None:
        report, voice, _ = await self.run_interview(
            [GOOD_ANSWER, OperatorAction.END], {**SHORT, "question_count": 3}
        )
        self.assertEqual(report.questions_answered, 1)
        self.assertTrue(any("end of the interview" in t for t in voice.texts))

    async def test_reset_returns_none(self) -> None:
        report, _, _ = await self.run_interview([OperatorAction.RESET], SHORT)
        self.assertIsNone(report)


if __name__ == "__main__":
    unittest.main()
