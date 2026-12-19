import unittest

from helpers import CONFIG, GOOD_ANSWER, EngineDriver, settings

from ibot.analytics.report import build_report
from ibot.engine.machine import _MAX_RELISTENS
from ibot.messages import (
    BuildReport,
    DecideFollowUp,
    FollowUpDecided,
    Gesture,
    Listen,
    NoResponse,
    OperatorAction,
    OperatorCommand,
    Phase,
    PlanReady,
    ReportReady,
    Say,
    SessionRequested,
    SetExpression,
    ShowMood,
    SpeechFinished,
    StopListening,
    StopSpeaking,
    UserTurnEnded,
)
from ibot.models import Answer, AnswerLabel, CandidateProfile, Plan, QuestionKind


def answer(text: str = GOOD_ANSWER) -> UserTurnEnded:
    return UserTurnEnded(Answer(text, thinking_s=1.0, duration_s=60.0))


class GreetingAndAsking(unittest.TestCase):
    def test_intro_then_first_question_then_listen(self) -> None:
        d = EngineDriver()
        d.start(warmup=True)
        self.assertIs(d.engine.phase, Phase.GREETING)
        self.assertIn("practice interview robot", d.said()[-1])
        d.finish_speech()
        self.assertIs(d.engine.phase, Phase.ASKING)
        d.finish_speech()
        self.assertIs(d.engine.phase, Phase.LISTENING)
        self.assertIsInstance(d.out[-1], Listen)

    def test_resume_text_triggers_reading_line(self) -> None:
        d = EngineDriver()
        msgs = d.send(SessionRequested("s1", settings(), CandidateProfile(resume_text="x")))
        self.assertTrue(any(isinstance(m, Say) and "résumé" in m.text for m in msgs))

    def test_stale_and_foreign_events_are_ignored(self) -> None:
        d = EngineDriver()
        d.start()
        self.assertEqual(d.send(SpeechFinished("not-the-current-utterance")), [])
        self.assertEqual(d.send(PlanReady("other-session", Plan(()))), [])
        self.assertEqual(d.send(answer()), [])
        self.assertIs(d.engine.phase, Phase.GREETING)


class Turns(unittest.TestCase):
    def setUp(self) -> None:
        self.d = EngineDriver()
        self.d.start(warmup=False, question_count=2, followups_per_question=1)
        self.d.finish_speech()
        self.d.finish_speech()

    def test_mood_shows_before_the_reaction(self) -> None:
        req = next(m for m in self.d.send(answer()) if isinstance(m, DecideFollowUp))
        self.d.finish_speech()
        out = self.d.send(
            FollowUpDecided(
                req.request_id,
                AnswerLabel.NO_EXAMPLE,
                "Can you give a real example?",
                reaction="That sounds general.",
                mood="skeptical",
            )
        )
        kinds = [type(m) for m in out]
        self.assertIn(ShowMood, kinds)
        self.assertEqual(next(m for m in out if isinstance(m, ShowMood)).name, "skeptical")
        self.assertLess(kinds.index(ShowMood), kinds.index(Say))

    def test_answer_starts_thinking_silently(self) -> None:
        msgs = self.d.send(answer())
        kinds = [type(m) for m in msgs]
        self.assertNotIn(Say, kinds)
        self.assertIn(Gesture, kinds)
        self.assertIn(DecideFollowUp, kinds)
        self.assertTrue(any(isinstance(m, SetExpression) and m.name == "thinking" for m in msgs))

    def test_waits_for_the_decision(self) -> None:
        msgs = self.d.send(answer())
        req = next(m for m in msgs if isinstance(m, DecideFollowUp))
        self.assertIs(self.d.engine.phase, Phase.ACKNOWLEDGING)
        self.d.decide(req.request_id, "And what was the outcome?")
        self.assertIs(self.d.engine.phase, Phase.ASKING)
        self.assertEqual(self.d.said()[-1], "And what was the outcome?")

    def test_followup_budget_is_respected(self) -> None:
        req = next(m for m in self.d.send(answer()) if isinstance(m, DecideFollowUp))
        self.assertTrue(req.allow_followup)
        self.d.finish_speech()
        self.d.decide(req.request_id, "Can you tell me more about that?")
        self.d.finish_speech()
        req2 = next(m for m in self.d.send(answer()) if isinstance(m, DecideFollowUp))
        self.assertFalse(req2.allow_followup)
        self.d.finish_speech()
        self.assertIs(self.d.engine.phase, Phase.ACKNOWLEDGING)
        self.d.decide(req2.request_id)
        self.assertIs(self.d.engine.phase, Phase.ASKING)

    def test_reaction_is_spoken_before_followup_and_next_question(self) -> None:
        req = next(m for m in self.d.send(answer()) if isinstance(m, DecideFollowUp))
        self.d.finish_speech()
        self.d.decide(
            req.request_id,
            "What changed after that?",
            reaction="Rewriting the deploy script yourself is concrete.",
        )
        self.assertEqual(
            self.d.said()[-2:],
            ["Rewriting the deploy script yourself is concrete.", "What changed after that?"],
        )
        self.d.finish_speech()
        req2 = next(m for m in self.d.send(answer()) if isinstance(m, DecideFollowUp))
        self.d.finish_speech()
        self.d.decide(req2.request_id, reaction="So the failures dropped by eighty percent.")
        said = self.d.said()
        self.assertIn("So the failures dropped by eighty percent.", said)
        self.assertNotIn(said[-1], ("Next question.", "Let's move on.", "Here's another one."))

    def test_relisten_clarifies_then_listens_again_for_same_question(self) -> None:
        req = next(m for m in self.d.send(answer()) if isinstance(m, DecideFollowUp))
        turns = len(self.d.engine.transcript().turns)
        self.d.finish_speech()
        self.d.send(
            FollowUpDecided(
                req.request_id,
                AnswerLabel.TOO_SHORT,
                reaction="I mean any time a plan fell apart. Whenever you're ready.",
                relisten=True,
            )
        )
        self.assertEqual(
            self.d.said()[-1], "I mean any time a plan fell apart. Whenever you're ready."
        )
        self.assertEqual(len(self.d.engine.transcript().turns), turns - 1)
        out = self.d.finish_speech()
        self.assertIs(self.d.engine.phase, Phase.LISTENING)
        self.assertTrue(any(isinstance(m, Listen) for m in out))
        req2 = next(m for m in self.d.send(answer()) if isinstance(m, DecideFollowUp))
        self.assertEqual(req2.question, req.question)
        self.assertEqual(req2.prompt, req.prompt)

    def test_history_and_recent_lines_reach_the_brain(self) -> None:
        req = next(m for m in self.d.send(answer()) if isinstance(m, DecideFollowUp))
        self.d.finish_speech()
        self.d.decide(req.request_id, "What changed after that?", reaction="That's concrete.")
        self.d.finish_speech()
        req2 = next(m for m in self.d.send(answer()) if isinstance(m, DecideFollowUp))
        self.assertEqual(len(req2.history), 1)
        self.assertEqual(req2.history[0][0], req.prompt)
        self.assertEqual(req2.recent_lines, ("That's concrete.",))

    def test_without_reaction_a_canned_ack_prefaces_the_next_question(self) -> None:
        self.d.send(answer())
        req = next(m for m in self.d.out if isinstance(m, DecideFollowUp))
        self.d.finish_speech()
        before = len(self.d.said())
        self.d.decide(req.request_id)
        said = self.d.said()[before:]
        self.assertIn(len(said), (2, 3))
        self.assertIn(said[0], ("Okay, thanks.", "Alright, thank you.", "Okay, got it."))
        self.assertTrue(said[-1].endswith((".", "?")))

    def test_late_decision_for_old_request_is_ignored(self) -> None:
        req = next(m for m in self.d.send(answer()) if isinstance(m, DecideFollowUp))
        self.d.send(OperatorCommand(OperatorAction.SKIP))
        phase = self.d.engine.phase
        self.d.decide(req.request_id, "And what was the outcome?")
        self.assertIs(self.d.engine.phase, phase)
        self.assertNotEqual(self.d.said()[-1], "And what was the outcome?")

    def test_spoken_repeat_request_repeats_the_question(self) -> None:
        question = self.d.said()[-1]
        self.d.send(answer("Sorry, could you repeat the question?"))
        self.assertIs(self.d.engine.phase, Phase.ASKING)
        self.assertEqual(self.d.said()[-1], question)
        self.assertEqual(self.d.engine.transcript().turns, ())

    def test_silence_nudges_once_then_moves_on(self) -> None:
        self.d.send(NoResponse())
        self.assertIs(self.d.engine.phase, Phase.ASKING)
        self.d.finish_speech()
        self.assertIs(self.d.engine.phase, Phase.LISTENING)
        self.d.send(NoResponse())
        turns = self.d.engine.transcript().turns
        self.assertEqual(len(turns), 1)
        self.assertIsNone(turns[0].answer)


class Operator(unittest.TestCase):
    def setUp(self) -> None:
        self.d = EngineDriver()
        self.d.start(warmup=False, question_count=2)
        self.d.finish_speech()
        self.d.finish_speech()

    def test_pause_and_resume_reasks(self) -> None:
        question = self.d.said()[-1]
        msgs = self.d.send(OperatorCommand(OperatorAction.PAUSE))
        self.assertTrue(any(isinstance(m, StopListening) for m in msgs))
        self.assertIs(self.d.engine.phase, Phase.PAUSED)
        self.d.send(OperatorCommand(OperatorAction.RESUME))
        self.assertIs(self.d.engine.phase, Phase.ASKING)
        self.assertEqual(self.d.said()[-1], question)

    def test_end_closes_and_builds_report(self) -> None:
        msgs = self.d.send(OperatorCommand(OperatorAction.END))
        self.assertTrue(any(isinstance(m, StopSpeaking) for m in msgs))
        self.assertIs(self.d.engine.phase, Phase.CLOSING)
        self.assertTrue(any(isinstance(m, BuildReport) for m in msgs))

    def test_reset_returns_to_idle(self) -> None:
        self.d.send(OperatorCommand(OperatorAction.RESET))
        self.assertIs(self.d.engine.phase, Phase.IDLE)
        self.assertIsNone(self.d.engine.transcript())

    def test_commands_in_wrong_phase_do_nothing(self) -> None:
        self.assertEqual(self.d.send(OperatorCommand(OperatorAction.RESUME)), [])


class Closing(unittest.TestCase):
    def test_full_interview_reaches_done(self) -> None:
        d = EngineDriver()
        d.start(warmup=True, question_count=1, candidate_questions=True, followups_per_question=0)
        d.finish_speech()
        kinds = []
        while d.engine.phase is not Phase.CLOSING:
            d.finish_speech()
            msgs = d.send(answer())
            for m in msgs:
                if isinstance(m, DecideFollowUp):
                    d.decide(m.request_id)
            kinds.append(d.engine.transcript().turns[-1].question.kind)
            d.finish_speech()
        self.assertEqual(kinds, [QuestionKind.WARMUP, QuestionKind.MAIN, QuestionKind.CANDIDATE])
        build = d.last(BuildReport)
        d.finish_speech()
        self.assertIs(d.engine.phase, Phase.CLOSING)
        d.send(ReportReady("s1", build_report(build.transcript, CONFIG.metrics)))
        self.assertIs(d.engine.phase, Phase.DONE)

    def _at_candidate_question(self) -> EngineDriver:
        d = EngineDriver()
        d.start(warmup=False, question_count=1, candidate_questions=True, followups_per_question=0)
        d.finish_speech()
        d.finish_speech()
        req = next(m for m in d.send(answer()) if isinstance(m, DecideFollowUp))
        d.decide(req.request_id)
        d.finish_speech()
        self.assertIs(d.engine.phase, Phase.LISTENING)
        self.assertEqual(d.said()[-1], "Before we wrap up, do you have any questions for me?")
        return d

    def _candidate_says(self, d: EngineDriver, reaction: str, relisten: bool) -> None:
        req = next(m for m in d.send(answer("How are you?")) if isinstance(m, DecideFollowUp))
        d.send(
            FollowUpDecided(req.request_id, AnswerLabel.GOOD, reaction=reaction, relisten=relisten)
        )

    def test_candidate_question_is_answered_then_robot_listens_again(self) -> None:
        d = self._at_candidate_question()
        reply = "I'm doing well, thanks for asking. Anything else you'd like to ask me?"
        self._candidate_says(d, reply, relisten=True)
        self.assertEqual(d.said()[-1], reply)
        d.finish_speech()
        self.assertIs(d.engine.phase, Phase.LISTENING)
        self._candidate_says(d, "Thanks, it was good talking with you.", relisten=False)
        self.assertIs(d.engine.phase, Phase.CLOSING)
        self.assertIn("Thanks, it was good talking with you.", d.said())
        kinds = [t.question.kind for t in d.engine.transcript().turns]
        self.assertEqual(kinds.count(QuestionKind.CANDIDATE), 2)

    def test_candidate_questions_stop_after_the_cap_without_a_dangling_question(self) -> None:
        d = self._at_candidate_question()
        reply = "Good question. Anything else you'd like to ask me?"
        for _ in range(_MAX_RELISTENS):
            self._candidate_says(d, reply, relisten=True)
            d.finish_speech()
        self._candidate_says(d, reply, relisten=True)
        self.assertIs(d.engine.phase, Phase.CLOSING)
        self.assertIn("Good question.", d.said())
        self.assertFalse(any(line.endswith("?") for line in d.said()[-2:]))

    def test_report_waits_for_outstanding_verdict(self) -> None:
        d = EngineDriver()
        d.start(warmup=False, question_count=1, candidate_questions=False, followups_per_question=0)
        d.finish_speech()
        d.finish_speech()
        req = next(m for m in d.send(answer()) if isinstance(m, DecideFollowUp))
        d.finish_speech()
        self.assertIs(d.engine.phase, Phase.ACKNOWLEDGING)
        self.assertFalse(any(isinstance(m, BuildReport) for m in d.out))
        msgs = d.decide(req.request_id)
        self.assertIs(d.engine.phase, Phase.CLOSING)
        build = next(m for m in msgs if isinstance(m, BuildReport))
        self.assertIsNotNone(build.transcript.turns[0].label)

    def test_new_session_after_done(self) -> None:
        d = EngineDriver()
        d.start(warmup=False, question_count=1, candidate_questions=False)
        d.send(OperatorCommand(OperatorAction.END))
        d.finish_speech()
        d.send(ReportReady("s1", build_report(d.last(BuildReport).transcript, CONFIG.metrics)))
        self.assertIs(d.engine.phase, Phase.DONE)
        d.start()
        self.assertIs(d.engine.phase, Phase.GREETING)
        self.assertEqual(d.engine.transcript().turns, ())


if __name__ == "__main__":
    unittest.main()
