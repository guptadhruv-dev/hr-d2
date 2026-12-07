import unittest

from ibot.speech.turns import TurnDetector, TurnState, TurnTiming

TIMING = TurnTiming(end_of_turn_s=1.6, no_speech_timeout_s=10.0, max_answer_s=60.0)
FRAME = 0.032


def run(detector: TurnDetector, start: float, end: float, speech: bool) -> float:
    t = start
    while t < end and detector.state not in (TurnState.ENDED, TurnState.NO_RESPONSE):
        t += FRAME
        detector.update(t, speech, FRAME)
    return t


class TurnDetectorTest(unittest.TestCase):
    def test_no_response_after_timeout(self) -> None:
        d = TurnDetector(TIMING)
        run(d, 0, 11, False)
        self.assertIs(d.state, TurnState.NO_RESPONSE)

    def test_ends_after_silence(self) -> None:
        d = TurnDetector(TIMING)
        run(d, 0, 2, False)
        run(d, 2, 6, True)
        self.assertIs(d.state, TurnState.SPEAKING)
        t = run(d, 6, 10, False)
        self.assertIs(d.state, TurnState.ENDED)
        self.assertAlmostEqual(t - 6, 1.6, delta=0.1)
        self.assertAlmostEqual(d.speech_start, 2.0, delta=0.1)

    def test_thinking_pause_mid_answer_does_not_end_turn(self) -> None:
        d = TurnDetector(TIMING)
        run(d, 0, 3, True)
        run(d, 3, 4.4, False)
        self.assertIs(d.state, TurnState.SPEAKING)
        run(d, 4.4, 6, True)
        self.assertIs(d.state, TurnState.SPEAKING)

    def test_cough_does_not_start_turn(self) -> None:
        d = TurnDetector(TIMING)
        run(d, 0, 0.1, True)
        run(d, 0.1, 2, False)
        self.assertIs(d.state, TurnState.WAITING)

    def test_max_answer_length(self) -> None:
        d = TurnDetector(TIMING)
        run(d, 0, 70, True)
        self.assertIs(d.state, TurnState.ENDED)


if __name__ == "__main__":
    unittest.main()
