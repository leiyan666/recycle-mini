import unittest

from game.controller import Game, State
from game.rules import ORDER, Label


class GameTests(unittest.TestCase):
    def setUp(self):
        self.messages = []
        self.events = []
        self.feedback = []
        self.game = Game(self.messages.append,
                         lambda name, **fields: self.events.append((name, fields)),
                         self.feedback.append, participants=3)
        self.game.start()

    def show(self, label):
        self.game.ready()
        self.game.result(label, source="mock")

    def test_perfect_run_and_exact_states(self):
        for label in ORDER:
            self.show(label)
        expected = [State.INTRO]
        for _ in ORDER:
            expected += [State.PROMPT, State.WAIT_FOR_OBJECT, State.CLASSIFY,
                         State.FEEDBACK, State.SORT, State.NEXT]
        expected += [State.END]
        self.assertEqual([fields["state"] for event, fields in self.events if event == "state"],
                         expected)
        self.assertEqual(self.game.score, 4)
        self.assertIn("Round 4. Player 1", " ".join(self.messages))
        self.assertEqual(self.events[-1], ("complete", {"score": 4, "victory": True}))

    def test_wrong_then_correct_retry_does_not_score(self):
        self.show(Label.TISSUE)
        self.assertIn("Try once more", self.messages[-1])
        self.show(Label.BOTTLE)
        first = self.game.rounds[0]
        self.assertEqual((first.first, first.retry), (Label.TISSUE, Label.BOTTLE))
        self.assertEqual(self.feedback, [False, True])
        self.assertEqual(self.game.score, 0)
        for label in ORDER[1:]:
            self.show(label)
        self.assertEqual(self.events[-1], ("complete", {"score": 3, "victory": True}))

    def test_failed_retry_reveals_and_advances(self):
        self.show(Label.TISSUE)
        self.show(Label.LEAVES)
        self.assertEqual(self.game.index, 1)
        self.assertIn("A clean, empty plastic bottle goes in", " ".join(self.messages))
        for _ in ORDER[1:]:
            self.game.skip()
        self.assertEqual(self.events[-1], ("complete", {"score": 0, "victory": False}))

    def test_uncertainty_and_timeout_trigger_labeled_fallback(self):
        self.show(Label.UNCERTAIN)
        self.game.timeout()
        self.assertIsNone(self.game.current.first)
        self.assertFalse(self.feedback)
        with self.assertRaisesRegex(ValueError, "manual classification"):
            self.game.ready()
        self.game.result(Label.BOTTLE, source="manual")
        self.assertEqual(self.game.score, 1)
        self.assertIn("manual", [f["source"] for e, f in self.events if e == "prediction"])

    def test_uncertainty_in_retry_preserves_first_attempt(self):
        self.show(Label.TISSUE)
        self.show(Label.UNCERTAIN)
        self.show(Label.BOTTLE)
        self.assertEqual(self.game.rounds[0].first, Label.TISSUE)
        self.assertEqual(self.game.rounds[0].retry, Label.BOTTLE)
        self.assertEqual(self.game.score, 0)

    def test_pause_during_classification_resume_abort_reset(self):
        self.game.ready()
        self.game.pause()
        self.assertEqual(self.game.state, State.PAUSED)
        with self.assertRaises(ValueError):
            self.game.result(Label.BOTTLE, source="mock")
        self.game.resume()
        self.assertEqual(self.game.state, State.WAIT_FOR_OBJECT)
        self.game.abort()
        with self.assertRaises(ValueError):
            self.game.ready()
        self.game.reset()
        self.assertFalse(self.game.rounds)
        self.game.start()
        self.assertEqual(self.game.index, 0)
