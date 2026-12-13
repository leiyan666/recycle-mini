from concurrent.futures import ThreadPoolExecutor
from threading import Event
import json
import unittest
from unittest.mock import patch

import numpy as np

from game.controller import State
from game.rules import ORDER, Label
from main import Console
from vision.classifier import RealClassifier


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.pool = self.enterContext(ThreadPoolExecutor(max_workers=1))

    def console(self, classifier):
        console = Console(self.pool, lambda e, **f: self.events.append((e, f)),
                          None, classifier, 4, ORDER, False)
        console.dispatch("start")
        return console

    def test_failed_inference_is_uncertain_without_scoring(self):
        class BrokenClassifier:
            def classify(self, cancelled):
                raise OSError("camera dropped")

        console = self.console(BrokenClassifier())
        console.dispatch("ready")
        console.jobs[0][1].result(timeout=2)
        console.tick()
        self.assertEqual(console.game.state, State.WAIT_FOR_OBJECT)
        self.assertIsNone(console.game.current.first)
        self.assertTrue(any(e == "prediction" and f["reason"] == "OSError"
                            for e, f in self.events))
        console.dispatch("manual bottle")
        self.assertEqual(console.game.score, 1)

    def test_abort_cancels_in_progress_camera_job(self):
        started = Event()

        class WaitingClassifier:
            def classify(self, cancelled):
                started.set()
                if not cancelled.wait(2):
                    raise AssertionError("Abort failed to signal cancellation")
                return None

        console = self.console(WaitingClassifier())
        console.dispatch("ready")
        self.assertTrue(started.wait(2))
        console.dispatch("abort")
        console.jobs[0][1].result(timeout=2)
        console.tick()
        self.assertEqual(console.game.state, State.ABORTED)
        self.assertFalse(any(e == "prediction" for e, _ in self.events))

    def test_four_rounds_through_vlm_backend(self):
        camera = np.zeros((80, 96, 3), dtype=np.uint8)
        console = self.console(RealClassifier(lambda: camera))
        replies = [
            {"object": "", "category": "uncertain", "status": "empty"},
            {"object": "facial tissue", "category": "trash", "status": "clear"},
            *({"object": name, "category": category, "status": "clear"} for name, category in (
                ("water bottle", "containers_recycling"), ("cardboard", "paper_recycling"),
                ("vegetable leaves", "compost"), ("facial tissue", "trash"),
            )),
        ]
        wire_replies = [
            json.dumps({"done": True, "message": {"content": json.dumps(payload)}}).encode()
            for payload in replies
        ]
        with patch("vision.classifier.request_model", side_effect=wire_replies):
            for _ in replies:
                console.dispatch("ready")
                console.jobs[0][1].result(timeout=2)
                console.tick()
        self.assertEqual(console.game.state, State.END)
        self.assertEqual(console.game.score, 3)
        self.assertEqual(console.game.rounds[0].first, Label.TISSUE)
        self.assertEqual(console.game.rounds[0].retry, Label.BOTTLE)

    def test_vlm_explanations_and_single_retry_are_spoken(self):
        camera = np.zeros((80, 96, 3), dtype=np.uint8)
        console = self.console(RealClassifier(lambda: camera))
        console.dialogue_model = "local-vision"
        said = []
        console.game.say = said.append
        console.say = said.append

        def wire(**content):
            return json.dumps({"done": True, "message": {"content": json.dumps(content)}}).encode()

        retry = "Try again. Show something for metal, glass, plastic, and cartons recycling."
        wrong = "Facial tissue is hygiene waste, so it goes in trash and this round asks for recycling."
        correct = "That bottle is rigid plastic, which can be processed into new material."
        with (
            patch("vision.classifier.request_model", side_effect=[
                wire(object="facial tissue", category="trash", status="clear"),
                wire(object="water bottle", category="containers_recycling", status="clear"),
            ]),
            patch("vision.dialogue.request_model", side_effect=[
                wire(explanation=wrong, invitation=retry),
                wire(explanation=correct, invitation=""),
            ]) as dialogue,
        ):
            console.dispatch("ready")
            console.jobs[0][1].result(timeout=2)
            console.tick()
            self.assertEqual(console.game.current.first, Label.TISSUE)
            console.dispatch("repeat")
            console.dispatch("ready")
            console.jobs[0][1].result(timeout=2)
            console.tick()
        self.assertIn(wrong, said)
        self.assertEqual(said.count(retry), 2)
        self.assertIn(correct, said)
        self.assertEqual(console.game.score, 0)
        self.assertEqual(console.game.index, 1)
        requests = [call.args[0]["messages"][0]["content"] for call in dialogue.call_args_list]
        self.assertIn("outcome is incorrect", requests[0])
        self.assertIn("outcome is correct", requests[1])
        self.assertIn("attempt 2", requests[1])

    def test_dialogue_failure_preserves_manual_classification_and_explanation(self):
        console = self.console(None)
        console.dialogue_model = "local-vision"
        said = []
        console.game.say = said.append
        console.say = said.append
        with patch("vision.dialogue.request_model", side_effect=TimeoutError):
            console.dispatch("manual bottle")
            console.jobs[0][1].result(timeout=2)
            console.tick()
        self.assertEqual(console.game.score, 1)
        self.assertIn("rigid plastic", " ".join(said))
        self.assertTrue(any(e == "feedback_dialogue" and f["source"] == "scripted"
                            for e, f in self.events))

    def test_camera_preview_saves_model_inputs_without_classifying(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        camera = np.zeros((80, 96, 3), dtype=np.uint8)
        console = self.console(RealClassifier(lambda: camera))
        with (
            TemporaryDirectory() as directory,
            patch("main.mkdtemp", return_value=directory),
            patch("vision.classifier.request_model") as request,
        ):
            console.dispatch("preview")
            console.jobs[0][1].result(timeout=2)
            console.tick()
            self.assertEqual(len(list(Path(directory).glob("*.png"))), 2)
            request.assert_not_called()
        self.assertEqual(console.game.state, State.WAIT_FOR_OBJECT)
        self.assertIsNone(console.game.current.first)

    def test_inspect_calls_model_with_exact_saved_images_without_scoring(self):
        from base64 import b64decode
        from pathlib import Path
        from tempfile import TemporaryDirectory

        camera = np.full((80, 96, 3), 180, dtype=np.uint8)
        console = self.console(RealClassifier(lambda: camera))
        response = json.dumps({"done": True, "message": {"content": json.dumps({
            "object": "plastic bottle", "category": "containers_recycling", "status": "clear",
        })}}).encode()
        with (
            TemporaryDirectory() as directory,
            patch("main.mkdtemp", return_value=directory),
            patch("vision.classifier.request_model", return_value=response) as request,
        ):
            console.dispatch("inspect")
            console.jobs[0][1].result(timeout=2)
            console.tick()
            images = request.call_args.args[0]["messages"][0]["images"]
            for index, image in enumerate(images, start=1):
                self.assertEqual((Path(directory) / f"frame-{index}.png").read_bytes(),
                                 b64decode(image))
        self.assertTrue(any(name == "inspect" and fields["label"] == Label.BOTTLE
                            for name, fields in self.events))
        self.assertIsNone(console.game.current.first)

    def test_semantic_item_scores_and_dialogue_names_actual_item(self):
        camera = np.zeros((80, 96, 3), dtype=np.uint8)
        console = self.console(RealClassifier(lambda: camera))
        console.dialogue_model = "local-vision"
        said = []
        console.game.say = said.append

        def wire(**content):
            return json.dumps({"done": True, "message": {"content": json.dumps(content)}}).encode()

        with (
            patch("vision.classifier.request_model", return_value=wire(
                object="aluminum can", category="containers_recycling", status="clear")),
            patch("vision.dialogue.request_model", return_value=wire(
                explanation="An aluminum can goes here because it is recyclable metal.",
                invitation="")) as dialogue,
        ):
            console.dispatch("ready")
            console.jobs[0][1].result(timeout=2)
            console.tick()
        prompt = dialogue.call_args.args[0]["messages"][0]["content"]
        self.assertIn("aluminum can", prompt)
        self.assertIn("one combined NYC stream", prompt)
        self.assertIn("affirming that the student's choice is correct", prompt)
        self.assertEqual(console.game.score, 1)
        self.assertIn("An aluminum can goes here because it is recyclable metal.", said)

    def test_armed_robot_feedback_through_game_attempts(self):
        self.check_robot_feedback(auto_gestures=False)

    def test_auto_gestures_through_game_attempts_without_arming(self):
        self.check_robot_feedback(auto_gestures=True)

    def check_robot_feedback(self, *, auto_gestures):
        from unittest.mock import Mock

        from robot.antennas import AntennaMotion, MotionProfile
        from robot.hardware import Robot
        from vision.classifier import MockClassifier

        mini = Mock()
        mini.get_present_antenna_joint_positions.return_value = [0.0, 0.0]
        profile = MotionProfile((0.0, 0.0), (0.04, 0.0), (0.0, -0.04))
        robot = Robot(Mock(), "mock-robot", speech=False, motion=AntennaMotion(mini, profile))
        classifier = MockClassifier([Label.TISSUE, Label.BOTTLE, Label.UNCERTAIN, Label.LEAVES])
        console = Console(self.pool, lambda e, **f: self.events.append((e, f)),
                          robot, classifier, 4, ORDER, False, auto_gestures=auto_gestures)
        console.dispatch("start")
        console.jobs[0][1].result(timeout=2)
        self.assertEqual(console.game.state, State.IDLE)
        console.tick()
        self.assertEqual(console.game.state, State.WAIT_FOR_OBJECT)

        def present():
            if not auto_gestures:
                console.dispatch("arm")
            console.dispatch("ready")
            while console.jobs:
                console.jobs[0][1].result(timeout=2)
                console.tick()

        with patch("robot.antennas.HOLD_SECONDS", 0):
            present()  # Wrong first attempt: red cross (SDK left).
            present()  # Correct retry: green check (SDK right), still zero points.
            self.assertEqual(console.game.score, 0)
            present()  # Uncertain classification, no movement.
            if not auto_gestures:
                console.dispatch("arm")
            console.dispatch("skip")  # Skip, no movement.
            present()  # Correct first answer: green check and one point.
        self.assertEqual(console.game.score, 1)
        self.assertEqual([entry.kwargs["antennas"] for entry in mini.goto_target.call_args_list], [
            [0.0, 0.0], [0.0, -0.04], [0.0, 0.0], [0.04, 0.0], [0.0, 0.0],
            [0.04, 0.0], [0.0, 0.0],
        ])
        gestures = [fields for event, fields in self.events if event == "gesture"]
        self.assertEqual([entry["correct"] for entry in gestures], [False, True, True])
        self.assertEqual([entry["sign"] for entry in gestures],
                         ["red-cross", "green-check", "green-check"])
        self.assertEqual([entry["sdk_channel"] for entry in gestures], ["left", "right", "right"])

    def test_game_waits_at_idle_if_starting_pose_fails(self):
        from unittest.mock import Mock

        robot = Mock()
        robot.motion.reset_antennas.side_effect = RuntimeError("outside envelope")
        console = Console(self.pool, lambda e, **f: self.events.append((e, f)),
                          robot, None, 4, ORDER, False)
        console.dispatch("start")
        with self.assertRaises(RuntimeError):
            console.jobs[0][1].result(timeout=2)
        console.tick()
        self.assertEqual(console.game.state, State.IDLE)
        robot.say.assert_not_called()
        self.assertIn(("initial_pose", {"result": "error", "error": "RuntimeError"}), self.events)

    def test_gloves_score_by_round_and_keep_existing_sign_and_retry_behavior(self):
        from unittest.mock import Mock

        from robot.antennas import AntennaMotion, MotionProfile
        from robot.hardware import Robot

        camera = np.zeros((80, 96, 3), dtype=np.uint8)
        profile = MotionProfile((0.0, 0.0), (0.04, 0.0), (0.0, -0.04))

        def wire(name, category, status="clear"):
            return json.dumps({"done": True, "message": {"content": json.dumps({
                "object": name, "category": category, "status": status,
            })}}).encode()

        for target, retry_name, retry_category in (
                (Label.TISSUE, None, None),
                (Label.BOTTLE, "aluminum can", "containers_recycling"),
                (Label.CARDBOARD, "clean paper", "paper_recycling"),
                (Label.LEAVES, "banana peel", "compost"),
        ):
            with self.subTest(round_target=target):
                events = []
                mini = Mock()
                mini.get_present_antenna_joint_positions.return_value = list(profile.neutral)
                robot = Robot(Mock(), "mock-robot", speech=False, motion=AntennaMotion(mini, profile))
                order = (target, *(label for label in ORDER if label != target))
                console = Console(self.pool, lambda event, **fields: events.append((event, fields)),
                                  robot, RealClassifier(lambda: camera), 4, order, False,
                                  dialogue_model="mock-vlm", auto_gestures=True)
                messages = []
                console.game.say = messages.append

                def drain():
                    while console.jobs:
                        console.jobs[0][1].result(timeout=2)
                        console.tick()

                replies = [wire("unclear white item", "uncertain", "ambiguous"),
                           wire("nitrile glove", "trash")]
                if retry_name:
                    replies.append(wire(retry_name, retry_category))
                with (
                    patch("vision.classifier.request_model", side_effect=replies),
                    patch("main.feedback_lines", return_value=None) as dialogue,
                    patch("robot.antennas.HOLD_SECONDS", 0),
                ):
                    console.dispatch("start")
                    drain()
                    console.dispatch("ready")
                    drain()
                    self.assertIsNone(console.game.current.first)
                    self.assertIn("show one prop clearly", messages[-1])
                    self.assertEqual(mini.goto_target.call_count, 1)  # Initial pose only.
                    console.dispatch("ready")
                    drain()
                    self.assertIn("nitrile glove", " ".join(messages))
                    self.assertEqual(dialogue.call_args.kwargs["observed_object"], "nitrile glove")
                    if retry_name:
                        self.assertIn("Try once more", messages[-1])
                        console.dispatch("ready")
                        drain()

                scoring = [fields for event, fields in events if event == "scoring"]
                gestures = [fields["sign"] for event, fields in events if event == "gesture"]
                if retry_name:
                    self.assertEqual(gestures, ["red-cross", "green-check"])
                    self.assertEqual([score["point_awarded"] for score in scoring], [False, False])
                    self.assertEqual(console.game.score, 0)
                else:
                    self.assertEqual(gestures, ["green-check"])
                    self.assertTrue(scoring[0]["point_awarded"])
                    self.assertEqual(console.game.score, 1)
                self.assertEqual(console.game.index, 1)

    def test_facilitator_reviews_before_feedback_and_can_override(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import Mock

        from vision.classifier import Prediction

        classifier = Mock()
        classifier.classify.return_value = Prediction(
            Label.TISSUE, reason="clear", observed_object="glove", category="trash")
        robot = Mock()
        robot.motion.reset_antennas.return_value = "completed"
        robot.gesture.return_value = "completed"
        robot.say.return_value = "spoken"
        console = Console(self.pool, lambda event, **fields: self.events.append((event, fields)),
                          robot, classifier, 4, ORDER, False, dialogue_model="local-vision",
                          auto_gestures=True, review_predictions=True)

        def drain():
            while console.jobs:
                console.jobs[0][1].result(timeout=2)
                console.tick()

        output = StringIO()
        with redirect_stdout(output), patch("main.feedback_lines", return_value=None) as draft:
            console.dispatch("start")
            drain()
            robot.say.reset_mock()
            console.dispatch("ready")
            drain()
            self.assertIn("VLM: glove → trash", output.getvalue())
            self.assertEqual(console.game.score, 0)
            self.assertIsNone(console.game.current.first)
            robot.gesture.assert_not_called()
            robot.say.assert_not_called()
            draft.assert_not_called()
            console.dispatch("manual containers_recycling aluminum can")
            drain()
        self.assertEqual(console.game.score, 1)
        draft.assert_called_once()
        self.assertEqual(draft.call_args.kwargs["observed_object"], "aluminum can")
        robot.gesture.assert_called_once()
        self.assertTrue(robot.gesture.call_args.args[0])
        reviews = [fields for event, fields in self.events if event == "vision_review"]
        self.assertEqual((reviews[0]["action"], reviews[0]["model_category"]), ("override", "trash"))
        predictions = [fields for event, fields in self.events if event == "prediction"]
        self.assertEqual((predictions[0]["source"], predictions[0]["category"]),
                         ("manual", "containers_recycling"))

    def test_facilitator_can_reject_then_accept_without_losing_first_attempt(self):
        from unittest.mock import Mock

        from vision.classifier import Prediction

        classifier = Mock()
        classifier.classify.return_value = Prediction(
            Label.BOTTLE, reason="clear", observed_object="water bottle",
            category="containers_recycling")
        console = Console(self.pool, lambda event, **fields: self.events.append((event, fields)),
                          None, classifier, 4, ORDER, False, review_predictions=True)
        console.dispatch("start")
        for decision in ("reject", ""):
            console.dispatch("ready")
            console.jobs[0][1].result(timeout=2)
            console.tick()
            self.assertIsNotNone(console.pending)
            console.dispatch(decision)
            self.assertIsNone(console.pending)
        self.assertEqual(console.game.score, 1)
        self.assertEqual(console.game.rounds[0].first, Label.BOTTLE)
        guesses = [fields for event, fields in self.events if event == "prediction"]
        self.assertEqual([guess["attempt"] for guess in guesses], [1, 1])

    def test_shortcuts_override_the_pending_model_result(self):
        from unittest.mock import Mock

        from vision.classifier import Prediction

        for shortcut, target, category, name in (
                ("b", Label.BOTTLE, "containers_recycling", "a plastic bottle"),
                ("c", Label.CARDBOARD, "paper_recycling", "cardboard"),
                ("g", Label.TISSUE, "trash", "a disposable glove"),
                ("l", Label.LEAVES, "compost", "a leaf"),
                ("v", Label.LEAVES, "compost", "a vegetable leaf"),
                ("t", Label.TISSUE, "trash", "a tissue"),
                ("p", Label.CARDBOARD, "paper_recycling", "paper"),
                ("m", Label.BOTTLE, "containers_recycling", "a milk carton"),
        ):
            with self.subTest(shortcut=shortcut):
                events = []
                classifier = Mock()
                classifier.classify.return_value = Prediction(Label.UNCERTAIN, reason="ambiguous")
                order = (target, *(label for label in ORDER if label != target))
                console = Console(self.pool, lambda event, **fields: events.append((event, fields)),
                                  None, classifier, 4, order, False, review_predictions=True)
                spoken = []
                console.game.say = spoken.append
                console.dispatch("start")
                console.dispatch("ready")
                console.jobs[0][1].result(timeout=2)
                console.tick()
                console.dispatch(shortcut)
                self.assertEqual(console.game.score, 1)
                self.assertIn(name, " ".join(spoken))
                prediction = next(fields for event, fields in events if event == "prediction")
                self.assertEqual((prediction["source"], prediction["category"]),
                                 ("manual", category))

    def test_robot_manual_input_runs_four_rounds_without_camera_or_ollama(self):
        from contextlib import nullcontext
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import main

        original_run = Console.run

        def run_game(console):
            self.assertIsNone(console.classifier)
            self.assertIsNone(console.dialogue_model)
            console.dispatch("start")
            for shortcut in ("m", "p", "v", "t"):
                console.dispatch(shortcut)
            self.assertEqual(console.game.state, State.END)
            self.assertEqual(console.game.score, 4)
            self.assertFalse(console.jobs)

        with (
            TemporaryDirectory() as directory,
            patch("main.sys.argv", ["main.py", "--mode", "robot", "--manual-input"]),
            patch("main.connect", return_value=nullcontext(object())),
            patch("main.Path", side_effect=lambda name: Path(directory) / name),
            patch.object(Console, original_run.__name__, run_game),
            patch("main.open_camera") as camera,
            patch("main.feedback_lines") as feedback,
        ):
            self.assertEqual(main.main(), 0)
            camera.assert_not_called()
            feedback.assert_not_called()
            log = next((Path(directory) / "logs").glob("*.jsonl"))
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertTrue(rows[0]["manual_input"])
            self.assertEqual([row["source"] for row in rows if row["event"] == "prediction"],
                             ["manual"] * 4)
