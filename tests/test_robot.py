import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, call, patch

from robot.antennas import AntennaMotion, AntennaSDK, MotionProfile, load_motion
from robot.hardware import Robot
from robot.voice import recognized_command


class RobotTests(unittest.TestCase):
    def test_motion_profile_rejects_wrong_side_and_excessive_offset(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        file = directory / "motion.json"
        profile = {"neutral": [0.1, -0.2], "correct": [0.14, -0.2],
                   "incorrect": [0.1, -0.24]}
        file.write_text(json.dumps(profile))
        self.assertEqual(load_motion(file).correct, (0.14, -0.2))
        for invalid in ([0.1, -0.24], [0.3, -0.2]):
            profile["correct"] = invalid
            file.write_text(json.dumps(profile))
            with self.assertRaises(ValueError):
                load_motion(file)

    def test_feedback_moves_only_its_side_and_returns_to_neutral(self):
        mini = Mock()
        profile = MotionProfile((0.1, -0.2), (0.14, -0.2), (0.1, -0.24))
        mini.get_present_antenna_joint_positions.return_value = list(profile.neutral)
        motion = AntennaMotion(mini, profile)
        for callback, target in ((motion.feedback_correct, profile.correct),
                                 (motion.feedback_incorrect, profile.incorrect)):
            mini.reset_mock()
            token = Mock(spec=Event)
            token.is_set.return_value = False
            token.wait.return_value = False
            self.assertEqual(callback(token), "completed")
            mini.get_present_antenna_joint_positions.assert_called_once()
            self.assertEqual(mini.goto_target.call_args_list, [
                call(antennas=list(target), duration=0.8, method="minjerk", body_yaw=None),
                call(antennas=list(profile.neutral), duration=0.8, method="minjerk", body_yaw=None),
            ])
            token.wait.assert_called_once_with(2.0)

    def test_cancelled_feedback_blocks_overlap_and_allows_explicit_reset(self):
        mini = Mock()
        profile = MotionProfile((0.0, 0.0), (0.04, 0.0), (0.0, -0.04))
        mini.get_present_antenna_joint_positions.return_value = [0.0, 0.0]
        motion = AntennaMotion(mini, profile)
        cancelled = Event()

        def on_move(**kwargs):
            self.assertEqual(motion.feedback_incorrect(), "busy")
            self.assertEqual(motion.reset_antennas(), "busy")
            cancelled.set()

        mini.goto_target.side_effect = on_move
        self.assertEqual(motion.feedback_correct(cancelled), "cancelled")
        self.assertEqual(mini.goto_target.call_count, 1)
        mini.goto_target.side_effect = None
        mini.get_present_antenna_joint_positions.return_value = [0.04, 0.0]
        with self.assertRaisesRegex(RuntimeError, "neutral tolerance"):
            motion.feedback_incorrect()
        self.assertEqual(motion.reset_antennas(), "completed")
        self.assertEqual(mini.goto_target.call_args.kwargs["antennas"], [0.0, 0.0])

    def test_probe_reads_neutral_and_only_offsets_selected_side(self):
        mini = Mock()
        mini.get_present_antenna_joint_positions.return_value = [0.1, -0.2]
        motion = AntennaMotion(mini)
        with patch("robot.antennas.PROBE_HOLD_SECONDS", 0):
            self.assertEqual(motion.probe_antenna("right", -0.025), "completed")
        first, second = mini.goto_target.call_args_list
        self.assertAlmostEqual(first.kwargs["antennas"][0], 0.075)
        self.assertEqual(first.kwargs["antennas"][1], -0.2)
        self.assertEqual(second.kwargs["antennas"], [0.1, -0.2])
        with self.assertRaises(ValueError):
            motion.probe_antenna("left", 0.1)

    def test_existing_client_uses_installed_sdk_goto_request(self):
        client = Mock()
        client.get_current_joints.return_value = ([0] * 7, [0.1, -0.2])
        mini = AntennaSDK(client)
        self.assertEqual(mini.get_present_antenna_joint_positions(), [0.1, -0.2])
        mini.goto_target(antennas=[0.1, -0.24], duration=0.8, method="minjerk", body_yaw=None)
        request = client.send_task_request.call_args.args[0]
        self.assertEqual(request.antennas, [0.1, -0.24])
        self.assertIsNone(request.head)
        self.assertIsNone(request.body_yaw)

    def test_local_tts_and_stop_remote_playback(self):
        robot = Robot(Mock(), "example", speech=True, motion=None)
        cancelled = Event()
        requests = self.enterContext(patch("requests.post"))
        cleanup = self.enterContext(patch("requests.delete"))

        def post(url, **options):
            if url.endswith("/sounds/upload"):
                audio = options["files"]["file"][1]
                self.assertEqual(audio.read(4), b"RIFF")
            if url.endswith("/play_sound"):
                cancelled.set()
            return Mock()

        requests.side_effect = post
        self.assertEqual(robot.say("Ready to sort.", cancelled), "cancelled")
        self.assertEqual([call.args[0].split("/")[-1] for call in requests.call_args_list],
                         ["upload", "play_sound", "stop_sound"])
        cleanup.assert_called_once()

    def test_voice_accepts_only_confident_exact_commands(self):
        for text, confidence, expected in (
                ("ready", 0.95, "ready"), ("repeat", 0.95, "repeat"),
                ("ready", 0.4, None), ("start", 0.99, None), ("ready now", 0.99, None)):
            with self.subTest(text=text, confidence=confidence):
                result = json.dumps({"text": text, "result": [{"word": text, "conf": confidence}]})
                self.assertEqual(recognized_command(result), expected)

    def test_probe_reports_measured_displacement_during_hold(self):
        mini = Mock()
        mini.get_present_antenna_joint_positions.side_effect = [[0.1, -0.2], [0.1, -0.18]]
        report = Mock()
        motion = AntennaMotion(mini)
        with patch("robot.antennas.PROBE_HOLD_SECONDS", 0):
            self.assertEqual(motion.probe_antenna("left", 0.025, report=report), "completed")
        report.assert_any_call("Measured change from neutral [right, left] rad: [0.0, 0.02]")
        self.assertEqual(mini.goto_target.call_args.kwargs["antennas"], [0.1, -0.2])

    def test_exercise_offsets_sign_channel_and_returns_to_measured_pose(self):
        mini = Mock()
        mini.get_present_antenna_joint_positions.return_value = [0.1, -0.2]
        token = Mock(spec=Event)
        token.is_set.return_value = False
        token.wait.return_value = False
        motion = AntennaMotion(mini)
        self.assertEqual(motion.test_sign("green-check", 0.12, token), "completed")
        self.assertEqual(motion.test_sign("red-cross", -0.12, token), "completed")
        expected = [[0.22, -0.2], [0.1, -0.2], [0.1, -0.32], [0.1, -0.2]]
        for command, pose in zip(mini.goto_target.call_args_list, expected, strict=True):
            for actual, target in zip(command.kwargs["antennas"], pose, strict=True):
                self.assertAlmostEqual(actual, target)
        self.assertEqual(token.wait.call_args_list, [call(2.0), call(2.0)])
        with self.assertRaises(ValueError):
            motion.test_sign("green-check", 0.5)

    def test_classroom_profile_uses_controller_angles_and_fast_raise(self):
        profile = load_motion(Path(__file__).resolve().parents[1] / "profiles/classroom-antennas.json")
        mini = Mock()
        mini.get_present_antenna_joint_positions.return_value = [-2.782641149224553, 2.794912995527638]
        motion = AntennaMotion(mini, profile)
        with patch("robot.antennas.HOLD_SECONDS", 0):
            self.assertEqual(motion.feedback_correct(), "completed")
            self.assertEqual(motion.feedback_incorrect(), "completed")
        moves = [entry.kwargs for entry in mini.goto_target.call_args_list]
        self.assertEqual([move["antennas"] for move in moves], [
            [-0.4, 2.793], [-2.793, 2.793], [-2.793, 0.4], [-2.793, 2.793],
        ])
        self.assertEqual([move["duration"] for move in moves], [0.8, 2.5, 0.8, 2.5])
        mini.get_present_antenna_joint_positions.return_value = [-2.793, 0.4]
        self.assertEqual(motion.reset_antennas(), "completed")

    def test_reset_reports_outside_channel_without_commanding_motion(self):
        mini = Mock()
        mini.get_present_antenna_joint_positions.return_value = [-2.793, 0.0]
        profile = MotionProfile((-2.793, 2.793), (-0.4, 2.793), (-2.793, 0.4), True)
        with self.assertRaisesRegex(RuntimeError, r"SDK left is \+0\.000 rad"):
            AntennaMotion(mini, profile).reset_antennas()
        mini.goto_target.assert_not_called()
