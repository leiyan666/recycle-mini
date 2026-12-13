"""Calibrated, serialized antenna feedback in SDK [right, left] order."""
from collections.abc import Callable
from dataclasses import dataclass
import json
from math import isfinite, pi
from pathlib import Path
from threading import Event, Lock

from config import ANTENNA_CHANNEL_BY_SIGN

RIGHT, LEFT = 0, 1
SIDES = {"right": RIGHT, "left": LEFT}
FEEDBACK_SIGN = {"correct": "green-check", "incorrect": "red-cross"}
FEEDBACK_CHANNEL = {outcome: ANTENNA_CHANNEL_BY_SIGN[sign]
                    for outcome, sign in FEEDBACK_SIGN.items()}
TRANSITION_SECONDS = 0.8
LONG_LOWER_SECONDS = 2.5
HOLD_SECONDS = 2.0
PROBE_HOLD_SECONDS = 1.0
MAX_OFFSET = 0.12
MAX_PROBE_OFFSET = 0.035
NEUTRAL_TOLERANCE = 0.02


def validate_pose(angles) -> tuple[float, float]:
    if (not isinstance(angles, (list, tuple)) or len(angles) != 2
            or any(type(angle) not in (int, float) or not isfinite(angle)
                   or abs(angle) > pi for angle in angles)):
        raise ValueError("Expected two finite antenna angles [right, left] in radians.")
    return tuple(angles)


@dataclass(frozen=True)
class MotionProfile:
    neutral: tuple[float, float]
    correct: tuple[float, float]
    incorrect: tuple[float, float]
    long_travel: bool = False


def load_motion(path: Path) -> MotionProfile:
    data = json.loads(path.read_text())
    neutral, correct, incorrect = (validate_pose(data[key])
                                  for key in ("neutral", "correct", "incorrect"))
    long_travel = data.get("long_travel", False)
    if type(long_travel) is not bool:
        raise ValueError("long_travel must be true or false.")
    for key, target in (("correct", correct), ("incorrect", incorrect)):
        channel = FEEDBACK_CHANNEL[key]
        side = SIDES[channel]
        if target[1 - side] != neutral[1 - side]:
            raise ValueError(f"{key} may only move the {FEEDBACK_SIGN[key]} "
                             f"(SDK {channel} channel).")
        offset = abs(target[side] - neutral[side])
        if offset == 0 or (offset > MAX_OFFSET and not long_travel):
            raise ValueError(f"{key} requires a nonzero angle within 0.12 radians "
                             "or a long_travel profile.")
    return MotionProfile(neutral, correct, incorrect, long_travel)


class AntennaSDK:
    """Use SDK motion methods on the app-owned WebSocket connection.

    The full SDK constructor configures robot-wide settings and media. These
    SDK 1.14 methods only require the client. Connection ownership stays with
    the existing hardware context.
    """

    def __init__(self, client):
        self.client = client

    def get_current_joint_positions(self):
        return self.client.get_current_joints()

    def get_present_antenna_joint_positions(self):
        from reachy_mini import ReachyMini

        return ReachyMini.get_present_antenna_joint_positions(self)

    def goto_target(self, **kwargs):
        from reachy_mini import ReachyMini

        return ReachyMini.goto_target(self, **kwargs)


class AntennaMotion:
    def __init__(self, mini, profile: MotionProfile | None = None):
        self.mini = mini
        self.profile = profile
        self._lock = Lock()

    def positions(self) -> tuple[float, float]:
        return validate_pose(self.mini.get_present_antenna_joint_positions())

    def _goto(self, target: tuple[float, float], duration: float = TRANSITION_SECONDS) -> None:
        # The SDK defaults body_yaw to 0.0. Explicit None preserves current yaw.
        self.mini.goto_target(antennas=list(target), duration=duration,
                              method="minjerk", body_yaw=None)

    def _cycle(self, target, neutral, cancelled: Event,
               during_hold: Callable[[], None] | None = None, *,
               hold_seconds: float | None = None,
               lower_duration: float = TRANSITION_SECONDS) -> str:
        if cancelled.is_set():
            return "cancelled"
        self._goto(target)
        remaining_hold = HOLD_SECONDS if hold_seconds is None else hold_seconds
        if during_hold:
            remaining_hold /= 2
            if cancelled.wait(remaining_hold):
                return "cancelled"
            try:
                during_hold()
            except Exception:
                if not cancelled.is_set():
                    self._goto(neutral, lower_duration)
                raise
        if cancelled.wait(remaining_hold):
            return "cancelled"
        self._goto(neutral, lower_duration)
        return "completed"

    def feedback_correct(self, cancelled: Event | None = None) -> str:
        return self._feedback("correct", cancelled or Event())

    def feedback_incorrect(self, cancelled: Event | None = None) -> str:
        return self._feedback("incorrect", cancelled or Event())

    def _feedback(self, outcome: str, cancelled: Event) -> str:
        if self.profile is None:
            raise ValueError("A calibrated motion profile is required.")
        if not self._lock.acquire(blocking=False):
            return "busy"
        try:
            if cancelled.is_set():
                return "cancelled"
            neutral = self.profile.neutral
            if any(abs(actual - expected) > NEUTRAL_TOLERANCE
                   for actual, expected in zip(self.positions(), neutral)):
                raise RuntimeError("Antennas are outside the calibrated neutral tolerance.")
            lower_duration = LONG_LOWER_SECONDS if self.profile.long_travel else TRANSITION_SECONDS
            return self._cycle(getattr(self.profile, outcome), neutral, cancelled,
                               lower_duration=lower_duration)
        finally:
            self._lock.release()

    def reset_antennas(self, cancelled: Event | None = None) -> str:
        if self.profile is None:
            raise ValueError("A calibrated motion profile is required.")
        if not self._lock.acquire(blocking=False):
            return "busy"
        try:
            if cancelled and cancelled.is_set():
                return "cancelled"
            neutral = self.profile.neutral
            positions = self.positions()
            for channel, position, down, correct, incorrect in zip(
                    ("right", "left"), positions, neutral, self.profile.correct,
                    self.profile.incorrect, strict=True):
                lower = min(down, correct, incorrect) - NEUTRAL_TOLERANCE
                upper = max(down, correct, incorrect) + NEUTRAL_TOLERANCE
                if not lower <= position <= upper:
                    raise RuntimeError(
                        f"SDK {channel} is {position:+.3f} rad, outside the calibrated "
                        f"range [{lower:+.3f}, {upper:+.3f}] rad. "
                        f"Measured SDK [right, left]: {list(positions)}. "
                        f"Lowered target: {list(neutral)}."
                    )
            duration = LONG_LOWER_SECONDS if self.profile.long_travel else TRANSITION_SECONDS
            if cancelled and cancelled.is_set():
                return "cancelled"
            self._goto(neutral, duration)
            return "completed"
        finally:
            self._lock.release()

    def probe_antenna(self, side: str, offset: float, cancelled: Event | None = None, *,
                      report: Callable[[str], None] | None = None) -> str:
        return self._test_offset(side, offset, MAX_PROBE_OFFSET, PROBE_HOLD_SECONDS,
                                 cancelled, report)

    def test_sign(self, sign: str, offset: float, cancelled: Event | None = None, *,
                  report: Callable[[str], None] | None = None) -> str:
        return self._test_offset(ANTENNA_CHANNEL_BY_SIGN[sign], offset, MAX_OFFSET,
                                 HOLD_SECONDS, cancelled, report)

    def _test_offset(self, side: str, offset: float, max_offset: float, hold_seconds: float,
                     cancelled: Event | None, report: Callable[[str], None] | None) -> str:
        if not isfinite(offset) or not 0 < abs(offset) <= max_offset:
            raise ValueError(f"Supply a signed nonzero offset up to {max_offset:g} radians.")
        index = SIDES[side]
        if not self._lock.acquire(blocking=False):
            return "busy"
        try:
            neutral = self.positions()
            target = list(neutral)
            target[index] += offset
            target = validate_pose(target)
            during_hold = None
            if report:
                report(f"Probe target [right, left] rad: {list(target)}")

                def during_hold():
                    actual = self.positions()
                    delta = [round(end - start, 5) for start, end in zip(neutral, actual)]
                    report(f"Measured during hold [right, left] rad: {list(actual)}")
                    report(f"Measured change from neutral [right, left] rad: {delta}")

            return self._cycle(target, neutral, cancelled or Event(), during_hold,
                               hold_seconds=hold_seconds)
        finally:
            self._lock.release()
