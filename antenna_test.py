"""Inspect or exercise one Reachy Mini antenna trajectory."""
import argparse
from pathlib import Path
import sys

from config import HOST
from robot.antennas import (
    AntennaMotion, AntennaSDK, FEEDBACK_CHANNEL, FEEDBACK_SIGN, MAX_OFFSET, MAX_PROBE_OFFSET, load_motion,
)
from robot.hardware import connect


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=HOST)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("positions", help="Read current [right, left] angles without moving.")
    probe = modes.add_parser("probe", help="Try one small signed calibration offset.")
    probe.add_argument("side", choices=["left", "right"], help="SDK channel name.")
    probe.add_argument("offset_rad", type=float)
    exercise = modes.add_parser("exercise", help="Move one sign by a signed offset and return.")
    exercise.add_argument("sign", choices=FEEDBACK_SIGN.values())
    exercise.add_argument("offset_rad", type=float)
    feedback = modes.add_parser("feedback", help="Test one approved feedback gesture.")
    feedback.add_argument("sign", choices=["green-check", "red-cross", "left", "right"],
                          help="Sign name or SDK channel name.")
    reset = modes.add_parser("reset", help="Return to calibrated neutral after checking clearance.")
    for command in (feedback, reset):
        command.add_argument("--profile", type=Path, required=True)
    for command in (probe, exercise, feedback, reset):
        command.add_argument("--execute", action="store_true",
                             help="Confirm this specific real movement is approved and clear.")
    args = parser.parse_args()
    if args.action != "positions" and not args.execute:
        parser.error("Motion requires explicit approval and --execute.")
    limits = {"probe": MAX_PROBE_OFFSET, "exercise": MAX_OFFSET}
    if args.action in limits and not 0 < abs(args.offset_rad) <= limits[args.action]:
        parser.error(f"Supply a signed nonzero offset up to {limits[args.action]:g} radians.")

    def report(message: str) -> None:
        print(message, flush=True)
    try:
        profile = load_motion(args.profile) if args.action in ("feedback", "reset") else None
        with connect(args.host) as client:
            motion = AntennaMotion(AntennaSDK(client), profile)
            print(f"Current [right, left] radians: {list(motion.positions())}", flush=True)
            if args.action == "positions":
                return 0
            if args.action == "probe":
                result = motion.probe_antenna(args.side, args.offset_rad,
                                              report=report)
            elif args.action == "exercise":
                print(f"Testing {args.sign}.", flush=True)
                result = motion.test_sign(args.sign, args.offset_rad, report=report)
            elif args.action == "reset":
                result = motion.reset_antennas()
            else:
                outcome = next(key for key, sign in FEEDBACK_SIGN.items()
                               if args.sign in (sign, FEEDBACK_CHANNEL[key]))
                print(f"Testing {FEEDBACK_SIGN[outcome]} (SDK {FEEDBACK_CHANNEL[outcome]}).",
                      flush=True)
                result = (motion.feedback_correct() if outcome == "correct"
                          else motion.feedback_incorrect())
            print(f"{result}. Current [right, left] radians: {list(motion.positions())}")
            return 0 if result == "completed" else 1
    except KeyboardInterrupt:
        print("Stopped queuing moves. Check the antenna pose before resuming.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Antenna test failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
