"""Facilitator console for the four-round Recycle Mini game."""
import argparse
from base64 import b64decode
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
from queue import Empty, Queue
import sys
from tempfile import mkdtemp
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

from config import HOST, VLM_MODEL, WAIT_TIMEOUT
from game.controller import Game, State
from game.rules import ORDER, STREAMS, Label
from robot.antennas import AntennaMotion, AntennaSDK, FEEDBACK_CHANNEL, FEEDBACK_SIGN, load_motion
from robot.hardware import Robot, connect, open_camera
from vision.classifier import CATEGORY_LABELS, MockClassifier, Prediction, RealClassifier
from vision.dialogue import feedback_lines

HELP = ("Commands: start, ready (Enter), repeat, pause, resume, "
        "accept, b/c/g/l/v/t/p/m, reject, manual <category> [object], skip, abort, reset, quit.")
TERMINAL_STATES = {State.IDLE, State.END, State.ABORTED}


MANUAL_CATEGORIES = {
    **CATEGORY_LABELS,
    "recycling": Label.BOTTLE,
    "paper": Label.CARDBOARD,
    **{label.value: label for label in ORDER},
}


def manual_prediction(command: str) -> Prediction:
    parts = command.split(maxsplit=2)
    if len(parts) < 2 or parts[1] not in MANUAL_CATEGORIES:
        raise ValueError(
            "Use manual <containers_recycling|paper_recycling|compost|trash> <object>, "
            "or a shortcut such as manual bottle."
        )
    label = MANUAL_CATEGORIES[parts[1]]
    category = next(key for key, value in CATEGORY_LABELS.items() if label == value)
    name = parts[2] if len(parts) == 3 else None
    if name is not None and (len(name) > 100 or not name.isprintable()):
        raise ValueError("Enter a short printable object description (up to 100 characters).")
    return Prediction(label, observed_object=name, category=category)


OBJECT_SHORTCUTS = {
    "b": "manual containers_recycling a plastic bottle",
    "c": "manual paper_recycling cardboard",
    "g": "manual trash a disposable glove",
    "l": "manual compost a leaf",
    "v": "manual compost a vegetable leaf",
    "t": "manual trash a tissue",
    "p": "manual paper_recycling paper",
    "m": "manual containers_recycling a milk carton",
}


def read_commands(queue: Queue) -> None:
    for line in sys.stdin:
        queue.put(line.strip().lower())
    queue.put("quit")


class Console:
    def __init__(self, pool: ThreadPoolExecutor, log, robot, classifier,
                 players: int, order: tuple[Label, ...], auto_exit: bool, voice=None, dialogue_model: str | None = None, *,
                 auto_gestures: bool = False, review_predictions: bool = False):
        self.pool = pool
        self.log = log
        self.robot = robot
        self.classifier = classifier
        self.auto_exit = auto_exit
        self.voice = voice
        self.dialogue_model = dialogue_model
        self.auto_gestures = auto_gestures
        self.review_predictions = review_predictions
        self.pending: tuple[Prediction, float] | None = None
        self.cancelled = Event()
        self.jobs: list[tuple[str, Future, dict]] = []
        self.deadline = monotonic() + WAIT_TIMEOUT
        self.armed = False
        self.game = Game(self.say, log, self.gesture, players, order)

    def say(self, text: str) -> None:
        print(text, flush=True)
        if self.robot and self.robot.speech:
            self.submit("speech", self.robot.say, text)

    def gesture(self, correct: bool) -> None:
        outcome = "correct" if correct else "incorrect"
        details = {"correct": correct, "sign": FEEDBACK_SIGN[outcome],
                   "sdk_channel": FEEDBACK_CHANNEL[outcome]}
        if self.robot and self.robot.motion and (self.armed or self.auto_gestures):
            self.submit("gesture", self.robot.gesture, correct, details=details)
        else:
            self.log("gesture", result="not_armed" if self.robot and self.robot.motion
                     else "disabled", **details)
        self.armed = False

    def submit(self, name: str, action, *args, details: dict | None = None) -> None:
        token = self.cancelled

        def run():
            if token.is_set():
                return "cancelled"
            result = action(*args, token)
            return "cancelled" if token.is_set() else result

        self.jobs.append((name, self.pool.submit(run), details or {}))

    def interrupt(self) -> None:
        self.pending = None
        self.armed = False
        self.cancelled.set()
        self.cancelled = Event()

    def collect(self) -> None:
        while self.jobs and self.jobs[0][0] != "vision" and self.jobs[0][1].done():
            name, future, details = self.jobs.pop(0)
            try:
                result = future.result()
                if name == "initial_pose":
                    self.log(name, result=result)
                    if result == "completed":
                        self.game.start()
                    elif result != "cancelled":
                        print("Unable to lower both signs. Check clearance and enter start again.",
                              flush=True)
                elif name == "voice":
                    self.log(name, result=result or "no_command")
                    if self.game.state == State.WAIT_FOR_OBJECT:
                        if result is None:
                            print("No voice command recognized. Use ready or repeat.", flush=True)
                        elif result != "cancelled":
                            self.dispatch(result)
                elif name == "inspect" and result != "cancelled":
                    folder, prediction, elapsed = result
                    print(f"VLM result: {prediction.category or prediction.label} ({prediction.reason}), "
                          f"{elapsed:.1f}s. Open the exact input: open {folder}/*.png",
                          flush=True)
                    if prediction.observed_object:
                        print(f"Model saw: {prediction.observed_object}", flush=True)
                    self.log(name, label=prediction.label, category=prediction.category,
                             reason=prediction.reason,
                             inference_seconds=elapsed)
                elif name == "preview" and result != "cancelled":
                    print(f"Camera crops saved locally. Open with: open {result}/*.png",
                          flush=True)
                    self.log(name, result="saved")
                else:
                    self.log(name, result=result, **details)
            except Exception as exc:
                if name == "initial_pose":
                    print(f"Game did not start. Could not lower both signs: {exc}", flush=True)
                    self.log(name, result="error", error=type(exc).__name__)
                    continue
                print(f"{name.capitalize()} failed ({type(exc).__name__}). Continuing with text.",
                      flush=True)
                self.log(name, result="error", error=type(exc).__name__, **details)

    def save_preview(self, inspect: bool, cancelled: Event):
        images = self.classifier.capture_images(cancelled)
        if cancelled.is_set():
            return "cancelled"
        folder = Path(mkdtemp(prefix="camera-preview-", dir="logs"))
        for index, image in enumerate(images, start=1):
            (folder / f"frame-{index}.png").write_bytes(b64decode(image))
        if not inspect:
            return str(folder)
        started = monotonic()
        try:
            prediction = self.classifier.classify_images(images, cancelled)
        except (OSError, ValueError) as exc:
            prediction = Prediction(Label.UNCERTAIN, reason=type(exc).__name__)
        return folder, prediction, monotonic() - started

    def classify(self) -> None:
        if self.classifier is None:
            print("Manual input: b bottle, c cardboard, g glove, l leaf, v vegetable leaf, t tissue, p paper, m milk carton.", flush=True)
            return
        self.game.ready()
        self.request_feedback()

    def request_feedback(self, manual: Prediction | None = None) -> None:
        source = ("manual" if manual is not None else
                  "mock" if isinstance(self.classifier, MockClassifier) else "camera")
        if manual is not None:
            self.finish_prediction(manual, 0.0, source)
        elif self.review_predictions:
            self.submit("vision", self.observe, details={"review": True, "source": source})
        else:
            self.submit("vision", self.observe_and_draft, self.game.current.target,
                        self.attempt, details={"source": source})

    @property
    def attempt(self) -> int:
        return 1 if self.game.current.first is None else 2

    def observe(self, cancelled: Event) -> tuple[Prediction, float]:
        started = monotonic()
        try:
            result = self.classifier.classify(cancelled)
        except Exception as exc:
            if isinstance(self.classifier, RealClassifier) and not cancelled.is_set():
                print(f"Vision unavailable. {exc}" if isinstance(exc, (ConnectionError, TimeoutError))
                      else "Vision unavailable. Check the camera and local Ollama service.", flush=True)
            result = Prediction(Label.UNCERTAIN, reason=type(exc).__name__)
        return result, monotonic() - started

    def observe_and_draft(self, target: Label, attempt: int, cancelled: Event):
        prediction, elapsed = self.observe(cancelled)
        return self.draft(prediction, elapsed, target, attempt, cancelled)

    def draft(self, prediction: Prediction, elapsed: float, target: Label, attempt: int,
              cancelled: Event) -> tuple[Prediction, float, tuple[str, str] | None]:
        dialogue = None
        if self.dialogue_model and prediction.label != Label.UNCERTAIN and not cancelled.is_set():
            try:
                dialogue = feedback_lines(prediction.label, target, attempt,
                                          self.dialogue_model, cancelled,
                                          observed_object=prediction.observed_object)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                if not cancelled.is_set():
                    print("Using prepared English feedback for this turn.", flush=True)
        return prediction, elapsed, dialogue

    def finish_prediction(self, prediction: Prediction, elapsed: float, source: str) -> None:
        if self.dialogue_model and prediction.label != Label.UNCERTAIN:
            self.submit("vision", self.draft, prediction, elapsed, self.game.current.target,
                        self.attempt, details={"source": source})
        else:
            self.apply_prediction(prediction, elapsed, None, source)

    def apply_prediction(self, prediction: Prediction, elapsed: float, dialogue, source: str):
        if prediction.label == Label.UNCERTAIN:
            self.armed = False
        self.game.result(prediction.label, source=source, confidence=prediction.confidence,
                         elapsed=elapsed, reason=prediction.reason, dialogue=dialogue,
                         observed_object=prediction.observed_object, category=prediction.category)
        self.deadline = monotonic() + WAIT_TIMEOUT

    def show_review(self, prediction: Prediction) -> None:
        name = prediction.observed_object or "unconfirmed object"
        category = STREAMS.get(prediction.label, "uncertain")
        status = prediction.reason or "clear"
        print(f"VLM: {name} → {category} ({status}).", flush=True)
        print("Review: Enter to accept. Override: b bottle, c cardboard, g glove, l leaf, v vegetable leaf, t tissue, p paper, m milk carton. "
              "Use reject to re-present or skip to advance.",
              flush=True)

    def review(self, action: str, replacement: Prediction | None = None) -> None:
        prediction, elapsed = self.pending
        self.pending = None
        self.log("vision_review", action=action, round=self.game.index + 1,
                 attempt=self.attempt, model_label=prediction.label,
                 model_category=prediction.category, model_reason=prediction.reason,
                 inference_seconds=elapsed)
        if action == "skip":
            self.armed = False
            self.game.enter(State.WAIT_FOR_OBJECT)
            self.game.skip()
        elif action == "override":
            self.finish_prediction(replacement, 0.0, "manual")
        elif action == "reject":
            self.finish_prediction(Prediction(Label.UNCERTAIN, reason="facilitator_rejected"),
                                   0.0, "manual")
        else:
            self.finish_prediction(prediction, elapsed, "camera")

    def tick(self) -> None:
        # Vision is queued only when preceding output has finished.
        if self.jobs and self.jobs[0][0] == "vision" and self.jobs[0][1].done():
            _, job, details = self.jobs.pop(0)
            observation = job.result()
            if self.game.state == State.CLASSIFY and observation != "cancelled":
                if details.get("review"):
                    self.pending = observation
                    self.show_review(observation[0])
                else:
                    prediction, elapsed, dialogue = observation
                    self.apply_prediction(prediction, elapsed, dialogue, details["source"])
        had_jobs = bool(self.jobs)
        self.collect()
        if had_jobs and not self.jobs:
            self.deadline = monotonic() + WAIT_TIMEOUT

    def dispatch(self, command: str) -> None:
        command = OBJECT_SHORTCUTS.get(command, command)
        if command in ("abort", "reset", "pause"):
            if command == "pause":
                self.game.pause()
            else:
                getattr(self.game, command)()
            self.interrupt()
            print(self.game.state, flush=True)
            return
        if command == "help":
            print(HELP, flush=True)
            return
        if self.jobs:
            raise ValueError("Action in progress. Pause, abort or reset are available.")
        if self.pending is not None:
            if command in ("", "accept"):
                self.review("accept")
            elif command.startswith("manual "):
                self.review("override", manual_prediction(command))
            elif command in ("reject", "skip"):
                self.review(command)
            elif command == "repeat":
                self.show_review(self.pending[0])
            else:
                raise ValueError("Review with Enter, b/c/g/l/v/t/p/m, manual, reject, or skip.")
            return
        if command == "arm" and self.game.state == State.WAIT_FOR_OBJECT:
            if not self.robot or not self.robot.motion:
                raise ValueError("Motion is disabled.")
            self.armed = True
            print("One gesture armed. Keep the signs clear until feedback finishes.", flush=True)
        elif command == "start":
            if self.game.state != State.IDLE or not (self.robot and self.robot.motion):
                self.game.start()
            else:
                print("Lowering both signs to their calibrated starting position.", flush=True)
                self.submit("initial_pose", self.robot.motion.reset_antennas)
        elif command == "resume":
            self.game.resume()
        elif command in ("ready", ""):
            self.classify()
        elif command in ("preview", "inspect"):
            if not isinstance(self.classifier, RealClassifier):
                raise ValueError("Camera preview requires the robot camera.")
            self.submit(command, self.save_preview, command == "inspect")
        elif command == "listen" and self.game.state == State.WAIT_FOR_OBJECT:
            if self.voice is None:
                raise ValueError("Voice is unavailable. Use ready or repeat.")
            self.armed = False
            self.submit("voice", self.voice.listen)
        elif command == "repeat" and self.game.state == State.WAIT_FOR_OBJECT:
            self.say(self.game.last_prompt)
        elif command.startswith("manual ") and self.game.state == State.WAIT_FOR_OBJECT:
            prediction = manual_prediction(command)
            self.game.enter(State.CLASSIFY)
            self.request_feedback(prediction)
        elif command == "skip":
            self.armed = False
            self.game.skip()
        else:
            raise ValueError("Command unavailable in this state. Enter help for controls.")
        self.deadline = monotonic() + WAIT_TIMEOUT

    def run(self) -> None:
        queue: Queue = Queue()
        Thread(target=read_commands, args=(queue,), daemon=True).start()
        print(HELP, flush=True)
        if self.robot and self.robot.motion:
            if self.auto_gestures:
                print("Start lowers both signs. Automatic feedback is enabled. Keep signs clear.",
                      flush=True)
            else:
                print("Start lowers both signs. Confirm clearance before start and before each arm.",
                      flush=True)
        if isinstance(self.classifier, RealClassifier):
            print("Enter inspect to diagnose recognition, or preview to save crops without inference.", flush=True)
            if self.review_predictions:
                print("After each recognition, confirm or correct the result in this terminal.",
                      flush=True)
        if self.voice:
            print("Enter listen to open an optional voice-command window.", flush=True)
        if self.auto_exit:
            self.dispatch("start")
        try:
            while True:
                if not queue.empty():
                    command = queue.get_nowait()
                    if command not in ("abort", "reset", "pause", "quit"):
                        self.tick()
                else:
                    self.tick()
                    if self.auto_exit and not self.jobs:
                        if self.game.state == State.END:
                            return
                        if self.game.state == State.WAIT_FOR_OBJECT:
                            self.dispatch("skip" if self.game.current.fallback else "ready")
                            continue
                    if (not self.jobs and self.game.state == State.WAIT_FOR_OBJECT
                            and not self.game.current.fallback and monotonic() >= self.deadline):
                        self.armed = False
                        self.game.timeout()
                        self.deadline = monotonic() + WAIT_TIMEOUT
                    try:
                        command = queue.get(timeout=0.05)
                    except Empty:
                        continue
                if command == "quit":
                    if self.auto_exit and self.game.state != State.END:
                        # An unattended scripted run has no standard input.
                        continue
                    return
                try:
                    self.dispatch(command)
                except ValueError as exc:
                    print(exc, flush=True)
        finally:
            if self.game.state not in TERMINAL_STATES:
                self.game.abort()
            self.interrupt()
            for name, job, details in self.jobs:
                if name == "vision":
                    job.result()
                    continue
                try:
                    self.log(name, result=job.result(), **details)
                except Exception as exc:
                    self.log(name, result="error", error=type(exc).__name__, **details)
            self.jobs.clear()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["mock", "manual", "robot"], default="mock")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--players", type=int, choices=[3, 4], default=4)
    parser.add_argument("--order", nargs=4, type=Label, default=ORDER)
    parser.add_argument("--script", type=Label, nargs="+", help="Run an unattended mock demo.")
    parser.add_argument("--vlm-model", default=VLM_MODEL, help="Installed local Ollama vision model.")
    input_options = parser.add_mutually_exclusive_group()
    input_options.add_argument("--no-camera", action="store_true",
                               help="Use manual labels with model-generated dialogue.")
    input_options.add_argument("--manual-input", action="store_true",
                               help="Use b/c/g/l/v/t/p/m without camera or Ollama requests.")
    parser.add_argument("--speech", action="store_true", help="Allow audio on the robot speaker.")
    parser.add_argument("--approved-motion-profile", type=Path)
    parser.add_argument("--auto-gestures", action="store_true",
                        help="Enable automatic signs for each confirmed answer.")
    parser.add_argument("--voice-model", type=Path, help="Local Vosk model for push-to-listen.")
    args = parser.parse_args()
    if sorted(args.order) != sorted(ORDER):
        parser.error("--order must include each of the four props once.")
    if args.script and args.mode != "mock":
        parser.error("--script is only for mock mode.")
    if args.mode != "robot" and (args.speech or args.approved_motion_profile or args.no_camera
                                 or args.manual_input or args.voice_model):
        parser.error("Robot options require --mode robot.")
    if args.auto_gestures and (args.mode != "robot" or not args.approved_motion_profile):
        parser.error("--auto-gestures requires robot mode and an approved motion profile.")
    if args.voice_model and (args.no_camera or args.manual_input):
        parser.error("--voice-model needs the WebRTC media session.")
    classifier = MockClassifier(args.script or args.order) if args.mode == "mock" else None
    started = monotonic()
    try:
        motion = load_motion(args.approved_motion_profile) if args.approved_motion_profile else None
        with ExitStack() as stack:
            robot = None
            voice = None
            if args.mode == "robot":
                client = stack.enter_context(connect(args.host))
                media = None
                if not (args.no_camera or args.manual_input):
                    try:
                        media = open_camera(client, args.host)
                        stack.callback(media.close)
                    except Exception as exc:
                        print(f"WebRTC unavailable ({type(exc).__name__}). Using manual labels.",
                              flush=True)
                actuator = AntennaMotion(AntennaSDK(client), motion) if motion else None
                robot = Robot(client, args.host, speech=args.speech, motion=actuator)
                if media and args.voice_model:
                    try:
                        from robot.voice import VoiceCommands

                        voice = VoiceCommands(media, args.voice_model)
                    except Exception as exc:
                        print(f"Voice unavailable ({type(exc).__name__}). Using keyboard controls.",
                              flush=True)
                if media:
                    classifier = RealClassifier(media.get_frame, args.vlm_model)
                    print(f"Camera recognition uses local Ollama model {args.vlm_model}.",
                          flush=True)
            folder = Path("logs")
            folder.mkdir(exist_ok=True)
            logfile = folder / f"{uuid4().hex}.jsonl"
            handle = stack.enter_context(logfile.open("x", encoding="utf-8"))
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))

            def log(event: str, **fields) -> None:
                print(json.dumps({"event": event, "seconds": round(monotonic() - started, 3),
                                  **fields}), file=handle, flush=True)

            mode = "robot with manual input" if args.manual_input else args.mode
            print(f"Mode {mode}. Game events at {logfile}.", flush=True)
            if args.manual_input:
                print("After each item is presented, type b bottle, c cardboard, "
                      "g glove, l leaf, v vegetable leaf, t tissue, p paper, or m milk carton and press Enter.", flush=True)
            log("session", mode=args.mode, participants=args.players,
                camera=isinstance(classifier, RealClassifier),
                vlm_model=classifier.model if isinstance(classifier, RealClassifier) else None,
                speech=args.speech, motion=motion is not None, voice=voice is not None,
                auto_gestures=args.auto_gestures, manual_input=args.manual_input)
            Console(pool, log, robot, classifier, args.players, tuple(args.order),
                    args.script is not None, voice,
                    args.vlm_model if args.mode == "robot" and not args.manual_input else None,
                    auto_gestures=args.auto_gestures, review_predictions=isinstance(classifier, RealClassifier)).run()
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
        return 130
    except Exception as exc:
        print(f"Recycle Mini could not continue: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
