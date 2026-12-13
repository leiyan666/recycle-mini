from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

from config import UNCERTAINTY_LIMIT
from game.rules import ORDER, REASONS, STREAMS, Label, mapping


class State(StrEnum):
    IDLE = "IDLE"
    INTRO = "INTRO"
    PROMPT = "PROMPT"
    WAIT_FOR_OBJECT = "WAIT_FOR_OBJECT"
    CLASSIFY = "CLASSIFY"
    FEEDBACK = "FEEDBACK"
    SORT = "SORT"
    NEXT = "NEXT"
    END = "END"
    PAUSED = "PAUSED"
    ABORTED = "ABORTED"


@dataclass
class Round:
    target: Label
    first: Label | None = None
    retry: Label | None = None
    rejects: int = 0
    fallback: bool = False

    @property
    def point(self) -> bool:
        return self.first == self.target


@dataclass
class Game:
    say: Callable[[str], None]
    log: Callable[..., None]
    feedback: Callable[[bool], None]
    participants: int = 4
    order: tuple[Label, ...] = ORDER
    state: State = field(init=False, default=State.IDLE)
    rounds: list[Round] = field(init=False, default_factory=list)
    index: int = field(init=False, default=0)
    last_prompt: str = field(init=False, default="")

    def __post_init__(self) -> None:
        if self.participants not in (3, 4) or sorted(self.order) != sorted(ORDER):
            raise ValueError("Use three or four players and each disposal stream once.")

    @property
    def current(self) -> Round:
        return self.rounds[self.index]

    @property
    def score(self) -> int:
        return sum(round_.point for round_ in self.rounds)

    def enter(self, state: State) -> None:
        self.log("state", previous=self.state, state=state, round=self.index + 1
                 if self.rounds else None,
                 stream=STREAMS[self.current.target] if self.rounds else None)
        self.state = state

    def start(self) -> None:
        if self.state != State.IDLE:
            raise ValueError("Reset before starting another game.")
        self.rounds = [Round(label) for label in self.order]
        self.enter(State.INTRO)
        self.say("Welcome to Recycle Mini! In New York City, sorting helps us reuse "
                 "materials and turn food scraps into compost. Our four streams are "
                 "metal, glass, plastic and cartons recycling, such as bottles; "
                 "paper and cardboard recycling, such as dry boxes; compost, such "
                 "as vegetable scraps; and trash, such as used tissues or disposable gloves. "
                 "Show one prop at a time in the presentation "
                 "zone. Keep hands and props away from the robot and its signs.")
        self.prompt()

    def prompt(self) -> None:
        self.enter(State.PROMPT)
        player = self.index % self.participants + 1
        self.last_prompt = (f"Round {self.index + 1}. Player {player}, show one item "
                            f"that belongs in {STREAMS[self.current.target]}.")
        self.say(self.last_prompt)
        self.enter(State.WAIT_FOR_OBJECT)

    def ready(self) -> None:
        if self.state != State.WAIT_FOR_OBJECT:
            raise ValueError("Wait for the object prompt.")
        if self.current.fallback:
            raise ValueError("Use a labeled manual classification, skip, or abort.")
        self.enter(State.CLASSIFY)

    def result(self, label: Label, *, source: str, confidence: float | None = None,
               elapsed: float | None = None, reason: str | None = None,
               dialogue: tuple[str, str] | None = None,
               observed_object: str | None = None, category: str | None = None) -> None:
        if self.state == State.WAIT_FOR_OBJECT and source == "manual":
            self.enter(State.CLASSIFY)
        if self.state != State.CLASSIFY:
            raise ValueError("There is no active classification.")
        round_ = self.current
        attempt = 1 if round_.first is None else 2
        self.log("prediction", round=self.index + 1, stream=STREAMS[round_.target],
                 label=label, source=source, attempt=attempt, confidence=confidence,
                 inference_seconds=elapsed, reason=reason, category=category)
        if label == Label.UNCERTAIN:
            round_.rejects += 1
            round_.fallback = round_.rejects >= UNCERTAINTY_LIMIT
            self.last_prompt = (
                "I still need help. Facilitator, identify the visible item or skip this round."
                if round_.fallback else
                "I could not identify one item. Please show one prop clearly and try again."
            )
            self.say(self.last_prompt)
            self.enter(State.WAIT_FOR_OBJECT)
            return

        correct = label == round_.target
        if attempt == 1:
            round_.first = label
        else:
            round_.retry = label
        round_.rejects = 0
        round_.fallback = False
        self.enter(State.FEEDBACK)
        self.log("scoring", round=self.index + 1, attempt=attempt, source=source,
                 correct=correct, point_awarded=correct and attempt == 1)
        self.log("feedback_dialogue", round=self.index + 1, attempt=attempt,
                 source="vlm" if dialogue else "scripted")
        if observed_object and not dialogue:
            opening = ("Nice sorting!" if correct else
                       f"This round asks for {STREAMS[round_.target]}.")
            self.say(f"{opening} The item is {observed_object}. It belongs in {STREAMS[label]}.")
        elif dialogue:
            self.say(dialogue[0])
        elif correct:
            opening = "Nice sorting!" if attempt == 1 else "You got it on the retry!"
            self.say(f"{opening} {mapping(label)} {REASONS[label]}")
        else:
            self.say(f"This round asks for {STREAMS[round_.target]}. "
                     f"{mapping(label)} {REASONS[label]}")
        self.feedback(correct)
        if correct or attempt == 2:
            self.advance()
        else:
            self.last_prompt = (dialogue[1] if dialogue else
                                f"Try once more. Show one item for {STREAMS[round_.target]}.")
            self.say(self.last_prompt)
            self.enter(State.WAIT_FOR_OBJECT)

    def timeout(self) -> None:
        self.ready()
        self.result(Label.UNCERTAIN, source="timeout", reason="presentation_timeout")

    def advance(self) -> None:
        self.enter(State.SORT)
        round_ = self.current
        reveal = "" if round_.first == round_.target or round_.retry == round_.target else (
            mapping(round_.target) + " ")
        self.say(reveal + "Set the prop aside.")
        self.enter(State.NEXT)
        if self.index < len(self.rounds) - 1:
            self.index += 1
            self.prompt()
            return
        self.enter(State.END)
        victory = self.score >= 3
        self.log("complete", score=self.score, victory=victory)
        summary = " ".join(mapping(label) for label in ORDER)
        outcome = "You reached the team goal!" if victory else "Keep practicing together!"
        self.say(f"You scored {self.score} out of 4 on first tries. {outcome} "
                 f"{summary} Thanks for sorting with me!")

    def skip(self) -> None:
        if self.state != State.WAIT_FOR_OBJECT:
            raise ValueError("You can skip while waiting for an object.")
        self.log("skipped", round=self.index + 1)
        self.advance()

    def pause(self) -> None:
        if self.state not in (State.WAIT_FOR_OBJECT, State.CLASSIFY):
            raise ValueError("You can pause an active round.")
        self.enter(State.PAUSED)

    def resume(self) -> None:
        if self.state != State.PAUSED:
            raise ValueError("The game is not paused.")
        self.enter(State.WAIT_FOR_OBJECT)
        self.say(self.last_prompt)

    def abort(self) -> None:
        self.enter(State.ABORTED)

    def reset(self) -> None:
        self.rounds.clear()
        self.index = 0
        self.last_prompt = ""
        self.enter(State.IDLE)
