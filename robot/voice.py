"""Optional bounded, local recognition on the Reachy Mini audio stream."""
import json
from pathlib import Path
from threading import Event
from time import monotonic

import numpy as np

COMMANDS = ("ready", "repeat")
LISTEN_SECONDS = 2.5
MIN_WORD_CONFIDENCE = 0.80


def recognized_command(result: str) -> str | None:
    decoded = json.loads(result)
    text = decoded.get("text")
    words = decoded.get("result", [])
    if (text in COMMANDS and len(words) == 1 and words[0].get("word") == text
            and words[0].get("conf", 0) >= MIN_WORD_CONFIDENCE):
        return text
    return None


class VoiceCommands:
    def __init__(self, media, model: Path):
        from vosk import KaldiRecognizer, Model

        self.media = media
        self.model = Model(str(model))
        self.recognizer = KaldiRecognizer

    def listen(self, cancelled: Event) -> str | None:
        # The SDK buffers audio even while idle. Drain it before opening the window.
        drain_deadline = monotonic() + 1
        while not cancelled.is_set():
            if self.media.get_audio_sample() is None:
                break
            if monotonic() >= drain_deadline:
                raise TimeoutError("Could not clear queued robot audio.")
        if cancelled.is_set():
            return None
        rate = self.media.get_input_audio_samplerate()
        recognizer = self.recognizer(self.model, rate, json.dumps([*COMMANDS, "[unk]"]))
        recognizer.SetWords(True)
        print("Listening now. Say ready or repeat.", flush=True)
        deadline = monotonic() + LISTEN_SECONDS
        segments = []
        while not cancelled.is_set() and monotonic() < deadline:
            chunk = self.media.get_audio_sample()
            if chunk is None:
                cancelled.wait(0.01)
                continue
            mono = np.clip(chunk.mean(axis=1), -1, 1)
            pcm = (mono * 32767).astype("<i2").tobytes()
            if recognizer.AcceptWaveform(pcm):
                segments.append(recognizer.Result())
        if cancelled.is_set():
            return None
        segments.append(recognizer.FinalResult())
        spoken = [segment for segment in segments if json.loads(segment).get("text")]
        return recognized_command(spoken[0]) if len(spoken) == 1 else None
