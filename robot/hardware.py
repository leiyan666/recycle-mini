from contextlib import contextmanager
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from uuid import uuid4
import wave

from config import CONNECT_TIMEOUT, PORT
from robot.antennas import AntennaMotion

HTTP_TIMEOUT = 3


@contextmanager
def connect(host: str):
    from reachy_mini.io.ws_client import WSClient

    with socket.create_connection((host, PORT), CONNECT_TIMEOUT):
        pass
    client = WSClient(host, PORT)
    try:
        client.wait_for_connection(timeout=CONNECT_TIMEOUT)
        yield client
    finally:
        client.disconnect()


def open_camera(client, host: str):
    from reachy_mini.media.camera_constants import get_camera_specs_by_name
    from reachy_mini.media.media_manager import MediaBackend, MediaManager

    status = client.get_status(timeout=CONNECT_TIMEOUT)
    if status.no_media:
        raise RuntimeError("The daemon reports media is unavailable.")
    name = getattr(status, "camera_specs_name", "")
    return MediaManager(backend=MediaBackend.WEBRTC, signalling_host=host,
                        camera_specs=get_camera_specs_by_name(name) if name else None,
                        daemon_url=f"http://{host}:{PORT}")


class Robot:
    def __init__(self, client, host: str, *, speech: bool, motion: AntennaMotion | None):
        self.client = client
        self.media_url = f"http://{host}:{PORT}/api/media"
        self.speech = speech
        self.motion = motion

    def say(self, text: str, cancelled: Event) -> str:
        if not self.speech:
            return "disabled"
        import requests

        with TemporaryDirectory() as directory:
            wav_path = Path(directory) / f"recycle-{uuid4().hex}.wav"
            with subprocess.Popen(
                ["/usr/bin/say", "-v", "Samantha", "-r", "180", "-o", str(wav_path),
                 "--data-format=LEI16@22050", text],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ) as process:
                deadline = monotonic() + 15
                while process.poll() is None:
                    if cancelled.wait(0.05) or monotonic() >= deadline:
                        process.kill()
                        if cancelled.is_set():
                            return "cancelled"
                        raise TimeoutError("Mac speech synthesis timed out.")
                if process.returncode:
                    raise RuntimeError("Mac speech synthesis failed. Check the Samantha voice.")
            with wave.open(str(wav_path)) as wav:
                duration = wav.getnframes() / wav.getframerate()
            if cancelled.is_set():
                return "cancelled"
            try:
                with wav_path.open("rb") as audio:
                    upload = requests.post(f"{self.media_url}/sounds/upload",
                                           files={"file": (wav_path.name, audio)},
                                           timeout=HTTP_TIMEOUT)
                upload.raise_for_status()
                if cancelled.is_set():
                    return "cancelled"
                try:
                    play = requests.post(f"{self.media_url}/play_sound",
                                         json={"file": wav_path.name}, timeout=HTTP_TIMEOUT)
                    play.raise_for_status()
                    if not cancelled.wait(duration + 0.25):
                        return "playback_requested"
                except Exception:
                    requests.post(f"{self.media_url}/stop_sound",
                                  timeout=HTTP_TIMEOUT).raise_for_status()
                    raise
                requests.post(f"{self.media_url}/stop_sound",
                              timeout=HTTP_TIMEOUT).raise_for_status()
                return "cancelled"
            finally:
                cleanup = requests.delete(f"{self.media_url}/sounds/{wav_path.name}",
                                          timeout=HTTP_TIMEOUT)
                if cleanup.status_code != 404:
                    cleanup.raise_for_status()

    def gesture(self, correct: bool, cancelled: Event) -> str:
        if self.motion is None:
            return "disabled"
        feedback = self.motion.feedback_correct if correct else self.motion.feedback_incorrect
        return feedback(cancelled)
