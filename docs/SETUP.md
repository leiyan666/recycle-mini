# Mac and Reachy Mini setup

## SDK import on this Mac

The existing `.venv` is Python 3.11.13 from `/opt/anaconda3/bin/python3.11`. With Conda base active, importing Reachy Mini 1.14.0 failed in `gi/_gi`. A fresh shell with a system-only PATH and the Conda, loader, GI, GStreamer, and Python overrides cleared reproduced the failure after activating that same virtualenv. The loader selected Anaconda's GLib for the SDK bundle's `libgirepository`, which references `_g_once_init_enter_pointer`. `otool -L` confirmed the bundled library requests GLib via `@rpath`.

On macOS, `run.sh` puts the active virtualenv's `gstreamer_libs/lib` first in `DYLD_LIBRARY_PATH` for the launched process. It also includes the Python library directory when a matching shared Python library exists, for the GStreamer scanner. The bundled GLib takes precedence over that directory. The existing virtualenv and global Conda configuration were preserved.

```sh
./run.sh -c 'from reachy_mini import ReachyMini; print("OK")'
./run.sh connect.py
```

The import passed. GStreamer initialized at 1.28.9 and discovered WebRTC, appsink, Opus, and decode elements. A separate python.org Python 3.12 environment was tried, but the package index returned no installable SDK distribution from this session. The project uses the verified existing virtualenv. To use another environment with SDK 1.14.0 already installed from `requirements.txt`, set `RECYCLE_PYTHON` to the full interpreter path when invoking the launcher.

The read-only diagnostic uses SDK `WSClient` to read joint positions on daemon port 8000. The SDK's high-level constructor sends an automatic-body-yaw setting, and its explicit `no_media` path can release daemon media. The app uses `WSClient` plus the SDK `MediaManager` for WebRTC, or only `WSClient` in robot manual mode. WebRTC signaling uses port 8443. The workspace returned `Operation not permitted` at TCP connect to `192.168.8.198:8000`. See [Test results](TEST_RESULTS.md).

## Local vision-language model

Install and launch the [Ollama Mac app](https://ollama.com/download/mac), then run `ollama pull qwen2.5vl:3b`. The default model requires a one-time download of about 3.2 GB. When Ollama is running on the Mac, launch `./run.sh main.py --mode robot`. No API key or prop enrollment is required. Use `--vlm-model` to select a different installed local vision model. [Qwen2.5-VL model](https://ollama.com/library/qwen2.5vl:3b) · [Vision API](https://docs.ollama.com/capabilities/vision) · [Structured output](https://docs.ollama.com/capabilities/structured-outputs)

Place one prop in the middle of the Reachy Mini camera view, away from the signs. Keep faces out of that area and use a clean background. On `ready`, the app discards the queued frame and sends two freshly captured crops (central 50% of the width and about 90% of the height) to the local Ollama service at `127.0.0.1:11434`. The VLM describes the item and directly selects one of the four NYC household waste streams, or uncertainty. The request includes the stream definitions and omits the current round target. The app validates the response format and checks the selected stream against the current target. Any clearly recognized item in the requested stream may score. Enter `inspect` to see the model description and the exact cropped inputs for a diagnosis. A malformed reply, unavailable model, or timeout follows the uncertainty path. Camera and inference deadlines are 4 and 30 seconds respectively. After each accepted category, the same local VLM receives the observed item, predicted stream, and the attempt outcome in a separate text request. It generates an English explanation and, for the first wrong answer, a short invitation to discuss and retry. The app validates the response structure and length and uses prepared English feedback when the request fails. Session logs record the dialogue source and omit generated dialogue text. Pilot timing and classification quality require live measurement.

## Speech and optional voice commands

`--speech` synthesizes English with the Mac's built-in Samantha voice and uploads a short WAV to the daemon's media endpoint for speaker playback. The game deletes its temporary sound after the playback request and estimated duration. On cancellation it requests `stop_sound` if playback may have started. A network failure can prevent that request from reaching the robot. Speech errors leave text and controls available. Verify room volume and disable any externally enabled head tracking or audio-reactive motion before enabling speech in a stationary session.

For optional voice input, install `requirements-voice.txt` in the same environment and obtain an unpacked small English Vosk model, such as `vosk-model-small-en-us-0.15`. Start robot mode with `--voice-model /path/to/model`. Enter `listen`, wait for the console cue, and say one word, `ready` or `repeat`. The local recognizer runs for 2.5 seconds, checks a single recognized word at confidence 0.80 or above, and leaves scoring to the vision FSM. Voice never arms motion. Keyboard controls remain available when the model is missing or a command is rejected. [Vosk models](https://alphacephei.com/vosk/models) · [Vosk recognizer API](https://github.com/alphacep/vosk-api/blob/master/python/vosk/__init__.py)

## Calibrate and enable antenna feedback

Read the stationary pose with `./run.sh antenna_test.py positions`. Angles use SDK order **[right, left]**, in radians. The latest Controller calibration uses dashboard Left for correct (green check) and Right for incorrect (red cross). The live SDK readback was approximately [-2.783, 2.795] with Controller Left = -2.793 and Right = +2.793. The first SDK coordinate therefore controls Controller Left (green), and the second controls Controller Right (red). Before any probe, confirm clearance around the shell and camera with both acrylic signs fitted. Keep hands and props clear and pause external tracking and other controllers.

After explicit approval, try one antenna at a time with `./run.sh antenna_test.py probe SIDE SIGNED_OFFSET_RAD --execute`. Start with a small offset, such as 0.025 rad (about 1.4°), and observe the physical direction. The initial sign is a probe, not an assumed raising direction. The probe allows offsets up to 0.035 rad and returns to the measured starting pose. Review clearance and direction separately for the other antenna.

To test a more visible single-side movement without a pose file, run `./run.sh antenna_test.py exercise green-check 0.12 --execute` or select `red-cross`. This test offsets the measured pose and returns to it after a two-second hold. The signed offset can be adjusted within ±0.12 rad. This is a relative test, so start with the signs lowered.

Save the individually verified absolute angles in a private JSON profile:

- `neutral` contains both calibrated angles with the signs visibly lowered.
- `correct` sets the calibrated raised green-check angle (SDK `right`) and keeps SDK `left` neutral.
- `incorrect` sets the calibrated raised red-cross angle (SDK `left`) and keeps SDK `right` neutral.

Default profiles allow travel up to 0.12 rad. The checked-in `profiles/classroom-antennas.json` uses the supplied long-travel Controller endpoints. The angles for down, correct and incorrect are `[-2.793, 2.793]`, `[-0.400, 2.793]`, and `[-2.793, 0.400]` respectively. The long-travel profile raises in 0.8 seconds, holds for two seconds, and lowers in 2.5 seconds. Before each gesture the measured joints must be within 0.02 rad of the profile's neutral. All profiles use the SDK's minimum-jerk interpolation. The SDK holds the current head pose and body yaw for these antenna-only targets.

Test the approved poses one at a time with `./run.sh antenna_test.py feedback green-check --profile /path/to/profile.json --execute` and the corresponding `feedback red-cross` command. Start the full game with `./run.sh main.py --mode robot --speech --approved-motion-profile /path/to/profile.json`. With the approved motion profile active, `start` first lowers both signs to the calibrated position and then begins the game. Enter `arm` before the answer you want to animate, after checking clearance. Arming is per answer, including retries. To enable automatic signs for an entire session, add `--auto-gestures` to the launch command and keep the sweep area clear throughout the game. Uncertain predictions and skips do not move an antenna.

Abort or Ctrl-C cancels queued actions. A blocking SDK transition already submitted may finish, and cancellation may leave the antenna raised. After confirming clearance, the operator can explicitly return to neutral using `./run.sh antenna_test.py reset --profile /path/to/profile.json --execute`.
