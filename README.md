# Recycle Mini

A facilitator-led, four-round NYC waste-sorting game for three or four middle school students. The Mac runs the game. Reachy Mini Wireless supplies the camera and, when enabled, speech and calibrated antenna feedback.

## Run on the Mac

The robot runs its existing Reachy Mini daemon. The game runs on a Mac with Python 3.11 and SDK 1.14.0. Put the Mac and the Reachy Mini Wireless on the same reachable network. Install the project dependencies from the repository root:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run.sh connect.py --host YOUR_ROBOT_IP
```

Pass the same `--host` to either robot launch command if your address differs from the project default. For macOS SDK import troubleshooting, see [Setup](docs/SETUP.md).

```sh
./run.sh -m unittest discover -s tests
./run.sh main.py --script bottle cardboard leaves tissue
./run.sh main.py --mode manual
```

In an interactive game, enter `start`. Present one item in the marked zone, then enter `ready` or press Enter. In robot mode the terminal shows the VLM's item and category before feedback or scoring. Press Enter again or type `accept` to confirm. For a quick override, enter `b` for bottle, `c` for cardboard, `g` for disposable glove, `l` for a tree leaf, `v` for a vegetable leaf, `t` for tissue, `p` for paper, or `m` for a milk carton. For another item, enter a category and description, such as `manual trash disposable glove`, `manual containers_recycling aluminum can`, `manual paper_recycling clean paper`, or `manual compost banana peel`. Existing shortcuts such as `manual bottle` still work. Enter `reject` to ask for another presentation without consuming an attempt, or `skip` to advance. The log records model reviews and labeled manual judgments.

Use `repeat` to hear the prompt again or redisplay a pending result, `pause` and `resume` to pause and continue, and `abort` or Ctrl-C to cancel. For a fresh session, use `reset` then `start`.

In robot mode, the local VLM assigns the visible item to a NYC waste stream and writes a short English explanation. It also writes an invitation after the first wrong answer so the player can try again. Prepared English feedback is available if the VLM response fails. The first reliable answer earns a point if correct. A wrong answer gets one retry. A correct retry teaches the mapping and leaves the first-attempt score as recorded. Two uncertain results or presentation timeouts on the same attempt lead to facilitator fallback. Three first-attempt points meet the team goal. Use `--players 3` for three students, or `--order` followed by the four distinct prop labels to change the round order.

| Example prop | Stream |
| --- | --- |
| Clean, empty plastic bottle | Metal, glass, plastic, and cartons recycling |
| Dry cardboard | Paper and cardboard recycling |
| Vegetable leaves | Compost |
| Clean facial tissue or disposable glove as a demonstration prop | Trash |

[NYC DSNY recycling guidance](https://www.nyc.gov/site/dsny/collection/residents/recycling.page) · [Composting guidance](https://www.nyc.gov/site/dsny/collection/residents/curbside-composting.page) · [Trash guidance](https://www.nyc.gov/site/dsny/collection/residents/trash.page)

## Run the robot with direct facilitator input

```sh
./run.sh main.py --mode robot --manual-input --speech \
  --approved-motion-profile profiles/classroom-antennas.json --auto-gestures
```

Enter `start`. After each prompt, type `b` (bottle), `c` (cardboard), `g` (glove), `l` (tree leaf), `v` (vegetable leaf), `t` (tissue), `p` (paper), or `m` (milk carton) and press Enter. The game immediately uses that item for scoring and gives ordinary English feedback. This mode skips camera recognition, Ollama dialogue, and the review step. Logs identify facilitator entries as manual.

## Run with the robot

```sh
./run.sh connect.py
ollama pull qwen2.5vl:3b
./run.sh main.py --mode robot
# After approving speaker playback
./run.sh main.py --mode robot --speech
# Speaker and facilitator labels if WebRTC or Ollama is unavailable
./run.sh main.py --mode robot --no-camera --speech
```

Use `--host` if the address changes. Begin with motion disabled. See [Setup](docs/SETUP.md) for local VLM setup, optional push-to-listen, and calibration and test commands for left/right antenna feedback. See the public robot output samples below for recorded validation runs.

Session JSONL files under `logs/` contain elapsed time, round transitions, classifier or manual labels, rejection reasons, timing, scoring, and feedback status. The app sends cropped camera images only to local Ollama. For camera troubleshooting, enter `preview` to save two local crops under `logs/` and print an `open` command. Keep people outside the crop and delete the preview files when finished. Enter `inspect` to run the VLM on the exact saved crops and display its label and reason without scoring a turn. Normal play saves no images or microphone recordings.

## Repository contents and public evidence

| Material | Location |
| --- | --- |
| Game controller, keyboard entry, robot integration, and model prompts | [main.py](main.py), [game](game), [robot](robot), and [vision](vision) |
| Configuration and automated tests | [profiles](profiles), [requirements.txt](requirements.txt), and [tests](tests) |
| Sound | English speech is synthesized at runtime by macOS Samantha. The project uses no prerecorded sound assets. |

### Robot output samples

The following extracts retain game decisions and device outcomes while omitting camera images, audio, names, device addresses, and local session identifiers.

- [Midpoint robot test](evidence/midpoint-robot-test.jsonl) — 2/4 first-attempt points. The compost round was skipped and the trash item was categorized as paper.
- [Vision and facilitator-review demo](evidence/vision-review-demo.jsonl) — 4/4 first-attempt points, including a facilitator override. The score represents the game outcome, not autonomous model accuracy.
- [Direct-keyboard robot demo](evidence/direct-keyboard-demo.jsonl) — 4/4 first-attempt points from facilitator input, with four completed gestures. This local demo log has no verified link to the classroom session. No classroom student response times are reported.
