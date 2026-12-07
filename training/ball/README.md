# Ball detector tools

These tools build, train and measure the ball model: a small network that finds the squash ball in a frame of a Session filmed from the Court View. Later work derives trajectories, speeds, Contacts and wall hits from its detections. The model is ours, trained from scratch, and its weights never enter the repository (`docs/adr/0007-court-model-own-network-clean-data.md`).

A squash ball is a 40 mm dark sphere. In 1080p footage from behind the back wall it is 3 to 8 pixels across, often a blurred streak, and often hidden by a Player. A single frame is ambiguous, so the model looks at three consecutive frames.

## The contract (`ball-heatmap-v1`)

`ball_net.py` holds the contract and the reference code for it.

- Input: frames t-1, t and t+1, each on a 960 x 544 canvas. A portrait frame is rotated 90 degrees clockwise first. The frame is scaled to fit, centred, and padded with grey 114 (`ball_net.to_canvas`).
- Output: one `[1, 1, 272, 480]` heatmap of probabilities, stride 2.
- Cell `(row, col)` is centred on canvas pixel `((col + 0.5) * 2, (row + 0.5) * 2)`.
- Decode: the peak is the confidence. The position is the peak cell refined by a log-parabola through its neighbours. This is the court model's decode (`court_net.decode_heatmaps`), so the app can share one implementation.
- A detection is a peak of 0.5 or more. Its position is the ball's centre at frame t, or the centre of its blur streak.

The Core ML export takes three image inputs, `frame_prev`, `frame` and `frame_next`, so the app can pass pixel buffers directly. Its metadata key `rallyiq.ball.contract` names the contract.

## Data

Everything lives in `$RALLYIQ_DATA/ball/` (default `~/rallyiq-data/ball/`). Frames show people, so none of it is committed.

| Path | What |
|---|---|
| `sessions.json` | Each Session: court, role (`train`, `heldout`, `skip`), evaluation windows |
| `cameras/<session>.json` | The Session's camera, fitted from court landmarks |
| `eval/` | The evaluation set: frames, `items.jsonl`, `labels.jsonl`, candidate lists, sheets |
| `frames/<session>/<chunk>/` | Training frames, stored on the model canvas, with real-ball candidates |
| `runs/<name>/` | Checkpoints and logs |

Training reads only `train` Sessions, and never within 3 seconds of an evaluation window (`footage.Session.training_ranges`). The `heldout` Session is never read by training. It is the unseen-court test.

## Tools

| File | Role |
|---|---|
| `footage.py` | Reads frames with ffmpeg in display orientation; the Session registry |
| `court_camera.py` | Fits a pinhole camera from court floor landmarks (uses `training/court/fit_court.py`) |
| `motion.py` | Finds small dark objects that moved: candidate balls, without a model |
| `label_tool.py` | Builds and labels the evaluation set |
| `ball_factory.py` | Composites synthetic balls into real frames: the training data |
| `ball_net.py` | The network and its contract |
| `train_ball.py` | Trains the network |
| `eval_ball.py` | Measures a checkpoint on the evaluation set |
| `export_ball_coreml.py` | Exports a checkpoint to Core ML and checks parity |

## How the training data is made

`ball_factory.py` takes three consecutive real frames and draws a synthetic ball into each. The ball flies through the court in metres, with gravity, air drag and bounces off the walls and floor. The Session's camera projects it, so its position and apparent size follow from its distance. Each frame's ball is the average of discs along its path during the exposure, which gives motion blur along its velocity. Its grey level, haze from the glass, and lens blur are drawn at random. The label is the projected centre at frame t, so it is exact.

The real frames already contain a real ball that is not labeled. `ball_factory.py candidates` finds small dark moving objects in every stored frame once (`ball_factory.real_ball_candidates`). Training ignores the loss within 6 canvas pixels of each one. The network is then neither taught that a real ball is background, nor rewarded for finding it. The finder errs towards too many places: a real ball it misses is taught as background, and the misses cluster next to moving racquets and Players.

Contacts: real balls are hardest to find right beside a moving racquet, so half of the synthetic balls are placed there (`--contact-share`, default 0.5). The factory marks the pixels that change between the three real frames, takes a dense patch of them as a Player, and projects the lowest moving pixel below it to the floor as the Player's feet. Half of the Contacts land within 1.3 m of the feet, between ankle and overhead height. The other half land on the moving pixel farthest out from the Player's body, where a swung racquet's head is, at the feet's distance from the camera. The ball arrives at it slowly and leaves fast (`contact_flight`), and frame t is up to 2 frames from the Contact. Half of these balls pass behind the Player, whose moving pixels then hide them.

A ball is labeled only when its centre is in the crop, at least 30% of its ink shows, and it changes frame t by 12 grey levels somewhere. A dark ball over a dark shirt cannot be seen, so a ball that fails one of these tests is ignored, neither labeled nor taught as background (`label_kind`).

Other augmentation: random crops at 0.8 to 1.3 times the app's scale, mirror, JPEG re-compression, relighting (`train_court.relight`) and sensor noise. 120 fps footage is stored at 60 fps, and 60 fps footage is also read at every second frame, to look like 30 fps.

## The evaluation set

Frames are sampled every 0.8 to 0.9 seconds inside each Session's evaluation windows, plus extra frames inside rallies of the held-out Session. Each frame is labeled from its two neighbours on each side, with `label_tool.py`:

- `scan` shows the court with frames t-1, t and t+1 in the red, green and blue channels, amplified. Still things are grey. A flying ball is a cyan, magenta and yellow dot in a row.
- `spots` shows close-ups at 3x around a rough position, with a pixel grid.
- `set` writes a label. `--cand N` starts from motion candidate N and snaps to the centroid of the motion within 4 pixels.
- `verify` draws each label's crosshair on frame t at 4x for a final check.

Each frame is `visible` (centre labeled), `occluded` or `absent` (no ball can be seen), or `uncertain`. Uncertain frames are skipped when scoring. Tags record the phase: `flight`, `front_wall`, `side_wall`, `floor`, `racquet`, `blurred`, `dead`.

## Usage

```sh
PY=~/rallyiq-data/.venv/bin/python
$PY -m pytest -q tests

# Register a Session and fit its camera from court landmarks (check the overlay).
$PY footage.py SESSION --court SQ9 --role train --eval-window 120-140
$PY court_camera.py SESSION --landmarks lm.json --frame frame.jpg

# Evaluation set.
$PY label_tool.py extract && $PY label_tool.py propose
$PY label_tool.py scan --items 0-3
$PY label_tool.py set 12 --cand 0 --tags flight

# Training data, training, evaluation, export.
$PY ball_factory.py extract && $PY ball_factory.py candidates
$PY ball_factory.py preview --out preview.jpg
$PY train_ball.py --out ~/rallyiq-data/ball/runs/r1 --steps 4000
$PY eval_ball.py --weights ~/rallyiq-data/ball/runs/r1/last.pt --failures fail.jpg
$PY export_ball_coreml.py --weights ~/rallyiq-data/ball/runs/r1/last.pt
```

The court model's training tools (`training/court/train_court.py`) are imported for relighting, so keep both folders together.

## A long run on an NVIDIA GPU

One process composites about 74 samples a second on a cloud AMD EPYC core. An RTX PRO 6000 Blackwell trains at about 1,900 samples a second at batch 64, and the 27 cores its Runpod machine gets composite about 1,850, so that machine is balanced. A machine with fewer cores leaves its GPU waiting. Set `--workers` to the core count minus two. Copy `training/` and these parts of the data folder, then train from scratch:

```sh
# On the GPU machine: RALLYIQ_DATA holds ball/frames, ball/cameras and ball/sessions.json.
export RALLYIQ_DATA=/workspace/rallyiq-data
cd training/ball
python train_ball.py --out "$RALLYIQ_DATA"/ball/runs/long1 --steps 20000 --batch 64 --lr 4e-3 \
    --workers 25 --val-every 2000
```

Bring `runs/long1/last.pt` back and measure it with `eval_ball.py`. The evaluation set stays on the Mac.
