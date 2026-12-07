# Court keypoint model tools

These tools build, train, evaluate and export the court keypoint model, the model that gives the app an automatic Court Lock.

The model is a small heatmap network written for this project and trained from scratch (`docs/adr/0007-court-model-own-network-clean-data.md`). The repository holds the code and the labels. Weights, datasets and footage stay outside it.

## The keypoint contract

The 10 floor landmarks use a fixed channel order. Four places must agree on it: `court_keypoints.yaml`, `LANDMARK_ORDER` in `bootstrap_from_calibrations.py`, `fit_court.ORDER`, and `VisionCourtKeypointDetector.landmarkOrder` in `RallyIQ/Services/CourtKeypointDetector.swift`.

```
0 front_left   1 front_right   2 short_left_wall   3 short_left_outer   4 t_point
5 short_right_outer   6 short_right_wall   7 service_left_rear   8 service_center_rear   9 service_right_rear
```

The court is chiral, so do not use horizontal-flip augmentation.

The model's input and output are the `heatmap-v1` contract, written at the top of `court_net.py`. The app refuses a model whose metadata does not name that contract and this landmark order.

## Tools

| File | Role |
|---|---|
| `court_net.py` | The network, the heatmap contract, and the reference decode |
| `train_court.py` | Trains the network from datasets on disk, or from frames rendered on the fly |
| `eval_court.py` | Scores a checkpoint with the app's own Court Lock gates, on labeled or unlabeled frames |
| `export_court_coreml.py` | Exports a checkpoint to the Core ML package the app loads |
| `package_court_release.py` | Packages a checkpoint for release: Core ML, ONNX, safetensors, each checked against PyTorch |
| `export_court_tflite.py` | Exports a checkpoint to TensorFlow Lite, in its own environment |
| `compare_swift_parity.py` | Compares the app's Swift detector with this reference on the same frames |
| `refine_court.py` | Refines a court fit against the lines visible in the image; the app's `CourtLineRefiner` ports it |
| `compare_refine_parity.py` | Compares the app's Swift line refiner with `refine_court.py` on the same median image |
| `synth_court.py` | Samples cameras and renders labeled synthetic court frames |
| `synth_scene.py` | Draws one synthetic court scene: surfaces, glass, players, lighting |
| `fetch_cc0_textures.py` | Downloads the CC0 photo textures the renderer uses |
| `autolabel_clip.py` | Labels a static-camera clip with the model, gated by court geometry |
| `fetch_eval_frames.py` | Rebuilds the evaluation set from `eval/court_eval_v1.jsonl` |
| `fit_court.py` | Fits the court homography; every label must pass it |
| `build_v0_dataset.py` | Turns one calibration per clip into labels for every frame of the clip |
| `bootstrap_from_calibrations.py` | Converts manual calibrations into keypoint labels |
| `export_calibrations.py` | Exports manual calibrations from the app to JSONL |
| `manifest.py` | Content-addressed ledger of the clips in each dataset |
| `merge_court.py` | Merges ledger datasets into one train/val set, split by clip |
| `render_cal_overlay.py` | Draws a calibration over a frame for visual checks |
| `court_keypoints.yaml` | Dataset config and the keypoint-order contract |

Labels use the YOLO-pose text layout because it is simple and widely supported. The layout is a file format, not a dependency.

## Train a model

Keep datasets, textures and runs outside the repository. Set `RALLYIQ_DATA` to a data directory. The training tools need PyTorch, and the export needs coremltools.

```sh
# 1. Photo textures for the renderer (CC0). Without them the renderer draws procedural surfaces.
python fetch_cc0_textures.py --out "$RALLYIQ_DATA"/textures
export RALLYIQ_TEXTURES="$RALLYIQ_DATA"/textures

# 2. A synthetic dataset. Use a different --seed per process to render in parallel.
python synth_court.py --out "$RALLYIQ_DATA"/court-synth --n 60000 --seed 1 --width 768 --height 432

# 3. Train. Add more --data directories to mix in real labeled clips.
python train_court.py --out "$RALLYIQ_DATA"/court-run --steps 60000 --batch 64 --data "$RALLYIQ_DATA"/court-synth

# 4. Score it on courts it has never seen.
python fetch_eval_frames.py --manifest eval/court_eval_v1.jsonl --out "$RALLYIQ_DATA"/court-eval
python eval_court.py --weights "$RALLYIQ_DATA"/court-run/last.pt --dataset "$RALLYIQ_DATA"/court-eval

# 5. Export into the app. The package is ignored by git; the next app build bundles it.
python export_court_coreml.py --weights "$RALLYIQ_DATA"/court-run/last.pt
```

To ship a model, run `package_court_release.py` and `export_court_tflite.py` into one folder, publish the folder on Hugging Face (`skahessay/squash-court-keypoint-s`) with a version tag, and update the version and hash in `scripts/fetch-court-model`. Builds that only need the published model run that script instead of training.

## Add real footage

Real clips may be trained on only if `docs/adr/0006-data-sourcing.md` allows it. Record each source and its license before you use it.

```sh
python autolabel_clip.py --weights run/last.pt --frames clip_frames/ --out-cal clip.cal.json --out-overlay clip.jpg
python build_v0_dataset.py --out "$RALLYIQ_DATA"/court-real --clip clip.cal.json clip_frames/ train
```

`autolabel_clip.py` accepts a clip only when the court geometry holds across its frames. Look at the overlay before you train on the clip: a wrong court that is consistent with itself can pass.

## Evaluate

`eval/court_eval_v1.jsonl` lists the evaluation frames as public video IDs, timestamps and our labels. The frames are fetched to your machine for evaluation only. Hold out whole clips and whole courts: a model is judged only on courts it was never trained on.

To check the app itself, replay fixed-camera clips (frames plus a `cal.json`, the layout `eval_court.py --clips` reads) through the app's Court Lock pipeline in the simulator. Run it from the repository root, then compare the Swift detector with this reference:

```sh
TEST_RUNNER_RALLYIQ_COURT_CLIPS="$RALLYIQ_DATA"/court-clips TEST_RUNNER_RALLYIQ_COURT_REPLAY_OUT="$PWD"/replay \
  xcodebuild test -project RallyIQ.xcodeproj -scheme RallyIQ \
  -destination "platform=iOS Simulator,name=iPhone 17 Pro" -parallel-testing-enabled NO \
  -only-testing:RallyIQTests/CourtLockReplayTests
python training/court/compare_swift_parity.py --weights run/last.pt --clips "$RALLYIQ_DATA"/court-clips \
  --report replay/court-replay-court-clips.json
python training/court/compare_refine_parity.py --clips "$RALLYIQ_DATA"/court-clips \
  --report replay/court-replay-court-clips.json
```

The report holds, per clip, the frames and seconds to Court Lock, the fit, and the floor error in centimetres against the clip's `cal.json`, for the network fit and for the locked fit, which is the line-refined fit when the refiner accepted it. After the first Court Lock the test keeps feeding the clip through five re-checks and reports how many re-check frames paused tracking, how many times the fit was swapped, and the floor error of the final fit. A clip comes from one fixed camera, so a paused frame or a swap is a false alarm, and the test fails on a swap. With parallel testing on, the printed lines do not reach the xcodebuild log; the JSON report has the same numbers. `compare_refine_parity.py` runs `refine_court.py` on the frame median the app refined against, from the same network fit, and prints how far apart the two refined fits put the floor.

## Tests

```sh
uv run --python 3.12 --with numpy --with pillow --with pytest pytest -q tests
```

Tests that need PyTorch are skipped when it is not installed.
