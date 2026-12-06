# Court keypoint data tools

These tools build training data for the court keypoint model, the model that gives the app an automatic Court Lock. They are model-agnostic. They produce labels and synthetic frames, not weights.

There is no trained model in this repository yet. The previous model was an Ultralytics YOLO export, which is AGPL-3.0 and cannot ship in an Apache-2.0 App Store app (see `docs/adr/0003-apache-2-no-ultralytics.md`). Until a model is retrained on a permissively licensed architecture, the app falls back to manual Court Lock.

## The keypoint contract

The 10 floor landmarks use a fixed channel order. Three places must agree on it: `court_keypoints.yaml`, `LANDMARK_ORDER` in `bootstrap_from_calibrations.py`, and `VisionCourtKeypointDetector.landmarkOrder` in `RallyIQ/Services/CourtKeypointDetector.swift`.

```
0 front_left   1 front_right   2 short_left_wall   3 short_left_outer   4 t_point
5 short_right_outer   6 short_right_wall   7 service_left_rear   8 service_center_rear   9 service_right_rear
```

The court is chiral, so do not use horizontal-flip augmentation.

## Tools

| File | Role |
|---|---|
| `court_keypoints.yaml` | Dataset config and the keypoint-order contract |
| `export_calibrations.py` | Exports manual calibrations from the app to JSONL |
| `bootstrap_from_calibrations.py` | Converts manual calibrations into keypoint labels |
| `build_v0_dataset.py` | Builds a dataset from bootstrapped labels |
| `manifest.py` | Content-addressed ledger of the clips in each dataset |
| `merge_court.py` | Merges ledger datasets into one train/val set, split by clip |
| `synth_court.py` | Renders synthetic court frames from the known court geometry |
| `fit_court.py` | Fits the court homography; every synthetic label must pass it |
| `render_cal_overlay.py` | Draws a calibration over a frame for visual checks |

Labels use the YOLO-pose text layout because it is simple and widely supported. The layout is a file format, not a dependency.

## Usage

Keep datasets outside the repository. Set `RALLYIQ_DATA` to a data directory.

```sh
uv run --python 3.12 --with numpy --with pillow --with pytest pytest -q tests
python bootstrap_from_calibrations.py --cals cals.jsonl --out "$RALLYIQ_DATA"/dataset_court_bootstrap --extract-frames
python synth_court.py --out "$RALLYIQ_DATA"/synth-smoke --n 25 --seed 7
python merge_court.py --out "$RALLYIQ_DATA"/dataset_court_all --val-videos <held-out clip names>
```

Hold out whole clips, and whole courts, for validation. A model is judged only on courts it was never trained on (see `docs/adr/0006-data-sourcing.md` for which footage may be used for training and which only for evaluation).
