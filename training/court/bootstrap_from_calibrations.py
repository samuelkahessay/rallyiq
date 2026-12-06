"""
Bootstrap YOLO-pose court-keypoint labels from owned manual calibrations.

Every manual calibration a user has already done IS a labeled 10-keypoint set
(`CalibrationDraft.landmarksPx`). This converts a JSONL export of those calibrations
into YOLO-pose labels in the FROZEN channel order that the on-device
`VisionCourtKeypointDetector.landmarkOrder` expects — so training and inference agree
byte-for-byte. This is the calibration flywheel: no scraping, owned data, and it grows
every time a user taps a manual calibration.

Input JSONL, one calibration per line (extra keys ignored):
    {
      "stem": "S10_clip3_f00120",                       # output label/image basename (required)
      "width": 1920, "height": 1080,                    # frame pixel size (required)
      "landmarks_px": {"front_left": [x, y], "t_point": [x, y], ...},  # any subset of the 10
      "video": "/path/clip.mov",                        # optional, for --extract-frames
      "calibration_timestamp_ms": 4012                  # optional, for --extract-frames
    }
`landmarks_px` keys are CalibrationLandmark rawValues (front_left, t_point, ...), exactly
as `CalibrationDraft` encodes them.

Output (Ultralytics layout):
    <out>/labels/<stem>.txt    one line:  0 cx cy w h  x1 y1 v1 ... x10 y10 v10   (all normalized)
    <out>/images/<stem>.jpg    only with --extract-frames (needs ffmpeg + video + timestamp)

Missing landmarks are written with visibility 0 (x=y=0). The bbox encloses the visible
keypoints with a small margin → a single `court` instance per frame. Calibrations with
fewer than --min-keypoints visible are skipped (they would not fit a homography anyway).

These are *bootstrap* labels: project them straight from the manual taps, then correct a
sample in a keypoint tool before training. Record the dataset with manifest.py.

Run:
    python bootstrap_from_calibrations.py --cals cals.jsonl --out dataset_court_bootstrap
    python bootstrap_from_calibrations.py --cals cals.jsonl --out dataset_court_bootstrap --extract-frames
"""
import argparse
import json
import os
import subprocess
import sys

# FROZEN channel order — must byte-match VisionCourtKeypointDetector.landmarkOrder and
# court_keypoints.yaml. Do not sort or reorder.
LANDMARK_ORDER = [
    "front_left", "front_right", "short_left_wall", "short_left_outer", "t_point",
    "short_right_outer", "short_right_wall", "service_left_rear", "service_center_rear", "service_right_rear",
]


def clamp01(v):
    return min(max(v, 0.0), 1.0)


def label_line(landmarks_px, width, height, margin_frac):
    """Return (label_text, n_visible) for one calibration, or (None, n_visible) if too few."""
    pts = []  # (norm_x, norm_y) in frozen order, or None
    visible = []
    for name in LANDMARK_ORDER:
        xy = landmarks_px.get(name)
        if xy and len(xy) == 2:
            nx, ny = clamp01(xy[0] / width), clamp01(xy[1] / height)
            pts.append((nx, ny))
            visible.append((nx, ny))
        else:
            pts.append(None)
    if len(visible) < 1:
        return None, 0

    xs = [p[0] for p in visible]
    ys = [p[1] for p in visible]
    mx0, my0, mx1, my1 = min(xs), min(ys), max(xs), max(ys)
    mx0 = clamp01(mx0 - margin_frac); my0 = clamp01(my0 - margin_frac)
    mx1 = clamp01(mx1 + margin_frac); my1 = clamp01(my1 + margin_frac)
    cx, cy = (mx0 + mx1) / 2, (my0 + my1) / 2
    bw, bh = max(mx1 - mx0, 1e-4), max(my1 - my0, 1e-4)

    fields = [f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
    for p in pts:
        if p is None:
            fields += ["0.000000", "0.000000", "0"]   # visibility 0 = absent
        else:
            fields += [f"{p[0]:.6f}", f"{p[1]:.6f}", "2"]  # visibility 2 = labeled
    return "0 " + " ".join(fields), len(visible)


def extract_frame(video, timestamp_ms, dst):
    ts = max(timestamp_ms, 0) / 1000.0
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.3f}", "-i", video, "-frames:v", "1", "-q:v", "2", dst],
            capture_output=True, check=True)
        return os.path.exists(dst)
    except Exception as e:
        print(f"[warn] frame extract failed for {os.path.basename(video)} @ {ts:.3f}s: {e}", file=sys.stderr)
        return False


def main():
    ap = argparse.ArgumentParser(description="Bootstrap YOLO-pose court labels from manual calibrations.")
    ap.add_argument("--cals", required=True, help="JSONL of manual calibrations")
    ap.add_argument("--out", required=True, help="output dataset dir (labels/ [+ images/])")
    ap.add_argument("--min-keypoints", type=int, default=4, help="skip cals with fewer visible landmarks")
    ap.add_argument("--margin", type=float, default=0.02, help="bbox margin as a fraction of frame size")
    ap.add_argument("--extract-frames", action="store_true", help="pull the calibration frame via ffmpeg")
    args = ap.parse_args()

    labels_dir = os.path.join(args.out, "labels", "train")
    images_dir = os.path.join(args.out, "images", "train")
    os.makedirs(labels_dir, exist_ok=True)
    if args.extract_frames:
        os.makedirs(images_dir, exist_ok=True)

    written = skipped = frames = 0
    with open(args.cals) as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as e:
                print(f"[warn] line {lineno}: bad JSON ({e}) — skipped", file=sys.stderr)
                skipped += 1
                continue

            stem = rec.get("stem")
            width, height = rec.get("width"), rec.get("height")
            landmarks = rec.get("landmarks_px") or {}
            if not stem or not width or not height:
                print(f"[warn] line {lineno}: missing stem/width/height — skipped", file=sys.stderr)
                skipped += 1
                continue

            text, n_visible = label_line(landmarks, float(width), float(height), args.margin)
            if text is None or n_visible < args.min_keypoints:
                print(f"[skip] {stem}: {n_visible} visible < {args.min_keypoints}", file=sys.stderr)
                skipped += 1
                continue

            with open(os.path.join(labels_dir, stem + ".txt"), "w") as out:
                out.write(text + "\n")
            written += 1

            if args.extract_frames and rec.get("video") and rec.get("calibration_timestamp_ms") is not None:
                if extract_frame(rec["video"], rec["calibration_timestamp_ms"],
                                 os.path.join(images_dir, stem + ".jpg")):
                    frames += 1

    print(f"wrote {written} labels, {frames} frames, skipped {skipped} → {args.out}")
    print("Next: drop the matching frames into images/train (or use --extract-frames), correct a "
          "sample in a keypoint tool, record with manifest.py, then merge_court.py.")


if __name__ == "__main__":
    main()
