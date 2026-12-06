"""
Build a v0 court-keypoint dataset from owned calibrations + already-extracted static-court frames.

The court is STATIC within a clip, so one calibration labels EVERY frame of that clip (static-court
propagation). This turns real glass-court footage plus the
manual-cal landmarks into a YOLO-pose dataset with perfect projected labels and zero hand-labeling.

CLIP-SPLIT: pass whole clips to train or val (no temporal leakage — frames from one clip never
straddle the split). Images are symlinked (no copy).

Run:
  python build_v0_dataset.py --out "$RALLYIQ_DATA"/dataset_court_v0 \
     --clip <cal.json> <frames_dir> train --clip <cal2.json> <frames2_dir> val [--stride 4]
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bootstrap_from_calibrations import label_line  # noqa: E402  (frozen order + bbox logic)

IMG_EXTS = (".jpg", ".jpeg", ".png")


def add_clip(cal_path, frames_dir, out, split, stride, margin, width, height):
    cal = json.load(open(cal_path))
    landmarks = cal.get("landmarks_px") or {}
    if not landmarks:
        sys.exit(f"{cal_path}: no landmarks_px")
    # Normalize by EACH clip's real frame size (clips span 1080p / 4K / portrait); a cal's pixels
    # are in its own native resolution, so a global default would corrupt 4K/portrait labels.
    frames0 = sorted(f for f in os.listdir(frames_dir) if f.lower().endswith(IMG_EXTS))
    if frames0:
        from PIL import Image
        width, height = Image.open(os.path.join(frames_dir, frames0[0])).size
    text, visible = label_line(landmarks, float(width), float(height), margin)
    if text is None:
        sys.exit(f"{cal_path}: only {visible} landmarks — too few")

    frames = sorted(f for f in os.listdir(frames_dir) if f.lower().endswith(IMG_EXTS))[::stride]
    img_dir = os.path.join(out, "images", split)
    lbl_dir = os.path.join(out, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    for fn in frames:
        src = os.path.abspath(os.path.join(frames_dir, fn))
        dst = os.path.join(img_dir, fn)
        if not os.path.exists(dst):
            try:
                os.symlink(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        with open(os.path.join(lbl_dir, os.path.splitext(fn)[0] + ".txt"), "w") as f:
            f.write(text + "\n")
    return len(frames), visible


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", nargs=3, action="append", metavar=("CAL", "FRAMES", "SPLIT"),
                    required=True, help="calibration json, frames dir, split (train|val)")
    ap.add_argument("--stride", type=int, default=4, help="keep every Nth frame (static court -> dedupe)")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    args = ap.parse_args()

    if os.path.exists(args.out) and os.listdir(args.out):
        sys.exit(f"--out {args.out!r} exists and is non-empty; pick a fresh dir.")

    print(f"{'clip':28} {'split':5} {'frames':>6} {'kpts':>5}")
    print("-" * 50)
    totals = {}
    for cal, frames_dir, split in args.clip:
        n, visible = add_clip(cal, frames_dir, args.out, split, args.stride, args.margin, args.width, args.height)
        totals[split] = totals.get(split, 0) + n
        print(f"{os.path.basename(frames_dir):28} {split:5} {n:>6} {visible:>5}")
    print("-" * 50)
    for split, n in totals.items():
        print(f"TOTAL {split}: {n} frames")
    print(f"\ndataset at {args.out}")


if __name__ == "__main__":
    main()
