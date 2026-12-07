"""Label a static-camera clip with the current model, and accept it only if the geometry holds.

The camera does not move within a clip, so the court sits at the same pixels in every frame. The
tool predicts the landmarks on each frame, takes the per-landmark median across frames, and fits
the rigid court model to the medians. The clip is accepted only when the fit uses enough
landmarks, projects a plausible court, has a low reprojection error, and agrees with the frames
that lock on their own. An accepted clip gets one calibration that `build_v0_dataset.py` turns
into labels for every frame.

A pass here is not proof: a wrong but self-consistent court can pass. Look at the overlay before
you train on a clip. Only label footage that may be trained on (docs/adr/0006-data-sourcing.md).

Run:
  python autolabel_clip.py --weights run/last.pt --frames clip_frames/ \
      --out-cal clip.cal.json --out-overlay clip.overlay.jpg
  # exit 0: accepted, exit 3: rejected (the reason is printed)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fit_court  # noqa: E402
from eval_court import (MIN_LANDMARKS_FOR_LOCK, clip_fit, court_divergence_px, draw_overlay,  # noqa: E402
                        fit_prediction, is_plausible_court, load_model, predict)


def label_clip(model, frame_paths, max_rms_frac=0.008, agree_frac=0.03, min_agreeing=0.7, device="cpu"):
    """Returns `(calibration dict or None, reason, middle frame, median prediction, fit)`."""
    predictions, size = [], None
    for path in frame_paths:
        img = Image.open(path).convert("RGB")
        if size is None:
            size = img.size
        elif img.size != size:
            return None, f"frame sizes differ: {path.name}", None, None, None
        predictions.append(predict(model, img, device))
    middle = Image.open(frame_paths[len(frame_paths) // 2]).convert("RGB")
    longest = max(size)

    median, fit = clip_fit(predictions)
    if fit is None:
        return None, "no fit from the median landmarks", middle, median, None
    H, inliers, rms, _ = fit
    if len(inliers) < MIN_LANDMARKS_FOR_LOCK:
        return None, f"only {len(inliers)} landmarks agree with one court", middle, median, fit
    if not is_plausible_court(H):
        return None, "the fitted court is not a plausible view", middle, median, fit
    if rms > max_rms_frac * longest:
        return None, f"reprojection error {rms:.1f}px is too high", middle, median, fit

    # Frames that lock on their own must mostly land on the clip's court. A moving camera, or a
    # second court in view, shows up here as locks that disagree.
    frame_fits = [f for f in (fit_prediction(p) for p in predictions) if f is not None and f[3]]
    agreeing = sum(1 for f in frame_fits if court_divergence_px(f[0], H, size) <= agree_frac * longest)
    if agreeing < max(3, min_agreeing * len(frame_fits)):
        return None, f"only {agreeing} of {len(frame_fits)} locking frames agree with the clip's court", middle, median, fit

    landmarks = {n: [round(float(v), 1) for v in fit_court._apply(H, m)] for n, m in fit_court.LANDMARKS_M.items()}
    calibration = {
        "ok": True, "landmarks_px": landmarks, "width": size[0], "height": size[1],
        "reprojection_error_px": round(rms, 2), "inliers": inliers,
        "frames": len(predictions), "locking_frames": len(frame_fits), "agreeing_frames": agreeing,
        "source": "autolabel",
    }
    return calibration, "accepted", middle, median, fit


def main():
    ap = argparse.ArgumentParser(description="Label a static-camera clip with the model, gated by geometry.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--frames", required=True, help="directory of frames from one static-camera clip")
    ap.add_argument("--out-cal", required=True)
    ap.add_argument("--out-overlay", help="where to draw the fitted court, for the visual check")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    frames = sorted(Path(args.frames).glob("*.jpg"))
    if len(frames) < 3:
        sys.exit(f"{args.frames}: need at least 3 frames")
    model = load_model(args.weights, args.device)
    calibration, reason, middle, median, fit = label_clip(model, frames, device=args.device)
    if args.out_overlay and middle is not None and median is not None:
        draw_overlay(middle, median, fit).save(args.out_overlay, quality=90)
    if calibration is None:
        print(f"rejected: {reason}")
        sys.exit(3)
    Path(args.out_cal).write_text(json.dumps(calibration, indent=2))
    print(f"accepted: rms {calibration['reprojection_error_px']}px, "
          f"{calibration['agreeing_frames']} of {calibration['locking_frames']} locking frames agree")


if __name__ == "__main__":
    main()
