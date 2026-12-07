"""Evaluate a court keypoint checkpoint the way the app uses it.

For each frame the tool predicts the 10 landmarks, fits the court homography with `fit_court`
(the same solver the app runs), and reports whether the frame would give a Court Lock.

Three modes:

  # Labeled frames (YOLO-pose layout): keypoint error and how far the fitted court is from truth.
  python eval_court.py --weights run/last.pt --dataset "$RALLYIQ_DATA"/court-eval

  # Fixed-camera clips: Court Lock from many frames, close to the app's, scored in metres on the floor.
  python eval_court.py --weights run/last.pt --clips "$RALLYIQ_DATA"/court-clips

  # Unlabeled frames: draw the predicted court over each frame for a visual check.
  python eval_court.py --weights run/last.pt --frames frames/ --out overlays/

A model is judged only on courts it was never trained on (docs/adr/0006-data-sourcing.md).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import court_net  # noqa: E402
import fit_court  # noqa: E402

# PyTorch is imported only where a model runs, so the court geometry checks below work without it.

# The app's gates (RallyIQ/Services/CourtCalibrator.swift, CalibrationData).
MIN_CONFIDENCE = 0.5
MIN_LANDMARKS_FOR_LOCK = 8
COURT_CORNERS_M = [(0.0, 0.0), (fit_court.W_M, 0.0), (fit_court.W_M, fit_court.L_M), (0.0, fit_court.L_M),
                   fit_court.LANDMARKS_M["t_point"]]


def load_model(weights, device="cpu"):
    import torch
    state = torch.load(weights, map_location="cpu")
    model = court_net.build_model(state.get("width", 1.0))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def predict(model, img, device="cpu"):
    """PIL image -> `{landmark: (x, y, confidence)}` in source pixels, for every landmark."""
    import torch
    from train_court import letterbox_image
    x = torch.from_numpy(letterbox_image(img)[None]).to(device)
    with torch.no_grad():
        heatmaps = model(x)[0].cpu().numpy()
    out = {}
    for name, (mx, my, confidence) in zip(fit_court.ORDER, court_net.decode_heatmaps(heatmaps)):
        sx, sy = court_net.to_source_xy((mx, my), *img.size)
        out[name] = (sx, sy, confidence)
    return out


def is_plausible_court(H):
    """Port of `CourtHomography.projectsPlausibleCourt`: the landmarks lie in front of the camera,
    and the part of the court in front of the camera projects to a convex, consistently wound shape.

    A camera close behind the back wall with a wide lens can have a back corner of the court
    behind it while every landmark is in view; that court is real, so only the part in front is
    judged. A fit to non-floor features (glass bars, wall corners) puts landmarks behind the
    camera or folds the court, and is rejected.
    """
    def w(x, y):
        return float(H[2] @ np.array([x, y, 1.0]))

    landmark_w = [w(*fit_court.LANDMARKS_M[n]) for n in fit_court.ORDER]
    if min(abs(v) for v in landmark_w) < 1e-9 or len({v > 0 for v in landmark_w}) != 1:
        return False
    front = 1.0 if landmark_w[0] > 0 else -1.0
    eps = 1e-3 * max(abs(v) for v in landmark_w)
    corners = [np.array(c, float) for c in COURT_CORNERS_M[:4]]
    visible = []
    for i in range(4):  # clip the court to the half-plane in front of the camera
        a, b = corners[i], corners[(i + 1) % 4]
        wa, wb = front * w(*a), front * w(*b)
        if wa > eps:
            visible.append(a)
        if (wa > eps) != (wb > eps):
            visible.append(a + (eps - wa) / (wb - wa) * (b - a))
    if len(visible) < 3:
        return False
    projected = [fit_court._apply(H, p) for p in visible]
    winding = 0.0
    for i in range(len(projected)):
        a, b, c = projected[i], projected[(i + 1) % len(projected)], projected[(i + 2) % len(projected)]
        cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(cross) < 1e-6:
            return False
        sign = 1.0 if cross > 0 else -1.0
        if winding == 0:
            winding = sign
        elif sign != winding:
            return False
    return True


def fit_prediction(prediction):
    """Fit the court from confident keypoints. Returns `(H, inliers, rms, lockable)` or None."""
    confident = {n: [p[0], p[1]] for n, p in prediction.items() if p[2] >= MIN_CONFIDENCE}
    result = fit_court.fit(confident)
    if result is None:
        return None
    H, inliers, rms = result
    lockable = len(inliers) >= MIN_LANDMARKS_FOR_LOCK and is_plausible_court(H)
    return H, inliers, rms, lockable


# Floor points where two fits are compared: a grid over the whole court.
DIVERGENCE_GRID_M = [(x, y) for x in np.linspace(0, fit_court.W_M, 5) for y in np.linspace(0, fit_court.L_M, 9)]


def court_divergence_px(H_a, H_b, size):
    """Largest gap, in pixels, between two fits over the floor points `H_b` puts inside the
    `size` (width, height) frame.

    Points outside the frame are left out: when the camera sits close behind the back wall, the
    back corners project far outside the image, where two fits that agree on everything visible
    can still differ by tens of pixels. Returns infinity when no grid point is in view.
    """
    width, height = size
    gaps = []
    for m in DIVERGENCE_GRID_M:
        pb = fit_court._apply(H_b, m)
        if 0 <= pb[0] <= width and 0 <= pb[1] <= height:
            gaps.append(float(np.linalg.norm(fit_court._apply(H_a, m) - pb)))
    return max(gaps) if gaps else float("inf")


# Floor positions spread over the court, in metres, where a fit's error is measured.
FLOOR_PROBES_M = [(x, y) for x in (0.8, 3.2, 5.6) for y in (1.5, 4.0, 5.44, 7.0, 9.0)]


def floor_error_m(H, H_truth):
    """How far a fit misplaces a Player on the floor, in metres: `(mean, worst)` over the court.

    Each probe is a true floor position. Its pixel under the true court is mapped back to the
    floor through the fitted court, as the app does with a Player's feet.
    """
    inverse = np.linalg.inv(H)
    errors = []
    for probe in FLOOR_PROBES_M:
        pixel = fit_court._apply(H_truth, probe)
        errors.append(float(np.linalg.norm(fit_court._apply(inverse, pixel) - np.array(probe))))
    return float(np.mean(errors)), float(np.max(errors))


def clip_fit(predictions, min_share=0.4):
    """Court Lock for a fixed camera, close to the app's: the median of each landmark over the
    frames that saw it confidently, then one fit. Unlike the app, a landmark must be seen in
    `min_share` of the frames. Returns `(median prediction, fit or None)`."""
    needed = max(3, int(np.ceil(min_share * len(predictions))))
    median = {}
    for name in fit_court.ORDER:
        seen = [(p[name][0], p[name][1]) for p in predictions if p[name][2] >= MIN_CONFIDENCE]
        if len(seen) >= needed:
            xs, ys = zip(*seen)
            median[name] = (float(np.median(xs)), float(np.median(ys)), 1.0)
        else:
            median[name] = (0.0, 0.0, 0.0)
    return median, fit_prediction(median)


def draw_overlay(img, prediction, fit):
    img = img.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    scale = max(img.size) / 960
    if fit is not None:
        H, _, rms, lockable = fit
        color = (0, 230, 0) if lockable else (255, 170, 0)
        for a, b in fit_court.COURT_LINES_M:
            pa, pb = fit_court._apply(H, a), fit_court._apply(H, b)
            draw.line([pa[0], pa[1], pb[0], pb[1]], fill=color, width=max(2, int(2 * scale)))
        draw.text((8, 8), f"{'LOCK' if lockable else 'no lock'} rms={rms:.1f}px", fill=color)
    else:
        draw.text((8, 8), "no fit", fill=(255, 60, 60))
    r = 5 * scale
    for index, name in enumerate(fit_court.ORDER):
        x, y, confidence = prediction[name]
        if confidence < 0.2:
            continue
        color = (255, 40, 40) if confidence >= MIN_CONFIDENCE else (255, 255, 0)
        draw.ellipse([x - r, y - r, x + r, y + r], outline=color, width=max(2, int(2 * scale)))
        draw.text((x + r + 2, y - r), f"{index}:{confidence:.2f}", fill=color)
    return img


def evaluate_dataset(model, root, split, device):
    """Keypoint error and lock quality over a labeled dataset. Errors are in 1080p-equivalent pixels."""
    from train_court import read_pose_label
    root = Path(root)
    errors, divergences, floor, frames, locks, wrong_locks, missed, false_pos = [], [], [], 0, 0, 0, 0, 0
    for image_path in sorted((root / "images" / split).glob("*.jpg")):
        label_path = root / "labels" / split / (image_path.stem + ".txt")
        if not label_path.is_file():
            continue
        img = Image.open(image_path).convert("RGB")
        truth = read_pose_label(label_path, *img.size)
        to_1080 = 1920 / max(img.size)
        prediction = predict(model, img, device)
        frames += 1
        for name in fit_court.ORDER:
            x, y, confidence = prediction[name]
            if truth[name] is None:
                false_pos += confidence >= MIN_CONFIDENCE
            elif confidence >= MIN_CONFIDENCE:
                errors.append(float(np.hypot(x - truth[name][0], y - truth[name][1])) * to_1080)
            else:
                missed += 1
        fit = fit_prediction(prediction)
        truth_fit = fit_court.fit({n: v for n, v in truth.items() if v is not None})
        if fit is not None and fit[3]:
            locks += 1
            if truth_fit is not None:
                divergence = court_divergence_px(fit[0], truth_fit[0], img.size) * to_1080
                divergences.append(divergence)
                wrong_locks += divergence > 60
                floor.append(floor_error_m(fit[0], truth_fit[0])[0])
    return {
        "frames": frames,
        "keypoint_error_px_mean": float(np.mean(errors)) if errors else None,
        "keypoint_error_px_p90": float(np.percentile(errors, 90)) if errors else None,
        "missed_keypoints": missed,
        "false_keypoints": false_pos,
        "lock_rate": locks / max(frames, 1),
        "wrong_lock_rate": wrong_locks / max(frames, 1),
        "court_divergence_px_median": float(np.median(divergences)) if divergences else None,
        "court_divergence_px_p90": float(np.percentile(divergences, 90)) if divergences else None,
        "floor_error_m_median": float(np.median(floor)) if floor else None,
    }


def evaluate_clips(model, root, device, max_frames=30):
    """Court Lock per fixed-camera clip, scored against the clip's true calibration.

    `root` holds one directory per clip: its frames and a `cal.json` with `landmarks_px`.
    """
    rows = []
    for clip in sorted(p for p in Path(root).iterdir() if (p / "cal.json").is_file()):
        frames = sorted(clip.glob("*.jpg"))
        if not frames:
            continue
        picks = [frames[i] for i in np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).astype(int)]
        predictions = [predict(model, Image.open(f).convert("RGB"), device) for f in picks]
        truth = json.loads((clip / "cal.json").read_text())["landmarks_px"]
        H_truth = fit_court.fit({n: v for n, v in truth.items() if v is not None})[0]
        _, fit = clip_fit(predictions)
        row = {"clip": clip.name, "frames": len(picks), "lock": bool(fit is not None and fit[3])}
        if row["lock"]:
            row["floor_error_m_mean"], row["floor_error_m_worst"] = (round(v, 3) for v in floor_error_m(fit[0], H_truth))
        rows.append(row)
    locked = [r for r in rows if r["lock"]]
    return {
        "clips": len(rows),
        "lock_rate": len(locked) / max(len(rows), 1),
        "floor_error_m_median": float(np.median([r["floor_error_m_mean"] for r in locked])) if locked else None,
        "floor_error_m_worst": max((r["floor_error_m_worst"] for r in locked), default=None),
        "per_clip": rows,
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate a court keypoint checkpoint.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--dataset", help="labeled dataset root (images/<split>, labels/<split>)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--clips", help="directory of fixed-camera clips, each with frames and a cal.json")
    ap.add_argument("--frames", help="directory of unlabeled frames to overlay")
    ap.add_argument("--out", help="directory for overlay images (with --frames)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model = load_model(args.weights, args.device)
    if args.dataset:
        print(json.dumps(evaluate_dataset(model, args.dataset, args.split, args.device), indent=2))
    if args.clips:
        print(json.dumps(evaluate_clips(model, args.clips, args.device), indent=2))
    if args.frames:
        out = Path(args.out) if args.out else Path(args.frames) / "overlays"
        out.mkdir(parents=True, exist_ok=True)
        for path in sorted(Path(args.frames).glob("*.jpg")):
            img = Image.open(path).convert("RGB")
            prediction = predict(model, img, args.device)
            fit = fit_prediction(prediction)
            confident = sum(1 for p in prediction.values() if p[2] >= MIN_CONFIDENCE)
            status = "no fit" if fit is None else f"rms={fit[2]:.1f}px inliers={len(fit[1])} lock={fit[3]}"
            print(f"{path.name}: keypoints={confident}/10 {status}")
            draw_overlay(img, prediction, fit).save(out / path.name, quality=90)


if __name__ == "__main__":
    main()
