"""Refine a court homography so the projected court lines land on the lines visible in the image.

The keypoint network gives a fit that agrees with itself but can sit a few pixels off the painted
lines, which is 3 to 15 cm on the floor. `refine` starts from that fit and, for every painted floor
line and every floor/wall junction, searches across the projected line for the line's centre. Then it
refits the homography so those centres lie on the projected court lines. The search radius shrinks
over three rounds (12, 6, then 3 px at 1920 px).

Give it a per-pixel median of a fixed camera's frames, so Players mostly vanish. A single frame also
works, but less reliably. The refit is kept only when lines in both directions support it, it fits
them better than the input fit did, and no single line decides it. Otherwise the input fit comes back
unchanged. Numpy only, so the app can port it with Accelerate.

Run:
  # Fixed-camera clips: refine the clip's Court Lock on the median of its frames, scored in metres.
  python refine_court.py --weights run/last.pt --clips "$RALLYIQ_DATA"/own-clips-heldout

  # Labeled single frames (YOLO-pose layout): refine each lockable fit on its own frame.
  python refine_court.py --weights run/last.pt --dataset "$RALLYIQ_DATA"/court-eval
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fit_court import BOX, L_M, LANDMARKS_M, LINE_M, SHORT_Y, SVC_Y, W_M  # noqa: E402

# Court lines in metres: (name, axis, value, start, end). Axis "x" is the line x = value for y from
# start to end. Painted lines are 50 mm stripes, measured at their centres. Junctions are the creases
# where the floor meets a wall. The back wall is never measured, but samples keep clear of it.
PAINTED = [
    ("short", "y", SHORT_Y, 0.0, W_M),
    ("left_box_rear", "y", SVC_Y, 0.0, BOX),
    ("right_box_rear", "y", SVC_Y, W_M - BOX, W_M),
    ("half", "x", W_M / 2, SHORT_Y, L_M),
    ("left_box_side", "x", BOX, SHORT_Y, SVC_Y),
    ("right_box_side", "x", W_M - BOX, SHORT_Y, SVC_Y),
]
JUNCTIONS = [("front", "y", 0.0, 0.0, W_M), ("left_wall", "x", 0.0, 0.0, L_M), ("right_wall", "x", W_M, 0.0, L_M)]
BACK_WALL = ("back", "y", L_M, 0.0, W_M)

RADII_PX = (12.0, 6.0, 3.0)   # search radius per round, at 1920 px
STEP_PX = 0.5                 # spacing of profile samples across a line
SPACING_PX = 6.0              # spacing of samples along a line
JUNCTION_WIDTH_PX = 1.5       # expected width of a floor/wall crease
MIN_CONTRAST = 6.0            # colour distance (0-255) between a line and the floor beside it
MIN_SNR = 3.0                 # contrast over the colour noise of the floor beside the line
HUBER_PX = 2.0                # residuals beyond this count linearly, not quadratically
PRIOR_PX = 4.0                # how far the refit may move a landmark of the input fit for free
MIN_SAMPLES_PER_LINE = 5
MAX_LOO_SHIFT_M = 0.05        # dropping any one line may move the floor at most this far
MAX_SHIFT_PX = 20.0           # largest move of an in-image landmark, at 1920 px


def refine(H, image, radii=RADII_PX):
    """Refine `H` (court metres -> image pixels) against `image`, an (h, w, 3) RGB array.

    Returns `(H_out, report)`. `H_out` is the refit when `report["accepted"]`, else `H` itself.
    """
    image = np.asarray(image, dtype=np.float32)
    scale = max(image.shape[:2]) / 1920
    H0 = np.asarray(H, dtype=float)
    H0 = H0 / H0[2, 2]
    prior = _prior(H0, image.shape)
    current, report = H0, {"accepted": False, "rounds": []}
    for radius in radii:
        samples = measure(current, image, radius * scale)
        if len(samples[0]) < 2 * MIN_SAMPLES_PER_LINE:
            report["reason"] = f"{len(samples[0])} line samples"
            return H, report
        fitted = _fit(current, *_stack(samples, prior))
        if fitted is None:
            report["reason"] = "refit failed"
            return H, report
        current = fitted
        report["rounds"].append({"radius_px": radius * scale, "samples": len(samples[0])})
    accepted, reason, checks = _guard(H0, current, samples, prior, image.shape)
    report.update(checks, accepted=accepted, reason=reason)
    return (current if accepted else H), report


def measure(H, image, radius):
    """Line-centre samples near each projected court line: `(points (n, 2), lines (n, 3), names (n,))`.

    `lines` holds each sample's court line as homogeneous coefficients (a, b, c), a*x + b*y + c = 0.
    """
    segments = {}
    for line in PAINTED + JUNCTIONS + [BACK_WALL]:
        _, px, _ = _stations(H, line, image.shape, 0.0, 2.0)
        if len(px) >= 2:
            segments[line[0]] = (px[0], px[-1])
    points, lines, names = [], [], []
    for line in PAINTED + JUNCTIONS:
        name, axis, value, _, _ = line
        s, px, direction = _stations(H, line, image.shape, radius + 16.0, SPACING_PX)
        if len(px) < 3:
            continue
        normal = np.array([-direction[1], direction[0]])
        if line in PAINTED:
            width = _stripe_width(H, axis, value, s, normal)
        else:
            width = np.full(len(px), JUNCTION_WIDTH_PX * max(image.shape[:2]) / 1920)
        # Room for the search, a band, and the floor on both sides of it (see _stripe_centres).
        reach = radius + width.max() / 2 + 1.0 + max(2.0, width.max() / 2) + 1.0
        offsets = np.arange(-np.ceil(reach / STEP_PX), np.ceil(reach / STEP_PX) + 1) * STEP_PX
        keep = _clear_of_other_lines(line, px, normal, offsets, segments, H)
        if keep.sum() < 3:
            continue
        px, width = px[keep], width[keep]
        q = px[:, None, :] + offsets[None, :, None] * normal
        centre = _stripe_centres(_bilinear(image, q[..., 0], q[..., 1]), width, radius)
        found = np.isfinite(centre)
        points.append(px[found] + centre[found, None] * normal)
        lines.append(np.repeat(_court_line(axis, value)[None], found.sum(), axis=0))
        names += [name] * int(found.sum())
    if not points:
        return np.zeros((0, 2)), np.zeros((0, 3)), np.array([], dtype=str)
    return np.concatenate(points), np.concatenate(lines), np.array(names)


def _stripe_centres(profile, width, radius):
    """Sub-pixel centre (px from the middle of each profile) of a band, or NaN if none is clear.

    A band is a run of `width` px whose colour differs, in the same direction, from both sides of it:
    paint on floor, or the shadowed crease where a wall meets the floor. The search takes the strongest
    band within `radius`. Its centre is the midpoint of the two half-height crossings, each measured
    against the colour on its own side, so a wall brighter than the floor does not shift it.
    """
    n, length, _ = profile.shape
    half = np.maximum(1, np.round(width / 2 / STEP_PX)).astype(int)
    gap = int(round(1.0 / STEP_PX))
    band = np.maximum(int(round(2.0 / STEP_PX)), half)
    cumulative = np.concatenate([np.zeros((n, 1, 3)), np.cumsum(profile, axis=1)], axis=1)
    middle = length // 2
    reach = int(round(radius / STEP_PX))
    candidates = np.arange(middle - reach, middle + reach + 1)[None, :]

    def mean(lo, hi):
        lo, hi = np.clip(lo, 0, length - 1), np.clip(hi, 0, length - 1)
        total = (np.take_along_axis(cumulative, (hi + 1)[..., None].repeat(3, -1), 1)
                 - np.take_along_axis(cumulative, lo[..., None].repeat(3, -1), 1))
        return total / (hi - lo + 1)[..., None]

    k, b = half[:, None], band[:, None]
    inside = mean(candidates - k, candidates + k)
    left_side = mean(candidates - k - gap - b, candidates - k - gap - 1)
    right_side = mean(candidates + k + gap + 1, candidates + k + gap + b)
    to_left, to_right = inside - left_side, inside - right_side
    contrast = np.where((to_left * to_right).sum(-1) > 0,
                        np.minimum(np.linalg.norm(to_left, axis=-1), np.linalg.norm(to_right, axis=-1)), 0.0)
    best = contrast.argmax(1)
    strength = contrast[np.arange(n), best]

    centres = np.full(n, np.nan)
    for i in np.flatnonzero(strength >= MIN_CONTRAST):
        c, h, w = candidates[0, best[i]], half[i], band[i]
        l0, l1, r0, r1 = c - h - gap - w, c - h - gap - 1, c + h + gap + 1, c + h + gap + w
        if l0 < 0 or r1 >= length:
            continue
        side_left, side_right = profile[i, l0:l1 + 1], profile[i, r0:r1 + 1]
        noise = np.sqrt(0.5 * (side_left.var(0).sum() + side_right.var(0).sum()))
        if strength[i] < MIN_SNR * noise:
            continue
        colour = profile[i, c - h:c + h + 1].mean(0) - (side_left.mean(0) + side_right.mean(0)) / 2
        colour /= np.linalg.norm(colour)
        signal = (profile[i] * colour).sum(1)
        peak = c - h - gap + int(np.argmax(signal[c - h - gap:c + h + gap + 1]))
        left_level = (signal[peak] + (side_left.mean(0) * colour).sum()) / 2
        right_level = (signal[peak] + (side_right.mean(0) * colour).sum()) / 2
        first = peak
        while first > l1 and signal[first - 1] > left_level:
            first -= 1
        last = peak
        while last < r0 and signal[last + 1] > right_level:
            last += 1
        rise = first - 1 + (left_level - signal[first - 1]) / max(signal[first] - signal[first - 1], 1e-9)
        fall = last + (signal[last] - right_level) / max(signal[last] - signal[last + 1], 1e-9)
        centre = ((rise + fall) / 2 - middle) * STEP_PX
        if abs(centre) <= radius and (fall - rise) * STEP_PX <= 2.5 * width[i] + 2.5:
            centres[i] = centre
    return centres


def _fit(H, points, lines, weights):
    """Robust Levenberg-Marquardt refit: each point should lie on its court line, in image pixels.

    Solves for G = inverse(H) (image -> court) in normalized coordinates, where a point-to-line
    distance and its derivative are short closed forms. Returns the refit H, or None.
    """
    t_image = _normalizer(points)
    t_court = _normalizer(np.array([[0.0, 0.0], [W_M, 0.0], [W_M, L_M], [0.0, L_M]]))
    p = np.c_[points, np.ones(len(points))] @ t_image.T
    court = lines @ np.linalg.inv(t_court)
    per_px = t_image[0, 0]
    try:
        G = t_court @ np.linalg.inv(H) @ np.linalg.inv(t_image)
    except np.linalg.LinAlgError:
        return None
    G /= np.linalg.norm(G)

    def residuals(G):
        image_lines = court @ G
        length = np.hypot(image_lines[:, 0], image_lines[:, 1])
        return (image_lines * p).sum(1) / length, image_lines, length

    r, image_lines, length = residuals(G)
    damping = 1e-3
    for _ in range(50):
        size = np.abs(r) / per_px
        w = weights * np.where(size <= HUBER_PX, 1.0, HUBER_PX / np.maximum(size, 1e-12))
        normal = image_lines / length[:, None]
        normal[:, 2] = 0.0
        J = (court[:, :, None] * (p - r[:, None] * normal)[:, None, :]).reshape(-1, 9) / length[:, None]
        A = np.einsum("ni,n,nj->ij", J, w, J)
        g = np.einsum("ni,n,n->i", J, w, r)
        cost = (w * r * r).sum()
        while True:
            step = np.linalg.solve(A + damping * (np.diag(np.diag(A)) + 1e-12 * np.eye(9)), -g)
            trial = G + step.reshape(3, 3)
            trial /= np.linalg.norm(trial)
            rt, lt, nt = residuals(trial)
            if (w * rt * rt).sum() < cost:
                G, r, image_lines, length = trial, rt, lt, nt
                damping = max(damping / 3, 1e-9)
                break
            damping *= 4
            if damping > 1e8:
                break
        if damping > 1e8 or np.abs(step).max() < 1e-10:
            break
    try:
        H_new = np.linalg.inv(np.linalg.inv(t_court) @ G @ t_image)
    except np.linalg.LinAlgError:
        return None
    return H_new / H_new[2, 2]


def _guard(H0, H, samples, prior, shape):
    """Keep the refit only if it rests on enough lines, beats the input fit, and is stable.

    Returns `(accepted, reason, checks)`.
    """
    points, lines, names = samples
    near = np.abs(_distances(H, points, lines)) <= 1.5 * max(shape[:2]) / 1920
    counts = {n: int((near & (names == n)).sum()) for n in sorted(set(names))}
    used = [line for line in PAINTED + JUNCTIONS if counts.get(line[0], 0) >= MIN_SAMPLES_PER_LINE]
    across = {line[2] for line in used if line[1] == "y"}
    along = {line[2] for line in used if line[1] == "x"}
    before = float(np.median(np.abs(_distances(H0, points, lines))))
    after = float(np.median(np.abs(_distances(H, points, lines))))
    loo = _leave_one_line_out(H, samples, prior, [line[0] for line in used])
    shift = _largest_landmark_shift(H0, H, shape) * 1920 / max(shape[:2])
    checks = {"samples_per_line": counts, "median_residual_px": {"before": before, "after": after},
              "loo_shift_m": loo, "max_landmark_shift_px": shift}
    if len(across) < 2 or len(along) < 2:
        return False, f"lines in both directions: {len(across)} across, {len(along)} along", checks
    if after >= before:
        return False, "residual did not drop", checks
    if max(loo.values()) > MAX_LOO_SHIFT_M:
        worst = max(loo, key=loo.get)
        return False, f"dropping {worst} moves the floor {loo[worst] * 100:.1f} cm", checks
    if shift > MAX_SHIFT_PX:
        return False, f"a landmark moved {shift:.1f} px", checks
    return True, "ok", checks


def _leave_one_line_out(H, samples, prior, used):
    """For each line, how far (m, mean over the landmarks) the floor moves when it is left out."""
    points, lines, names = samples
    probes = np.array(list(LANDMARKS_M.values()))
    pixels = _project(H, probes)
    moves = {}
    for name in used:
        keep = names != name
        refit = _fit(H, *_stack((points[keep], lines[keep], names[keep]), prior))
        if refit is None:
            moves[name] = float("inf")
            continue
        moves[name] = float(np.linalg.norm(_project(np.linalg.inv(refit), pixels) - probes, axis=1).mean())
    return moves


def _prior(H0, shape):
    """Each in-image landmark of the input fit, as two weak point-on-line rows (x and y)."""
    h, w = shape[:2]
    points, lines = [], []
    for x, y in LANDMARKS_M.values():
        v = H0 @ np.array([x, y, 1.0])
        p = v[:2] / v[2]
        if v[2] > 0 and 0 <= p[0] < w and 0 <= p[1] < h:
            points += [p, p]
            lines += [_court_line("x", x), _court_line("y", y)]
    sigma = PRIOR_PX * max(shape[:2]) / 1920
    return np.array(points).reshape(-1, 2), np.array(lines).reshape(-1, 3), np.full(len(points), 1 / sigma ** 2)


def _stack(samples, prior):
    points, lines, _ = samples
    return (np.r_[points, prior[0]], np.r_[lines, prior[1]], np.r_[np.ones(len(points)), prior[2]])


def _stations(H, line, shape, margin, spacing):
    """Points along a court line whose projection is in the image, about `spacing` px apart.

    Returns `(court positions along the line, image points, image direction)`.
    """
    _, axis, value, start, end = line
    s = np.linspace(start, end, 600)
    v = np.c_[_court_points(axis, value, s), np.ones(len(s))] @ H.T
    px = v[:, :2] / v[:, 2:3]
    h, w = shape[:2]
    inside = ((v[:, 2] > 0) & (px[:, 0] > margin) & (px[:, 0] < w - 1 - margin)
              & (px[:, 1] > margin) & (px[:, 1] < h - 1 - margin))
    picked, last = [], None
    for i in np.flatnonzero(inside):
        if last is None or np.hypot(*(px[i] - px[last])) >= spacing:
            picked.append(i)
            last = i
    if len(picked) < 2:
        return s[picked], px[picked], None
    direction = px[picked[-1]] - px[picked[0]]
    return s[picked], px[picked], direction / np.linalg.norm(direction)


def _clear_of_other_lines(line, px, normal, offsets, segments, H):
    """Stations whose profile stays clear of every crossing court line."""
    name, axis, value, _, _ = line
    profile = px[:, None, :] + offsets[None, ::4, None] * normal
    keep = np.ones(len(px), bool)
    for other in PAINTED + JUNCTIONS + [BACK_WALL]:
        if other[0] == name or other[0] not in segments or (other[1] == axis and other[2] == value):
            continue
        a, b = segments[other[0]]
        clearance = (_stripe_width(H, other[1], other[2], np.array([(other[3] + other[4]) / 2]),
                                   _unit_normal(b - a)).max() if other in PAINTED else 2.0)
        gap = _segment_distance(profile.reshape(-1, 2), a, b).reshape(profile.shape[:2]).min(1)
        keep &= gap > clearance / 2 + 4.0
    return keep


def _stripe_width(H, axis, value, s, normal):
    """Image width, across the line, of a painted stripe LINE_M wide at the court positions `s`."""
    lo = _project(H, _court_points(axis, value - LINE_M / 2, s))
    hi = _project(H, _court_points(axis, value + LINE_M / 2, s))
    return np.abs(((hi - lo) * normal).sum(1))


def _distances(H, points, lines):
    """Signed pixel distance of each point from its court line projected through H."""
    image_lines = lines @ np.linalg.inv(H)
    return ((image_lines[:, :2] * points).sum(1) + image_lines[:, 2]) / np.hypot(image_lines[:, 0], image_lines[:, 1])


def _largest_landmark_shift(H0, H, shape):
    h, w = shape[:2]
    court = np.array(list(LANDMARKS_M.values()))
    before, after = _project(H0, court), _project(H, court)
    inside = (before[:, 0] >= 0) & (before[:, 0] < w) & (before[:, 1] >= 0) & (before[:, 1] < h)
    return float(np.linalg.norm(after - before, axis=1)[inside].max()) if inside.any() else 0.0


def _project(H, points):
    v = np.c_[points, np.ones(len(points))] @ H.T
    return v[:, :2] / v[:, 2:3]


def _court_points(axis, value, s):
    s = np.asarray(s, dtype=float)
    fixed = np.full_like(s, value)
    return np.c_[fixed, s] if axis == "x" else np.c_[s, fixed]


def _court_line(axis, value):
    return np.array([1.0, 0.0, -value]) if axis == "x" else np.array([0.0, 1.0, -value])


def _unit_normal(d):
    return np.array([-d[1], d[0]]) / np.linalg.norm(d)


def _segment_distance(points, a, b):
    d = b - a
    t = np.clip(((points - a) * d).sum(1) / max(d @ d, 1e-12), 0, 1)
    return np.linalg.norm(points - (a + t[:, None] * d), axis=1)


def _normalizer(points):
    centre = points.mean(axis=0)
    spread = np.sqrt(((points - centre) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / spread if spread > 1e-9 else 1.0
    return np.array([[s, 0, -s * centre[0]], [0, s, -s * centre[1]], [0, 0, 1]])


def _bilinear(image, x, y):
    h, w = image.shape[:2]
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    top = image[y0, x0] * (1 - fx) + image[y0, x0 + 1] * fx
    bottom = image[y0 + 1, x0] * (1 - fx) + image[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def _score(name, H_net, H_truth, image, floor_error_m):
    """Refine one Court Lock and score it before and after, in metres on the floor."""
    start = time.perf_counter()
    H_out, report = refine(H_net, image)
    seconds = time.perf_counter() - start
    before, after = floor_error_m(H_net, H_truth), floor_error_m(H_out, H_truth)
    outcome = "kept" if report["accepted"] else "rejected: " + report["reason"]
    print(f"{name:24s} before {before[0] * 100:5.1f}/{before[1] * 100:5.1f} cm  "
          f"after {after[0] * 100:5.1f}/{after[1] * 100:5.1f} cm  {seconds:4.2f} s  {outcome}", flush=True)
    return {"name": name, "accepted": report["accepted"], "reason": report["reason"],
            "before": before, "after": after}


def _summary(rows):
    """Mean and worst floor error (m) over the scored fits, before and after, and what was rejected."""
    if not rows:
        return {"fits": 0}
    before, after = np.array([r["before"] for r in rows]), np.array([r["after"] for r in rows])
    return {"fits": len(rows), "kept": sum(r["accepted"] for r in rows),
            "floor_error_m_mean": {"before": round(float(before[:, 0].mean()), 4),
                                   "after": round(float(after[:, 0].mean()), 4)},
            "floor_error_m_worst": {"before": round(float(before[:, 1].max()), 4),
                                    "after": round(float(after[:, 1].max()), 4)},
            "rejected": {r["name"]: r["reason"] for r in rows if not r["accepted"]}}


def main():
    ap = argparse.ArgumentParser(description="Score line refinement of the court fit, before and after.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--clips", action="append", default=[],
                    help="directory of fixed-camera clips, each with frames and a cal.json (repeatable)")
    ap.add_argument("--dataset", help="labeled dataset root (images/<split>, labels/<split>)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from PIL import Image

    import eval_court
    import fit_court
    from train_court import read_pose_label

    model = eval_court.load_model(args.weights, args.device)
    for root in args.clips:
        rows = []
        for clip in sorted(p for p in Path(root).iterdir() if (p / "cal.json").is_file()):
            frames = sorted(clip.glob("*.jpg"))
            picks = [frames[i] for i in np.linspace(0, len(frames) - 1, min(30, len(frames))).astype(int)]
            images = [Image.open(f).convert("RGB") for f in picks]
            _, fit = eval_court.clip_fit([eval_court.predict(model, im, args.device) for im in images])
            truth = json.loads((clip / "cal.json").read_text())["landmarks_px"]
            H_truth = fit_court.fit({n: v for n, v in truth.items() if v is not None})[0]
            if fit is None or not fit[3]:
                print(f"{clip.name:24s} no Court Lock")
                continue
            median = np.median(np.stack([np.asarray(im) for im in images]), axis=0)
            rows.append(_score(clip.name, fit[0], H_truth, median, eval_court.floor_error_m))
        print(json.dumps({"clips": root, **_summary(rows)}, indent=2))
    if args.dataset:
        rows = []
        for image_path in sorted((Path(args.dataset) / "images" / args.split).glob("*.jpg")):
            label = Path(args.dataset) / "labels" / args.split / (image_path.stem + ".txt")
            if not label.is_file():
                continue
            img = Image.open(image_path).convert("RGB")
            truth = read_pose_label(label, *img.size)
            H_truth = fit_court.fit({n: v for n, v in truth.items() if v is not None})[0]
            fit = eval_court.fit_prediction(eval_court.predict(model, img, args.device))
            if fit is None or not fit[3]:
                print(f"{image_path.stem:24s} no Court Lock")
                continue
            rows.append(_score(image_path.stem, fit[0], H_truth, np.asarray(img), eval_court.floor_error_m))
        print(json.dumps({"dataset": args.dataset, **_summary(rows)}, indent=2))


if __name__ == "__main__":
    main()
