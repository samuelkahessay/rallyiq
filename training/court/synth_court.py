"""Synthetic squash-court frame generator (3D pinhole projection + domain randomization).

Why this exists: The court model's real training clips are "mined out" and the framings it FAILS on
(oblique / low / through-side-glass) can't be hand-labeled because the floor landmarks are barely
in frame. But the squash court is a KNOWN RIGID geometry, so we can *manufacture* labeled frames of
any framing with pixel-perfect labels.

The 10 landmarks all lie on the floor plane (z=0), so their projection through a pinhole camera is a
homography and round-trips through `fit_court.fit()` with ~0 reprojection error — that invariant
(tests/test_synth_court.py) is the anti-poisoning gate. Walls are drawn (z>0) only for visual realism;
they never contribute to a label.

Frozen keypoint order + label format are inherited from `fit_court` and `bootstrap_from_calibrations`
so synthetic labels are byte-compatible with the real pipeline.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fit_court  # noqa: E402
import synth_scene  # noqa: E402
from bootstrap_from_calibrations import label_line  # noqa: E402  (frozen order + bbox + visibility)

# Frozen court model (imported to prevent drift from the on-device contract).
ORDER = list(fit_court.ORDER)
LANDMARKS_M = dict(fit_court.LANDMARKS_M)

# Squash singles-court floor size (metres), for placing cameras.
W_M, L_M = synth_scene.W_M, synth_scene.L_M


def intrinsics(width, height, vfov_deg=62.0):
    """Pinhole K for a given vertical FOV, square pixels, centred principal point."""
    f = (height / 2.0) / np.tan(np.radians(vfov_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0],
                     [0.0, f, height / 2.0],
                     [0.0, 0.0, 1.0]])


def look_at_extrinsics(eye, target, world_up=(0.0, 0.0, 1.0)):
    """World->camera (R, t) for camera axes +X right, +Y down, +Z forward (toward target)."""
    eye = np.asarray(eye, float)
    target = np.asarray(target, float)
    up = np.asarray(world_up, float)
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-8:  # looking straight up/down
        x = np.cross(z, np.array([0.0, 1.0, 0.0]))
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)
    t = -R @ eye
    return R, t


def project_points(pts3d, K, R, t):
    """Project N x 3 world points -> (N x 2 pixels, N depths). Depth<=0 means behind camera."""
    pts3d = np.asarray(pts3d, float).reshape(-1, 3)
    cam = (R @ pts3d.T + t.reshape(3, 1)).T  # N x 3 (camera frame)
    depth = cam[:, 2].copy()
    safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
    img = (K @ cam.T).T
    pts2d = img[:, :2] / safe.reshape(-1, 1)
    return pts2d, depth


# How often each camera placement is drawn. The app supports one Court View, behind the back
# wall looking at the front wall, so most frames come from there. The side view is kept rare.
CAMERA_REGIMES = {"behind": 0.40, "behind_high": 0.25, "oblique": 0.18, "low": 0.12, "side": 0.05}


def _sample_camera(rng, regimes=None):
    """Sample a camera position and the point it looks at, in court metres. `regimes` maps a
    placement name to its weight; the default is `CAMERA_REGIMES`."""
    regimes = regimes or CAMERA_REGIMES
    names = list(regimes)
    total = sum(regimes.values())
    regime = rng.choice(names, p=[regimes[n] / total for n in names])
    cx = 3.20
    if regime in ("behind", "behind_high"):
        z = rng.uniform(0.9, 2.4) if regime == "behind" else rng.uniform(2.4, 4.5)
        eye = [cx + rng.uniform(-2.6, 2.6), L_M + rng.uniform(0.15, 3.5), z]
        target = [cx + rng.uniform(-1.0, 1.0), rng.uniform(1.5, 6.5), rng.uniform(0.0, 1.2)]
    elif regime == "oblique":  # off toward a back corner, steep tilt through the glass
        s = rng.choice([-1.0, 1.0])
        eye = [cx + s * rng.uniform(1.8, 3.8), L_M + rng.uniform(0.1, 2.2), rng.uniform(1.3, 2.9)]
        target = [cx - s * rng.uniform(0.0, 1.6), rng.uniform(2.5, 6.0), 0.0]
    elif regime == "low":  # camera near the floor behind the glass
        eye = [cx + rng.uniform(-1.5, 1.5), L_M + rng.uniform(0.2, 2.2), rng.uniform(0.3, 1.0)]
        target = [cx + rng.uniform(-1.0, 1.0), rng.uniform(3.5, 7.5), rng.uniform(0.0, 1.1)]
    else:  # side: through a side glass wall
        s = rng.choice([-1.0, 1.0])
        eye = [cx + s * (W_M / 2 + rng.uniform(0.3, 2.6)), rng.uniform(3.0, 8.5), rng.uniform(1.2, 2.7)]
        target = [cx - s * rng.uniform(0.0, 1.2), rng.uniform(2.0, 5.5), 0.0]
    return np.array(eye, float), np.array(target, float)


def _roll(R, t, degrees):
    """Rotate the camera about its optical axis: a phone is rarely level."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    spin = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return spin @ R, spin @ t


def _sample_vfov(rng, width, height):
    """Vertical field of view for a phone's main or ultra-wide lens, or an action camera."""
    if width >= height:
        low, high = [(36, 48), (48, 70), (70, 92)][int(rng.choice(3, p=[0.45, 0.20, 0.35]))]
    else:
        low, high = [(58, 76), (76, 104)][int(rng.choice(2, p=[0.6, 0.4]))]
    return float(rng.uniform(low, high))


# --- Domain-randomization palettes --------------------------------------------------------
# Real courts are not one look. Line paint is traditional faded red, but modern glass-back courts
# also use white, yellow or blue markings; floors range from pale to dark wood, high-gloss sealed
# timber, and painted sport-court coatings. Randomizing across these stops the net from
# keying on "red line on tan wood" and is the appearance half of closing the generalization gap.
LINE_PALETTES = {
    "red":    (190, 60, 55),    # traditional faded court red
    "white":  (238, 238, 235),  # modern white markings
    "yellow": (225, 205, 70),   # yellow markings (some show/glass courts)
    "blue":   (45, 80, 170),    # blue markings (some club courts)
}

FLOOR_PALETTES = {
    "maple":       (206, 184, 150),  # pale maple / light timber
    "aged_wood":   (188, 160, 126),  # warm aged wood
    "dark_wood":   (150, 118, 84),   # darker hardwood
    "gloss_seal":  (214, 196, 164),  # high-gloss sealed timber (brighter, more sheen)
    "sport_blue":  (70, 96, 140),    # painted blue sport coating
    "sport_green": (74, 120, 92),    # painted green sport coating
    "sport_grey":  (150, 150, 156),  # painted grey sport coating
}

# Named court styles = one (line colour, floor coating) combination each, chosen for realistic
# contrast. `weight` is how often the style is drawn: most club courts are red lines on wood.
# IDs are the unit of the per-court held-out eval hook: hold a style out of training (`exclude`)
# and generate the eval set from only that style (`include`) to measure generalization to a court
# appearance the model never trained on.
COURT_STYLES = [
    {"id": "classic_red_maple",  "line": "red",    "floor": "maple",       "weight": 0.34},
    {"id": "red_aged_wood",      "line": "red",    "floor": "aged_wood",   "weight": 0.24},
    {"id": "red_dark_wood",      "line": "red",    "floor": "dark_wood",   "weight": 0.12},
    {"id": "white_gloss",        "line": "white",  "floor": "gloss_seal",  "weight": 0.09},
    {"id": "white_sport_blue",   "line": "white",  "floor": "sport_blue",  "weight": 0.09},
    {"id": "yellow_sport_green", "line": "yellow", "floor": "sport_green", "weight": 0.06},
    {"id": "yellow_sport_grey",  "line": "yellow", "floor": "sport_grey",  "weight": 0.06},
    {"id": "blue_maple",         "line": "blue",   "floor": "maple",       "weight": 0.06},
]

COURT_STYLES_BY_ID = {c["id"]: c for c in COURT_STYLES}


def sample_style(rng, include=None, exclude=None):
    """Pick a court style, optionally restricted to `include` ids and/or minus `exclude` ids.

    This is the per-court held-out eval hook: pass `exclude=[held_out]` when generating training
    data and `include=[held_out]` when generating the eval set for that court."""
    pool = COURT_STYLES
    if include is not None:
        inc = set(include)
        pool = [c for c in pool if c["id"] in inc]
    if exclude is not None:
        exc = set(exclude)
        pool = [c for c in pool if c["id"] not in exc]
    if not pool:
        raise ValueError("no court styles remain after include/exclude filter")
    weights = np.array([c["weight"] for c in pool])
    return pool[int(rng.choice(len(pool), p=weights / weights.sum()))]


def _tint(rng, base, spread=12):
    return tuple(int(np.clip(base[i] + rng.integers(-spread, spread + 1), 0, 255)) for i in range(3))


def _domain_randomize(img, rng):
    from PIL import Image, ImageEnhance, ImageFilter
    import io
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.2))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.2))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.7, 1.15))
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.8)))
    arr = np.asarray(img).astype(np.float32)
    arr += rng.standard_normal(arr.shape, dtype=np.float32) * np.float32(rng.uniform(2, 10))  # sensor noise
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.5:                                        # jpeg recompress
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=int(rng.integers(45, 92)))
        buf.seek(0); img = Image.open(buf).convert("RGB")
    return img


def _draw(rng, width, height, K, R, t, style=None):
    """Render one court scene, then apply sensor effects. `style` selects the line colour and
    floor coating (see COURT_STYLES); random if None."""
    if style is None:
        style = sample_style(rng)
    scene = synth_scene.draw_scene(
        rng, width, height, K, R, t,
        eye=-R.T @ t,
        floor_rgb=_tint(rng, FLOOR_PALETTES[style["floor"]], 18),
        line_rgb=_tint(rng, LINE_PALETTES[style["line"]], 22),
        wood=style["floor"] in synth_scene.WOOD_FLOORS,
    )
    return _domain_randomize(scene, rng)


def _project_landmarks(K, R, t, width):
    """Project the 10 floor landmarks and apply the real-footage handedness flip (u -> width-u).
    A landmark behind the camera is None; the flip is a homography, so labels still round-trip."""
    lm3d = np.array([[LANDMARKS_M[n][0], LANDMARKS_M[n][1], 0.0] for n in ORDER])
    pts2d, depth = project_points(lm3d, K, R, t)
    return {n: ([float(width - pts2d[i, 0]), float(pts2d[i, 1])] if depth[i] > 0 else None)
            for i, n in enumerate(ORDER)}


def _usable(landmarks, width, height, need=4, margin=0.10):
    """A frame is trainable if >= `need` landmarks are in front and within (a slightly padded) frame."""
    lo_x, hi_x = -margin * width, (1 + margin) * width
    lo_y, hi_y = -margin * height, (1 + margin) * height
    n = sum(1 for v in landmarks.values()
            if v is not None and lo_x <= v[0] <= hi_x and lo_y <= v[1] <= hi_y)
    return n >= need


def render_sample(rng, width=1080, height=1920, vfov_deg=None, style=None, regimes=None):
    """Return (PIL image, {landmark: [x,y] or None}) for one randomized camera. Resamples until
    the frame is trainable (>=4 landmarks in frame), so we get hard-but-labelable framings.
    `style` (a COURT_STYLES entry) fixes the line colour + floor coating; random if None."""
    from PIL import Image
    K = R = t = None
    landmarks_px = {}
    for _ in range(40):
        vf = float(vfov_deg) if vfov_deg else _sample_vfov(rng, width, height)
        K = intrinsics(width, height, vf)
        eye, target = _sample_camera(rng, regimes)
        R, t = _roll(*look_at_extrinsics(eye, target), rng.normal(0, 2.5))
        landmarks_px = _project_landmarks(K, R, t, width)
        if _usable(landmarks_px, width, height):
            break
    # _draw renders the unflipped scene; flip the image so it matches the flipped landmark u-coords.
    img = _draw(rng, width, height, K, R, t, style=style).transpose(Image.FLIP_LEFT_RIGHT)
    return img, landmarks_px


def _label_for(landmarks_px, width, height, margin=0.03):
    """YOLO-pose label for one frame. Landmarks within a slightly padded frame are labeled (vis 2);
    off-frame or behind-camera landmarks are marked absent (vis 0) rather than clamped to the edge
    (which would teach a wrong on-edge position)."""
    lo_x, hi_x = -margin * width, (1 + margin) * width
    lo_y, hi_y = -margin * height, (1 + margin) * height
    keep = {n: v for n, v in landmarks_px.items()
            if v is not None and lo_x <= v[0] <= hi_x and lo_y <= v[1] <= hi_y}
    return label_line(keep, float(width), float(height), 0.02)


def generate(n, out_dir, width=1080, height=1920, seed=0, min_kp=4,
             split="train", include_courts=None, exclude_courts=None, regimes=None):
    """Write n synthetic frames + YOLO-pose labels to <out_dir>/images/<split> and labels/<split>.

    Per-court held-out eval hook: pass `exclude_courts=[id,...]` when generating the training split
    and `include_courts=[id,...]` (plus e.g. split="val") when generating the eval split for those
    held-out courts, to measure generalization to a court appearance never seen in training."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    img_dir, lbl_dir = out / "images" / split, out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    while written < n:
        style = sample_style(rng, include=include_courts, exclude=exclude_courts)
        img, lm = render_sample(rng, width, height, style=style, regimes=regimes)
        text, n_vis = _label_for(lm, width, height)
        if text is None or n_vis < min_kp:
            continue
        stem = f"synth_{seed:03d}_{written:06d}"
        img.save(img_dir / f"{stem}.jpg", quality=int(rng.integers(80, 93)))
        (lbl_dir / f"{stem}.txt").write_text(text + "\n")
        written += 1
    return written


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Generate synthetic squash-court keypoint training data.")
    ap.add_argument("--out", help="output dataset dir (required unless --list-courts)")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1920)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="train", help="dataset split subdir (train/val/...)")
    ap.add_argument("--holdout", default="",
                    help="comma-separated court style ids to EXCLUDE from this split (per-court holdout)")
    ap.add_argument("--only-court", default="",
                    help="comma-separated court style ids to INCLUDE (build a held-out eval split)")
    ap.add_argument("--regimes", default="",
                    help="camera placement weights, e.g. behind=0.5,behind_high=0.3,low=0.2 (default: all placements)")
    ap.add_argument("--list-courts", action="store_true", help="print available court style ids and exit")
    args = ap.parse_args()
    if args.list_courts:
        for c in COURT_STYLES:
            print(f"{c['id']:22s} line={c['line']:7s} floor={c['floor']}")
        sys.exit(0)
    if not args.out:
        ap.error("--out is required unless --list-courts")
    include = [s.strip() for s in args.only_court.split(",") if s.strip()] or None
    exclude = [s.strip() for s in args.holdout.split(",") if s.strip()] or None
    regimes = {k: float(v) for k, v in (item.split("=") for item in args.regimes.split(",") if item)} or None
    if regimes and set(regimes) - set(CAMERA_REGIMES):
        ap.error(f"unknown camera placement: {sorted(set(regimes) - set(CAMERA_REGIMES))}")
    count = generate(args.n, args.out, args.width, args.height, args.seed,
                     split=args.split, include_courts=include, exclude_courts=exclude, regimes=regimes)
    print(f"wrote {count} synthetic frames + labels -> {args.out} (split={args.split})")
