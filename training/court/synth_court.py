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
from bootstrap_from_calibrations import label_line  # noqa: E402  (frozen order + bbox + visibility)

# Frozen court model (imported to prevent drift from the on-device contract).
ORDER = list(fit_court.ORDER)
LANDMARKS_M = dict(fit_court.LANDMARKS_M)
FLOOR_LINES_M = list(fit_court.COURT_LINES_M)  # floor line segments in metres

# Squash singles-court dimensions (metres) for wall rendering.
W_M, L_M = 6.40, 9.75
FRONT_WALL_H, BACK_WALL_H = 4.57, 2.13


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


def _sample_camera(rng):
    """Sample a camera across framing regimes, biased toward the ones v1 FAILS on
    (oblique / low / through-side-glass), which is the whole reason this generator exists."""
    regime = rng.choice(["behind", "behind_high", "oblique", "low", "side"],
                        p=[0.26, 0.20, 0.26, 0.14, 0.14])
    cx = 3.20
    if regime in ("behind", "behind_high"):
        z = rng.uniform(1.5, 2.4) if regime == "behind" else rng.uniform(2.6, 3.7)
        eye = [cx + rng.uniform(-1.3, 1.3), L_M + rng.uniform(0.2, 2.8), z]
        target = [cx + rng.uniform(-0.8, 0.8), rng.uniform(3.0, 6.5), 0.0]
    elif regime == "oblique":  # off toward a back corner, steep tilt through the glass
        s = rng.choice([-1.0, 1.0])
        eye = [cx + s * rng.uniform(1.8, 3.8), L_M + rng.uniform(0.1, 2.2), rng.uniform(1.3, 2.9)]
        target = [cx - s * rng.uniform(0.0, 1.6), rng.uniform(2.5, 6.0), 0.0]
    elif regime == "low":  # camera near the floor behind the glass
        eye = [cx + rng.uniform(-1.5, 1.5), L_M + rng.uniform(0.2, 2.2), rng.uniform(0.5, 1.2)]
        target = [cx + rng.uniform(-1.0, 1.0), rng.uniform(3.5, 7.5), rng.uniform(0.0, 1.1)]
    else:  # side: through a side glass wall
        s = rng.choice([-1.0, 1.0])
        eye = [cx + s * (W_M / 2 + rng.uniform(0.3, 2.6)), rng.uniform(3.0, 8.5), rng.uniform(1.2, 2.7)]
        target = [cx - s * rng.uniform(0.0, 1.2), rng.uniform(2.0, 5.5), 0.0]
    return np.array(eye, float), np.array(target, float)


CEIL_H = 5.5  # nominal ceiling height for the drawn plane

# Filled planes (painter's-sorted at render time): floor, front/side walls, ceiling.
_PLANES = [
    ("floor", [(0, 0, 0), (W_M, 0, 0), (W_M, L_M, 0), (0, L_M, 0)]),
    ("front", [(0, 0, 0), (W_M, 0, 0), (W_M, 0, FRONT_WALL_H), (0, 0, FRONT_WALL_H)]),
    ("left",  [(0, 0, 0), (0, L_M, 0), (0, L_M, BACK_WALL_H), (0, 0, FRONT_WALL_H)]),
    ("right", [(W_M, 0, 0), (W_M, L_M, 0), (W_M, L_M, BACK_WALL_H), (W_M, 0, FRONT_WALL_H)]),
    ("ceil",  [(0, 0, CEIL_H), (W_M, 0, CEIL_H), (W_M, L_M, CEIL_H), (0, L_M, CEIL_H)]),
]

# Red court lines that live on the walls (z>0), for realism.
WALL_LINES_M = [
    [(0, 0, FRONT_WALL_H), (W_M, 0, FRONT_WALL_H)],   # front-wall out line
    [(0, 0, 1.78), (W_M, 0, 1.78)],                   # front-wall service line
    [(0, 0, 0.48), (W_M, 0, 0.48)],                   # tin (top of board)
    [(0, 0, FRONT_WALL_H), (0, L_M, BACK_WALL_H)],    # left out line (slopes down to back)
    [(W_M, 0, FRONT_WALL_H), (W_M, L_M, BACK_WALL_H)],# right out line
    [(0, L_M, BACK_WALL_H), (W_M, L_M, BACK_WALL_H)], # back-wall top
]

# --- Domain-randomization palettes --------------------------------------------------------
# Real courts are not one look. Line paint is traditional faded red, but modern glass-back courts
# also use white or (occasionally) yellow markings; floors range from pale to dark wood, high-gloss
# sealed timber, and painted sport-court coatings. Randomizing across these stops the net from
# keying on "red line on tan wood" and is the appearance half of closing the generalization gap.
LINE_PALETTES = {
    "red":    (190, 60, 55),    # traditional faded court red
    "white":  (238, 238, 235),  # modern white markings
    "yellow": (225, 205, 70),   # yellow markings (some show/glass courts)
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
# contrast. IDs are the unit of the per-court held-out eval hook: hold a style out of training
# (`exclude`) and generate the eval set from only that style (`include`) to measure generalization
# to a court appearance the model never trained on.
COURT_STYLES = [
    {"id": "classic_red_maple",  "line": "red",    "floor": "maple"},
    {"id": "red_aged_wood",      "line": "red",    "floor": "aged_wood"},
    {"id": "red_dark_wood",      "line": "red",    "floor": "dark_wood"},
    {"id": "white_gloss",        "line": "white",  "floor": "gloss_seal"},
    {"id": "white_sport_blue",   "line": "white",  "floor": "sport_blue"},
    {"id": "yellow_sport_green", "line": "yellow", "floor": "sport_green"},
    {"id": "yellow_sport_grey",  "line": "yellow", "floor": "sport_grey"},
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
    return pool[int(rng.integers(0, len(pool)))]


_NEAR = 0.05  # metres in front of the camera to clip against


def _to_cam(pts3d, R, t):
    return (R @ np.asarray(pts3d, float).reshape(-1, 3).T + t.reshape(3, 1)).T


def _proj_cam(pts_cam, K):
    z = np.where(np.abs(pts_cam[:, 2]) < 1e-9, 1e-9, pts_cam[:, 2])
    img = (K @ pts_cam.T).T
    return img[:, :2] / z.reshape(-1, 1)


def _clip_poly_near(poly_cam):
    """Sutherland–Hodgman clip a camera-space polygon against z >= _NEAR."""
    out = []
    n = len(poly_cam)
    for i in range(n):
        a, b = poly_cam[i], poly_cam[(i + 1) % n]
        a_in, b_in = a[2] >= _NEAR, b[2] >= _NEAR
        if a_in:
            out.append(a)
        if a_in != b_in:
            s = (_NEAR - a[2]) / (b[2] - a[2])
            out.append(a + s * (b - a))
    return np.array(out) if len(out) >= 3 else None


def _clip_seg_near(a, b):
    if a[2] < _NEAR and b[2] < _NEAR:
        return None
    if a[2] < _NEAR:
        a = a + (_NEAR - a[2]) / (b[2] - a[2]) * (b - a)
    elif b[2] < _NEAR:
        b = b + (_NEAR - b[2]) / (a[2] - b[2]) * (a - b)
    return np.array([a, b])


def _fill_plane(d, corners3d, R, t, K, color):
    clipped = _clip_poly_near(_to_cam(corners3d, R, t))
    if clipped is None:
        return
    d.polygon([tuple(p) for p in _proj_cam(clipped, K)], fill=color)


def _seg(d, a, b, R, t, K, color, w):
    clipped = _clip_seg_near(*_to_cam([a, b], R, t))
    if clipped is None:
        return
    p = _proj_cam(clipped, K)
    d.line([p[0, 0], p[0, 1], p[1, 0], p[1, 1]], fill=color, width=w)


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
    arr += rng.normal(0, rng.uniform(2, 10), arr.shape)          # sensor noise
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.5:                                        # jpeg recompress
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=int(rng.integers(45, 92)))
        buf.seek(0); img = Image.open(buf).convert("RGB")
    return img


def _draw(rng, width, height, K, R, t, style=None):
    """Render a stylized-but-structurally-correct squash court: filled planes (painter's order),
    court lines on floor + walls, optional player occluders + glass haze, then DR. `style` selects
    the line colour + floor coating (see COURT_STYLES); random if None."""
    from PIL import Image, ImageDraw
    if style is None:
        style = sample_style(rng)
    floor_base = FLOOR_PALETTES[style["floor"]]
    line_base = LINE_PALETTES[style["line"]]
    base = {
        "floor": _tint(rng, floor_base, 18),         # wood / sealed / painted sport coating
        "front": _tint(rng, (232, 232, 230), 10),   # white plaster
        "left":  _tint(rng, (226, 226, 226), 10),
        "right": _tint(rng, (226, 226, 226), 10),
        "ceil":  _tint(rng, (208, 210, 214), 12),   # grey ceiling
    }
    line_col = _tint(rng, line_base, 22)             # court line paint (red / white / yellow)
    img = Image.new("RGB", (width, height), base["ceil"])
    d = ImageDraw.Draw(img, "RGBA")

    # painter's algorithm: fill planes far -> near
    order = sorted(_PLANES, key=lambda pc: -np.mean(_to_cam(pc[1], R, t)[:, 2]))
    for name, corners in order:
        _fill_plane(d, corners, R, t, K, base[name])

    lw = max(2, int(round(width / 300)))
    for a, b in FLOOR_LINES_M:
        _seg(d, (a[0], a[1], 0.0), (b[0], b[1], 0.0), R, t, K, line_col, lw)
    for a, b in WALL_LINES_M:
        _seg(d, a, b, R, t, K, line_col, lw)

    # 0–2 player occluders standing on the floor (narrow torso capsule + head, not blobs)
    for _ in range(int(rng.integers(0, 3))):
        px, py = rng.uniform(0.4, W_M - 0.4), rng.uniform(1.5, L_M - 0.5)
        feet = _to_cam([(px, py, 0.0)], R, t)[0]
        head = _to_cam([(px, py, rng.uniform(1.55, 1.9))], R, t)[0]
        if feet[2] <= _NEAR or head[2] <= _NEAR:
            continue
        f = _proj_cam(feet[None], K)[0]; h = _proj_cam(head[None], K)[0]
        ph = abs(f[1] - h[1])
        if ph < 12 or ph > height * 1.6:   # skip degenerate / frame-filling
            continue
        bw = ph * rng.uniform(0.10, 0.16)          # half torso width
        shirt = tuple(int(c) for c in rng.integers(25, 130, 3))
        skin = tuple(int(c) for c in rng.integers(70, 160, 3))
        a = int(rng.integers(190, 245))
        neck = h[1] + ph * 0.16
        d.rounded_rectangle([h[0] - bw, neck, h[0] + bw, f[1]], radius=bw * 0.7, fill=shirt + (a,))
        hr = bw * 0.9
        d.ellipse([h[0] - hr, h[1], h[0] + hr, h[1] + 2 * hr], fill=skin + (a,))

    # glass haze / reflection streaks (through-the-glass look)
    if rng.random() < 0.7:
        haze = int(rng.integers(8, 40))
        d.rectangle([0, 0, width, height], fill=(255, 255, 255, haze))
        for _ in range(int(rng.integers(0, 3))):
            x0 = rng.integers(0, width)
            d.line([x0, 0, x0 + rng.integers(-60, 60), height],
                   fill=(255, 255, 255, int(rng.integers(30, 90))), width=int(rng.integers(4, 18)))

    return _domain_randomize(img, rng)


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


def render_sample(rng, width=1080, height=1920, vfov_deg=None, style=None):
    """Return (PIL image, {landmark: [x,y] or None}) for one randomized camera. Resamples until
    the frame is trainable (>=4 landmarks in frame), so we get hard-but-labelable framings.
    `style` (a COURT_STYLES entry) fixes the line colour + floor coating; random if None."""
    from PIL import Image
    K = R = t = None
    landmarks_px = {}
    for _ in range(40):
        vf = float(vfov_deg) if vfov_deg else float(rng.uniform(52, 74))
        K = intrinsics(width, height, vf)
        eye, target = _sample_camera(rng)
        R, t = look_at_extrinsics(eye, target)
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
             split="train", include_courts=None, exclude_courts=None):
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
        img, lm = render_sample(rng, width, height, style=style)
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
    count = generate(args.n, args.out, args.width, args.height, args.seed,
                     split=args.split, include_courts=include, exclude_courts=exclude)
    print(f"wrote {count} synthetic frames + labels -> {args.out} (split={args.split})")
