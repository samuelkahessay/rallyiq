"""Training samples for the ball network, made from real Sessions without hand labels.

A sample is three consecutive real frames with a synthetic ball composited into them, so the
label is known exactly. The ball flies through the real court in metres (gravity, air drag,
bounces off the walls and floor), and the Session's camera (`court_camera.py`) projects it, so
its position, apparent size and motion blur match its distance and speed.

The real frames already contain a real, unlabeled ball. Where `motion.ball_candidates` finds a
small dark object moving in frame t, the loss is ignored within `IGNORE_RADIUS`, so the network is
neither taught that a real ball is background nor taught to find it from a guess.

  python ball_factory.py extract            # store training frames from the registry
  python ball_factory.py preview --out s.jpg  # look at composited samples next to real balls

Stored frames are canvas images (`ball_net.to_canvas`), so the training input is a crop of exactly
what the app feeds the network. Frames live in `$RALLYIQ_DATA/ball/frames/<session>/<chunk>/`.
"""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ball_net  # noqa: E402
import court_camera  # noqa: E402
import footage  # noqa: E402
import motion  # noqa: E402

FRAMES_DIR = footage.BALL_DATA / "frames"
CHUNK_S, CHUNK_EVERY_S = 6.0, 20.0
CROP_W, CROP_H = 512, 288
IGNORE_RADIUS = 6.0       # canvas pixels around a real-ball candidate
MAX_IGNORE = 24
CANDIDATES_VERSION = 2    # bump to recompute the stored real-ball candidates
CANDIDATE_MIN_SCORE = 3.0
BALL_RADIUS_M = 0.020
GRAVITY = 9.81
SIM_DT = 1 / 600
SIM_STEPS = 1500          # 2.5 s of flight
CONTACT_SHARE = 0.5       # share of balls placed at a Contact by a moving Player
CONTACT_STEPS = 180       # 0.3 s on each side of a Contact
CONTACT_FRAMES = 2        # frame t is up to this many frames before or after the Contact
REACH_M = 1.3             # how far from a Player's feet the racquet meets the ball
MOVING_LUM = 15.0         # luminance change that marks a moving Player or racquet
MIN_COVERAGE = 0.3        # a ball with less visible ink is neither labeled nor taught as background
MIN_CONTRAST = 12.0       # grey levels a labeled ball must change frame t by


# --- Flight -----------------------------------------------------------------------------------

def simulate(rng, n, start=None, launch_speed=None, steps=SIM_STEPS):
    """`n` ball flights through the court, `[n, steps, 3]` positions in metres.

    Each flight starts at racquet height somewhere on court, or at `start` `[n, 3]`, and is aimed
    at the front wall (sometimes a side wall first, sometimes high and slow), then bounces until
    it runs out of time. `launch_speed` `[n]` in m/s replaces the drawn speeds.
    """
    W, L, r = court_camera.W_M, court_camera.L_M, BALL_RADIUS_M
    p = np.stack([rng.uniform(0.3, W - 0.3, n), rng.uniform(2.0, L - 0.3, n), rng.uniform(0.1, 2.2, n)], 1)
    if start is not None:
        p = np.asarray(start, np.float64).reshape(n, 3).copy()
    kind = rng.random(n)
    target = np.stack([rng.uniform(0.1, W - 0.1, n), np.zeros(n), rng.uniform(0.5, 4.4, n)], 1)
    boast = kind < 0.15
    side = np.where(rng.random(n) < 0.5, 0.0, W)
    target[boast] = np.stack([side, rng.uniform(2.0, 8.0, n), rng.uniform(0.3, 2.5, n)], 1)[boast]
    lob = (kind >= 0.15) & (kind < 0.3)
    target[lob, 2] = rng.uniform(3.0, 4.5, lob.sum())
    speed = np.where(rng.random(n) < 0.6, rng.uniform(15, 45, n), rng.uniform(5, 15, n))
    speed = np.where(rng.random(n) < 0.15, rng.uniform(40, 62, n), speed)
    speed[lob] = rng.uniform(6, 14, lob.sum())
    if launch_speed is not None:
        speed = np.asarray(launch_speed, np.float64)
    d = target - p
    dist = np.linalg.norm(d, axis=1, keepdims=True)
    v = d / dist * speed[:, None]
    v[:, 2] += GRAVITY * (dist[:, 0] / speed) / 2   # aim up by the drop over the flight
    drag = rng.uniform(0.011, 0.020, n)[:, None]      # 0.5 rho Cd A / m, per metre
    e_floor, e_wall = rng.uniform(0.35, 0.6, n), rng.uniform(0.3, 0.6, n)
    out = np.empty((n, steps, 3), np.float32)
    for step in range(steps):
        out[:, step] = p
        speed_now = np.linalg.norm(v, axis=1, keepdims=True)
        v = v - SIM_DT * drag * speed_now * v
        v[:, 2] -= SIM_DT * GRAVITY
        p = p + SIM_DT * v
        for axis, low, high, e in ((0, r, W - r, e_wall), (1, r, L - r, e_wall), (2, r, np.inf, e_floor)):
            hit_low, hit_high = p[:, axis] < low, p[:, axis] > high
            for hit, bound in ((hit_low, low), (hit_high, high)):
                if hit.any():
                    p[hit, axis] = 2 * bound - p[hit, axis]
                    v[hit, axis] = -v[hit, axis] * e[hit]
                    others = [a for a in range(3) if a != axis]
                    v[np.ix_(hit, others)] *= 0.85
    return out


def position_at(flight, t):
    """Linearly interpolated position at time `t` seconds into a flight `[steps, 3]`."""
    s = np.clip(np.asarray(t) / SIM_DT, 0, len(flight) - 1.001)
    i = np.floor(s).astype(int)
    w = (s - i)[..., None]
    return flight[i] * (1 - w) + flight[i + 1] * w


def contact_flight(rng, point):
    """A Contact at `point`: the ball arrives, the racquet hits it, and it leaves.

    Returns `(flight, t_contact)`, with the ball at `point` at time `t_contact`. The arriving leg
    is a flight launched backwards from the Contact and played in reverse: gravity is the same
    either way in time, and over a few frames the drag that breaks the symmetry is small. It
    arrives slower than it leaves, as after the front wall.
    """
    start = np.repeat(np.asarray(point, np.float64)[None], 2, axis=0)
    legs = simulate(rng, 2, start=start, launch_speed=[rng.uniform(4, 20), rng.uniform(10, 50)], steps=CONTACT_STEPS)
    return np.concatenate([legs[0, ::-1], legs[1, 1:]]), (CONTACT_STEPS - 1) * SIM_DT


# --- Players ----------------------------------------------------------------------------------

def moving_masks(frames, threshold=MOVING_LUM):
    """`[3, H, W]` bool for frames t-1, t, t+1: pixels unlike another of the frames.

    These are the moving Players and racquets in that frame, the parts that can hide a ball. A
    Player's trunk overlaps itself between frames, so a pixel unlike either other frame counts;
    the mask then also holds the background a Player has just uncovered, a small excess.
    """
    lum = motion.luminance(np.stack(frames))
    masks = []
    for i in range(3):
        j, k = [n for n in range(3) if n != i]
        masks.append(np.maximum(np.abs(lum[i] - lum[j]), np.abs(lum[i] - lum[k])) > threshold)
    return np.stack(masks)


def floor_point(cam, uv):
    """The court floor point `(x, y, 0)` seen at pixel `uv`, or None if that ray misses the floor."""
    K, R, t = court_camera.as_arrays(cam)
    ray = R.T @ np.linalg.solve(K, [uv[0], uv[1], 1.0])
    eye = -R.T @ t
    if ray[2] > -1e-6:
        return None
    return eye - eye[2] / ray[2] * ray


def contact_point(moving, cam, rng, mode=None, cell=4, min_density=0.25):
    """A Contact by a moving Player, `(x, y, z)` metres, or None.

    `moving` is frame t's moving mask. A Player is a dense patch of moving pixels; a cell of it is
    drawn at random, and the lowest moving pixel below it is taken as the Player's feet. In
    `"reach"` mode the Contact lands within `REACH_M` of the feet, between ankle and overhead
    height. In `"racquet"` mode it lands on a moving pixel at the Player's far side, where a swung
    racquet's head is, at the feet's distance from the camera. `None` picks either mode.
    """
    h, w = moving.shape
    small = moving[:h // cell * cell, :w // cell * cell].reshape(h // cell, cell, w // cell, cell).mean((1, 3))
    padded = np.pad(small, 2)
    density = np.lib.stride_tricks.sliding_window_view(padded, (5, 5)).mean((2, 3))
    rows, cols = np.nonzero((small > 0) & (density >= min_density))
    if len(rows) == 0:
        return None
    pick = int(rng.integers(len(rows)))
    band = (np.abs(cols - cols[pick]) <= 2)
    feet = floor_point(cam, ((cols[pick] + 0.5) * cell, (rows[band].max() + 1) * cell))
    W, L = court_camera.W_M, court_camera.L_M
    if feet is None or not (-0.5 < feet[0] < W + 0.5 and -0.5 < feet[1] < L + 0.5):
        return None
    if (mode or ("racquet" if rng.random() < 0.5 else "reach")) == "reach":
        angle, reach = rng.uniform(0, 2 * np.pi), REACH_M * np.sqrt(rng.random())
        x = np.clip(feet[0] + reach * np.cos(angle), 0.1, W - 0.1)
        y = np.clip(feet[1] + reach * np.sin(angle), 0.3, L - 0.1)
        return np.array([x, y, rng.uniform(0.15, 2.0)])
    # Moving cells within racquet reach of the Player and below head height; the far ones are the
    # racquet's head.
    (fu, fv), (_, top), (ru, _) = court_camera.project(cam, [feet, feet + [0, 0, 2.2], feet + [REACH_M + 0.7, 0, 0]])[0]
    all_rows, all_cols = np.nonzero(small > 0)
    span = abs(ru - fu) / cell
    centre = cols[np.abs(cols - cols[pick]) <= span].mean()   # the Player's body
    near = (np.abs(all_cols - centre) <= span) & (all_rows >= top / cell) & (all_rows <= fv / cell)
    if not near.any():
        return None
    far = np.abs(all_cols[near] - centre)
    tips = np.nonzero(far >= far.max() - 2)[0]     # the extremity, not the body's own edges
    tip = tips[int(rng.integers(len(tips)))]
    uv = ((all_cols[near][tip] + 0.5) * cell, (all_rows[near][tip] + 0.5) * cell)
    point = point_at_depth(cam, uv, feet)
    if not (0.1 < point[2] < 2.6 and -0.2 < point[0] < W + 0.2 and 0.0 < point[1] < L + 0.2):
        return None
    return np.array([np.clip(point[0], 0.1, W - 0.1), np.clip(point[1], 0.3, L - 0.1), point[2]])


def point_at_depth(cam, uv, reference):
    """The court point seen at pixel `uv` as far from the camera as `reference` (metres)."""
    K, R, t = court_camera.as_arrays(cam)
    depth = (R @ np.asarray(reference, float) + t)[2]
    return R.T @ (np.linalg.solve(K, [uv[0], uv[1], 1.0]) * depth - t)


# --- Rendering --------------------------------------------------------------------------------

def ball_alpha(centres, radii, shape, psf_sigma=0.0):
    """Coverage `[H, W]` of a ball swept through `centres` (`[N, 2]` pixels) with `radii` (`[N]`).

    Each sub-position contributes an anti-aliased disc; their mean is the motion blur.
    """
    h, w = shape
    pad = radii.max() + 2 + 3 * psf_sigma
    x0, x1 = int(max(0, np.floor(centres[:, 0].min() - pad))), int(min(w, np.ceil(centres[:, 0].max() + pad)))
    y0, y1 = int(max(0, np.floor(centres[:, 1].min() - pad))), int(min(h, np.ceil(centres[:, 1].max() + pad)))
    alpha = np.zeros(shape, np.float32)
    if x1 <= x0 or y1 <= y0:
        return alpha
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
    cover = np.zeros(xs.shape, np.float32)
    for (cx, cy), r in zip(centres, radii):
        dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
        cover += np.clip(r + 0.5 - dist, 0.0, 1.0)
    cover /= len(centres)
    if psf_sigma > 0.05:
        radius = max(1, int(np.ceil(3 * psf_sigma)))
        k = np.exp(-np.arange(-radius, radius + 1) ** 2 / (2 * psf_sigma ** 2))
        k /= k.sum()
        padded = np.pad(cover, radius)
        h_out, w_out = cover.shape
        cover = sum(k[i] * padded[:, i:i + w_out] for i in range(len(k)))
        cover = sum(k[i] * cover[i:i + h_out] for i in range(len(k)))
    alpha[y0:y1, x0:x1] = cover
    return alpha


def composite(frame, alpha, colour, opacity):
    """Ball of `colour` over `frame` `[H, W, 3]` uint8, with `opacity` for haze from the glass."""
    a = (alpha * opacity)[..., None]
    out = frame.astype(np.float32) * (1 - a) + np.asarray(colour, np.float32) * a
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


class Look:
    """What one composited ball looks like: colour, glass haze, blur and exposure."""

    def __init__(self, rng, fps):
        grey = rng.uniform(15, 85)
        self.colour = grey + rng.uniform(-6, 6, 3)
        self.opacity = 1.0 - rng.uniform(0.0, 0.4)
        self.psf = rng.uniform(0.3, 0.9)
        self.exposure = min(np.exp(rng.uniform(np.log(1 / 2000), np.log(1 / 60))), 0.9 / fps)
        self.size = rng.uniform(0.9, 1.1)   # error in the camera's scale


def render(frame, cam, flight, t, look, occluder=None):
    """Composite the ball at time `t` of `flight` into `frame`. Returns (frame, centre, coverage).

    `centre` is the ball's pixel position at `t` (the label), or None when it is behind the
    camera. `occluder` `[H, W]` bool marks pixels in front of the ball, which hide it.
    `coverage` is the share of the ball's ink that is inside the frame and not hidden.
    """
    times = t + np.linspace(-look.exposure / 2, look.exposure / 2, 7)
    pts = position_at(flight, times)
    uv, depth = court_camera.project(cam, pts)
    if (depth <= 0.2).any():
        return frame, None, 0.0
    radii = BALL_RADIUS_M * court_camera.focal_px(cam) / depth * look.size
    # Sub-positions closer than a pixel add nothing but cost; a still ball needs only one.
    span = np.linalg.norm(uv[-1] - uv[0])
    keep = max(1, min(len(times), int(np.ceil(span / max(0.5, radii.min()))) + 1))
    idx = np.linspace(0, len(times) - 1, keep).round().astype(int)
    alpha = ball_alpha(uv[idx], radii[idx], frame.shape[:2], look.psf)
    if occluder is not None:
        alpha = alpha * ~occluder
    centre = court_camera.project(cam, position_at(flight, t)[None])[0][0]
    ink = float(np.pi * radii.mean() ** 2)
    return composite(frame, alpha, look.colour, look.opacity), centre, float(alpha.sum()) / max(ink, 1e-6)


# --- Stored frames ----------------------------------------------------------------------------

def canvas_camera(rec):
    """The Session's camera in canvas pixels of its stored frames."""
    cam = court_camera.load(rec.name)
    rotate, scale, pad_x, pad_y = ball_net.canvas_geometry(rec.width, rec.height)
    if rotate:
        cam = court_camera.rotated_cw(cam)
    return court_camera.scaled(cam, scale, scale, pad_x, pad_y)


def extract(args):
    """Store training chunks for every `train` Session, skipping chunks already stored."""
    for rec in footage.load_registry():
        if rec.role != "train" or (args.only and rec.name not in args.only):
            continue
        count = int(CHUNK_S * rec.fps)
        thin = max(1, round(rec.fps / 60))   # 120 fps is stored as 60 fps
        # Footage larger than 1080p is scaled down while decoding; the canvas is smaller anyway.
        shrink = min(1.0, 1920 / max(rec.width, rec.height))
        decode_size = None if shrink == 1.0 else (round(rec.width * shrink), round(rec.height * shrink))
        for start, end in rec.training_ranges():
            for chunk in range(start, end - count, int(CHUNK_EVERY_S * rec.fps)):
                out = FRAMES_DIR / rec.name / f"{chunk:06d}"
                if (out / "chunk.json").exists():
                    continue
                out.mkdir(parents=True, exist_ok=True)
                frames = footage.read_frames(rec.path, chunk, count, rec.fps, size=decode_size)[::thin]
                for k, frame in enumerate(frames):
                    canvas = ball_net.to_canvas(frame).transpose(1, 2, 0)
                    Image.fromarray(canvas).save(out / f"{k:04d}.jpg", quality=92)
                (out / "chunk.json").write_text(json.dumps(
                    {"session": rec.name, "start": chunk, "fps": rec.fps / thin, "count": len(frames)}))
                print(f"{rec.name} {chunk}: {len(frames)} frames", flush=True)


def real_ball_candidates(cur, others):
    """Places in a stored canvas frame where a real, unlabeled ball may be, `[(x, y, score)]`.

    A missed real ball would be taught as background, so this errs towards finding too many: the
    isolated candidates, plus the plain darkening peaks, which include balls next to a racquet.
    """
    cands = motion.ball_candidates(cur, others, k=8, ball_px=3.5, min_score=CANDIDATE_MIN_SCORE)
    cands += motion.ball_candidates(cur, others, k=16, ball_px=3.5, min_score=CANDIDATE_MIN_SCORE, isolate=False)
    kept = []
    for x, y, v in cands:
        if all(np.hypot(x - a, y - b) > 3 for a, b, _ in kept):
            kept.append((x, y, v))
    return kept[:MAX_IGNORE]


def _chunk_candidates(directory):
    import torch
    torch.set_num_threads(1)
    info = json.loads((directory / "chunk.json").read_text())
    frames = {}

    def frame(k):
        if k not in frames:
            frames[k] = np.asarray(Image.open(directory / f"{k:04d}.jpg").convert("RGB"))
        return frames[k]

    out = {}
    for k in range(2, info["count"] - 2):
        cands = real_ball_candidates(frame(k), [frame(k + d) for d in (-2, -1, 1, 2)])
        out[k] = [[round(x, 1), round(y, 1), round(v, 1)] for x, y, v in cands]
        frames.pop(k - 2, None)
    (directory / "candidates.json").write_text(json.dumps({"version": CANDIDATES_VERSION, "frames": out}))
    return directory


def _has_candidates(directory):
    path = directory / "candidates.json"
    if not path.exists():
        return False
    with path.open() as f:
        return f.read(32).startswith(f'{{"version": {CANDIDATES_VERSION}')


def candidates(args):
    """Find the real balls in every stored frame once, so training does not search per sample."""
    from multiprocessing import Pool
    todo = [d for d, _ in list_chunks(require_candidates=False) if not _has_candidates(d)]
    with Pool(args.workers) as pool:
        for done in pool.imap_unordered(_chunk_candidates, todo):
            print(done, flush=True)


def list_chunks(root=FRAMES_DIR, sessions=None, require_candidates=True):
    chunks = []
    for meta in sorted(Path(root).glob("*/*/chunk.json")):
        info = json.loads(meta.read_text())
        if require_candidates and not _has_candidates(meta.parent):
            continue
        if sessions is None or info["session"] in sessions:
            chunks.append((meta.parent, info))
    return chunks


# --- Samples ----------------------------------------------------------------------------------

class SampleMaker:
    """Makes training samples from stored chunks. One per worker; it keeps a bank of flights."""

    BANK = 192

    def __init__(self, seed, chunks, registry=None, contact_share=CONTACT_SHARE):
        self.rng = np.random.default_rng(seed)
        self.chunks = chunks
        self.contact_share = contact_share
        registry = registry or footage.load_registry()
        self.cams = {r.name: canvas_camera(r) for r in registry if any(i["session"] == r.name for _, i in chunks)}
        self.bank, self.used = None, 0
        self._real = {}
        # Each Session gets the same share, whatever its length.
        names = [info["session"] for _, info in chunks]
        counts = {n: names.count(n) for n in set(names)}
        self.weights = np.array([1.0 / counts[n] for n in names])
        self.weights /= self.weights.sum()

    def real_balls(self, directory):
        if directory not in self._real:
            self._real[directory] = json.loads((directory / "candidates.json").read_text())["frames"]
        return self._real[directory]

    def flight(self):
        if self.bank is None or self.used >= 2 * self.BANK:
            self.bank, self.used = simulate(self.rng, self.BANK), 0
        self.used += 1
        return self.bank[int(self.rng.integers(self.BANK))]

    @staticmethod
    def load(directory, indices, box, size):
        """Frames `indices` of a chunk, cropped to `box` and scaled to `size`, as uint8 arrays."""
        out = []
        for k in indices:
            img = Image.open(directory / f"{k:04d}.jpg").convert("RGB").crop(box)
            if img.size != size:
                img = img.resize(size, Image.BILINEAR)
            out.append(np.asarray(img))
        return out

    def make(self, p_ball=0.8):
        """One sample: `(pixels [9, CROP_H, CROP_W] uint8, target [3], ignore [MAX_IGNORE, 3])`.

        `target` is `(x, y, 1)` in crop pixels for a visible ball and zeros otherwise. `ignore`
        rows are `(x, y, 1)` places where the loss is ignored, zero-padded.
        """
        rng = self.rng
        directory, info = self.chunks[int(rng.choice(len(self.chunks), p=self.weights))]
        # A 60 fps chunk is also read at every second frame, so it looks like 30 fps.
        step = int(rng.choice([k for k in (1, 2) if 24 <= info["fps"] / k <= 65]))
        k = int(rng.integers(step, info["count"] - step))
        k = min(max(k, 2), info["count"] - 3)
        indices = [k + d * step for d in (-1, 0, 1)]
        cam = self.cams[info["session"]]
        fps = info["fps"] / step

        # A crop of the stored canvas: at the app's scale half the time, else zoomed in or out.
        scale = 1.0 if rng.random() < 0.5 else float(np.exp(rng.uniform(np.log(0.8), np.log(1.3))))
        cw, ch = min(ball_net.INPUT_W, round(CROP_W / scale)), min(ball_net.INPUT_H, round(CROP_H / scale))
        x0, y0 = int(rng.integers(0, ball_net.INPUT_W - cw + 1)), int(rng.integers(0, ball_net.INPUT_H - ch + 1))
        sx, sy = CROP_W / cw, CROP_H / ch
        frames = self.load(directory, indices, (x0, y0, x0 + cw, y0 + ch), (CROP_W, CROP_H))
        cam = court_camera.scaled(court_camera.scaled(cam, 1, 1, -x0, -y0), sx, sy)

        # Real balls: small dark objects moving in frame t, found once by `candidates`.
        real = [((x - x0) * sx, (y - y0) * sy, v) for x, y, v in self.real_balls(directory).get(str(k), [])]
        real = [r for r in real if -IGNORE_RADIUS <= r[0] <= CROP_W + IGNORE_RADIUS
                and -IGNORE_RADIUS <= r[1] <= CROP_H + IGNORE_RADIUS]

        target = np.zeros(3, np.float32)
        stack = frames
        if rng.random() < p_ball:
            look = Look(rng, fps)
            flight, t, occluders = self.place(frames, cam, rng, fps)
            if t is not None:
                rendered, centre, coverage = [], None, 0.0
                for d, frame, occluder in zip((-1, 0, 1), stack, occluders):
                    out, c, cov = render(frame, cam, flight, t + d / fps, look, occluder)
                    rendered.append(out)
                    if d == 0:
                        centre, coverage = c, cov
                kind = label_kind(centre, coverage, stack[1], rendered[1])
                stack = rendered
                if kind == "label":
                    target = np.array([centre[0], centre[1], 1.0], np.float32)
                elif kind == "ignore":
                    real = real + [(centre[0], centre[1], 0.0)]
        ignore = ignore_rows(real, target)

        if rng.random() < 0.5:   # mirror: a ball has no handedness
            stack = [f[:, ::-1] for f in stack]
            for row in (target, *ignore):
                if row[2] > 0:
                    row[0] = CROP_W - row[0]
        if rng.random() < 0.6:   # re-compress, as the camera's encoder would
            quality = int(rng.integers(55, 95))
            stack = [jpeg(f, quality) for f in stack]
        pixels = np.concatenate([np.ascontiguousarray(f).transpose(2, 0, 1) for f in stack], 0)
        return pixels, target, ignore

    def place(self, frames, cam, rng, fps):
        """A flight and a time for frame t, and each frame's occluder: `(flight, t, occluders)`.

        A `contact_share` of balls are at a Contact by a moving Player, up to `CONTACT_FRAMES`
        frames from it. Half of those pass behind the Player, whose moving pixels then hide them.
        The rest fly anywhere in view. `t` is None when no flight is in view.
        """
        if rng.random() < self.contact_share:
            moving = moving_masks(frames)
            point = contact_point(moving[1], cam, rng)
            if point is not None:
                flight, t_contact = contact_flight(rng, point)
                t = t_contact + rng.uniform(-CONTACT_FRAMES, CONTACT_FRAMES) / fps
                behind = rng.random() < 0.5
                return flight, t, list(moving) if behind else [None] * 3
        flight = self.flight()
        return flight, self.pick_time(flight, cam, rng), [None] * 3

    @staticmethod
    def pick_time(flight, cam, rng, tries=12):
        """A time at which the flight is inside the crop, or None."""
        for _ in range(tries):
            t = rng.uniform(0.05, (SIM_STEPS - 2) * SIM_DT - 0.05)
            uv, depth = court_camera.project(cam, position_at(flight, t)[None])
            if depth[0] > 0.2 and -10 <= uv[0, 0] <= CROP_W + 10 and -10 <= uv[0, 1] <= CROP_H + 10:
                return t
        return None


def label_kind(centre, coverage, before, after):
    """How frame t's composited ball is taught: "label", "ignore", or None for background.

    A ball is labeled when its centre is in the crop, at least `MIN_COVERAGE` of its ink shows,
    and it changes frame t (`before` -> `after`) by `MIN_CONTRAST` grey levels somewhere: a ball
    as dark as the shirt behind it cannot be seen. A ball that shows a little, cut by the crop
    edge, mostly hidden or too faint, is ignored. A fully hidden ball is background.
    """
    if centre is None or coverage <= 0.0:
        return None
    inside = 0 <= centre[0] < before.shape[1] and 0 <= centre[1] < before.shape[0]
    contrast = float(np.abs(motion.luminance(after) - motion.luminance(before)).max())
    return "label" if inside and coverage > MIN_COVERAGE and contrast >= MIN_CONTRAST else "ignore"


def ignore_rows(real, target):
    """`[MAX_IGNORE, 3]` rows `(x, y, 1)` where the loss is ignored, from `real` `[(x, y, score)]`.

    A real-ball candidate close enough to the label that its ignored disc would cover the label's
    peak is dropped: the label wins.
    """
    ignore = np.zeros((MAX_IGNORE, 3), np.float32)
    clear = IGNORE_RADIUS + ball_net.STRIDE
    rows = [(x, y) for x, y, _ in real if target[2] == 0 or np.hypot(x - target[0], y - target[1]) > clear]
    for i, (x, y) in enumerate(rows[:MAX_IGNORE]):
        ignore[i] = (x, y, 1.0)
    return ignore


def jpeg(frame, quality):
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(frame)).save(buffer, format="JPEG", quality=quality)
    return np.asarray(Image.open(buffer).convert("RGB"))


def preview(args):
    """A sheet of composited samples: each shows frames t-1, t, t+1 around the label, zoomed."""
    maker = SampleMaker(args.seed, list_chunks())
    tiles = []
    while len(tiles) < args.n:
        pixels, target, ignore = maker.make(p_ball=1.0)
        if target[2] == 0:
            continue
        row = Image.new("RGB", (3 * 128 + 8, 128))
        for j in range(3):
            frame = pixels[3 * j:3 * j + 3].transpose(1, 2, 0)
            x, y = int(target[0]), int(target[1])
            pad = np.pad(frame, ((32, 32), (32, 32), (0, 0)))
            patch = pad[y:y + 64, x:x + 64]
            row.paste(Image.fromarray(patch).resize((128, 128), Image.NEAREST), (j * 132, 0))
        tiles.append(row)
    cols = 3
    sheet = Image.new("RGB", (cols * 400, ((len(tiles) + cols - 1) // cols) * 134), (40, 40, 40))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * 400, (i // cols) * 134))
    sheet.save(args.out, quality=92)
    print(args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--only", nargs="*")
    p = sub.add_parser("candidates")
    p.add_argument("--workers", type=int, default=10)
    p = sub.add_parser("preview")
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(footage.BALL_DATA / "preview.jpg"))
    args = ap.parse_args()
    {"extract": extract, "candidates": candidates, "preview": preview}[args.command](args)


if __name__ == "__main__":
    main()
