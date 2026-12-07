"""Find places where a small dark object moved: candidate balls, without a model.

A squash ball is darker than the walls and floor behind it. Where the ball is in frame t, frame t
is darker than both frame t-1 and frame t+1, because the ball was elsewhere in those frames. The
score is that darkening, kept only where it forms a small blob. Players also move and darken
pixels, but over large areas, which the blob filter suppresses.

The labeling tool uses the candidates to find the ball quickly, and the data factory uses them to
find the real, unlabeled ball in a training frame so that its loss can be ignored there.
"""
import numpy as np
import torch
import torch.nn.functional as F


def luminance(frames):
    """`[..., H, W, 3]` uint8 -> `[..., H, W]` float32 in 0...255."""
    f = frames.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def _blur(x, sigma):
    radius = max(1, int(3 * sigma))
    k = torch.exp(-torch.arange(-radius, radius + 1, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).to(x)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k.view(1, 1, -1, 1))


def darkening_score(cur, others, ball_px=6.0):
    """Blob score map `[H, W]` for a ball in `cur`, against the neighbouring frames `others`.

    Frames are `[H, W, 3]` uint8. A pixel scores only if `cur` is darker there than in every
    other frame, so a slow limb that overlaps itself between frames scores low and a fast ball
    scores high. `ball_px` is the typical ball diameter in these frames; it sets the blob filter.
    """
    lum = torch.from_numpy(luminance(np.stack([cur, *others])))[:, None]
    dark = (lum[1:] - lum[0:1]).min(dim=0).values.clamp(min=0)[None]
    sigma = max(0.7, ball_px / 4)
    small = _blur(dark, sigma)
    wide = _blur(dark, sigma * 4)
    return (small - wide).clamp(min=0)[0, 0].numpy()


def isolated_score(cur, others, ball_px=6.0, damping=0.15):
    """The darkening score, divided down where much of the area around it is changing too.

    A ball moves through still surroundings. A limb or racquet moves with the rest of a Player,
    so the area around it changes as well.
    """
    dark = darkening_score(cur, others, ball_px)
    lum = torch.from_numpy(luminance(np.stack([cur, *others])))[:, None]
    change = (lum[1:] - lum[0:1]).abs().max(dim=0).values[None]
    # The surroundings are wide and smooth, so they are measured at a quarter of the resolution.
    small = F.avg_pool2d(change, 4, ceil_mode=True)
    busy = F.interpolate(_blur(small, ball_px * 3 / 4), size=change.shape[-2:], mode="bilinear",
                         align_corners=False)[0, 0].numpy()
    return dark / (1 + damping * busy)


def ball_candidates(cur, others, k=10, ball_px=6.0, min_score=2.0, spacing=None, isolate=True):
    """Top-`k` local maxima of the darkening score, as `[(x, y, score)]` in pixels of `cur`.

    With `isolate`, the score is damped where the surroundings move too (`isolated_score`): fewer
    candidates on Players, but a ball next to a moving racquet ranks low.
    """
    score_map = isolated_score(cur, others, ball_px) if isolate else darkening_score(cur, others, ball_px)
    score = torch.from_numpy(score_map)[None, None]
    spacing = spacing or 5
    peaks = score == F.max_pool2d(score, spacing, 1, spacing // 2)
    values = torch.where(peaks, score, torch.zeros_like(score)).flatten()
    top = torch.topk(values, min(k, values.numel()))
    width = score.shape[-1]
    out = []
    for value, index in zip(top.values.tolist(), top.indices.tolist()):
        if value < min_score:
            break
        out.append((index % width + 0.0, index // width + 0.0, value))
    return out


def refine_centre(cur, others, xy, radius=6, ball_px=6.0):
    """Move a rough ball position to the darkening-weighted centroid within `radius` pixels.

    Returns the refined `(x, y)`, or the input when there is no darkening nearby (a still ball).
    """
    score = darkening_score(cur, others, ball_px)
    h, w = score.shape
    x0, y0 = int(round(xy[0])), int(round(xy[1]))
    xa, xb, ya, yb = max(0, x0 - radius), min(w, x0 + radius + 1), max(0, y0 - radius), min(h, y0 + radius + 1)
    patch = score[ya:yb, xa:xb]
    if patch.size == 0 or patch.max() <= 0:
        return tuple(xy)
    patch = np.where(patch >= 0.3 * patch.max(), patch, 0)
    ys, xs = np.mgrid[ya:yb, xa:xb]
    total = patch.sum()
    return float((xs * patch).sum() / total), float((ys * patch).sum() / total)


def colour_composite(stack):
    """Frames t-1, t, t+1 as one image: each frame's luminance in its own channel.

    The red channel holds t-1, green holds t and blue holds t+1. Still things are grey. A dark
    ball is a dot of a different colour in each frame: cyan where it was in t-1, magenta where
    it is in t and yellow where it will be in t+1.
    """
    lum = luminance(np.stack(stack[1:4]))
    return np.clip(lum.transpose(1, 2, 0), 0, 255).astype(np.uint8)
