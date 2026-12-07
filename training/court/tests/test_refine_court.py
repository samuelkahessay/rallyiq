"""Tests for refine_court.refine on synthetic courts drawn through a known homography."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import fit_court  # noqa: E402
import refine_court  # noqa: E402

SIZE = (1280, 720)
# A real behind-the-back-wall calibration, scaled to 1280 x 720.
LANDMARKS_PX = {
    "front_left": (371.4, 403.1), "front_right": (909.7, 412.3), "short_left_wall": (170.7, 505.8),
    "short_left_outer": (415.8, 509.7), "t_point": (652.1, 513.5), "short_right_outer": (887.3, 517.3),
    "short_right_wall": (1128.8, 521.1), "service_left_rear": (350.4, 583.1),
    "service_center_rear": (659.8, 587.8), "service_right_rear": (967.2, 592.5),
}
WOOD, RED, BLUE, WHITE, WALL = (205, 180, 140), (170, 45, 45), (60, 95, 150), (245, 245, 245), (235, 235, 230)


def render(H, floor=WOOD, paint=RED, walls=True, occluders=(), seed=0):
    """Court lines through `H` on a plain floor, 4x4 supersampled, with mild noise.

    With `walls`, everything off the floor is wall, and each floor/wall junction is a shadowed crease
    2 px wide, about what a real corner shows.
    """
    width, height = SIZE
    sub = 4
    G = np.linalg.inv(H)
    xs = (np.arange(width * sub) + 0.5) / sub - 0.5
    image = np.empty((height, width, 3))
    half = fit_court.LINE_M / 2
    for top in range(0, height, 48):
        ys = (np.arange(top * sub, min(top + 48, height) * sub) + 0.5) / sub - 0.5
        u, v = np.meshgrid(xs, ys)
        w = G[2, 0] * u + G[2, 1] * v + G[2, 2]
        x = (G[0, 0] * u + G[0, 1] * v + G[0, 2]) / w
        y = (G[1, 0] * u + G[1, 1] * v + G[1, 2]) / w
        on_floor = (w > 0) & (x >= 0) & (x <= fit_court.W_M) & (y >= 0) if walls else np.ones_like(u, bool)
        painted = np.zeros_like(u, bool)
        for _, axis, value, start, end in refine_court.PAINTED:
            across, along = (x, y) if axis == "x" else (y, x)
            painted |= (np.abs(across - value) <= half) & (along >= start - half) & (along <= end + half)
        crease = np.zeros_like(u, bool)
        for _, axis, value, start, end in refine_court.JUNCTIONS if walls else ():
            line = (np.array([1.0, 0.0, -value]) if axis == "x" else np.array([0.0, 1.0, -value])) @ G
            pixels = np.abs(line[0] * u + line[1] * v + line[2]) / np.hypot(line[0], line[1])
            along = y if axis == "x" else x
            crease |= (w > 0) & (pixels <= 1.0) & (along >= start - 0.1) & (along <= end + 0.1)
        colour = np.where(on_floor[..., None], np.array(floor, float), np.array(WALL, float))
        colour = np.where((painted & on_floor)[..., None], np.array(paint, float), colour)
        colour = np.where(crease[..., None], 0.5 * np.array(floor, float), colour)
        rows = colour.reshape(len(ys) // sub, sub, width, sub, 3).mean(axis=(1, 3))
        image[top:top + len(rows)] = rows
    for x0, y0, x1, y1 in occluders:
        image[y0:y1, x0:x1] = (40, 40, 60)
    noise = np.random.default_rng(seed).normal(0, 2.0, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.float32)


def true_homography():
    return fit_court.fit(LANDMARKS_PX)[0]


def perturbed_homography(seed=1, pixels=4.0):
    """The true court fitted to landmarks moved by up to `pixels`, like a network fit."""
    rng = np.random.default_rng(seed)
    moved = {name: (x + rng.uniform(-pixels, pixels), y + rng.uniform(-pixels, pixels))
             for name, (x, y) in LANDMARKS_PX.items()}
    return fit_court.fit(moved)[0]


def worst_line_gap_px(H_a, H_b):
    """Largest pixel distance between two fits over the in-image points of the painted lines."""
    gaps = []
    for _, axis, value, start, end in refine_court.PAINTED:
        s = np.linspace(start, end, 50)
        court = np.c_[np.full_like(s, value), s] if axis == "x" else np.c_[s, np.full_like(s, value)]
        a = np.array([fit_court._apply(H_a, c) for c in court])
        b = np.array([fit_court._apply(H_b, c) for c in court])
        inside = (b[:, 0] >= 0) & (b[:, 0] < SIZE[0]) & (b[:, 1] >= 0) & (b[:, 1] < SIZE[1])
        gaps.append(np.linalg.norm(a - b, axis=1)[inside].max())
    return max(gaps)


@pytest.mark.parametrize("floor, paint", [(WOOD, RED), (BLUE, WHITE)], ids=["red-on-wood", "white-on-blue"])
def test_recovers_the_true_court_from_a_perturbed_fit(floor, paint):
    H_true = true_homography()
    start = perturbed_homography()
    assert worst_line_gap_px(start, H_true) > 3.0

    refined, report = refine_court.refine(start, render(H_true, floor, paint))

    assert report["accepted"], report["reason"]
    assert worst_line_gap_px(refined, H_true) < 0.1


def test_players_standing_on_lines_do_not_pull_the_fit():
    H_true = true_homography()
    players = [(630, 430, 680, 540), (300, 470, 340, 600), (880, 480, 930, 610)]  # on the T and both box sides

    refined, report = refine_court.refine(perturbed_homography(seed=2), render(H_true, occluders=players))

    assert report["accepted"], report["reason"]
    assert worst_line_gap_px(refined, H_true) < 0.15


def test_keeps_the_input_fit_when_the_image_has_no_lines():
    start = perturbed_homography()
    floor_only = np.random.default_rng(3).normal(150, 2.0, (SIZE[1], SIZE[0], 3)).astype(np.float32)

    refined, report = refine_court.refine(start, floor_only)

    assert not report["accepted"]
    assert np.array_equal(refined, start)


def test_keeps_the_input_fit_when_only_one_direction_of_line_is_visible():
    H_true = true_homography()
    image = render(H_true, walls=False)
    # Hide everything below the short line: the box and half lines, the only lines along the court.
    image[525:] = np.array(WOOD, np.float32)
    start = perturbed_homography()

    refined, report = refine_court.refine(start, image)

    assert not report["accepted"]
    assert np.array_equal(refined, start)
