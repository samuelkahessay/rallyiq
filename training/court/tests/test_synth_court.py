"""TDD tests for synth_court.py — the synthetic court-frame generator.

Run:  .venv/bin/python tests/test_synth_court.py     (plain runner; also pytest-compatible)

Core invariant (the anti-poisoning gate): the 10 court landmarks all lie on the
floor plane (z=0), so projecting them through a pinhole camera is a homography.
Therefore a CORRECT projection must round-trip through fit_court.fit() with ~0
reprojection error. If the projection (or the frozen keypoint order) is wrong, the
round-trip breaks — catching label corruption before we ever train on it.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # training/court
sys.path.insert(0, str(ROOT))

import fit_court  # noqa: E402
import synth_court as S  # noqa: E402


def test_landmark_order_matches_frozen_contract():
    # A reorder silently maps t_point -> front_right and poisons every label.
    assert list(S.ORDER) == list(fit_court.ORDER)
    assert set(S.LANDMARKS_M.keys()) == set(fit_court.LANDMARKS_M.keys())
    for name in S.ORDER:
        assert tuple(S.LANDMARKS_M[name]) == tuple(fit_court.LANDMARKS_M[name])


def test_intrinsics_principal_point_centered():
    K = S.intrinsics(1080, 1920, vfov_deg=60)
    assert abs(K[0, 2] - 540.0) < 1e-6
    assert abs(K[1, 2] - 960.0) < 1e-6
    assert K[0, 0] > 0 and K[1, 1] > 0


def test_point_on_optical_axis_projects_to_principal_point():
    # A target point straight ahead of the camera lands at the image center.
    K = S.intrinsics(1000, 1000, vfov_deg=60)
    eye = np.array([3.20, 13.0, 1.5])
    target = np.array([3.20, 0.0, 1.5])  # dead ahead along -y at same height
    R, t = S.look_at_extrinsics(eye, target)
    pts2d, depth = S.project_points(np.array([target]), K, R, t)
    assert depth[0] > 0
    assert abs(pts2d[0, 0] - 500.0) < 1.0
    assert abs(pts2d[0, 1] - 500.0) < 1.0


def test_up_in_world_is_up_in_image():
    # A point 1m above the target must render ABOVE it (smaller v / y-pixel).
    K = S.intrinsics(1000, 1000, vfov_deg=60)
    eye = np.array([3.20, 13.0, 1.5])
    target = np.array([3.20, 0.0, 1.5])
    R, t = S.look_at_extrinsics(eye, target)
    higher = target + np.array([0.0, 0.0, 1.0])
    pts2d, _ = S.project_points(np.array([target, higher]), K, R, t)
    assert pts2d[1, 1] < pts2d[0, 1]  # higher in world -> smaller y pixel (toward top)


def test_floor_landmarks_roundtrip_through_fit_court():
    # THE anti-poisoning invariant: project the 10 floor landmarks from a plausible
    # "behind the back glass, elevated" camera, then fit_court must recover them.
    K = S.intrinsics(1080, 1920, vfov_deg=62)
    eye = np.array([3.20, 13.0, 2.6])       # behind the back wall (y>9.75), elevated
    target = np.array([3.20, 4.87, 0.0])    # look at court center on the floor
    R, t = S.look_at_extrinsics(eye, target)
    lm3d = np.array([[S.LANDMARKS_M[n][0], S.LANDMARKS_M[n][1], 0.0] for n in S.ORDER])
    pts2d, depth = S.project_points(lm3d, K, R, t)
    assert np.all(depth > 0), "all floor landmarks must be in front of the camera"

    landmarks_px = {n: [float(pts2d[i, 0]), float(pts2d[i, 1])] for i, n in enumerate(S.ORDER)}
    result = fit_court.fit(landmarks_px)
    assert result is not None, "fit_court must recover a homography from the projection"
    H, inliers, rms = result
    assert len(inliers) == 10, f"all 10 landmarks should be inliers, got {len(inliers)}"
    assert rms < 1.0, f"projected floor landmarks must round-trip ~0 reproj, got {rms:.3f}px"


def test_synth_handedness_matches_real_footage():
    # Verified against a real manual calibration: in real behind-glass footage front_left is on the
    # image LEFT (front_left.x 505 < front_right.x 1336). Synthetic frames MUST match, or mixing
    # synthetic + real training data corrupts the chiral court (a mirrored court was a real bug).
    K = S.intrinsics(1080, 1920, vfov_deg=62)
    R, t = S.look_at_extrinsics(np.array([3.20, 12.0, 2.5]), np.array([3.20, 4.87, 0.0]))
    lm = S._project_landmarks(K, R, t, 1080)
    assert lm["front_left"] is not None and lm["front_right"] is not None and lm["t_point"] is not None
    assert lm["front_left"][0] < lm["front_right"][0], "front_left must be on the image LEFT"
    assert lm["front_left"][0] < lm["t_point"][0] < lm["front_right"][0], "T sits between the front corners"


def test_render_sample_returns_image_and_roundtripping_landmarks():
    rng = np.random.default_rng(0)
    img, landmarks_px = S.render_sample(rng, width=1080, height=1920)
    assert img.size == (1080, 1920)
    visible = {k: v for k, v in landmarks_px.items() if v is not None}
    assert len(visible) >= 4, "a usable sample must expose >=4 landmarks"
    result = fit_court.fit(visible)
    assert result is not None
    _, _, rms = result
    assert rms < 2.0, f"rendered-sample labels must be geometrically consistent, got {rms:.3f}px"


def test_label_text_roundtrips_through_fit_court():
    # The ACTUAL training label (normalized text) must decode back to court-consistent points.
    # This is the anti-poisoning gate on the emitted labels, not just the projected landmarks.
    rng = np.random.default_rng(5)
    _, lm = S.render_sample(rng, 1080, 1920)
    text, n_visible = S._label_for(lm, 1080, 1920)
    assert text is not None and n_visible >= 4
    parts = text.split()
    assert parts[0] == "0" and len(parts) == 1 + 4 + 30  # class + bbox + 10*(x,y,v)
    kp = parts[5:]
    named = {}
    for i, name in enumerate(S.ORDER):
        x, y, v = float(kp[3 * i]), float(kp[3 * i + 1]), int(kp[3 * i + 2])
        assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and v in (0, 2)
        if v == 2:
            named[name] = [x * 1080.0, y * 1920.0]
    result = fit_court.fit(named)
    assert result is not None, "the labeled (visible) keypoints must fit a court homography"
    _, _, rms = result
    assert rms < 3.0, f"decoded label must be court-consistent, got {rms:.3f}px"


def test_offscreen_landmarks_are_marked_absent_not_clamped():
    # A landmark far outside the frame must be visibility 0 (absent), NOT clamped to the edge as
    # visibility 2 — otherwise we'd teach a wrong on-edge position.
    lm = {n: [500.0, 900.0] for n in S.ORDER}
    lm["service_right_rear"] = [5000.0, 900.0]   # far off the right edge
    lm["service_left_rear"] = [-4000.0, 900.0]   # far off the left edge
    text, _ = S._label_for(lm, 1080, 1920)
    kp = text.split()[5:]
    vis = {name: int(kp[3 * i + 2]) for i, name in enumerate(S.ORDER)}
    assert vis["service_right_rear"] == 0 and vis["service_left_rear"] == 0
    assert vis["t_point"] == 2  # in-frame ones stay visible


# --- Widened domain randomization across real line colours + floor coatings ---

def test_line_palettes_include_real_line_colours():
    # Real courts are not only faded red: modern glass-back courts use white or yellow
    # line paint. Training only on red teaches a colour-dependent line detector.
    keys = set(S.LINE_PALETTES.keys())
    assert {"red", "white", "yellow"}.issubset(keys)


def test_floor_palettes_cover_wood_and_sport_coatings():
    # Floor coatings vary widely: pale/aged/dark wood, high-gloss sealed, and painted
    # sport-court coatings (blue/green/grey). Cover several so the net stops keying on tan wood.
    keys = set(S.FLOOR_PALETTES.keys())
    assert len(keys) >= 5
    assert any(k.startswith("sport_") for k in keys), "need at least one painted sport coating"
    assert "maple" in keys


def test_court_styles_span_line_colours():
    # The per-court style table must exercise every real line colour, else the holdout
    # eval can't measure generalization to (say) a yellow-line court.
    line_colours = {c["line"] for c in S.COURT_STYLES}
    assert {"red", "white", "yellow"}.issubset(line_colours)
    for c in S.COURT_STYLES:
        assert c["line"] in S.LINE_PALETTES and c["floor"] in S.FLOOR_PALETTES


def test_sample_style_include_and_exclude_is_the_per_court_holdout_hook():
    rng = np.random.default_rng(0)
    all_ids = [c["id"] for c in S.COURT_STYLES]
    held_out = all_ids[0]

    # exclude: the training generator must never emit the held-out court.
    for _ in range(200):
        assert S.sample_style(rng, exclude=[held_out])["id"] != held_out
    # include: the eval generator must emit ONLY the held-out court.
    for _ in range(50):
        assert S.sample_style(rng, include=[held_out])["id"] == held_out


def test_randomized_court_style_labels_still_roundtrip():
    # Appearance (line colour / floor coating) must not perturb the geometric labels:
    # a yellow-line sport-court frame must round-trip through fit_court just like red-on-wood.
    rng = np.random.default_rng(7)
    yellow = next(c for c in S.COURT_STYLES if c["line"] == "yellow")
    img, landmarks_px = S.render_sample(rng, width=1080, height=1920, style=yellow)
    assert img.size == (1080, 1920)
    visible = {k: v for k, v in landmarks_px.items() if v is not None}
    assert len(visible) >= 4
    result = fit_court.fit(visible)
    assert result is not None
    _, _, rms = result
    assert rms < 2.0, f"styled-sample labels must stay court-consistent, got {rms:.3f}px"


# --- plain runner (no pytest dependency in this venv) ---
if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
