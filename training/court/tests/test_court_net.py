"""Tests for the court keypoint network's heatmap contract.

The contract is shared with the app: `RallyIQ/Services/CourtKeypointDetector.swift` decodes the
heatmaps with the same arithmetic as `court_net.decode_heatmaps`, and its unit tests pin the same
reference vectors as `test_decode_matches_the_reference_vectors_pinned_in_the_app`.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import court_net  # noqa: E402
import fit_court  # noqa: E402


def test_one_heatmap_channel_per_landmark_in_the_frozen_order():
    assert court_net.NUM_LANDMARKS == len(fit_court.ORDER) == 10
    assert court_net.INPUT_SIZE % court_net.STRIDE == 0


def test_letterbox_roundtrips_source_pixels():
    for width, height in [(1920, 1080), (1080, 1920), (640, 480)]:
        point = (0.3 * width, 0.8 * height)
        model_xy = court_net.to_model_xy(point, width, height)
        assert all(0 <= v <= court_net.INPUT_SIZE for v in model_xy)
        back = court_net.to_source_xy(model_xy, width, height)
        assert back == pytest.approx(point, abs=1e-6)


def test_letterbox_centres_a_landscape_frame_vertically():
    scale, pad_x, pad_y = court_net.letterbox_geometry(1920, 1080)
    assert scale == pytest.approx(0.25)
    assert pad_x == pytest.approx(0.0)
    assert pad_y == pytest.approx((480 - 270) / 2)


def test_encode_then_decode_recovers_subpixel_positions():
    points = [(100.3, 200.7), (250.0, 250.0), (17.9, 461.2)]
    decoded = court_net.decode_heatmaps(court_net.encode_heatmaps(points))
    for (x, y), (dx, dy, confidence) in zip(points, decoded):
        assert (dx, dy) == pytest.approx((x, y), abs=0.05)
        assert confidence > 0.9


def test_absent_landmark_encodes_to_an_empty_channel():
    heatmaps = court_net.encode_heatmaps([None, (100.0, 100.0)])
    assert heatmaps[0].max() == 0.0
    assert court_net.decode_heatmaps(heatmaps)[0][2] == 0.0


def test_decode_matches_the_reference_vectors_pinned_in_the_app():
    heatmaps = np.zeros((3, 8, 8))
    heatmaps[0, 3, 4], heatmaps[0, 3, 3], heatmaps[0, 3, 5] = 0.8, 0.2, 0.5
    heatmaps[0, 2, 4], heatmaps[0, 4, 4] = 0.4, 0.1
    heatmaps[1, 0, 7], heatmaps[1, 0, 6], heatmaps[1, 1, 7] = 0.9, 0.3, 0.6
    heatmaps[2, 5, 2], heatmaps[2, 5, 1], heatmaps[2, 5, 3] = 0.6, 0.3, 0.3
    heatmaps[2, 4, 2] = 0.05
    decoded = court_net.decode_heatmaps(heatmaps, stride=4)
    assert decoded[0] == pytest.approx((18.9872, 13.0, 0.8), abs=1e-4)
    assert decoded[1] == pytest.approx((30.0, 2.0, 0.9), abs=1e-4)
    assert decoded[2] == pytest.approx((10.0, 20.6295, 0.6), abs=1e-4)


def test_network_returns_one_probability_map_per_landmark():
    torch = pytest.importorskip("torch")
    model = court_net.build_model().eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, court_net.INPUT_SIZE, court_net.INPUT_SIZE))
    assert tuple(out.shape) == (1, court_net.NUM_LANDMARKS, court_net.HEATMAP_SIZE, court_net.HEATMAP_SIZE)
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0


def test_device_targets_match_the_reference_encoder():
    torch = pytest.importorskip("torch")
    import train_court
    points = [(100.3, 200.7), None, (17.9, 461.2)]
    reference = court_net.encode_heatmaps(points)
    batch = torch.tensor([[[100.3, 200.7, 1.0], [0.0, 0.0, 0.0], [17.9, 461.2, 1.0]]])
    built = train_court.gaussian_targets(batch)[0].numpy()
    assert np.abs(built - reference).max() < 1e-5


def test_relight_leaves_the_letterbox_padding_untouched():
    torch = pytest.importorskip("torch")
    import train_court
    x = torch.full((2, 3, 480, 480), court_net.PAD_VALUE / 255.0)
    x[:, :, 105:375, :] = torch.rand(2, 3, 270, 480)
    boxes = torch.tensor([[0.0, 105.0, 480.0, 270.0]] * 2)
    out = train_court.relight(x, boxes)
    assert torch.equal(out[:, :, :105], x[:, :, :105])
    assert torch.equal(out[:, :, 375:], x[:, :, 375:])
    assert not torch.equal(out[:, :, 105:375], x[:, :, 105:375])


def test_divergence_ignores_court_points_outside_the_frame():
    import eval_court
    # A camera close behind the back wall: the visible floor fits, the back corners are far off-frame.
    truth = {"front_left": [700, 300], "front_right": [1220, 300], "short_left_wall": [300, 700],
             "t_point": [960, 700], "short_right_wall": [1620, 700], "service_center_rear": [960, 900]}
    H, _, _ = fit_court.fit(truth)
    nudged = {n: [x + (2 if i % 2 else -2), y + 2] for i, (n, (x, y)) in enumerate(truth.items())}
    H_nudged, _, _ = fit_court.fit(nudged)
    back_corner_gap = float(np.linalg.norm(fit_court._apply(H_nudged, (0, fit_court.L_M)) - fit_court._apply(H, (0, fit_court.L_M))))
    in_view_gap = eval_court.court_divergence_px(H_nudged, H, (1920, 1080))
    assert in_view_gap < 10 < back_corner_gap


def _camera_homography(eye, target, roll_deg=0.0, vfov_deg=95.0, size=(1080, 1920)):
    import synth_court
    K = synth_court.intrinsics(size[0], size[1], vfov_deg)
    R, t = synth_court.look_at_extrinsics(np.array(eye, float), np.array(target, float))
    return K @ np.column_stack([R[:, 0], R[:, 1], t])  # floor plane z = 0


def test_plausible_court_with_a_back_corner_behind_a_wide_camera():
    import eval_court
    # Ultra-wide phone just behind the back wall, turned toward the right wall: the back-left
    # corner is behind the camera, every landmark is in front.
    H = _camera_homography(eye=(3.6, fit_court.L_M + 0.15, 1.65), target=(5.0, 2.0, 0.6))
    w_back_left = (H @ np.array([0.0, fit_court.L_M, 1.0]))[2]
    w_t = (H @ np.array([*fit_court.LANDMARKS_M["t_point"], 1.0]))[2]
    assert w_back_left * w_t < 0
    assert eval_court.is_plausible_court(H)


def test_court_with_landmarks_behind_the_camera_is_not_plausible():
    import eval_court
    behind_the_wall = _camera_homography(eye=(3.2, fit_court.L_M + 2.0, 2.0), target=(3.2, 4.0, 0.0))
    assert eval_court.is_plausible_court(behind_the_wall)
    # A fit that puts the camera on the court facing the front wall leaves the service-box
    # landmarks behind it, the way a fit to glass bars or a wall corner can.
    on_the_court = _camera_homography(eye=(3.2, 6.0, 1.6), target=(3.2, 0.0, 1.0))
    assert not eval_court.is_plausible_court(on_the_court)
