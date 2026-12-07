"""Tests for the ball network's contract, its decode, and the data factory's invariants.

Run from `training/ball`:  python -m pytest -q tests
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "court"))

import ball_factory  # noqa: E402
import ball_net  # noqa: E402
import court_camera  # noqa: E402
import court_net  # noqa: E402
import fit_court  # noqa: E402
import footage  # noqa: E402


# --- Contract ---------------------------------------------------------------------------------

def test_canvas_and_heatmap_sizes_divide_evenly():
    assert ball_net.INPUT_W % 32 == 0 and ball_net.INPUT_H % 32 == 0
    assert ball_net.HEATMAP_W * ball_net.STRIDE == ball_net.INPUT_W
    assert ball_net.HEATMAP_H * ball_net.STRIDE == ball_net.INPUT_H


@pytest.mark.parametrize("width,height", [(1920, 1080), (1280, 720), (1080, 1920), (640, 480)])
def test_canvas_coordinates_roundtrip(width, height):
    for point in [(0.3 * width, 0.8 * height), (0.0, 0.0), (width - 1.0, height - 1.0)]:
        canvas = ball_net.to_canvas_xy(point, width, height)
        assert 0 <= canvas[0] <= ball_net.INPUT_W and 0 <= canvas[1] <= ball_net.INPUT_H
        assert ball_net.to_display_xy(canvas, width, height) == pytest.approx(point, abs=1e-6)


@pytest.mark.parametrize("width,height", [(1920, 1080), (1080, 1920)])
def test_canvas_image_puts_a_pixel_where_the_coordinates_say(width, height):
    frame = np.full((height, width, 3), 200, np.uint8)
    x, y = int(0.7 * width), int(0.2 * height)
    frame[y - 4:y + 4, x - 4:x + 4] = 0
    canvas = ball_net.to_canvas(frame)
    assert canvas.shape == (3, ball_net.INPUT_H, ball_net.INPUT_W)
    dark = np.argwhere(canvas[0] < 60)   # below the grey padding
    cy, cx = dark.mean(axis=0) + 0.5
    ex, ey = ball_net.to_canvas_xy((x, y), width, height)
    assert (cx, cy) == pytest.approx((ex, ey), abs=1.0)


def test_portrait_frames_are_rotated_clockwise_onto_the_canvas():
    rotate, scale, pad_x, pad_y = ball_net.canvas_geometry(1080, 1920)
    assert rotate
    # The top-left of a portrait frame ends up at the top-right of the canvas.
    x, y = ball_net.to_canvas_xy((0, 0), 1080, 1920)
    assert x == pytest.approx(ball_net.INPUT_W - pad_x) and y == pytest.approx(pad_y)


def test_encode_then_decode_recovers_subpixel_positions():
    for point in [(100.3, 200.7), (480.0, 272.0), (3.9, 540.2)]:
        x, y, confidence = ball_net.decode_heatmap(ball_net.encode_heatmap(point))
        assert (x, y) == pytest.approx(point, abs=0.05)
        assert confidence > 0.75      # a point between cells peaks below 1


def test_no_ball_encodes_to_an_empty_heatmap():
    heatmap = ball_net.encode_heatmap(None)
    assert heatmap.max() == 0.0
    assert ball_net.decode_heatmap(heatmap)[2] < ball_net.THRESHOLD


def test_decode_is_the_court_model_reference_decode():
    rng = np.random.default_rng(0)
    heatmap = rng.random((ball_net.HEATMAP_H, ball_net.HEATMAP_W)) * 0.3
    heatmap[100, 200], heatmap[100, 199], heatmap[100, 201], heatmap[99, 200], heatmap[101, 200] = 0.9, 0.5, 0.7, 0.4, 0.6
    expected = court_net.decode_heatmaps(heatmap[None], stride=ball_net.STRIDE)[0]
    assert ball_net.decode_heatmap(heatmap) == pytest.approx(expected)


def test_network_returns_one_probability_map_at_stride_two():
    torch = pytest.importorskip("torch")
    model = ball_net.build_model().eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3 * ball_net.FRAMES, ball_net.INPUT_H, ball_net.INPUT_W))
    assert tuple(out.shape) == (1, 1, ball_net.HEATMAP_H, ball_net.HEATMAP_W)
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0


# --- Camera -----------------------------------------------------------------------------------

def synthetic_camera(width=1920, height=1080):
    """A camera behind the back wall, and the landmarks it sees."""
    K = np.array([[1000.0, 0, width / 2], [0, 1000.0, height / 2], [0, 0, 1]])
    eye, target = np.array([3.2, 12.5, 1.7]), np.array([3.2, 3.0, 0.8])
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    if np.linalg.det(R) < 0:
        R[0] = -R[0]
    cam = {"K": K.tolist(), "R": R.tolist(), "t": (-R @ eye).tolist(), "width": width, "height": height}
    names = list(fit_court.LANDMARKS_M)
    uv, _ = court_camera.project(cam, [(*fit_court.LANDMARKS_M[n], 0.0) for n in names])
    return cam, {n: list(map(float, p)) for n, p in zip(names, uv)}


def test_camera_from_landmarks_recovers_the_true_camera():
    cam, landmarks = synthetic_camera()
    fitted = court_camera.camera_from_landmarks(landmarks, 1920, 1080)
    points = [(1.0, 2.0, 0.0), (3.2, 0.0, 1.78), (5.0, 7.0, 2.0), (0.0, 4.0, 3.0)]
    truth, _ = court_camera.project(cam, points)
    got, _ = court_camera.project(fitted, points)
    assert np.abs(truth - got).max() < 1.0


def test_camera_follows_the_frame_onto_the_canvas():
    cam, _ = synthetic_camera(1080, 1920)
    rotate, scale, pad_x, pad_y = ball_net.canvas_geometry(1080, 1920)
    canvas_cam = court_camera.scaled(court_camera.rotated_cw(cam), scale, scale, pad_x, pad_y)
    point = [(2.0, 6.0, 1.0)]
    display, _ = court_camera.project(cam, point)
    canvas, _ = court_camera.project(canvas_cam, point)
    assert canvas[0] == pytest.approx(ball_net.to_canvas_xy(display[0], 1080, 1920), abs=1e-6)


# --- Data factory -----------------------------------------------------------------------------

class StillFlight:
    """A flight that hangs at one point, so the ball's label and ink can be compared exactly."""

    @staticmethod
    def make(point):
        return np.repeat(np.asarray(point, np.float32)[None], ball_factory.SIM_STEPS, axis=0)


def look(rng, exposure):
    lk = ball_factory.Look(rng, 30.0)
    lk.colour, lk.opacity, lk.psf, lk.size, lk.exposure = np.zeros(3), 1.0, 0.5, 1.0, exposure
    return lk


def ink_centroid(before, after):
    ink = before.astype(np.float32).mean(axis=2) - after.astype(np.float32).mean(axis=2)
    ys, xs = np.mgrid[0:ink.shape[0], 0:ink.shape[1]] + 0.5
    return (xs * ink).sum() / ink.sum(), (ys * ink).sum() / ink.sum()


def test_composited_ball_is_drawn_where_its_label_says():
    cam, _ = synthetic_camera(512, 288)
    rng = np.random.default_rng(1)
    frame = np.full((288, 512, 3), 220, np.uint8)
    flight = StillFlight.make((3.0, 6.0, 1.2))
    out, centre, coverage = ball_factory.render(frame, cam, flight, 0.5, look(rng, 1 / 1000))
    assert coverage == pytest.approx(1.0, abs=0.05)
    assert ink_centroid(frame, out) == pytest.approx(tuple(centre), abs=0.1)


def test_portrait_sessions_get_a_ball_of_the_same_size_on_the_canvas():
    cam, _ = synthetic_camera(1080, 1920)
    rotate, scale, pad_x, pad_y = ball_net.canvas_geometry(1080, 1920)
    canvas_cam = court_camera.scaled(court_camera.rotated_cw(cam), scale, scale, pad_x, pad_y)
    assert court_camera.focal_px(canvas_cam) == pytest.approx(court_camera.focal_px(cam) * scale)
    frame = np.full((ball_net.INPUT_H, ball_net.INPUT_W, 3), 220, np.uint8)
    out, centre, coverage = ball_factory.render(frame, canvas_cam, StillFlight.make((3.0, 6.0, 1.2)), 0.5,
                                                look(np.random.default_rng(4), 1 / 1000))
    assert coverage == pytest.approx(1.0, abs=0.05)
    assert ink_centroid(frame, out) == pytest.approx(tuple(centre), abs=0.1)


def test_blurred_ball_is_labeled_at_the_centre_of_its_streak():
    cam, _ = synthetic_camera(512, 288)
    rng = np.random.default_rng(2)
    flight = np.zeros((ball_factory.SIM_STEPS, 3), np.float32)
    t = np.arange(ball_factory.SIM_STEPS) * ball_factory.SIM_DT
    flight[:, 0], flight[:, 1], flight[:, 2] = 1.0 + 25.0 * t, 6.0, 1.5   # 25 m/s across the court
    frame = np.full((288, 512, 3), 220, np.uint8)
    out, centre, _ = ball_factory.render(frame, cam, flight, 0.1, look(rng, 1 / 120))
    ink = frame.astype(np.float32).mean(axis=2) - out.astype(np.float32).mean(axis=2)
    columns = np.nonzero(ink.max(axis=0) > 10)[0]
    assert columns.max() - columns.min() > 6          # it is a streak, not a dot
    assert ink_centroid(frame, out) == pytest.approx(tuple(centre), abs=0.3)


def test_apparent_size_shrinks_with_distance():
    cam, _ = synthetic_camera(1920, 1080)
    K = np.asarray(cam["K"])
    near_uv, near_depth = court_camera.project(cam, [(3.2, 8.0, 1.0)])
    far_uv, far_depth = court_camera.project(cam, [(3.2, 0.5, 1.0)])
    near, far = (2 * ball_factory.BALL_RADIUS_M * K[0, 0] / d for d in (near_depth[0], far_depth[0]))
    assert near > far
    assert 2 < far < near < 10      # a few pixels across in 1080p, as in the Sessions


def test_simulated_flights_stay_inside_the_court():
    flights = ball_factory.simulate(np.random.default_rng(3), 64)
    r = ball_factory.BALL_RADIUS_M
    assert flights[..., 0].min() >= r - 1e-3 and flights[..., 0].max() <= court_camera.W_M - r + 1e-3
    assert flights[..., 1].min() >= r - 1e-3 and flights[..., 1].max() <= court_camera.L_M - r + 1e-3
    assert flights[..., 2].min() >= r - 1e-3
    speeds = np.linalg.norm(np.diff(flights[:, :2], axis=1), axis=2).max(axis=1) / ball_factory.SIM_DT
    assert speeds.max() > 30      # some flights are fast


def test_training_never_reads_an_evaluation_window_or_the_heldout_session():
    rec = footage.Session("r", Path("r.mov"), "c", "train", 1920, 1080, 30.0, 30 * 600,
                            eval_windows=[[100, 120], [300, 320]])
    for start, end in rec.training_ranges():
        for a, b in rec.eval_windows:
            assert end / rec.fps <= a - footage.EVAL_GUARD_S + 1e-6 or start / rec.fps >= b + footage.EVAL_GUARD_S - 1e-6
    heldout = footage.Session("h", Path("h.mov"), "c", "heldout", 1920, 1080, 30.0, 9000)
    assert heldout.training_ranges() == []


def test_loss_is_ignored_around_real_balls_but_not_around_the_label():
    torch = pytest.importorskip("torch")
    import train_ball
    target = torch.tensor([[100.0, 60.0, 1.0]])
    ignore = torch.zeros(1, ball_factory.MAX_IGNORE, 3)
    ignore[0, 0] = torch.tensor([300.0, 200.0, 1.0])
    heat, weight = train_ball.targets_and_weights(target, ignore, 288, 512)
    stride = ball_net.STRIDE
    assert weight[0, 0, 200 // stride, 300 // stride] == 0
    assert weight[0, 0, 60 // stride, 100 // stride] == 1
    assert weight.mean() > 0.99
    reference = ball_net.encode_heatmap((100.0, 60.0), 512, 288)
    assert np.abs(heat[0, 0].numpy() - reference).max() < 1e-5


def test_a_real_ball_next_to_a_moving_player_is_found_and_ignored():
    """The real ball in a training frame must not be taught as background, even beside a Player."""
    frames, balls = [], []
    for t in range(5):
        frame = np.full((288, 512, 3), 210, np.uint8)
        x = 150 + 8 * t                             # a Player moving right
        frame[60:240, x:x + 50] = 50
        frame[120:126, x + 50:x + 90] = 60          # arm and racquet
        bx, by = x + 50 + 10, 150 + 5 * t           # the ball, 10 pixels from the Player
        frame[by - 2:by + 2, bx - 2:bx + 2] = 30
        frames.append(frame)
        balls.append((bx, by))
    found = ball_factory.real_ball_candidates(frames[2], frames[:2] + frames[3:])
    assert min(np.hypot(x - balls[2][0], y - balls[2][1]) for x, y, _ in found) <= 3


# --- Contacts ---------------------------------------------------------------------------------

def player_frames(cam, feet_m, size=(512, 288), step_px=8):
    """Frames t-1, t, t+1 of a dark Player standing at `feet_m` on the floor and moving right."""
    (fx, fy), (_, head_y) = court_camera.project(cam, [(*feet_m, 0.0), (*feet_m, 1.8)])[0]
    assert 0 <= head_y < fy < size[1]
    frames = []
    for t in (-1, 0, 1):
        frame = np.full((size[1], size[0], 3), 210, np.uint8)
        x = int(fx) + step_px * t
        frame[int(head_y):int(fy), x - 20:x + 20] = 50
        frames.append(frame)
    return frames


def test_a_contact_flight_meets_the_contact_point_and_stays_in_the_court():
    rng = np.random.default_rng(5)
    point = np.array([2.0, 7.0, 1.0])
    flight, t_contact = ball_factory.contact_flight(rng, point)
    assert ball_factory.position_at(flight, t_contact) == pytest.approx(point, abs=1e-4)
    before = ball_factory.position_at(flight, t_contact - 0.05)
    after = ball_factory.position_at(flight, t_contact + 0.05)
    assert np.linalg.norm(before - point) > 0.1 and np.linalg.norm(after - point) > 0.1
    r = ball_factory.BALL_RADIUS_M
    assert flight[:, 0].min() >= r - 1e-3 and flight[:, 0].max() <= court_camera.W_M - r + 1e-3
    assert flight[:, 1].min() >= r - 1e-3 and flight[:, 2].min() >= r - 1e-3


def test_contacts_are_placed_within_racquet_reach_of_a_moving_player():
    cam, _ = synthetic_camera(512, 288)
    feet = (2.5, 4.0)
    moving = ball_factory.moving_masks(player_frames(cam, feet))
    rng = np.random.default_rng(6)
    points = [ball_factory.contact_point(moving[1], cam, rng, mode="reach") for _ in range(50)]
    assert all(p is not None for p in points)
    for p in points:
        assert np.hypot(p[0] - feet[0], p[1] - feet[1]) <= ball_factory.REACH_M + 0.4
        assert 0.1 <= p[2] <= 2.0


def test_no_contact_is_placed_without_a_moving_player():
    cam, _ = synthetic_camera(512, 288)
    still = [np.full((288, 512, 3), 210, np.uint8)] * 3
    moving = ball_factory.moving_masks(still)
    assert not moving.any()
    assert ball_factory.contact_point(moving[1], cam, np.random.default_rng(7)) is None


def test_a_ball_hidden_by_a_player_loses_its_visible_ink():
    cam, _ = synthetic_camera(512, 288)
    frame = np.full((288, 512, 3), 220, np.uint8)
    flight = StillFlight.make((3.0, 10.0, 1.2))          # near the camera: about 16 pixels across
    lk = look(np.random.default_rng(8), 1 / 1000)
    _, centre, _ = ball_factory.render(frame, cam, flight, 0.5, lk)
    occluder = np.zeros((288, 512), bool)
    occluder[:, :round(centre[0])] = True                # the left half of the ball is behind a Player
    out, _, half = ball_factory.render(frame, cam, flight, 0.5, lk, occluder)
    assert half == pytest.approx(0.5, abs=0.1)
    assert (out[occluder] == 220).all()
    _, _, hidden = ball_factory.render(frame, cam, flight, 0.5, lk, np.ones((288, 512), bool))
    assert hidden == 0.0 < ball_factory.MIN_COVERAGE


def test_the_label_is_never_inside_an_ignored_disc():
    """A real-ball candidate beside the synthetic ball must not mask the label's peak."""
    torch = pytest.importorskip("torch")
    import train_ball
    target = np.array([100.0, 60.0, 1.0], np.float32)
    for gap in (2.0, 5.0, 7.0, 9.0, 12.0):
        ignore = ball_factory.ignore_rows([(100.0 + gap, 60.0, 5.0)], target)
        _, weight = train_ball.targets_and_weights(torch.from_numpy(target)[None], torch.from_numpy(ignore)[None],
                                                   288, 512)
        stride = ball_net.STRIDE
        assert weight[0, 0, 60 // stride, 100 // stride] == 1


def test_a_ball_as_dark_as_what_is_behind_it_is_ignored_not_labeled():
    cam, _ = synthetic_camera(512, 288)
    flight = StillFlight.make((3.0, 6.0, 1.2))
    lk = look(np.random.default_rng(9), 1 / 1000)
    lk.colour = np.full(3, 40.0)
    for background, expected in ((220, "label"), (45, "ignore")):
        frame = np.full((288, 512, 3), background, np.uint8)
        out, centre, coverage = ball_factory.render(frame, cam, flight, 0.5, lk)
        assert ball_factory.label_kind(centre, coverage, frame, out) == expected
    frame = np.full((288, 512, 3), 220, np.uint8)
    out, centre, coverage = ball_factory.render(frame, cam, flight, 0.5, lk, np.ones((288, 512), bool))
    assert ball_factory.label_kind(centre, coverage, frame, out) is None     # fully hidden: background


def test_racquet_contacts_are_placed_at_the_tip_of_a_swung_racquet():
    cam, _ = synthetic_camera(512, 288)
    feet = (2.5, 4.0)
    frames = player_frames(cam, feet)
    (fx, fy), (_, hip_y) = court_camera.project(cam, [(*feet, 0.0), (*feet, 1.0)])[0]
    tips = []
    for frame, t in zip(frames, (-1, 0, 1)):
        x, y = int(fx) + 8 * t + 20, int(hip_y) + 6 * t
        frame[y:y + 3, x:x + 45] = 40              # arm and racquet, swinging out to the right
        tips.append((x + 45, y + 1.5))
    moving = ball_factory.moving_masks(frames)
    rng = np.random.default_rng(10)
    points = [ball_factory.contact_point(moving[1], cam, rng, mode="racquet") for _ in range(30)]
    placed = [p for p in points if p is not None]   # None: no plausible Player there, a normal flight
    assert len(placed) >= 20
    uv, _ = court_camera.project(cam, placed)
    assert np.hypot(uv[:, 0] - tips[1][0], uv[:, 1] - tips[1][1]).max() < 14


def test_a_point_at_the_reference_depth_projects_back_to_its_pixel():
    cam, _ = synthetic_camera(512, 288)
    reference = np.array([2.5, 4.0, 0.0])
    point = ball_factory.point_at_depth(cam, (300.0, 120.0), reference)
    uv, depth = court_camera.project(cam, [point, reference])
    assert uv[0] == pytest.approx((300.0, 120.0), abs=1e-6)
    assert depth[0] == pytest.approx(depth[1], abs=1e-6)
