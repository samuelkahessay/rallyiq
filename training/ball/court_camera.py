"""A pinhole camera for each Session, from its court floor landmarks.

The data factory flies a ball through the real court in metres and projects it with this camera,
so the composited ball has the right position, size and blur for its distance. The camera comes
from the floor homography (`training/court/fit_court.py`): with square pixels and the principal
point at the frame centre, the homography fixes the focal length, rotation and position.

Court coordinates match `fit_court`: x across the court from the left wall, y from the front wall
towards the back wall, z up, in metres. A camera is a dict with `K`, `R`, `t` (court -> camera:
`p_cam = R @ p + t`), `width`, `height` and the fit's `rms_px`.

  python court_camera.py SESSION --landmarks lm.json --frame f.jpg
  # lm.json: {"t_point": [x, y], "front_left": [x, y], ...} in display pixels (4 or more)
  # writes $RALLYIQ_DATA/ball/cameras/SESSION.json and an overlay to check by eye: the front
  # wall's tin, service line and out line are drawn from the camera, not from the image.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "court"))

import fit_court  # noqa: E402
import footage  # noqa: E402

CAMERAS = footage.BALL_DATA / "cameras"
W_M, L_M = fit_court.W_M, fit_court.L_M
TIN_Z, SERVICE_Z, FRONT_OUT_Z, BACK_OUT_Z = 0.48, 1.78, 4.57, 2.13
# Used when the homography cannot fix the focal length: the iPhone main camera in 16:9 video.
DEFAULT_HFOV_DEG = 69.0


def camera_from_homography(H, width, height, focal=None):
    """`K`, `R`, `t` for a homography from court floor metres to pixels.

    `focal` fixes the focal length in pixels, for views whose floor landmarks sit too close
    together to determine it.
    """
    cx, cy = width / 2, height / 2
    G = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]]) @ H
    g1, g2 = G[:, 0], G[:, 1]
    # Columns 1 and 2 of K^-1 G are orthogonal and of equal length; both are linear in 1/f^2.
    a = np.array([g1[0] * g2[0] + g1[1] * g2[1], g1[0] ** 2 + g1[1] ** 2 - g2[0] ** 2 - g2[1] ** 2])
    b = np.array([g1[2] * g2[2], g1[2] ** 2 - g2[2] ** 2])
    w = -(a @ b) / (a @ a)
    f = focal or (1 / np.sqrt(w) if w > 0 else None)
    if f is None or not 0.25 * width < f < 4 * width:
        f = (width / 2) / np.tan(np.radians(DEFAULT_HFOV_DEG / 2))
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    M = np.linalg.inv(K) @ H
    scale = 2 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    r1, r2, t = M[:, 0] * scale, M[:, 1] * scale, M[:, 2] * scale
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    U, _, Vt = np.linalg.svd(np.stack([r1, r2, np.cross(r1, r2)], axis=1))
    R = U @ Vt
    # Court axes are left-handed (x right, y towards the camera, z up), so pick the sign of the
    # third axis that puts a raised point above the floor in the image.
    floor = project({"K": K, "R": R, "t": t}, [[W_M / 2, L_M / 2, 0.0]])[0][0]
    raised = project({"K": K, "R": R, "t": t}, [[W_M / 2, L_M / 2, 1.0]])[0][0]
    if raised[1] > floor[1]:
        R[:, 2] = -R[:, 2]
    return K, R, t


def camera_from_landmarks(landmarks_px, width, height, focal=None):
    result = fit_court.fit(landmarks_px)
    if result is None:
        raise ValueError("court fit failed: need 4 or more non-degenerate landmarks")
    H, inliers, rms = result
    K, R, t = camera_from_homography(H, width, height, focal)
    return {"K": K.tolist(), "R": R.tolist(), "t": t.tolist(), "width": width, "height": height,
            "rms_px": round(rms, 2), "inliers": inliers, "landmarks_px": landmarks_px}


def as_arrays(cam):
    return np.asarray(cam["K"], float), np.asarray(cam["R"], float), np.asarray(cam["t"], float)


def project(cam, points):
    """Court points `[N, 3]` in metres -> (`[N, 2]` pixels, `[N]` depth in metres)."""
    K, R, t = as_arrays(cam)
    p = np.asarray(points, float).reshape(-1, 3) @ R.T + t
    depth = p[:, 2]
    uv = p @ K.T
    return uv[:, :2] / np.where(np.abs(uv[:, 2:3]) < 1e-9, 1e-9, uv[:, 2:3]), depth


def focal_px(cam):
    """Focal length in pixels. Unlike `K[0, 0]`, it survives a rotation of the frame."""
    K = np.asarray(cam["K"], float)
    return float(np.sqrt(abs(np.linalg.det(K[:2, :2]))))


def scaled(cam, sx, sy, dx=0.0, dy=0.0):
    """The camera after the frame is scaled by `(sx, sy)` and then shifted by `(dx, dy)` pixels."""
    K = np.asarray(cam["K"], float)
    A = np.array([[sx, 0, dx], [0, sy, dy], [0, 0, 1.0]])
    return {**cam, "K": (A @ K).tolist()}


def rotated_cw(cam):
    """The camera after the frame is rotated 90 degrees clockwise (portrait -> landscape)."""
    K = np.asarray(cam["K"], float)
    height = cam["height"]
    A = np.array([[0, -1, height], [1, 0, 0], [0, 0, 1.0]])  # (x, y) -> (height - y, x)
    return {**cam, "K": (A @ K).tolist(), "width": cam["height"], "height": cam["width"]}


def load(name):
    return json.loads((CAMERAS / f"{name}.json").read_text())


def wall_lines():
    """3D segments of the court's painted lines, for the overlay."""
    lines = [((a[0], a[1], 0.0), (b[0], b[1], 0.0)) for a, b in fit_court.COURT_LINES_M]
    for z in (TIN_Z, SERVICE_Z, FRONT_OUT_Z):
        lines.append(((0, 0, z), (W_M, 0, z)))
    for x in (0.0, W_M):
        lines.append(((x, 0, FRONT_OUT_Z), (x, L_M, BACK_OUT_Z)))
        lines.append(((x, 0, 0), (x, 0, FRONT_OUT_Z)))
    return lines


def draw_overlay(img, cam):
    img = img.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    for a, b in wall_lines():
        (pa, pb), depth = project(cam, [a, b])
        if (depth > 0.1).all():
            draw.line([*pa, *pb], fill=(0, 255, 0), width=2)
    K = np.asarray(cam["K"])
    hfov = 2 * np.degrees(np.arctan(cam["width"] / 2 / K[0, 0]))
    draw.text((10, 10), f"f={K[0, 0]:.0f}px hfov={hfov:.0f}deg rms={cam['rms_px']}px", fill=(0, 255, 0))
    return img


def main():
    ap = argparse.ArgumentParser(description="Fit a Session's camera from court landmarks.")
    ap.add_argument("name")
    ap.add_argument("--landmarks", required=True)
    ap.add_argument("--frame", required=True, help="a display-orientation frame of the Session")
    ap.add_argument("--focal", type=float, help="fix the focal length in pixels (check the overlay)")
    args = ap.parse_args()
    img = Image.open(args.frame)
    landmarks = {k: v for k, v in json.loads(Path(args.landmarks).read_text()).items() if v}
    cam = camera_from_landmarks(landmarks, *img.size, args.focal)
    CAMERAS.mkdir(parents=True, exist_ok=True)
    (CAMERAS / f"{args.name}.json").write_text(json.dumps(cam, indent=1))
    draw_overlay(img, cam).save(CAMERAS / f"{args.name}.overlay.jpg", quality=90)
    K = np.asarray(cam["K"])
    print(f"{args.name}: f={K[0, 0]:.0f}px rms={cam['rms_px']}px inliers={len(cam['inliers'])} "
          f"camera at {(-np.asarray(cam['R']).T @ np.asarray(cam['t'])).round(2).tolist()} m")


if __name__ == "__main__":
    main()
