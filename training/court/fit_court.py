"""
Fit a squash-court homography from (possibly noisy) keypoint pixels, then RE-PROJECT clean,
geometry-consistent landmarks + render an overlay to verify the fit.

This is the regularizer for agent-labeled keypoints: an agent's clicks are noisy, but a homography
fit to the known rigid court model snaps them back onto a valid court. We then label from the
*reprojected* landmarks (perfectly court-consistent), not the raw clicks, and use the reprojection
error + the overlay as the quality gate. Ports the on-device normalized-DLT solver + greedy outlier
rejection (RallyIQ/Models/CourtHomography.swift) — numpy only, no OpenCV.

Run:
  python fit_court.py --keypoints kp.json --frame f.jpg --width W --height H \
     --out-cal cal.json --out-overlay overlay.png
  # kp.json: {"t_point":[x,y], "front_left":[x,y], ...}  (>=4 of the 10 landmarks)
  # prints reprojection_error_px and inlier count; exits non-zero if it cannot fit.
"""
import argparse
import json
import sys
import numpy as np
from PIL import Image, ImageDraw

# Court model in metres (SquashCourtGeometry). FROZEN landmark order.
# Landmarks sit on line CENTRES. World Squash specifies the lines by their edges (Specifications
# for Squash Courts, 5.05): the short line's rear edge is 4.26 m from the back wall, each service
# box has internal sides of 1.60 m, and lines are 50 mm wide.
W_M, L_M, LINE_M = 6.40, 9.75, 0.05
SHORT_Y = L_M - 4.26 - LINE_M / 2          # centre of the short line: 5.465
BOX = 1.60 + LINE_M / 2                     # centre of a box's inner side line, from its wall: 1.625
SVC_Y = L_M - 4.26 + 1.60 + LINE_M / 2     # centre of the boxes' rear lines: 7.115
LANDMARKS_M = {
    "front_left": (0.0, 0.0), "front_right": (W_M, 0.0),
    "short_left_wall": (0.0, SHORT_Y), "short_left_outer": (BOX, SHORT_Y), "t_point": (W_M / 2, SHORT_Y),
    "short_right_outer": (W_M - BOX, SHORT_Y), "short_right_wall": (W_M, SHORT_Y),
    "service_left_rear": (BOX, SVC_Y), "service_center_rear": (W_M / 2, SVC_Y), "service_right_rear": (W_M - BOX, SVC_Y),
}
ORDER = ["front_left", "front_right", "short_left_wall", "short_left_outer", "t_point",
         "short_right_outer", "short_right_wall", "service_left_rear", "service_center_rear", "service_right_rear"]
MAX_REPROJ_PX = 80.0
# Court line segments in meters (front, sides, short, half-court, service boxes) for the overlay.
COURT_LINES_M = [
    ((0, 0), (W_M, 0)), ((0, L_M), (W_M, L_M)), ((0, 0), (0, L_M)), ((W_M, 0), (W_M, L_M)),
    ((0, SHORT_Y), (W_M, SHORT_Y)), ((W_M / 2, SHORT_Y), (W_M / 2, L_M)),
    ((BOX, SHORT_Y), (BOX, SVC_Y)), ((0, SVC_Y), (BOX, SVC_Y)),
    ((W_M - BOX, SHORT_Y), (W_M - BOX, SVC_Y)), ((W_M - BOX, SVC_Y), (W_M, SVC_Y)),
]


def _normalization(pts):
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / d if d > 1e-9 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def _apply(H, p):
    v = H @ np.array([p[0], p[1], 1.0])
    return v[:2] / v[2]


def _solve(court, pixel):
    court, pixel = np.asarray(court, dtype=float), np.asarray(pixel, dtype=float)
    if len(court) < 4:
        return None
    tS, tD = _normalization(court), _normalization(pixel)
    src = np.array([_apply(tS, p) for p in court])
    dst = np.array([_apply(tD, p) for p in pixel])
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -x * u, -y * u]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -x * v, -y * v]); b.append(v)
    try:
        h, *_ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
    except np.linalg.LinAlgError:
        return None
    Hn = np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])
    return np.linalg.inv(tD) @ Hn @ tS


def fit(landmarks_px):
    items = [(n, LANDMARKS_M[n], landmarks_px[n]) for n in ORDER if landmarks_px.get(n)]
    if len(items) < 4:
        return None
    work = list(items)
    while len(work) >= 4:
        H = _solve([np.array(c) for _, c, _ in work], [np.array(p) for _, _, p in work])
        if H is None:
            return None
        errs = [np.linalg.norm(_apply(H, c) - np.array(p)) for _, c, p in work]
        wi = int(np.argmax(errs))
        if errs[wi] <= MAX_REPROJ_PX or len(work) == 4:
            rms = float(np.sqrt(np.mean(np.square(errs))))
            return H, [n for n, _, _ in work], rms
        work.pop(wi)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keypoints", required=True)
    ap.add_argument("--frame", required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--out-cal", required=True)
    ap.add_argument("--out-overlay", required=True)
    args = ap.parse_args()

    kp = json.load(open(args.keypoints))
    kp = {k: v for k, v in kp.items() if k in LANDMARKS_M and v and len(v) == 2}
    result = fit(kp)
    if result is None:
        print(json.dumps({"ok": False, "reason": "fit failed (need >=4 non-degenerate points)"}))
        sys.exit(2)
    H, inliers, rms = result

    # Re-project ALL 10 model landmarks through the fitted homography -> clean, court-consistent labels.
    reproj = {n: [float(round(_apply(H, m)[0], 1)), float(round(_apply(H, m)[1], 1))]
              for n, m in LANDMARKS_M.items()}

    im = Image.open(args.frame).convert("RGB")
    d = ImageDraw.Draw(im)
    for a, b in COURT_LINES_M:  # projected court skeleton
        pa, pb = _apply(H, a), _apply(H, b)
        d.line([pa[0], pa[1], pb[0], pb[1]], fill=(0, 230, 0), width=3)
    for n, (x, y) in reproj.items():  # reprojected landmark dots
        d.ellipse([x - 9, y - 9, x + 9, y + 9], outline=(255, 60, 60), width=4)
        d.text((x + 11, y - 11), n, fill=(255, 255, 0))
    d.rectangle([10, 10, 470, 36], fill=(0, 0, 0))
    d.text((14, 16), f"reproj_err={rms:.1f}px  inliers={len(inliers)}/10", fill=(0, 255, 0))
    im.save(args.out_overlay)

    json.dump({"ok": True, "reprojection_error_px": round(rms, 2), "inliers": inliers,
               "landmarks_px": reproj, "width": args.width, "height": args.height},
              open(args.out_cal, "w"), indent=2)
    print(json.dumps({"ok": True, "reprojection_error_px": round(rms, 2), "inliers": len(inliers)}))


if __name__ == "__main__":
    main()
