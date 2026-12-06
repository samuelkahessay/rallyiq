"""
Overlay a calibration's 10 court landmarks onto a frame, to judge (by eye or by a vision agent)
whether that calibration's camera setup matches the clip — i.e. whether the cal can be TRANSFERRED
to label this clip. If the labeled dots land on the real court features (T, service corners, front
corners), the setup matches and the transfer is valid; if they float off the lines, it does not.

Run:
  python render_cal_overlay.py --cal <cal.json> --frame <frame.jpg> --out <overlay.png> --label "..."
"""
import argparse
import json
from PIL import Image, ImageDraw

# Distinct colors per landmark so misalignment of any single point is obvious.
COLORS = {
    "front_left": (255, 80, 80), "front_right": (255, 160, 60),
    "short_left_wall": (255, 255, 80), "short_left_outer": (160, 255, 80),
    "t_point": (80, 255, 120), "short_right_outer": (80, 255, 255),
    "short_right_wall": (80, 160, 255), "service_left_rear": (160, 80, 255),
    "service_center_rear": (255, 80, 255), "service_right_rear": (255, 255, 255),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", required=True)
    ap.add_argument("--frame", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    landmarks = json.load(open(args.cal)).get("landmarks_px", {})
    im = Image.open(args.frame).convert("RGB")
    d = ImageDraw.Draw(im)
    for name, pt in landmarks.items():
        if not pt:
            continue
        x, y = int(pt[0]), int(pt[1])
        c = COLORS.get(name, (0, 255, 0))
        r = 11
        d.ellipse([x - r, y - r, x + r, y + r], outline=c, width=4)
        d.line([x - 16, y, x + 16, y], fill=c, width=2)
        d.line([x, y - 16, x, y + 16], fill=c, width=2)
        d.text((x + 13, y - 13), name, fill=c)
    if args.label:
        d.rectangle([10, 10, 10 + 8 * len(args.label), 34], fill=(0, 0, 0))
        d.text((14, 16), args.label, fill=(255, 255, 0))
    im.save(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
