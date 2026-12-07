"""Evaluate a ball checkpoint on the real evaluation set (`label_tool.py`).

The network sees what the app would feed it: frames t-1, t and t+1 on the full model canvas.
Distances are in 1080p-equivalent pixels (source pixels scaled so the long side is 1920).

  python eval_ball.py --weights "$RALLYIQ_DATA"/ball/runs/r1/last.pt
  python eval_ball.py --weights ... --failures fail.jpg     # crops of misses and false detections
  python eval_ball.py --weights ... --sweep                 # the numbers at several thresholds

Scored frames are `visible` (the ball's centre was labeled), and `absent` or `occluded` (no
ball can be seen). `uncertain` frames are skipped. For a radius r:

- recall@r: visible frames with a detection within r of the label, over all visible frames.
- precision@r: detections within r of a visible label, over all detections on scored frames.
- false detection rate: absent or occluded frames with any detection, over those frames.

The held-out Session (role `heldout` in the registry) is reported on its own: it is a court the
model never trained on. The other Sessions' frames come from windows training never reads.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ball_net  # noqa: E402
import label_tool  # noqa: E402

RADII = (5, 10)


def load_model(weights, device="cpu"):
    state = torch.load(weights, map_location="cpu")
    model = ball_net.build_model(state.get("width", 1.0))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def predict(model, frames, device="cpu"):
    """Display frames t-1, t, t+1 -> `(x, y, confidence)` in display pixels of frame t."""
    height, width = frames[1].shape[:2]
    x = np.concatenate([ball_net.to_canvas(f) for f in frames], 0)[None].astype(np.float32) / 255.0
    with torch.no_grad():
        heat = model(torch.from_numpy(x).to(device))[0, 0].cpu().numpy()
    cx, cy, conf = ball_net.decode_heatmap(heat)
    sx, sy = ball_net.to_display_xy((cx, cy), width, height)
    return sx, sy, conf


def run(model, device, root=label_tool.EVAL):
    """Predictions for every labeled item: list of `(item, label, (x, y, conf))`."""
    items, labels = label_tool.load_items(root), label_tool.load_labels(root)
    out = []
    for item in items:
        label = labels.get(item["id"])
        if label is None or label["visibility"] == "uncertain":
            continue
        frames = label_tool.load_stack(item, (-1, 0, 1), root)
        out.append((item, label, predict(model, frames, device)))
    return out


def score(rows, threshold):
    """Metrics for one set of rows at one detection threshold."""
    visible = [r for r in rows if r[1]["visibility"] == "visible"]
    empty = [r for r in rows if r[1]["visibility"] != "visible"]
    detections = sum(1 for r in rows if r[2][2] >= threshold)
    result = {"visible": len(visible), "no_ball": len(empty), "detections": detections}
    for radius in RADII:
        hits = 0
        for item, label, (x, y, conf) in visible:
            scale = 1920 / max(item["width"], item["height"])
            if conf >= threshold and np.hypot(x - label["ball"][0], y - label["ball"][1]) * scale <= radius:
                hits += 1
        result[f"recall@{radius}"] = round(hits / max(len(visible), 1), 3)
        result[f"precision@{radius}"] = round(hits / detections, 3) if detections else None
    result["false_detection_rate"] = round(sum(1 for r in empty if r[2][2] >= threshold) / max(len(empty), 1), 3)
    errors = []
    for item, label, (x, y, conf) in visible:
        if conf >= threshold:
            errors.append(np.hypot(x - label["ball"][0], y - label["ball"][1]) * 1920 / max(item["width"], item["height"]))
    result["median_error_px"] = round(float(np.median(errors)), 1) if errors else None
    return result


def report(rows, threshold):
    groups = {"all": rows,
              "heldout": [r for r in rows if r[0]["role"] == "heldout"],
              "seen_courts": [r for r in rows if r[0]["role"] != "heldout"]}
    out = {name: score(group, threshold) for name, group in groups.items()}
    phases = defaultdict(list)
    for r in rows:
        tags = r[1]["tags"] or ["untagged"]
        for tag in tags:
            phases[tag].append(r)
    out["by_phase"] = {tag: score(group, threshold) for tag, group in sorted(phases.items())}
    return out


def failure_sheet(rows, threshold, path, limit=48):
    """Crops of misses (green: label, red: prediction) and of false detections."""
    tiles = []
    for item, label, (x, y, conf) in rows:
        scale = 1920 / max(item["width"], item["height"])
        if label["visibility"] == "visible":
            err = np.hypot(x - label["ball"][0], y - label["ball"][1]) * scale
            if conf >= threshold and err <= 10:
                continue
            kind = f"miss c={conf:.2f} e={err:.0f}"
            centre = label["ball"]
        elif conf >= threshold:
            kind = f"false c={conf:.2f}"
            centre = (x, y)
        else:
            continue
        frame = label_tool.load_stack(item, (0,))[0]
        half = int(48 / scale)
        crop, (x0, y0) = label_tool.crop(frame, centre, half, 1)
        crop = crop.resize((192, 192), Image.BILINEAR)
        k = 192 / (2 * half)
        draw = ImageDraw.Draw(crop)
        if label["ball"]:
            u, v = (label["ball"][0] - x0) * k, (label["ball"][1] - y0) * k
            draw.ellipse([u - 9, v - 9, u + 9, v + 9], outline=(0, 255, 0), width=2)
        u, v = (x - x0) * k, (y - y0) * k
        draw.rectangle([u - 6, v - 6, u + 6, v + 6], outline=(255, 0, 0), width=2)
        draw.text((2, 2), f"#{item['id']} {kind}", fill=(255, 255, 0))
        draw.text((2, 180), ",".join(label["tags"]), fill=(255, 255, 0))
        tiles.append(crop)
        if len(tiles) >= limit:
            break
    if not tiles:
        return 0
    cols = 6
    sheet = Image.new("RGB", (cols * 196, ((len(tiles) + cols - 1) // cols) * 196))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * 196, (i // cols) * 196))
    sheet.save(path, quality=90)
    return len(tiles)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--threshold", type=float, default=ball_net.THRESHOLD)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--failures")
    ap.add_argument("--out", help="write the report as JSON here")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    model = load_model(args.weights, args.device)
    rows = run(model, args.device)
    result = report(rows, args.threshold)
    print(json.dumps({k: v for k, v in result.items() if k != "by_phase"}, indent=1))
    print("by phase:")
    for tag, metrics in result["by_phase"].items():
        print(f"  {tag:11s} {json.dumps(metrics)}")
    if args.sweep:
        for threshold in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            print(f"threshold {threshold}: heldout {json.dumps(score([r for r in rows if r[0]['role'] == 'heldout'], threshold))}")
            print(f"threshold {threshold}: seen    {json.dumps(score([r for r in rows if r[0]['role'] != 'heldout'], threshold))}")
            print(f"threshold {threshold}: all     {json.dumps(score(rows, threshold))}")
    if args.failures:
        print(f"{failure_sheet(rows, args.threshold, args.failures)} failures drawn to {args.failures}")
    if args.out:
        Path(args.out).write_text(json.dumps({"weights": args.weights, "threshold": args.threshold, **result}, indent=1))


if __name__ == "__main__":
    main()
