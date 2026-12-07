"""Build and label the real ball evaluation set.

The set lives in `$RALLYIQ_DATA/ball/eval/`, never in the repository, because its frames show
people. Each item is one frame of a Session, stored with its two neighbours on each side so a
labeler (and a model with a frame stack) can use motion. Labels are ball centres in display
pixels of the source frame, or a reason the ball is not labeled.

  python label_tool.py extract                 # frames for every eval window in the registry
  python label_tool.py propose                 # motion candidates for each item
  python label_tool.py find --items 0-4        # sheet: frame overview + candidate close-ups
  python label_tool.py zoom ID --xy X Y        # 5-frame close-up with a pixel grid
  python label_tool.py set ID --xy X Y --tags flight,blurred
  python label_tool.py set ID --absent --tags dead
  python label_tool.py verify --items 0-23     # sheet: close-ups with the label's crosshair

Label fields (`labels.jsonl`, one line per item, the last line for an item wins):
  ball        [x, y] in source pixels when the ball's centre is visible, else null
  visibility  visible | occluded (in play, hidden) | absent (not in play or out of frame)
              | uncertain (excluded from scores)
  tags        phases: flight, front_wall, racquet, floor, side_wall, blurred, dead
A blurred ball is labeled at the centre of its streak.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import footage  # noqa: E402
import motion  # noqa: E402

EVAL = footage.BALL_DATA / "eval"
OFFSETS = (-2, -1, 0, 1, 2)
STEP_S = {"heldout": 0.8, "train": 0.9}
VISIBILITY = ("visible", "occluded", "absent", "uncertain")
TAGS = ("flight", "front_wall", "racquet", "floor", "side_wall", "blurred", "dead", "serve")


def frame_path(item, offset, root=EVAL):
    return root / "frames" / item["session"] / f"{item['frame']:06d}_{offset:+d}.jpg"


def load_items(root=EVAL):
    return [json.loads(line) for line in (root / "items.jsonl").read_text().splitlines() if line]


def load_labels(root=EVAL):
    """`{item id: label}`; later lines override earlier ones."""
    path = root / "labels.jsonl"
    labels = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line:
                label = json.loads(line)
                labels[label["id"]] = label
    return labels


def load_stack(item, offsets=OFFSETS, root=EVAL):
    return [np.asarray(Image.open(frame_path(item, d, root)).convert("RGB")) for d in offsets]


def ball_px(item):
    """Typical ball diameter in an item's frames, for the blob filter."""
    return 7.0 * max(item["width"], item["height"]) / 1920


def parse_ids(spec, count):
    if not spec:
        return list(range(count))
    ids = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        ids += list(range(int(a), int(b or a) + 1))
    return [i for i in ids if i < count]


def extract(args):
    items = []
    for rec in footage.load_registry():
        if rec.role == "skip" or not rec.eval_windows:
            continue
        step = max(1, round(STEP_S[rec.role] * rec.fps))
        for start_s, end_s in rec.eval_windows:
            for frame in range(int(start_s * rec.fps), int(end_s * rec.fps), step):
                items.append({"session": rec.name, "court": rec.court, "role": rec.role, "frame": frame,
                              "time": round(frame / rec.fps, 3), "fps": rec.fps,
                              "width": rec.width, "height": rec.height})
    for index, item in enumerate(items):
        item["id"] = index
        if frame_path(item, 2).exists():
            continue
        rec = next(r for r in footage.load_registry() if r.name == item["session"])
        frames = footage.read_frames(rec.path, item["frame"] - 2, 5, rec.fps)
        frame_path(item, 0).parent.mkdir(parents=True, exist_ok=True)
        for offset, frame in zip(OFFSETS, frames):
            Image.fromarray(frame).save(frame_path(item, offset), quality=95)
        print(f"{index}: {item['session']} frame {item['frame']}", flush=True)
    (EVAL / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    print(f"{len(items)} items")


def _propose_one(item):
    import torch
    torch.set_num_threads(1)
    stack = load_stack(item)
    props = [(x, y, s, None) for x, y, s in motion.ball_candidates(
        stack[2], stack[:2] + stack[3:], k=8, ball_px=ball_px(item), min_score=1.0)]
    return {"id": item["id"], "candidates": [[round(x, 1), round(y, 1), round(s, 1),
                                              None if m is None else [list(map(float, m[0])), list(map(float, m[1]))]]
                                             for x, y, s, m in props[:8]]}


def add(args):
    """Append items at given frames of a Session (inside its eval windows) and extract them."""
    items = load_items()
    rec = next(r for r in footage.load_registry() if r.name == args.session)
    for frame in args.frames:
        t = frame / rec.fps
        if not any(a <= t <= b for a, b in rec.eval_windows):
            raise SystemExit(f"frame {frame} is outside the eval windows of {rec.name}")
        if any(it["session"] == rec.name and it["frame"] == frame for it in items):
            continue
        item = {"session": rec.name, "court": rec.court, "role": rec.role, "frame": frame,
                "time": round(t, 3), "fps": rec.fps, "width": rec.width, "height": rec.height,
                "id": len(items)}
        frames = footage.read_frames(rec.path, frame - 2, 5, rec.fps)
        frame_path(item, 0).parent.mkdir(parents=True, exist_ok=True)
        for offset, img in zip(OFFSETS, frames):
            Image.fromarray(img).save(frame_path(item, offset), quality=95)
        items.append(item)
        cands = _propose_one(item)
        with (EVAL / "candidates.jsonl").open("a") as out:
            out.write(json.dumps(cands) + "\n")
        print(f"{item['id']}: {rec.name} frame {frame}")
    (EVAL / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))


def propose(args):
    from multiprocessing import Pool
    items = load_items()
    with Pool(8) as pool, (EVAL / "candidates.jsonl").open("w") as out:
        for row in pool.imap(_propose_one, items):
            out.write(json.dumps(row) + "\n")
    print(f"candidates for {len(items)} items")


def load_candidates():
    path = EVAL / "candidates.jsonl"
    return {c["id"]: c["candidates"] for c in map(json.loads, path.read_text().splitlines())}


def crop(frame, xy, half, zoom):
    """Square crop centred on `xy`, padded with black at the frame edge, scaled by `zoom`."""
    x0, y0 = int(round(xy[0])) - half, int(round(xy[1])) - half
    h, w = frame.shape[:2]
    canvas = np.zeros((2 * half, 2 * half, 3), np.uint8)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + 2 * half), min(h, y0 + 2 * half)
    if xb > xa and yb > ya:
        canvas[ya - y0:yb - y0, xa - x0:xb - x0] = frame[ya:yb, xa:xb]
    return Image.fromarray(canvas).resize((2 * half * zoom, 2 * half * zoom), Image.NEAREST), (x0, y0)


def find_sheet(args):
    """Per item: a small overview, then for the top proposals the colour composite and frame t.

    In the composite a flying ball is three dots in a row: cyan (t-1), magenta (t), yellow (t+1).
    """
    items, cands = load_items(), load_candidates()
    rows = []
    for i in parse_ids(args.items, len(items)):
        item = items[i]
        stack = load_stack(item)
        comp = motion.colour_composite(stack)
        h, w = stack[2].shape[:2]
        scale = 240 / max(w, h)
        ov = Image.fromarray(stack[2]).resize((round(w * scale), round(h * scale)), Image.BILINEAR)
        draw = ImageDraw.Draw(ov)
        for k, (x, y, s, m) in enumerate(cands[i][:args.top]):
            draw.text((x * scale - 3, y * scale - 6), str(k), fill=(255, 0, 0))
        row = Image.new("RGB", (240 + args.top * 2 * 160, 170), (30, 30, 30))
        row.paste(ov, (0, 0))
        ImageDraw.Draw(row).text((2, 150), f"#{i} {item['session']}", fill=(255, 255, 0))
        for k, (x, y, s, m) in enumerate(cands[i][:args.top]):
            for j, img in enumerate((comp, stack[2])):
                im, (x0, y0) = crop(img, (x, y), 40, 2)
                im = im.resize((160, 160), Image.NEAREST)
                d = ImageDraw.Draw(im)
                cx, cy = (x - x0) * 2, (y - y0) * 2
                d.line([cx - 16, cy, cx - 8, cy], fill=(0, 255, 0))
                d.line([cx, cy - 16, cx, cy - 8], fill=(0, 255, 0))
                d.text((2, 2), f"{k} {s:.0f}{'' if m is None else ' T'}", fill=(255, 255, 0))
                row.paste(im, (240 + (2 * k + j) * 160, 0))
        rows.append(row)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    for k, r in enumerate(rows):
        sheet.paste(r, (0, k * r.height))
    sheet.save(args.out, quality=90)
    print(args.out)


def court_box(item, margin=40):
    """Bounding box of the court (walls up to the out line) in the item's frame, from its camera."""
    import court_camera
    cam = court_camera.load(item["session"])
    W, L = court_camera.W_M, court_camera.L_M
    corners = [(x, y, z) for x in (0, W) for y in (0, L) for z in (0, court_camera.FRONT_OUT_Z + 0.5)]
    uv, depth = court_camera.project(cam, corners)
    uv = uv[depth > 0.1]
    x0, y0 = np.maximum(0, uv.min(0) - margin).astype(int)
    x1, y1 = np.minimum([item["width"], item["height"]], uv.max(0) + margin).astype(int)
    return x0, y0, x1, y1


def motion_view(stack, gain=4.0):
    """The colour composite with its colour amplified, so a small moving ball stands out."""
    comp = motion.colour_composite(stack).astype(np.float32)
    grey = comp.mean(axis=2, keepdims=True)
    return np.clip(0.55 * grey + 50 + gain * (comp - grey), 0, 255).astype(np.uint8)


def scan_sheet(args):
    """Per item: the court region as an amplified motion view, with a grid in source pixels."""
    items, cands = load_items(), load_candidates()
    tiles = []
    for i in parse_ids(args.items, len(items)):
        item = items[i]
        x0, y0, x1, y1 = court_box(item)
        view = motion_view(load_stack(item))[y0:y1, x0:x1]
        scale = args.width / max(x1 - x0, y1 - y0)
        im = Image.fromarray(view).resize((round((x1 - x0) * scale), round((y1 - y0) * scale)), Image.BOX)
        draw = ImageDraw.Draw(im)
        for g in range((x0 // 100 + 1) * 100, x1, 100):
            draw.line([(g - x0) * scale, 0, (g - x0) * scale, 8], fill=(255, 255, 0))
            draw.text(((g - x0) * scale + 2, 0), str(g), fill=(255, 255, 0))
        for g in range((y0 // 100 + 1) * 100, y1, 100):
            draw.line([0, (g - y0) * scale, 8, (g - y0) * scale], fill=(255, 255, 0))
            draw.text((2, (g - y0) * scale + 1), str(g), fill=(255, 255, 0))
        for k, (x, y, _, _) in enumerate(cands[i][:8]):
            u, v = (x - x0) * scale, (y - y0) * scale
            draw.ellipse([u - 7, v - 7, u + 7, v + 7], outline=(0, 255, 0))
            draw.text((u + 7, v - 12), str(k), fill=(0, 160, 0))
        draw.text((im.width - 90, im.height - 12), f"#{i}", fill=(0, 255, 255))
        view_full = motion_view(load_stack(item))
        insets = Image.new("RGB", (2 * 100, 4 * 100), (0, 0, 0))
        for k, (x, y, _, _) in enumerate(cands[i][:8]):
            tile, _ = crop(view_full, (x, y), 20, 5)
            tile = tile.resize((98, 98), Image.NEAREST)
            ImageDraw.Draw(tile).text((2, 1), str(k), fill=(0, 160, 0))
            insets.paste(tile, ((k % 2) * 100, (k // 2) * 100))
        row = Image.new("RGB", (im.width + insets.width, max(im.height, insets.height)), (0, 0, 0))
        row.paste(im, (0, 0))
        row.paste(insets, (im.width, 0))
        tiles.append(row)
    cols = args.cols
    tw, th = max(t.width for t in tiles), max(t.height for t in tiles)
    sheet = Image.new("RGB", (cols * (tw + 4), ((len(tiles) + cols - 1) // cols) * (th + 4)), (255, 0, 255))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * (tw + 4), (k // cols) * (th + 4)))
    sheet.save(args.out, quality=92)
    print(args.out)


def spots_sheet(args):
    """Close-ups of rough ball positions, to confirm them: `--spots ID:X:Y ...`.

    Each tile shows the motion view and frames t-1, t, t+1 around the spot, with a grid.
    """
    items = load_items()
    tiles = []
    for spec in args.spots:
        i, x, y = spec.split(":")
        item, xy = items[int(i)], (float(x), float(y))
        stack = load_stack(item)
        half = args.half
        row = Image.new("RGB", (4 * (2 * half * 3) + 12, 2 * half * 3 + 12), (30, 30, 30))
        for j, img in enumerate((motion_view(stack), stack[1], stack[2], stack[3])):
            im, (cx0, cy0) = crop(img, xy, half, 3)
            draw = ImageDraw.Draw(im)
            for g in range((cx0 // 10 + 1) * 10, cx0 + 2 * half, 10):
                draw.line([(g - cx0) * 3, 0, (g - cx0) * 3, 4 if g % 50 else 10], fill=(255, 255, 0))
            for g in range((cy0 // 10 + 1) * 10, cy0 + 2 * half, 10):
                draw.line([0, (g - cy0) * 3, 4 if g % 50 else 10, (g - cy0) * 3], fill=(255, 255, 0))
            draw.text((12, 2), f"{cx0}-{cx0 + 2 * half}", fill=(255, 255, 0))
            draw.text((12, 12), f"{cy0}-{cy0 + 2 * half}", fill=(255, 255, 0))
            row.paste(im, (j * (2 * half * 3 + 4), 12))
        ImageDraw.Draw(row).text((2, 0), f"#{i} ({x},{y})", fill=(0, 255, 255))
        tiles.append(row)
    sheet = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles)))
    for k, t in enumerate(tiles):
        sheet.paste(t, (0, k * t.height))
    sheet.save(args.out, quality=92)
    print(args.out)


def zoom_sheet(args):
    item = load_items()[args.id]
    stack = load_stack(item)
    half, zoom = args.half, args.zoom
    tiles = []
    for offset, frame in zip(OFFSETS, stack):
        im, (x0, y0) = crop(frame, args.xy, half, zoom)
        draw = ImageDraw.Draw(im)
        grid = args.grid
        for g in range((x0 // grid + 1) * grid, x0 + 2 * half, grid):
            draw.line([(g - x0) * zoom, 0, (g - x0) * zoom, 6], fill=(255, 255, 0))
            draw.text(((g - x0) * zoom + 1, 6), str(g), fill=(255, 255, 0))
        for g in range((y0 // grid + 1) * grid, y0 + 2 * half, grid):
            draw.line([0, (g - y0) * zoom, 6, (g - y0) * zoom], fill=(255, 255, 0))
            draw.text((8, (g - y0) * zoom - 5), str(g), fill=(255, 255, 0))
        draw.text((im.width - 30, im.height - 14), f"{offset:+d}", fill=(0, 255, 255))
        tiles.append(im)
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 4 * len(tiles), tiles[0].height), (255, 0, 255))
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width + 4
    sheet.save(args.out, quality=92)
    print(args.out)


def set_label(args):
    item = load_items()[args.id]
    if args.cand is not None:
        args.xy = load_candidates()[args.id][args.cand][:2]
        args.snap = args.snap or 4
    if args.xy:
        xy = list(args.xy)
        if args.snap:
            m2, m1, cur, p1, p2 = load_stack(item)
            xy = list(motion.refine_centre(cur, [m2, m1, p1, p2], xy, radius=args.snap, ball_px=ball_px(item)))
        visibility = "visible"
        ball = [round(xy[0], 1), round(xy[1], 1)]
    else:
        visibility = "occluded" if args.occluded else "absent" if args.absent else "uncertain"
        ball = None
    if args.uncertain:
        visibility = "uncertain"
    tags = [t for t in args.tags.split(",") if t] if args.tags else []
    unknown = set(tags) - set(TAGS)
    if unknown:
        raise SystemExit(f"unknown tags {sorted(unknown)}; use {TAGS}")
    label = {"id": item["id"], "session": item["session"], "frame": item["frame"], "ball": ball,
             "visibility": visibility, "tags": tags, "note": args.note or ""}
    with (EVAL / "labels.jsonl").open("a") as out:
        out.write(json.dumps(label) + "\n")
    print(json.dumps(label))


def verify_sheet(args):
    items, labels = load_items(), load_labels()
    tiles = []
    for i in parse_ids(args.items, len(items)):
        label = labels.get(i)
        if label is None:
            continue
        stack = load_stack(items[i], (-1, 0, 1))
        centre = label["ball"] or args.default_centre or [items[i]["width"] / 2, items[i]["height"] / 2]
        tile = Image.new("RGB", (3 * 128 + 8, 128 + 14), (30, 30, 30))
        for j, frame in enumerate(stack):
            im, (x0, y0) = crop(frame, centre, 32, 4)
            im = im.resize((128, 128), Image.NEAREST)
            if label["ball"] and j == 1:
                draw = ImageDraw.Draw(im)
                cx, cy = (centre[0] - x0) * 2, (centre[1] - y0) * 2
                draw.line([cx - 14, cy, cx - 5, cy], fill=(0, 255, 0))
                draw.line([cx + 5, cy, cx + 14, cy], fill=(0, 255, 0))
                draw.line([cx, cy - 14, cx, cy - 5], fill=(0, 255, 0))
                draw.line([cx, cy + 5, cx, cy + 14], fill=(0, 255, 0))
            tile.paste(im, (j * 130, 14))
        ImageDraw.Draw(tile).text((2, 1), f"#{i} {label['visibility']} {','.join(label['tags'])}",
                                  fill=(255, 255, 0))
        tiles.append(tile)
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tiles[0].width + 6), rows * (tiles[0].height + 6)))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * (t.width + 6), (k // cols) * (t.height + 6)))
    sheet.save(args.out, quality=92)
    print(args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("extract")
    sub.add_parser("propose")
    p = sub.add_parser("add")
    p.add_argument("session")
    p.add_argument("frames", type=int, nargs="+")
    p = sub.add_parser("find")
    p.add_argument("--items")
    p.add_argument("--top", type=int, default=2)
    p.add_argument("--out", default=str(EVAL / "sheets" / "find.jpg"))
    p = sub.add_parser("scan")
    p.add_argument("--items")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--cols", type=int, default=1)
    p.add_argument("--out", default=str(EVAL / "sheets" / "scan.jpg"))
    p = sub.add_parser("spots")
    p.add_argument("spots", nargs="+", metavar="ID:X:Y")
    p.add_argument("--half", type=int, default=24)
    p.add_argument("--out", default=str(EVAL / "sheets" / "spots.jpg"))
    p = sub.add_parser("zoom")
    p.add_argument("id", type=int)
    p.add_argument("--xy", type=float, nargs=2, required=True)
    p.add_argument("--half", type=int, default=40)
    p.add_argument("--zoom", type=int, default=4)
    p.add_argument("--grid", type=int, default=10)
    p.add_argument("--out", default=str(EVAL / "sheets" / "zoom.jpg"))
    p = sub.add_parser("set")
    p.add_argument("id", type=int)
    p.add_argument("--xy", type=float, nargs=2)
    p.add_argument("--cand", type=int, help="use this candidate from `propose` as the rough position")
    p.add_argument("--snap", type=int, default=0, help="refine to the motion centroid within this radius")
    p.add_argument("--occluded", action="store_true")
    p.add_argument("--absent", action="store_true")
    p.add_argument("--uncertain", action="store_true")
    p.add_argument("--tags", default="")
    p.add_argument("--note")
    p = sub.add_parser("verify")
    p.add_argument("--items")
    p.add_argument("--default-centre", type=float, nargs=2)
    p.add_argument("--out", default=str(EVAL / "sheets" / "verify.jpg"))
    args = ap.parse_args()
    (EVAL / "sheets").mkdir(parents=True, exist_ok=True)
    {"extract": extract, "add": add, "propose": propose, "find": find_sheet, "scan": scan_sheet, "spots": spots_sheet, "zoom": zoom_sheet, "set": set_label,
     "verify": verify_sheet}[args.command](args)


if __name__ == "__main__":
    main()
