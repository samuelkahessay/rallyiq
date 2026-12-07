"""Rebuild the court evaluation set on this machine from its manifest.

The evaluation set is real courts the model never trains on. The repository holds only the
manifest: a public video ID, a timestamp, and our landmark labels. This tool fetches each frame
and writes a dataset in the YOLO-pose layout for `eval_court.py`. The frames stay on your
machine: they are for evaluation only and are never trained on or redistributed
(docs/adr/0006-data-sourcing.md).

Needs `yt-dlp` and `ffmpeg` on PATH.

Run:
  python fetch_eval_frames.py --manifest eval/court_eval_v1.jsonl --out "$RALLYIQ_DATA"/court-eval
  python eval_court.py --weights run/last.pt --dataset "$RALLYIQ_DATA"/court-eval
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bootstrap_from_calibrations import label_line  # noqa: E402

VIDEO_FORMAT = "bv*[height<=1080][ext=mp4]/bv*[height<=1080]/b"


def fetch_frame(video, seconds, out_path):
    """Save one frame of a public video. Returns False when the video cannot be read."""
    resolved = subprocess.run(["yt-dlp", "-f", VIDEO_FORMAT, "-g", "--", video],
                              capture_output=True, text=True)
    lines = resolved.stdout.strip().splitlines()
    if resolved.returncode != 0 or not lines:
        return False
    grabbed = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(seconds), "-i", lines[0],
                              "-frames:v", "1", "-q:v", "2", "-y", str(out_path)],
                             stdin=subprocess.DEVNULL)
    return grabbed.returncode == 0 and out_path.is_file()


def write_label(entry, image_path, label_path):
    """Write the YOLO-pose label, scaled if the fetched frame is not the labeled size.
    Returns False when too few landmarks fall inside the frame to make a label."""
    width, height = Image.open(image_path).size
    sx, sy = width / entry["width"], height / entry["height"]
    visible = {}
    for name, xy in entry["landmarks_px"].items():
        x, y = xy[0] * sx, xy[1] * sy
        if 0 <= x <= width and 0 <= y <= height:
            visible[name] = [x, y]
    text, _ = label_line(visible, float(width), float(height), 0.02)
    if text is None:
        return False
    label_path.write_text(text + "\n")
    return True


def main():
    ap = argparse.ArgumentParser(description="Fetch the court evaluation frames named in a manifest.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True, help="dataset directory, outside the repository")
    ap.add_argument("--split", default="val")
    args = ap.parse_args()

    out = Path(args.out)
    images, labels = out / "images" / args.split, out / "labels" / args.split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    entries = [json.loads(line) for line in Path(args.manifest).read_text().splitlines() if line.strip()]
    missing = 0
    for entry in entries:
        stem = f"{entry['video']}_{entry['time']}"
        image_path = images / f"{stem}.jpg"
        if not image_path.is_file() and not fetch_frame(entry["video"], entry["time"], image_path):
            print(f"unavailable: {entry['video']} at {entry['time']}s")
            missing += 1
            continue
        if not write_label(entry, image_path, labels / f"{stem}.txt"):
            print(f"too few landmarks in frame: {entry['video']} at {entry['time']}s")
            missing += 1
    print(f"{len(entries) - missing}/{len(entries)} frames ready in {out}")
    sys.exit(1 if missing == len(entries) else 0)


if __name__ == "__main__":
    main()
