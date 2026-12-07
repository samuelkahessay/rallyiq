"""Read frames from the Sessions with ffmpeg, in display orientation.

Every tool in this folder uses display orientation: the frame as a player sees it, after the
rotation stored in the video. A frame is addressed by its index, and its time is `index / fps`.

The registry (`sessions.json` in the data folder) lists each Session, its court, its role
(`train`, `heldout` or `skip`) and the time windows reserved for the evaluation set. Training
never reads a held-out Session or an evaluation window (see `training_ranges`).
"""
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("RALLYIQ_DATA", Path.home() / "rallyiq-data"))
BALL_DATA = DATA / "ball"
REGISTRY = BALL_DATA / "sessions.json"

# Frames this close to an evaluation window are never used for training, in seconds.
EVAL_GUARD_S = 3.0


@dataclass
class Session:
    name: str
    path: Path
    court: str
    role: str                    # "train", "heldout" or "skip"
    width: int = 0               # display orientation
    height: int = 0
    fps: float = 30.0
    frames: int = 0
    eval_windows: list = field(default_factory=list)  # [[start_s, end_s], ...]

    def training_ranges(self):
        """Frame ranges `[(start, end)]` that training may read: everything but the eval windows."""
        if self.role != "train":
            return []
        cuts = sorted((max(0.0, a - EVAL_GUARD_S), b + EVAL_GUARD_S) for a, b in self.eval_windows)
        ranges, start = [], 0.0
        for a, b in cuts:
            if a > start:
                ranges.append((start, a))
            start = max(start, b)
        ranges.append((start, self.frames / self.fps))
        return [(int(np.ceil(a * self.fps)), int(b * self.fps)) for a, b in ranges if b - a > 1.0]


def probe(path):
    """Display width, height, fps and frame count of a video."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames:stream_side_data=rotation", "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout
    stream = json.loads(out)["streams"][0]
    num, den = (int(v) for v in stream["r_frame_rate"].split("/"))
    width, height = stream["width"], stream["height"]
    rotation = 0
    for datum in stream.get("side_data_list", []):
        rotation = int(datum.get("rotation", rotation))
    if rotation % 180:
        width, height = height, width
    return width, height, num / den, int(stream.get("nb_frames", 0))


def load_registry(path=REGISTRY):
    entries = json.loads(Path(path).read_text())
    sessions = []
    for entry in entries:
        rec = Session(name=entry["name"], path=Path(entry["path"]), court=entry["court"], role=entry["role"],
                        eval_windows=entry.get("eval_windows", []))
        rec.width, rec.height, rec.fps, rec.frames = entry["width"], entry["height"], entry["fps"], entry["frames"]
        sessions.append(rec)
    return sessions


def read_frames(path, start, count, fps, size=None):
    """Frames `start .. start+count-1` as a uint8 array `[count, H, W, 3]`, in display orientation.

    `size` is an optional `(width, height)` to scale to (area filter, as a camera downscale would).
    """
    scale = ["-vf", f"scale={size[0]}:{size[1]}:flags=area"] if size is not None else []
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start / fps:.6f}", "-i", str(path), "-frames:v", str(count),
           *scale, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    if size is None:
        width, height, _, _ = probe(path)
    else:
        width, height = size
    frames = np.frombuffer(raw, dtype=np.uint8)
    n = frames.size // (width * height * 3)
    return frames[: n * width * height * 3].reshape(n, height, width, 3)


def register(name, court, role, eval_windows=(), path=None, registry=REGISTRY):
    """Add or replace one Session in the registry, probing its size and frame rate."""
    path = Path(path) if path else DATA / "own-recordings" / f"{name}.MOV"
    width, height, fps, frames = probe(path)
    registry = Path(registry)
    entries = json.loads(registry.read_text()) if registry.exists() else []
    entries = [e for e in entries if e["name"] != name]
    entries.append({"name": name, "path": str(path), "court": court, "role": role, "width": width,
                    "height": height, "fps": fps, "frames": frames,
                    "eval_windows": [list(w) for w in eval_windows]})
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(json.dumps(sorted(entries, key=lambda e: e["name"]), indent=1) + "\n")


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Add a Session to the ball registry.")
    ap.add_argument("name")
    ap.add_argument("--court", required=True)
    ap.add_argument("--role", required=True, choices=["train", "heldout", "skip"])
    ap.add_argument("--eval-window", action="append", default=[], metavar="START-END",
                    help="seconds reserved for the evaluation set (repeatable)")
    ap.add_argument("--path")
    args = ap.parse_args()
    windows = [tuple(float(v) for v in w.split("-")) for w in args.eval_window]
    register(args.name, args.court, args.role, windows, args.path)


if __name__ == "__main__":
    main()
