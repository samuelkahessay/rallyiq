"""
Training-data ledger (court keypoints) — records which source videos have
been processed into a dataset, so we never silently reprocess the same footage.

Content-addressed by sha1(filesize + first 4 MB), JSONL, append-only. Track defaults to "C"; "instances" counts labeled court
instances (one per frame for the court keypoint task).

CLI:
    python manifest.py check  <video>                          # exit 0=new, 3=already processed
    python manifest.py add    <video> --frames N --instances N --dataset DIR [--court venue-a/court-3] [...]
    python manifest.py list                                    # pretty table
    python manifest.py path                                    # print ledger path
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

DEFAULT_MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed_videos.jsonl")
HEAD_BYTES = 4 * 1024 * 1024  # 4 MB fingerprint window


def fingerprint(path):
    """Content key: sha1 of (filesize + first 4 MB). Fast and duplicate-robust."""
    size = os.path.getsize(path)
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(HEAD_BYTES))
    return h.hexdigest()[:16], size


def ffprobe_meta(path):
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,r_frame_rate",
             "-show_entries", "format=duration", "-of", "json", path],
            capture_output=True, text=True, check=True).stdout
        d = json.loads(out)
        st = (d.get("streams") or [{}])[0]
        num, _, den = (st.get("r_frame_rate") or "0/1").partition("/")
        fps = round(float(num) / float(den), 1) if float(den or 0) else None
        return {"width": st.get("width"), "height": st.get("height"),
                "fps_src": fps, "duration_s": round(float(d.get("format", {}).get("duration", 0)), 1)}
    except Exception:
        return {}


def load_keys(manifest):
    keys = {}
    if os.path.exists(manifest):
        with open(manifest) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    keys[r["key"]] = r
    return keys


def cmd_check(args):
    key, _ = fingerprint(args.video)
    rec = load_keys(args.manifest).get(key)
    if rec:
        print(f"ALREADY PROCESSED: {os.path.basename(args.video)} "
              f"(key {key}) → recorded as '{rec.get('video')}' on {rec.get('processed_at','?')}, "
              f"dataset {rec.get('dataset','?')}")
        return 3
    print(f"NEW: {os.path.basename(args.video)} (key {key}) — not in ledger")
    return 0


def cmd_add(args):
    key, size = fingerprint(args.video)
    keys = load_keys(args.manifest)
    if key in keys and not args.force:
        print(f"refusing to duplicate ledger entry for key {key} "
              f"({keys[key].get('video')}); pass --force to override")
        return 3
    rec = {
        "key": key,
        "video": os.path.basename(args.video),
        "path": os.path.abspath(args.video),
        "track": args.track,
        "size_gb": round(size / 1e9, 2),
        **ffprobe_meta(args.video),
        "sampled_fps": args.fps,
        "frames": args.frames,
        "instances": args.instances,
        "label_source": args.label_source,
        "dataset": args.dataset,
        "court": args.court,
        "note": args.note,
        "processed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(args.manifest, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"recorded {rec['video']} (key {key}, {rec['frames']} frames, {rec['instances']} court instances) → {args.manifest}")
    return 0


def cmd_list(args):
    keys = load_keys(args.manifest)
    if not keys:
        print(f"(ledger empty: {args.manifest})")
        return 0
    print(f"{'video':22} {'track':5} {'court':6} {'frames':>6} {'inst':>6} {'sampled':>7}  processed_at")
    print("-" * 86)
    tot_f = tot_i = 0
    for r in keys.values():
        tot_f += r.get("frames") or 0
        tot_i += r.get("instances") or 0
        print(f"{r.get('video','?'):22} {str(r.get('track','')):5} {str(r.get('court','')):6} "
              f"{r.get('frames',0):>6} {r.get('instances',0):>6} {str(r.get('sampled_fps','')):>7}  "
              f"{r.get('processed_at','')}")
    print("-" * 86)
    print(f"{'TOTAL ('+str(len(keys))+' videos)':22} {'':5} {'':6} {tot_f:>6} {tot_i:>6}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Court-keypoint training-data ledger (content-addressed).")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check"); c.add_argument("video"); c.set_defaults(fn=cmd_check)

    a = sub.add_parser("add"); a.add_argument("video")
    a.add_argument("--track", default="C", help="dataset track (C = court keypoints)")
    a.add_argument("--fps", type=float, default=None, help="sampled fps used")
    a.add_argument("--frames", type=int, default=0)
    a.add_argument("--instances", type=int, default=0, help="labeled court instances (1 per frame)")
    a.add_argument("--label-source", default="bootstrap", help="bootstrap | corrected | manual")
    a.add_argument("--dataset", default="")
    a.add_argument("--court", default="", help="court id, e.g. venue-a/court-3")
    a.add_argument("--note", default="")
    a.add_argument("--force", action="store_true")
    a.set_defaults(fn=cmd_add)

    sub.add_parser("list").set_defaults(fn=cmd_list)
    sub.add_parser("path").set_defaults(fn=lambda args: print(args.manifest) or 0)

    args = ap.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
