"""
Merge all ledger-recorded court keypoint datasets into ONE clip-split
training dataset.

Ledger-driven, one video = one clip so
whole videos go to train OR val (no temporal leakage), hardlinks when possible. The
only court-specific change is the emitted YOLO-pose yaml (kpt_shape + flip_idx + a
single `court` class) instead of a detection yaml.

Run:
    python merge_court.py --out "$RALLYIQ_DATA"/dataset_court_all --val-frac 0.2
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import manifest as M  # noqa: E402

IMG_EXTS = (".jpg", ".jpeg", ".png")
KPT_SHAPE = [10, 3]


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def video_frames(dataset):
    img = os.path.join(dataset, "images", "train")
    if not os.path.isdir(img):
        return []
    return sorted(f for f in os.listdir(img) if f.lower().endswith(IMG_EXTS))


def count_instances(dataset, frames):
    n = 0
    for fn in frames:
        lp = os.path.join(dataset, "labels", "train", os.path.splitext(fn)[0] + ".txt")
        if os.path.exists(lp):
            with open(lp) as fh:
                n += sum(1 for line in fh if line.strip())
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=M.DEFAULT_MANIFEST)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--val-videos", default="", help="comma-sep video-name substrings to force into val")
    args = ap.parse_args()

    if os.path.exists(args.out) and os.listdir(args.out):
        sys.exit(f"--out {args.out!r} exists and is non-empty; pick a fresh dir.")

    vids = []
    for r in M.load_keys(args.manifest).values():
        ds = r.get("dataset", "")
        frames = video_frames(ds) if ds else []
        if frames:
            vids.append((r, ds, frames))
        elif ds:
            print(f"[warn] {r.get('video')}: dataset missing/empty at {ds} — skipped", file=sys.stderr)
    if not vids:
        sys.exit("no datasets found from ledger")

    total = sum(len(f) for _, _, f in vids)
    if args.val_videos:
        want = [w.strip() for w in args.val_videos.split(",") if w.strip()]
        val_keys = {r["key"] for r, _, _ in vids if any(w in r.get("video", "") for w in want)}
    else:  # greedy smallest-first to ~val_frac, holding out whole videos
        val_keys, run = set(), 0
        for r, _, f in sorted(vids, key=lambda x: len(x[2])):
            if run >= args.val_frac * total:
                break
            val_keys.add(r["key"]); run += len(f)

    for split in ("train", "val"):
        os.makedirs(os.path.join(args.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", split), exist_ok=True)

    counts = {"train": [0, 0, 0], "val": [0, 0, 0]}  # videos, frames, instances
    print(f"{'video':26} {'court':6} {'split':5} {'frames':>6} {'inst':>6}")
    print("-" * 60)
    for r, ds, frames in sorted(vids, key=lambda x: x[0].get("video", "")):
        split = "val" if r["key"] in val_keys else "train"
        inst = 0
        for fn in frames:
            stem = os.path.splitext(fn)[0]
            link_or_copy(os.path.join(ds, "images", "train", fn),
                         os.path.join(args.out, "images", split, fn))
            lsrc = os.path.join(ds, "labels", "train", stem + ".txt")
            ldst = os.path.join(args.out, "labels", split, stem + ".txt")
            if os.path.exists(lsrc):
                link_or_copy(lsrc, ldst)
                with open(lsrc) as fh:
                    inst += sum(1 for line in fh if line.strip())
            else:
                open(ldst, "w").close()
        counts[split][0] += 1; counts[split][1] += len(frames); counts[split][2] += inst
        print(f"{r.get('video','?'):26} {str(r.get('court','')):6} {split:5} {len(frames):>6} {inst:>6}")

    print("-" * 60)
    for split in ("train", "val"):
        v, f, i = counts[split]
        print(f"{'TOTAL '+split:26} {'':6} {'':5} {f:>6} {i:>6}  ({v} videos)")

    yaml_path = args.out.rstrip("/") + ".yaml"
    with open(yaml_path, "w") as y:
        y.write(
            "# Court keypoints — merged, CLIP-SPLIT dataset (one video = one clip).\n"
            "# Built by merge_court.py from the content-addressed ledger. val = held-out videos.\n"
            "# Keypoint order is FROZEN — see court_keypoints.yaml; must match\n"
            "# VisionCourtKeypointDetector.landmarkOrder.\n"
            f"path: {os.path.abspath(args.out)}\ntrain: images/train\nval: images/val\n"
            f"kpt_shape: {KPT_SHAPE}\nflip_idx: {list(range(KPT_SHAPE[0]))}\nnames:\n  0: court\n"
        )
    print(f"\nwrote {yaml_path}")
    print("Next: human-correct prelabels (Roboflow/CVAT keypoint project), then "
          "`yolo pose train data=" + os.path.basename(yaml_path) + " model=yolo11n-pose.pt imgsz=480 ...`.")


if __name__ == "__main__":
    main()
