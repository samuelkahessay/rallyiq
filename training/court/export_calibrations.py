"""
Export iOS RallyIQ calibrations -> bootstrap JSONL for the court-keypoint flywheel.

Reads the app's `sessions.json` (a list of RallySession, each with a `calibrationDraft`) and emits one
JSONL line per session that has >= --min-keypoints placed landmarks, in the schema
`bootstrap_from_calibrations.py` consumes:
    {stem, width, height, landmarks_px, video, calibration_timestamp_ms}

Every manual calibration a user does is already a labeled 10-keypoint set
(`CalibrationDraft.landmarksPx`, keyed by CalibrationLandmark rawValues) — this is the owned-data
flywheel. Width/height come from ffprobe of the session video when resolvable, else --width/--height.

The app's `sessions.json` lives in the app container's Application Support/RallyIQ/ dir (device or
simulator); videos sit under `Videos/` beside it.

Run:
  python export_calibrations.py --sessions <sessions.json> \
     --videos-dir <.../Application Support/RallyIQ> --out cals.jsonl
  # then: python bootstrap_from_calibrations.py --cals cals.jsonl --out <dataset> --extract-frames
"""
import argparse
import json
import os
import subprocess
import sys


def ffprobe_wh(path):
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "json", path],
            capture_output=True, text=True, check=True).stdout
        st = (json.loads(out).get("streams") or [{}])[0]
        return st.get("width"), st.get("height")
    except Exception:
        return None, None


def main():
    ap = argparse.ArgumentParser(description="iOS RallyIQ calibrations -> bootstrap JSONL")
    ap.add_argument("--sessions", required=True, help="app sessions.json")
    ap.add_argument("--videos-dir", default="", help="dir that contains the Videos/ subfolder (for ffprobe)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-keypoints", type=int, default=4)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    args = ap.parse_args()

    data = json.load(open(args.sessions))
    sessions = data if isinstance(data, list) else data.get("sessions", [])
    written = skipped = 0
    with open(args.out, "w") as out:
        for s in sessions:
            cal = s.get("calibrationDraft") or s.get("calibration_draft")
            if not cal:
                skipped += 1
                continue
            raw = cal.get("landmarksPx") or cal.get("landmarks_px") or {}
            landmarks = {k: v for k, v in raw.items() if isinstance(v, (list, tuple)) and len(v) == 2}
            if len(landmarks) < args.min_keypoints:
                skipped += 1
                continue

            stem = os.path.splitext(s.get("originalFilename") or s.get("id") or "calibration")[0]
            width, height, video = args.width, args.height, ""
            rel = s.get("videoRelativePath")
            if rel and args.videos_dir:
                path = os.path.join(args.videos_dir, rel)
                if os.path.exists(path):
                    video = path
                    w, h = ffprobe_wh(path)
                    if w and h:
                        width, height = w, h

            rec = {
                "stem": stem,
                "width": width,
                "height": height,
                "landmarks_px": landmarks,
                "video": video,
                "calibration_timestamp_ms": cal.get("calibrationTimestampMs") or cal.get("calibration_timestamp_ms"),
            }
            out.write(json.dumps(rec) + "\n")
            written += 1

    print(f"exported {written} calibrations, skipped {skipped} -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
