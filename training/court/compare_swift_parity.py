"""Compare the app's Swift court detector with the PyTorch reference on the same frames.

`RallyIQTests/CourtLockReplayTests` replays clips through the app's Court Lock pipeline and writes a
report whose `parityKeypoints` hold the Swift detector's keypoints for a few frames per clip, in
source pixels. This tool runs `eval_court.predict` on the same JPEGs and reports, per frame, the
largest position gap and every landmark that one side finds (confidence >= 0.5) and the other does
not.

  python compare_swift_parity.py --weights run/step5000.pt --clips "$RALLYIQ_DATA"/own-clips-heldout \
      --report court-replay-own-clips-heldout.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import fit_court
from eval_court import MIN_CONFIDENCE, load_model, predict


def compare(swift, python):
    """Per-landmark gaps between one frame's Swift and Python keypoints.

    Returns `(position gaps in px for landmarks both sides find, confidence gaps, disagreements)`.
    """
    gaps, confidence_gaps, disagreements = {}, {}, []
    for name in fit_court.ORDER:
        px, py, pc = python[name]
        sx, sy, sc = swift.get(name, (0.0, 0.0, 0.0))
        confidence_gaps[name] = abs(sc - pc)
        found_swift, found_python = sc >= MIN_CONFIDENCE, pc >= MIN_CONFIDENCE
        if found_swift and found_python:
            gaps[name] = float(np.hypot(sx - px, sy - py))
        elif found_swift != found_python:
            disagreements.append(f"{name} swift={sc:.2f} python={pc:.2f}")
    return gaps, confidence_gaps, disagreements


def main():
    ap = argparse.ArgumentParser(description="Compare Swift court keypoints with the PyTorch reference.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--clips", required=True, help="the clip directory the replay test read")
    ap.add_argument("--report", required=True, help="the JSON report the replay test wrote")
    args = ap.parse_args()

    model = load_model(args.weights)
    report = json.loads(Path(args.report).read_text())
    worst_gap, worst_confidence, all_gaps, all_disagreements = 0.0, 0.0, [], []
    for clip in report["clips"]:
        for frame, swift in sorted(clip["parityKeypoints"].items()):
            img = Image.open(Path(args.clips) / clip["clip"] / frame).convert("RGB")
            gaps, confidence_gaps, disagreements = compare(swift, predict(model, img))
            all_gaps += gaps.values()
            all_disagreements += [f"{frame}: {d}" for d in disagreements]
            worst_gap = max(worst_gap, max(gaps.values(), default=0.0))
            worst_confidence = max(worst_confidence, max(confidence_gaps.values()))
            worst = max(gaps, key=gaps.get) if gaps else "-"
            print(f"{frame}: both={len(gaps)} max_gap={max(gaps.values(), default=0):.2f}px ({worst}) "
                  f"median_gap={np.median(list(gaps.values())) if gaps else 0:.2f}px "
                  f"max_conf_gap={max(confidence_gaps.values()):.3f} disagree={len(disagreements)}")
    print(f"\nlandmarks compared={len(all_gaps)} max_gap={worst_gap:.2f}px "
          f"median_gap={np.median(all_gaps) if all_gaps else 0:.2f}px max_conf_gap={worst_confidence:.3f}")
    for line in all_disagreements:
        print("disagree", line)


if __name__ == "__main__":
    main()
