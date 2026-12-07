"""Compare the app's Swift line refiner with `refine_court.refine` on the same median image.

`RallyIQTests/CourtLockReplayTests` replays clips through the app's Court Lock pipeline. For each
clip that locks it writes the frame median the app's line refiner read, as a PNG beside its report,
and records the network fit the refiner started from and the fit it returned. This tool runs
`refine_court.refine` on the same image from the same network fit and reports, per clip, how far
apart the two refined fits put the floor, and each one's floor error against the clip's cal.json.

  python compare_refine_parity.py --clips "$RALLYIQ_DATA"/own-clips-heldout \
      --report replay/court-replay-own-clips-heldout.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import fit_court
import refine_court
from eval_court import floor_error_m


def main():
    ap = argparse.ArgumentParser(description="Compare the Swift line refiner with the Python reference.")
    ap.add_argument("--clips", required=True, help="the clip directory the replay test read")
    ap.add_argument("--report", required=True, help="the JSON report the replay test wrote")
    args = ap.parse_args()

    report_path = Path(args.report)
    gaps = []
    for clip in json.loads(report_path.read_text())["clips"]:
        swift, timing = clip.get("lineRefinement"), clip.get("refinerTiming")
        if swift is None or timing is None:
            print(f"{clip['clip']:10s} no refinement")
            continue
        median = np.asarray(Image.open(report_path.parent / timing["medianImage"]).convert("RGB"), dtype=np.float32)
        H_net = np.array(swift["networkHomography"]).reshape(3, 3)
        H_swift = np.array(swift["refinedHomography"]).reshape(3, 3)
        H_python, python = refine_court.refine(H_net, median)
        truth = json.loads((Path(args.clips) / clip["clip"] / "cal.json").read_text())["landmarks_px"]
        H_truth = fit_court.fit({n: v for n, v in truth.items() if v is not None})[0]

        gap = floor_error_m(H_swift, H_python)
        gaps.append(gap)
        verdict = {True: "ok", False: "rejected"}
        print(f"{clip['clip']:10s} gap mean={gap[0] * 100:.2f}cm worst={gap[1] * 100:.2f}cm | "
              f"swift {verdict[swift['accepted']]} ({swift['reason']}) "
              f"{floor_error_m(H_swift, H_truth)[0] * 100:.1f}cm | "
              f"python {verdict[python['accepted']]} ({python['reason']}) "
              f"{floor_error_m(H_python, H_truth)[0] * 100:.1f}cm | "
              f"network {floor_error_m(H_net, H_truth)[0] * 100:.1f}cm")
    if gaps:
        gaps = np.array(gaps)
        print(f"\nclips={len(gaps)} gap mean={gaps[:, 0].mean() * 100:.2f}cm worst={gaps[:, 1].max() * 100:.2f}cm")


if __name__ == "__main__":
    main()
