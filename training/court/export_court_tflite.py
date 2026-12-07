"""Export a court keypoint checkpoint to TensorFlow Lite (LiteRT), for Android.

The converter needs a newer PyTorch than the trainer, so run it in its own environment:

  uv run --python 3.11 --with litert-torch --with numpy python export_court_tflite.py \
      --weights run/last.pt --out release/model.tflite

The model reads NCHW float32 `[1, 3, 480, 480]` RGB in 0...1, letterboxed on grey, and returns the
`[1, 10, 120, 120]` heatmaps of the `heatmap-v1` contract (see `court_net.py`). The tool fails if the
converted model's heatmaps differ from PyTorch's.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import court_net  # noqa: E402

MAX_DIFFERENCE = 1e-4


def main():
    import litert_torch

    ap = argparse.ArgumentParser(description="Export the court keypoint model to TensorFlow Lite.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    state = torch.load(args.weights, map_location="cpu")
    model = court_net.build_model(state.get("width", 1.0)).eval()
    model.load_state_dict(state["model"])
    size = court_net.INPUT_SIZE
    edge = litert_torch.convert(model, (torch.rand(1, 3, size, size),))
    edge.export(args.out)

    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(4):
        x = torch.from_numpy(rng.random((1, 3, size, size), dtype=np.float32))
        with torch.no_grad():
            reference = model(x).numpy()
        worst = max(worst, float(np.abs(reference - np.asarray(edge(x))).max()))
    print(f"wrote {args.out}; largest heatmap difference from PyTorch {worst:.1e}")
    if worst > MAX_DIFFERENCE:
        sys.exit("the converted model disagrees with PyTorch")


if __name__ == "__main__":
    main()
