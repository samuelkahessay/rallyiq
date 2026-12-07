"""Export a ball checkpoint to Core ML.

The model takes three images, `frame_prev`, `frame` and `frame_next` (frames t-1, t and t+1,
each already placed on the canvas as `ball_net.to_canvas` does), and returns `heatmap`. Three
image inputs let the app pass camera pixel buffers straight in. The package is never committed
(docs/adr/0007-court-model-own-network-clean-data.md); the default output is outside the repository.

Run:
  python export_ball_coreml.py --weights "$RALLYIQ_DATA"/ball/runs/r1/last.pt
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ball_net  # noqa: E402
import footage  # noqa: E402
from eval_ball import load_model  # noqa: E402

CONTRACT_KEY = "rallyiq.ball.contract"
DEFAULT_OUT = footage.BALL_DATA / "BallModel.mlpackage"


class ThreeFrames(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, frame_prev, frame, frame_next):
        return self.model(torch.cat([frame_prev, frame, frame_next], dim=1))


def export(weights, out):
    import coremltools as ct

    model = ThreeFrames(load_model(weights)).eval()
    shape = (1, 3, ball_net.INPUT_H, ball_net.INPUT_W)
    traced = torch.jit.trace(model, tuple(torch.rand(shape) for _ in range(3)))
    inputs = [ct.ImageType(name=name, shape=shape, scale=1 / 255.0, color_layout=ct.colorlayout.RGB)
              for name in ("frame_prev", "frame", "frame_next")]
    mlmodel = ct.convert(traced, inputs=inputs, outputs=[ct.TensorType(name="heatmap")],
                         convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17)
    mlmodel.short_description = "Squash ball position in the middle of three frames, as a heatmap."
    mlmodel.license = "Apache-2.0"
    mlmodel.user_defined_metadata[CONTRACT_KEY] = ball_net.CONTRACT
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(out))
    return model, mlmodel


def parity(model, mlmodel, samples=12):
    """PyTorch vs Core ML on labeled evaluation frames: largest heatmap gap and decode gap."""
    from PIL import Image
    import label_tool
    labels = label_tool.load_labels()
    items = [i for i in label_tool.load_items() if labels.get(i["id"], {}).get("visibility") == "visible"]
    worst_map, worst_xy, timings = 0.0, 0.0, []
    for item in items[:: max(1, len(items) // samples)][:samples]:
        frames = [ball_net.to_canvas(f).transpose(1, 2, 0) for f in label_tool.load_stack(item, (-1, 0, 1))]
        x = [torch.from_numpy(f.transpose(2, 0, 1)[None].astype(np.float32) / 255.0) for f in frames]
        with torch.no_grad():
            reference_map = model(*x)[0, 0].numpy()
        start = time.time()
        result = mlmodel.predict({n: Image.fromarray(f) for n, f in zip(("frame_prev", "frame", "frame_next"), frames)})
        timings.append(time.time() - start)
        converted_map = np.asarray(result["heatmap"][0, 0], np.float32)
        worst_map = max(worst_map, float(np.abs(reference_map - converted_map).max()))
        reference, converted = ball_net.decode_heatmap(reference_map), ball_net.decode_heatmap(converted_map)
        worst_xy = max(worst_xy, float(np.hypot(reference[0] - converted[0], reference[1] - converted[1])))
    return worst_map, worst_xy, float(np.median(timings))


def main():
    ap = argparse.ArgumentParser(description="Export the ball model to Core ML.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    model, mlmodel = export(args.weights, args.out)
    print(f"wrote {args.out}")
    worst_map, worst_xy, seconds = parity(model, mlmodel)
    print(f"parity: heatmap gap {worst_map:.4f}, decode gap {worst_xy:.2f} canvas px; "
          f"Mac predict {seconds * 1000:.0f} ms")


if __name__ == "__main__":
    main()
