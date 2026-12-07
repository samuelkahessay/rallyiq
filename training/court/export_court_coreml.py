"""Export a court keypoint checkpoint to Core ML, where the app loads it.

The default output path is the app's resource folder. The model package is ignored by git:
weights are never committed (see CONTRIBUTING.md). The app build picks the package up when it
is present and falls back to manual Court Lock when it is not.

Run:
  python export_court_coreml.py --weights "$RALLYIQ_DATA"/court-run-1/last.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import court_net  # noqa: E402
import fit_court  # noqa: E402
import synth_court  # noqa: E402
from eval_court import load_model  # noqa: E402

DEFAULT_OUT = HERE.parent.parent / "RallyIQ" / "Resources" / "CourtKeypointModel.mlpackage"

# Metadata keys the app checks before it trusts a model (CourtKeypointDetector.swift).
CONTRACT_KEY = "rallyiq.court.contract"
CONTRACT = "heatmap-v1"
LANDMARKS_KEY = "rallyiq.court.landmarks"


def export(weights, out):
    import coremltools as ct

    model = load_model(weights)
    size = court_net.INPUT_SIZE
    traced = torch.jit.trace(model, torch.rand(1, 3, size, size))
    mlmodel = ct.convert(
        traced,
        inputs=[ct.ImageType(name="image", shape=(1, 3, size, size), scale=1 / 255.0,
                             color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="heatmaps")],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
    )
    mlmodel.short_description = "Squash court floor landmarks as heatmaps, for automatic Court Lock."
    mlmodel.license = "Apache-2.0"
    mlmodel.user_defined_metadata[CONTRACT_KEY] = CONTRACT
    mlmodel.user_defined_metadata[LANDMARKS_KEY] = ",".join(fit_court.ORDER)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(out))
    return model, mlmodel


def parity(model, mlmodel, frames=8, seed=3):
    """Largest keypoint gap, in model pixels, between PyTorch and Core ML on synthetic frames."""
    from PIL import Image
    from train_court import letterbox_image

    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(frames):
        img, _ = synth_court.render_sample(rng, 768, 432)
        x = letterbox_image(img)
        with torch.no_grad():
            reference = court_net.decode_heatmaps(model(torch.from_numpy(x[None]))[0].numpy())
        pil = Image.fromarray((x.transpose(1, 2, 0) * 255).round().astype(np.uint8))
        converted = court_net.decode_heatmaps(mlmodel.predict({"image": pil})["heatmaps"][0])
        for (ax, ay, ac), (bx, by, bc) in zip(reference, converted):
            if ac >= 0.5 or bc >= 0.5:
                worst = max(worst, float(np.hypot(ax - bx, ay - by)))
    return worst


def main():
    ap = argparse.ArgumentParser(description="Export the court keypoint model to Core ML.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    model, mlmodel = export(args.weights, args.out)
    print(f"wrote {args.out}")
    print(f"parity: worst keypoint gap {parity(model, mlmodel):.2f} model px (PyTorch vs Core ML)")


if __name__ == "__main__":
    main()
