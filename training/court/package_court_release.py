"""Package a court keypoint checkpoint for release in every format, each checked against PyTorch.

  python package_court_release.py --weights run/last.pt --version v0.2 --out "$RALLYIQ_DATA"/release-v0.2

Writes into --out:

| File | For |
|---|---|
| `CourtKeypointModel.mlpackage/`, `.mlpackage.zip` | Core ML on iOS and macOS (the RallyIQ app) |
| `model.onnx` | ONNX Runtime: Android, web, Windows, Linux servers |
| `model.safetensors`, `config.json`, `court_net.py` | PyTorch, to run or fine-tune the network |
| `SHA256SUMS` | Hashes of the files above |

Every format carries the `heatmap-v1` contract and the landmark order in its metadata. The tool
fails if a converted model's landmarks differ from PyTorch's by more than a pixel.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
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
from export_court_coreml import CONTRACT, CONTRACT_KEY, LANDMARKS_KEY, export as export_coreml  # noqa: E402
from train_court import letterbox_image  # noqa: E402

MAX_GAP_PX = 1.0  # largest landmark gap, in model pixels, a converted format may show


def reference_inputs(count=6, seed=11):
    rng = np.random.default_rng(seed)
    return [letterbox_image(synth_court.render_sample(rng, 768, 432)[0]) for _ in range(count)]


def landmark_gap(reference, other):
    """Largest landmark gap, in model pixels, between two heatmap stacks, over landmarks either finds."""
    worst = 0.0
    for (ax, ay, ac), (bx, by, bc) in zip(court_net.decode_heatmaps(reference), court_net.decode_heatmaps(other)):
        if ac >= 0.5 or bc >= 0.5:
            worst = max(worst, float(np.hypot(ax - bx, ay - by)))
    return worst


def export_onnx(model, path, version):
    import onnx
    import onnxruntime
    size = court_net.INPUT_SIZE
    torch.onnx.export(model, torch.rand(1, 3, size, size), str(path), input_names=["image"],
                      output_names=["heatmaps"], opset_version=17,
                      dynamic_axes={"image": {0: "batch"}, "heatmaps": {0: "batch"}})
    proto = onnx.load(str(path))
    for key, value in {CONTRACT_KEY: CONTRACT, LANDMARKS_KEY: ",".join(fit_court.ORDER),
                       "version": version, "license": "Apache-2.0",
                       "input": "RGB float32 in 0...1, 480x480, letterboxed on grey 114/255"}.items():
        entry = proto.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.checker.check_model(proto)
    onnx.save(proto, str(path))
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    gaps = []
    for x in reference_inputs():
        with torch.no_grad():
            reference = model(torch.from_numpy(x[None]))[0].numpy()
        converted = session.run(["heatmaps"], {"image": x[None]})[0][0]
        gaps.append(landmark_gap(reference, converted))
    return max(gaps)


def export_safetensors(model, out, version, width):
    from safetensors.torch import save_file
    metadata = {CONTRACT_KEY: CONTRACT, LANDMARKS_KEY: ",".join(fit_court.ORDER), "version": version}
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"), metadata=metadata)
    config = {
        "architecture": "CourtKeypointNet",
        "builder": "court_net.build_model(width)",
        "width": width,
        "input_size": court_net.INPUT_SIZE,
        "input": "RGB, 0...1, the frame fitted inside the square without stretching, padded with grey 114/255",
        "stride": court_net.STRIDE,
        "heatmap_size": court_net.HEATMAP_SIZE,
        "pad_value": court_net.PAD_VALUE,
        "landmarks": list(fit_court.ORDER),
        "landmarks_m": {name: list(fit_court.LANDMARKS_M[name]) for name in fit_court.ORDER},
        "contract": CONTRACT,
        "version": version,
        "license": "Apache-2.0",
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    shutil.copy(HERE / "court_net.py", out / "court_net.py")
    rebuilt = court_net.build_model(width).eval()
    from safetensors.torch import load_file
    rebuilt.load_state_dict(load_file(str(out / "model.safetensors")))
    x = torch.from_numpy(reference_inputs(1)[0][None])
    with torch.no_grad():
        return float((rebuilt(x) - model(x)).abs().max())


def main():
    ap = argparse.ArgumentParser(description="Package a court keypoint checkpoint for release.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--version", required=True, help="release name written into every format, e.g. v0.2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    width = torch.load(args.weights, map_location="cpu").get("width", 1.0)
    model = load_model(args.weights).eval()

    mlpackage = out / "CourtKeypointModel.mlpackage"
    shutil.rmtree(mlpackage, ignore_errors=True)
    _, mlmodel = export_coreml(args.weights, mlpackage)
    from export_court_coreml import parity as coreml_parity
    coreml_gap = coreml_parity(model, mlmodel)
    zip_path = out / "CourtKeypointModel.mlpackage.zip"
    zip_path.unlink(missing_ok=True)
    subprocess.run(["ditto", "-c", "-k", "--keepParent", str(mlpackage), str(zip_path)], check=True)

    onnx_gap = export_onnx(model, out / "model.onnx", args.version)
    weights_gap = export_safetensors(model, out, args.version, width)

    print(f"Core ML landmark gap {coreml_gap:.2f} px, ONNX {onnx_gap:.2f} px, safetensors heatmap gap {weights_gap:.2e}")
    if max(coreml_gap, onnx_gap) > MAX_GAP_PX or weights_gap > 1e-5:
        sys.exit("a converted model disagrees with PyTorch")

    lines = []
    for path in sorted(p for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS"):
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
