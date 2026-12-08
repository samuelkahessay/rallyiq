"""Render fixed-camera 1920x1080 synthetic squash-court fixtures for web tests.

Writes into --out (expected to be git-ignored, e.g. web/.cache/fixtures):
  - manifest.json: frame dimensions, ground-truth floor landmarks_px, and RGB frame list
  - frame_XX.rgb: raw interleaved 8-bit RGB frames (width * height * 3 bytes)
  - fake_court.y4m: uncompressed YUV4MPEG2 loop for Chromium's --use-file-for-fake-video-capture

Uses synth_court.py and synth_scene.py directly (procedural surfaces when RALLYIQ_TEXTURES is unset).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fit_court  # noqa: E402
import synth_court  # noqa: E402
import synth_scene  # noqa: E402


def choose_fixed_camera(rng, width, height):
    """Find a realistic behind-the-back-wall camera where all 10 floor landmarks are in frame."""
    regimes = {"behind": 0.7, "behind_high": 0.3}
    for _ in range(200):
        vfov = float(rng.uniform(55.0, 74.0))
        K = synth_court.intrinsics(width, height, vfov)
        eye, target = synth_court._sample_camera(rng, regimes=regimes)
        R, t = synth_court._roll(*synth_court.look_at_extrinsics(eye, target), rng.normal(0, 1.5))
        lm = synth_court._project_landmarks(K, R, t, width)
        inside = sum(
            1
            for v in lm.values()
            if v is not None and 0.04 * width <= v[0] <= 0.96 * width and 0.06 * height <= v[1] <= 0.94 * height
        )
        if inside == len(fit_court.ORDER):
            return K, R, t, lm
    raise RuntimeError("Could not sample a camera with all 10 landmarks in frame")


def write_y4m(images, out_path, fps=15):
    """Write PIL RGB images to an uncompressed YUV4MPEG2 (I420 / C420jpeg) file."""
    width, height = images[0].size
    header = f"YUV4MPEG2 W{width} H{height} F{fps}:1 Ip A1:1 C420jpeg\n".encode("ascii")
    with open(out_path, "wb") as f:
        f.write(header)
        for im in images:
            ycbcr = np.asarray(im.convert("YCbCr"), dtype=np.uint8)
            y = ycbcr[:, :, 0]
            cb = ycbcr[:, :, 1].reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3)).astype(np.uint8)
            cr = ycbcr[:, :, 2].reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3)).astype(np.uint8)
            f.write(b"FRAME\n")
            f.write(y.tobytes())
            f.write(cb.tobytes())
            f.write(cr.tobytes())


def main():
    ap = argparse.ArgumentParser(description="Render synthetic court fixtures for web tests.")
    ap.add_argument("--out", required=True, help="Output directory (git-ignored)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    K, R, t, landmarks_px = choose_fixed_camera(rng, args.width, args.height)
    # Classic maple floor with red lines: high-contrast, unambiguous squash court.
    style = synth_court.COURT_STYLES[0]
    floor_rgb = synth_court._tint(rng, synth_court.FLOOR_PALETTES[style["floor"]], 6)
    line_rgb = synth_court._tint(rng, synth_court.LINE_PALETTES[style["line"]], 6)
    eye = -R.T @ t

    images = []
    frame_files = []
    for i in range(args.frames):
        frame_rng = np.random.default_rng(args.seed * 100 + i)
        scene = synth_scene.draw_scene(
            frame_rng,
            args.width,
            args.height,
            K,
            R,
            t,
            eye=eye,
            floor_rgb=floor_rgb,
            line_rgb=line_rgb,
            wood=True,
        )
        # Apply mild sensor noise while keeping the fixed camera geometry exact.
        arr = np.asarray(scene, dtype=np.float32)
        noise = frame_rng.normal(0.0, 2.5, size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr, mode="RGB").transpose(Image.FLIP_LEFT_RIGHT)
        images.append(im)

        fname = f"frame_{i:02d}.rgb"
        (out / fname).write_bytes(np.asarray(im, dtype=np.uint8).tobytes())
        frame_files.append(fname)

    # Repeat frames so Chromium's fake camera loops smoothly at 15 fps (~2s cycle).
    y4m_frames = [images[i % len(images)] for i in range(max(18, len(images) * 3))]
    y4m_path = out / "fake_court.y4m"
    write_y4m(y4m_frames, y4m_path, fps=15)

    manifest = {
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "style": style["id"],
        "landmarks_px": landmarks_px,
        "frames": frame_files,
        "y4m": y4m_path.name,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(frame_files)} RGB frames and {y4m_path.name} to {out}")


if __name__ == "__main__":
    main()
