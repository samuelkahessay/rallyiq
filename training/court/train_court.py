"""Train the court keypoint network.

With no `--data`, synthetic frames are rendered on the fly by `synth_court.py`, so a run needs no
dataset and no footage. That is slow. For a real run, render a dataset once with
`synth_court.py` and train from disk. Real datasets in the YOLO-pose label layout can be mixed
in the same way; they must follow the data policy in docs/adr/0006-data-sourcing.md.

Run:
  python train_court.py --out "$RALLYIQ_DATA"/court-run-1 --steps 30000 \
      --data "$RALLYIQ_DATA"/court-synth --data "$RALLYIQ_DATA"/court-real=0.3
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import court_net  # noqa: E402
import fit_court  # noqa: E402
import synth_court  # noqa: E402

# (width, height, probability): the frame shapes the app records, plus 4:3 for older cameras.
FRAME_SHAPES = [(768, 432, 0.70), (640, 480, 0.15), (432, 768, 0.15)]


def letterbox_bytes(img, size=court_net.INPUT_SIZE):
    """PIL image -> (`size` x `size` uint8 CHW array letterboxed on grey, content box).

    The content box is `(left, top, width, height)` of the picture inside the square.
    """
    width, height = img.size
    scale, pad_x, pad_y = court_net.letterbox_geometry(width, height, size)
    scaled = img.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (court_net.PAD_VALUE,) * 3)
    canvas.paste(scaled, (round(pad_x), round(pad_y)))
    box = (round(pad_x), round(pad_y), scaled.size[0], scaled.size[1])
    return np.asarray(canvas, dtype=np.uint8).transpose(2, 0, 1), box


def letterbox_image(img, size=court_net.INPUT_SIZE):
    """PIL image -> `size` x `size` float32 CHW array in 0...1, letterboxed on grey."""
    return letterbox_bytes(img, size)[0].astype(np.float32) / 255.0


def read_pose_label(path, width, height):
    """One YOLO-pose label line -> `{landmark: [x, y] or None}` in source pixels."""
    fields = path.read_text().split()
    values = [float(v) for v in fields[5:]]
    out = {}
    for index, name in enumerate(fit_court.ORDER):
        x, y, visible = values[index * 3:index * 3 + 3]
        out[name] = [x * width, y * height] if visible > 0 else None
    return out


def reframe(rng, img, landmarks, crop_min=0.8):
    """Crop a stored frame at random, so each one is seen with many framings.

    A crop is a change of camera framing, so cropped labels are still an exact court projection.
    `crop_min` is the smallest crop, as a share of each side.
    """
    width, height = img.size
    if rng.random() < 0.7:
        cw, ch = int(width * rng.uniform(crop_min, 1.0)), int(height * rng.uniform(crop_min, 1.0))
        x0, y0 = int(rng.integers(0, width - cw + 1)), int(rng.integers(0, height - ch + 1))
        img = img.crop((x0, y0, x0 + cw, y0 + ch))
        landmarks = {n: None if v is None else [v[0] - x0, v[1] - y0] for n, v in landmarks.items()}
    return img, landmarks


def relight(x, boxes):
    """Random brightness, contrast and saturation for a float batch, on the training device.

    The letterbox padding keeps its fixed grey, because the app always pads with that value.
    """
    count = x.shape[0]

    def draw(low, high):
        return torch.empty(count, 1, 1, 1, device=x.device).uniform_(low, high)

    saturation = torch.where(torch.rand(count, 1, 1, 1, device=x.device) < 0.05, draw(0.0, 1.3), draw(0.7, 1.3))
    grey = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    out = grey + saturation * (x - grey)
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    out = ((mean + draw(0.8, 1.25) * (out - mean)) * draw(0.75, 1.25)).clamp(0.0, 1.0)
    cols = torch.arange(x.shape[3], device=x.device).view(1, 1, 1, -1)
    rows = torch.arange(x.shape[2], device=x.device).view(1, 1, -1, 1)
    left, top, width, height = (boxes[:, i].view(-1, 1, 1, 1) for i in range(4))
    inside = (cols >= left) & (cols < left + width) & (rows >= top) & (rows < top + height)
    return torch.where(inside, out, x)


def gaussian_targets(points, cells=court_net.HEATMAP_SIZE, stride=court_net.STRIDE, sigma=court_net.SIGMA):
    """Target heatmaps for a batch of `[B, K, 3]` points `(x_model, y_model, visible)`.

    The same Gaussians as `court_net.encode_heatmaps`, built on the training device.
    """
    grid = torch.arange(cells, device=points.device, dtype=torch.float32)
    u = points[..., 0:1] / stride - 0.5
    v = points[..., 1:2] / stride - 0.5
    gx = torch.exp(-((grid - u) ** 2) / (2 * sigma ** 2))
    gy = torch.exp(-((grid - v) ** 2) / (2 * sigma ** 2))
    return gy.unsqueeze(-1) * gx.unsqueeze(-2) * points[..., 2].unsqueeze(-1).unsqueeze(-1)


def sample_to_bytes(img, landmarks_px):
    """Image and landmarks -> (uint8 input, `[K, 3]` model-pixel points, content box)."""
    width, height = img.size
    points = np.zeros((len(fit_court.ORDER), 3), dtype=np.float32)
    for index, name in enumerate(fit_court.ORDER):
        xy = landmarks_px.get(name)
        if xy is not None and 0 <= xy[0] <= width and 0 <= xy[1] <= height:
            points[index] = (*court_net.to_model_xy(xy, width, height), 1.0)
    pixels, box = letterbox_bytes(img)
    return pixels, points, np.array(box, dtype=np.float32)


class CourtFrames(IterableDataset):
    """Endless stream of training frames.

    With `datasets` (a list of `(directory, weight, negative)`), frames are drawn from disk and
    reframed. A negative dataset is a directory of images with no court in them; every landmark
    is absent, which teaches the network not to find a court in a wall or a corridor.
    Frames leave here as bytes; the training loop relights them and builds the targets on the
    training device, which keeps the CPU free for decoding.
    Without, synthetic frames are rendered on the fly, which needs no dataset but is slower.
    """

    # A dataset that is still being rendered grows during training, so it is listed again
    # after this many frames.
    RELIST_EVERY = 20000

    def __init__(self, seed, datasets=(), crop_min=0.8):
        self.seed = seed
        self.crop_min = crop_min
        self.roots = [Path(root) for root, _, _ in datasets]
        self.weights = [weight for _, weight, _ in datasets]
        self.negative = [negative for _, _, negative in datasets]
        self.pools = self._list_pools()
        for root, pool in zip(self.roots, self.pools):
            if not pool:
                raise SystemExit(f"no frames in {root}")

    def _list_pools(self):
        pools = []
        for root, negative in zip(self.roots, self.negative):
            # Names starting with "." are file-system metadata (macOS `._` files), not images.
            if negative:
                pools.append([(image, None) for image in sorted(root.rglob("*.jpg")) if not image.name.startswith(".")])
                continue
            labels = {p.stem for p in (root / "labels" / "train").glob("*.txt")}
            pools.append([(image, root / "labels" / "train" / (image.stem + ".txt"))
                          for image in sorted((root / "images" / "train").glob("*.jpg"))
                          if image.stem in labels and not image.name.startswith(".")])
        return pools

    def __iter__(self):
        info = get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        shapes = [(w, h) for w, h, _ in FRAME_SHAPES]
        shape_weights = [p for _, _, p in FRAME_SHAPES]
        pool_weights = np.array(self.weights) / sum(self.weights) if self.pools else None
        served = 0
        while True:
            served += 1
            if self.pools and served % self.RELIST_EVERY == 0:
                self.pools = self._list_pools()
            if self.pools:
                pool = self.pools[int(rng.choice(len(self.pools), p=pool_weights))]
                image_path, label_path = pool[int(rng.integers(len(pool)))]
                img = Image.open(image_path).convert("RGB")
                labels = read_pose_label(label_path, *img.size) if label_path else dict.fromkeys(fit_court.ORDER)
                img, landmarks = reframe(rng, img, labels, self.crop_min)
            else:
                width, height = shapes[int(rng.choice(len(shapes), p=shape_weights))]
                img, landmarks = synth_court.render_sample(rng, width, height)
            pixels, points, box = sample_to_bytes(img, landmarks)
            yield torch.from_numpy(pixels), torch.from_numpy(points), torch.from_numpy(box)


def focal_loss(logits, target, alpha=2.0, beta=4.0):
    """Penalty-reduced focal loss for Gaussian heatmaps (Law and Deng, CornerNet)."""
    log_p = F.logsigmoid(logits)
    log_not_p = F.logsigmoid(-logits)
    p = torch.sigmoid(logits)
    positive = (target > 0.99).float()
    pos = -log_p * (1 - p) ** alpha * positive
    neg = -log_not_p * p ** alpha * (1 - target) ** beta * (1 - positive)
    return (pos.sum() + neg.sum()) / positive.sum().clamp(min=1.0)


def fixed_validation_set(n, seed=12345):
    """A fixed synthetic set, so validation error is comparable between runs."""
    rng = np.random.default_rng(seed)
    samples = []
    for index in range(n):
        width, height, _ = FRAME_SHAPES[index % len(FRAME_SHAPES)]
        img, landmarks = synth_court.render_sample(rng, width, height)
        pixels, points, _ = sample_to_bytes(img, landmarks)
        samples.append((pixels.astype(np.float32) / 255.0, points))
    return samples


def validate(model, samples, device, threshold=0.5):
    """Mean keypoint error in model pixels, detection recall, and false-positive rate."""
    model.eval()
    errors, found, expected, false_pos, absent = [], 0, 0, 0, 0
    with torch.no_grad():
        for start in range(0, len(samples), 32):
            chunk = samples[start:start + 32]
            x = torch.from_numpy(np.stack([s[0] for s in chunk])).to(device)
            heatmaps = model(x).cpu().numpy()
            for (_, points), maps in zip(chunk, heatmaps):
                for (tx, ty, visible), (px, py, confidence) in zip(points, court_net.decode_heatmaps(maps)):
                    if not visible:
                        absent += 1
                        false_pos += confidence >= threshold
                        continue
                    expected += 1
                    if confidence >= threshold:
                        found += 1
                        errors.append(float(np.hypot(px - tx, py - ty)))
    model.train()
    return {
        "mean_error_px": float(np.mean(errors)) if errors else None,
        "p90_error_px": float(np.percentile(errors, 90)) if errors else None,
        "recall": found / max(expected, 1),
        "false_positive_rate": false_pos / max(absent, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Train the court keypoint network.")
    ap.add_argument("--out", required=True, help="run directory for checkpoints and the log")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=float, default=1.0, help="channel width multiplier")
    ap.add_argument("--sigma", type=float, default=court_net.SIGMA, help="target Gaussian radius, in heatmap cells")
    ap.add_argument("--data", action="append", default=[], metavar="DIR[=WEIGHT]",
                    help="dataset to draw frames from (repeatable); WEIGHT is its share, default 1")
    ap.add_argument("--negatives", action="append", default=[], metavar="DIR[=WEIGHT]",
                    help="directory of images with no court in them (repeatable)")
    ap.add_argument("--crop-min", type=float, default=0.8, help="smallest random crop of a stored frame, per side")
    ap.add_argument("--resume", help="checkpoint to start from")
    ap.add_argument("--val-every", type=int, default=1000)
    default_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    ap.add_argument("--device", default=default_device)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # Half precision and channels-last double throughput on an NVIDIA GPU (measured on an RTX 4090).
    fast = device.type == "cuda"
    model = court_net.build_model(args.width).to(device)
    if fast:
        model = model.to(memory_format=torch.channels_last)
    if args.resume:  # a resumed run starts a new schedule from the loaded weights
        model.load_state_dict(torch.load(args.resume, map_location="cpu")["model"])
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  device: {device}")

    datasets = []
    for specs, negative in ((args.data, False), (args.negatives, True)):
        for spec in specs:
            root, _, weight = spec.partition("=")
            datasets.append((root, float(weight) if weight else 1.0, negative))
    loader = DataLoader(
        CourtFrames(args.seed, datasets, args.crop_min),
        batch_size=args.batch, num_workers=args.workers, persistent_workers=args.workers > 0,
        pin_memory=fast,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)

    scaler = torch.amp.GradScaler(device.type, enabled=fast)
    val_samples = fixed_validation_set(96)
    log = (out / "log.jsonl").open("a")
    model.train()
    running, t0 = 0.0, time.time()
    step = 0
    for pixels, points, boxes in loader:
        if step >= args.steps:
            break
        x = pixels.to(device, non_blocking=True).float() / 255.0
        x = relight(x, boxes.to(device, non_blocking=True))
        y = gaussian_targets(points.to(device, non_blocking=True), sigma=args.sigma)
        if fast:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.float16, enabled=fast):
            logits = model.forward_logits(x)
        loss = focal_loss(logits.float(), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        step += 1
        running += loss.item()
        if step % 100 == 0:
            rate = 100 * args.batch / (time.time() - t0)
            print(f"step {step}/{args.steps} loss {running / 100:.4f} {rate:.0f} img/s", flush=True)
            log.write(json.dumps({"step": step, "loss": running / 100}) + "\n")
            log.flush()
            running, t0 = 0.0, time.time()
        if step % args.val_every == 0 or step == args.steps:
            metrics = validate(model, val_samples, device)
            print(f"  val {json.dumps(metrics)}", flush=True)
            log.write(json.dumps({"step": step, "val": metrics}) + "\n")
            log.flush()
            state = {"model": model.state_dict(), "step": step, "width": args.width}
            torch.save(state, out / "last.pt")
            torch.save(state, out / f"step{step}.pt")
    print(f"done: {out / 'last.pt'}")


if __name__ == "__main__":
    main()
