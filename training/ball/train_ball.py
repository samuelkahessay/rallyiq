"""Train the ball network on samples from the data factory (`ball_factory.py`).

Workers composite synthetic balls into real frames and ship bytes. The training device relights
the frames (`train_court.relight`, the same brightness, contrast and saturation jitter as the
court model), adds sensor noise and builds the target heatmaps and ignore masks.

Run:
  python train_ball.py --out "$RALLYIQ_DATA"/ball/runs/r1 --steps 6000
  python eval_ball.py --weights "$RALLYIQ_DATA"/ball/runs/r1/last.pt

Training reads only `train` Sessions outside their eval windows (`footage.Session.training_ranges`).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "court"))

import ball_factory  # noqa: E402
import ball_net  # noqa: E402
from train_court import relight  # noqa: E402


class BallSamples(IterableDataset):
    """Endless stream of `(pixels, target, ignore)` from the stored chunks."""

    def __init__(self, seed, frames_dir=ball_factory.FRAMES_DIR, contact_share=ball_factory.CONTACT_SHARE):
        self.seed = seed
        self.contact_share = contact_share
        self.chunks = ball_factory.list_chunks(frames_dir)
        if not self.chunks:
            raise SystemExit(f"no stored chunks in {frames_dir}; run ball_factory.py extract")

    def __iter__(self):
        torch.set_num_threads(1)
        info = get_worker_info()
        maker = ball_factory.SampleMaker([self.seed, info.id if info else 0], self.chunks,
                                         contact_share=self.contact_share)
        while True:
            pixels, target, ignore = maker.make()
            yield torch.from_numpy(pixels), torch.from_numpy(target), torch.from_numpy(ignore)


def targets_and_weights(target, ignore, height, width, stride=ball_net.STRIDE, sigma=ball_net.SIGMA,
                        ignore_radius=ball_factory.IGNORE_RADIUS):
    """Target heatmaps `[B, 1, H/stride, W/stride]` and loss weights (0 near ignored points).

    The Gaussians match `ball_net.encode_heatmap`.
    """
    rows = torch.arange(height // stride, device=target.device, dtype=torch.float32).view(1, -1, 1)
    cols = torch.arange(width // stride, device=target.device, dtype=torch.float32).view(1, 1, -1)
    u = (target[:, 0] / stride - 0.5).view(-1, 1, 1)
    v = (target[:, 1] / stride - 0.5).view(-1, 1, 1)
    heat = torch.exp(-((cols - u) ** 2 + (rows - v) ** 2) / (2 * sigma ** 2)) * target[:, 2].view(-1, 1, 1)
    iu = (ignore[..., 0] / stride - 0.5).view(*ignore.shape[:2], 1, 1)
    iv = (ignore[..., 1] / stride - 0.5).view(*ignore.shape[:2], 1, 1)
    near = ((cols[:, None] - iu) ** 2 + (rows[:, None] - iv) ** 2) <= (ignore_radius / stride) ** 2
    near = near & (ignore[..., 2] > 0).view(*ignore.shape[:2], 1, 1)
    weight = (~near.any(dim=1)).float()
    return heat[:, None], weight[:, None]


def masked_focal_loss(logits, target, weight, alpha=2.0, beta=4.0):
    """Penalty-reduced focal loss (CornerNet) with a per-cell weight, normalised by positives."""
    log_p, log_not_p, p = F.logsigmoid(logits), F.logsigmoid(-logits), torch.sigmoid(logits)
    positive = (target > 0.99).float()
    pos = -log_p * (1 - p) ** alpha * positive
    neg = -log_not_p * p ** alpha * (1 - target) ** beta * (1 - positive)
    return ((pos + neg) * weight).sum() / positive.sum().clamp(min=1.0)


def augment(x):
    """Relight a `[B, 9, H, W]` batch with one draw per sample for all three frames, add noise."""
    b, _, h, w = x.shape
    side_by_side = x.view(b, 3, 3, h, w).permute(0, 2, 3, 1, 4).reshape(b, 3, h, 3 * w)
    boxes = torch.tensor([[0.0, 0.0, 3 * w, h]], device=x.device).expand(b, 4)
    out = relight(side_by_side, boxes).view(b, 3, h, 3, w).permute(0, 3, 1, 2, 4).reshape(b, 9, h, w)
    noise = torch.rand(b, 1, 1, 1, device=x.device) * 0.02
    return (out + noise * torch.randn_like(out)).clamp(0.0, 1.0)


def fixed_validation_set(n, seed=4321):
    """Synthetic samples drawn once, so validation numbers compare between runs."""
    maker = ball_factory.SampleMaker(seed, ball_factory.list_chunks())
    return [maker.make() for _ in range(n)]


def validate(model, samples, device, threshold=ball_net.THRESHOLD):
    """Synthetic recall within 4 canvas px (about 8 px at 1080p), and the false-detection rate."""
    model.eval()
    hits, positives, false_det, negatives, errors = 0, 0, 0, 0, []
    with torch.no_grad():
        for start in range(0, len(samples), 32):
            chunk = samples[start:start + 32]
            x = torch.from_numpy(np.stack([s[0] for s in chunk])).to(device).float() / 255.0
            heat = model(x).cpu().numpy()
            for (_, target, _), h in zip(chunk, heat):
                px, py, conf = ball_net.decode_heatmap(h[0])
                if target[2] > 0:
                    positives += 1
                    err = float(np.hypot(px - target[0], py - target[1]))
                    if conf >= threshold:
                        errors.append(err)
                        hits += err <= 4.0
                else:
                    negatives += 1
                    false_det += conf >= threshold
    model.train()
    return {"recall_4px": hits / max(positives, 1), "false_detection_rate": false_det / max(negatives, 1),
            "median_error_px": float(np.median(errors)) if errors else None}


def main():
    ap = argparse.ArgumentParser(description="Train the ball network.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--frames-dir", default=str(ball_factory.FRAMES_DIR))
    ap.add_argument("--contact-share", type=float, default=ball_factory.CONTACT_SHARE,
                    help="share of balls placed at a Contact by a moving Player (0 turns it off)")
    ap.add_argument("--resume")
    ap.add_argument("--val-every", type=int, default=1000)
    default_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    ap.add_argument("--device", default=default_device)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    fast = device.type == "cuda"
    model = ball_net.build_model(args.width).to(device)
    if fast:
        model = model.to(memory_format=torch.channels_last)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location="cpu")["model"])
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  device: {device}", flush=True)

    loader = DataLoader(BallSamples(args.seed, Path(args.frames_dir), args.contact_share), batch_size=args.batch,
                        num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=fast,
                        prefetch_factor=4 if args.workers else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=fast)
    val_samples = fixed_validation_set(192)
    log = (out / "log.jsonl").open("a")
    model.train()
    running, t0, step = 0.0, time.time(), 0
    for pixels, target, ignore in loader:
        if step >= args.steps:
            break
        x = augment(pixels.to(device, non_blocking=True).float() / 255.0)
        heat, weight = targets_and_weights(target.to(device), ignore.to(device), x.shape[2], x.shape[3])
        if fast:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.float16, enabled=fast):
            logits = model.forward_logits(x)
        loss = masked_focal_loss(logits.float(), heat, weight)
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
            print(f"step {step}/{args.steps} loss {running / 100:.4f} {rate:.0f} samples/s", flush=True)
            log.write(json.dumps({"step": step, "loss": running / 100}) + "\n")
            log.flush()
            running, t0 = 0.0, time.time()
        if step % args.val_every == 0 or step == args.steps:
            metrics = validate(model, val_samples, device)
            print(f"  val {json.dumps(metrics)}", flush=True)
            log.write(json.dumps({"step": step, "val": metrics}) + "\n")
            log.flush()
            state = {"model": model.state_dict(), "step": step, "width": args.width, "contract": ball_net.CONTRACT}
            torch.save(state, out / "last.pt")
            torch.save(state, out / f"step{step}.pt")
    print(f"done: {out / 'last.pt'}")


if __name__ == "__main__":
    main()
