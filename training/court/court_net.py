"""The court keypoint network, and the heatmap contract it shares with the app.

The network takes a square, letterboxed RGB frame and returns one heatmap per court landmark, in
the frozen `fit_court.ORDER` channel order. A landmark that is out of frame has an empty heatmap.

The contract, which `RallyIQ/Services/CourtKeypointDetector.swift` decodes:

- Input: `INPUT_SIZE` x `INPUT_SIZE` RGB in 0...1, letterboxed with `PAD_VALUE` grey.
- Output: `[1, 10, INPUT_SIZE / STRIDE, INPUT_SIZE / STRIDE]` probabilities in 0...1.
- Heatmap cell `(row, col)` is centred on model pixel `((col + 0.5) * STRIDE, (row + 0.5) * STRIDE)`.
- A landmark's confidence is its peak value. Its position is the peak cell, moved by a
  log-parabola fit through the peak's two neighbours on each axis.

The architecture is written for this project and trained from scratch, so the weights carry no
third-party license (docs/adr/0003-apache-2-no-ultralytics.md).
"""
import numpy as np

INPUT_SIZE = 480
STRIDE = 4
HEATMAP_SIZE = INPUT_SIZE // STRIDE
PAD_VALUE = 114
SIGMA = 1.5
NUM_LANDMARKS = 10


def letterbox_geometry(width, height, size=INPUT_SIZE):
    """Scale and padding that fit a `width` x `height` frame inside a `size` square."""
    scale = min(size / width, size / height)
    pad_x = (size - width * scale) / 2
    pad_y = (size - height * scale) / 2
    return scale, pad_x, pad_y


def to_model_xy(xy, width, height, size=INPUT_SIZE):
    """Source pixel -> model-input pixel."""
    scale, pad_x, pad_y = letterbox_geometry(width, height, size)
    return xy[0] * scale + pad_x, xy[1] * scale + pad_y


def to_source_xy(xy, width, height, size=INPUT_SIZE):
    """Model-input pixel -> source pixel."""
    scale, pad_x, pad_y = letterbox_geometry(width, height, size)
    return (xy[0] - pad_x) / scale, (xy[1] - pad_y) / scale


def encode_heatmaps(points_model, size=INPUT_SIZE, stride=STRIDE, sigma=SIGMA):
    """Gaussian target heatmaps for model-pixel points. A `None` point gives an empty channel."""
    cells = size // stride
    grid = np.arange(cells, dtype=np.float32)
    out = np.zeros((len(points_model), cells, cells), dtype=np.float32)
    for channel, point in enumerate(points_model):
        if point is None:
            continue
        u = point[0] / stride - 0.5
        v = point[1] / stride - 0.5
        if not (-1 <= u <= cells and -1 <= v <= cells):
            continue
        gx = np.exp(-((grid - u) ** 2) / (2 * sigma ** 2))
        gy = np.exp(-((grid - v) ** 2) / (2 * sigma ** 2))
        out[channel] = np.outer(gy, gx)
    return out


def _refine(left, centre, right):
    """Sub-cell offset of a peak from its two neighbours. Exact when the peak is a Gaussian."""
    left, centre, right = (np.log(max(v, 1e-6)) for v in (left, centre, right))
    curvature = left - 2 * centre + right
    if curvature >= -1e-9:
        return 0.0
    return float(np.clip(0.5 * (left - right) / curvature, -1.0, 1.0))


def decode_heatmaps(heatmaps, stride=STRIDE):
    """Heatmaps `[K, H, W]` -> list of `(x_model, y_model, confidence)`.

    This is the reference decode. The Swift decode must return the same numbers.
    """
    heatmaps = np.asarray(heatmaps, dtype=np.float64)
    results = []
    for channel in heatmaps:
        rows, cols = channel.shape
        row, col = divmod(int(np.argmax(channel)), cols)
        confidence = float(channel[row, col])
        u, v = float(col), float(row)
        if 0 < col < cols - 1:
            u += _refine(channel[row, col - 1], confidence, channel[row, col + 1])
        if 0 < row < rows - 1:
            v += _refine(channel[row - 1, col], confidence, channel[row + 1, col])
        results.append(((u + 0.5) * stride, (v + 0.5) * stride, confidence))
    return results


def build_model(width=1.0):
    """The network. Imported lazily so the numpy helpers above work without PyTorch."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    def channels(n):
        return max(16, int(round(n * width / 8)) * 8)

    class ConvBlock(nn.Sequential):
        def __init__(self, c_in, c_out, kernel=3, stride=1, groups=1, act=True):
            layers = [
                nn.Conv2d(c_in, c_out, kernel, stride, kernel // 2, groups=groups, bias=False),
                nn.BatchNorm2d(c_out),
            ]
            if act:
                layers.append(nn.ReLU6(inplace=True))
            super().__init__(*layers)

    class Residual(nn.Module):
        """Inverted residual: expand, depthwise, project."""

        def __init__(self, c_in, c_out, stride=1, expand=4):
            super().__init__()
            mid = c_in * expand
            self.skip = stride == 1 and c_in == c_out
            self.body = nn.Sequential(
                ConvBlock(c_in, mid, 1),
                ConvBlock(mid, mid, 3, stride, groups=mid),
                ConvBlock(mid, c_out, 1, act=False),
            )

        def forward(self, x):
            return x + self.body(x) if self.skip else self.body(x)

    def stage(c_in, c_out, blocks, stride, expand=4):
        layers = [Residual(c_in, c_out, stride, expand)]
        layers += [Residual(c_out, c_out, 1, expand) for _ in range(blocks - 1)]
        return nn.Sequential(*layers)

    class CourtKeypointNet(nn.Module):
        def __init__(self):
            super().__init__()
            c4, c8, c16, c32 = channels(32), channels(64), channels(128), channels(224)
            head = channels(64)
            self.stem = nn.Sequential(ConvBlock(3, channels(24), 3, 2), ConvBlock(channels(24), c4, 3, 2))
            # The quarter-resolution stage is kept thin: it holds most of the activation memory.
            self.s4 = stage(c4, c4, 1, 1, expand=2)
            self.s8 = stage(c4, c8, 3, 2)
            self.s16 = stage(c8, c16, 4, 2)
            self.s32 = stage(c16, c32, 3, 2)
            # The landmarks are told apart by where they sit in the whole court, so the deepest
            # features are mixed with a global summary before the decoder.
            self.context = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c32, c32, 1), nn.ReLU6(inplace=True))
            self.l32 = ConvBlock(c32, head, 1)
            self.l16 = ConvBlock(c16, head, 1)
            self.l8 = ConvBlock(c8, head, 1)
            self.l4 = ConvBlock(c4, head, 1)
            self.m16 = Residual(head, head, expand=2)
            self.m8 = Residual(head, head, expand=2)
            self.m4 = Residual(head, head, expand=2)
            self.head = nn.Sequential(ConvBlock(head, head, 3), nn.Conv2d(head, NUM_LANDMARKS, 1))
            nn.init.constant_(self.head[-1].bias, -4.0)

        def forward_logits(self, x):
            f4 = self.s4(self.stem(x))
            f8 = self.s8(f4)
            f16 = self.s16(f8)
            f32 = self.s32(f16)
            f32 = f32 + self.context(f32)
            p = self.l32(f32)
            p = self.m16(self.l16(f16) + F.interpolate(p, scale_factor=2.0, mode="nearest"))
            p = self.m8(self.l8(f8) + F.interpolate(p, scale_factor=2.0, mode="nearest"))
            p = self.m4(self.l4(f4) + F.interpolate(p, scale_factor=2.0, mode="nearest"))
            return self.head(p)

        def forward(self, x):
            return torch.sigmoid(self.forward_logits(x))

    return CourtKeypointNet()
