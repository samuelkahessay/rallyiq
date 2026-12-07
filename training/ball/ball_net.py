"""The ball network, and the heatmap contract it shares with the app.

The network looks at three consecutive frames and returns one heatmap: where the ball is in the
middle frame. A single frame is often ambiguous (a dark shoe, a hinge, a racquet frame), and the
ball's motion between frames is what tells it apart.

The contract (`ball-heatmap-v1`):

- Input: frames t-1, t and t+1 of the camera stream, each as RGB in 0...1. Each frame is placed
  on an `INPUT_W` x `INPUT_H` canvas: a portrait frame is first rotated 90 degrees clockwise,
  then the frame is scaled to fit and centred, with `PAD_VALUE` grey around it
  (`canvas_geometry`). A 16:9 frame fills the width and leaves 2 grey rows above and below.
- Output: `[1, 1, INPUT_H / STRIDE, INPUT_W / STRIDE]` probabilities in 0...1.
- Heatmap cell `(row, col)` is centred on canvas pixel `((col + 0.5) * STRIDE, (row + 0.5) * STRIDE)`.
- The ball's confidence is the peak value. Its position is the peak cell, moved by a
  log-parabola fit through the peak's two neighbours on each axis: the same arithmetic as the
  court model, so `court_net.decode_heatmaps` is the reference decode for both.
- A detection is a peak at or above `THRESHOLD`. The position is the centre of the ball, or of
  its blur streak, at the time of frame t.

The architecture is written for this project and trained from scratch, so the weights carry no
third-party license (docs/adr/0007-court-model-own-network-clean-data.md).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "court"))

import court_net  # noqa: E402

CONTRACT = "ball-heatmap-v1"
INPUT_W, INPUT_H = 960, 544
FRAMES = 3
STRIDE = 2
HEATMAP_W, HEATMAP_H = INPUT_W // STRIDE, INPUT_H // STRIDE
PAD_VALUE = 114
SIGMA = 1.0          # target Gaussian, in heatmap cells
THRESHOLD = 0.5


def canvas_geometry(width, height):
    """`(rotate, scale, pad_x, pad_y)` that place a display frame on the model canvas.

    `rotate` is True for a portrait frame, which is rotated 90 degrees clockwise first.
    """
    rotate = height > width
    if rotate:
        width, height = height, width
    scale = min(INPUT_W / width, INPUT_H / height)
    return rotate, scale, (INPUT_W - width * scale) / 2, (INPUT_H - height * scale) / 2


def to_canvas_xy(xy, width, height):
    """Display pixel -> canvas pixel."""
    rotate, scale, pad_x, pad_y = canvas_geometry(width, height)
    x, y = xy
    if rotate:
        x, y = height - y, x
    return x * scale + pad_x, y * scale + pad_y


def to_display_xy(xy, width, height):
    """Canvas pixel -> display pixel."""
    rotate, scale, pad_x, pad_y = canvas_geometry(width, height)
    x, y = (xy[0] - pad_x) / scale, (xy[1] - pad_y) / scale
    if rotate:
        x, y = y, height - x
    return x, y


def to_canvas(frame):
    """Display frame `[H, W, 3]` uint8 -> canvas `[3, INPUT_H, INPUT_W]` uint8."""
    from PIL import Image
    height, width = frame.shape[:2]
    rotate, scale, pad_x, pad_y = canvas_geometry(width, height)
    img = Image.fromarray(frame)
    if rotate:
        img = img.transpose(Image.Transpose.ROTATE_270)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
    canvas = Image.new("RGB", (INPUT_W, INPUT_H), (PAD_VALUE,) * 3)
    canvas.paste(img, (round(pad_x), round(pad_y)))
    return np.asarray(canvas, dtype=np.uint8).transpose(2, 0, 1)


def encode_heatmap(point, width=INPUT_W, height=INPUT_H, stride=STRIDE, sigma=SIGMA):
    """Target heatmap `[H/stride, W/stride]` for a canvas-pixel point, or an empty one for None."""
    out = np.zeros((height // stride, width // stride), dtype=np.float32)
    if point is None:
        return out
    u, v = point[0] / stride - 0.5, point[1] / stride - 0.5
    gx = np.exp(-((np.arange(out.shape[1]) - u) ** 2) / (2 * sigma ** 2))
    gy = np.exp(-((np.arange(out.shape[0]) - v) ** 2) / (2 * sigma ** 2))
    return np.outer(gy, gx).astype(np.float32)


def decode_heatmap(heatmap, stride=STRIDE):
    """Heatmap `[H, W]` -> `(x_canvas, y_canvas, confidence)`. The reference decode."""
    return court_net.decode_heatmaps(np.asarray(heatmap)[None], stride=stride)[0]


def build_model(width=1.0):
    """The network. Imported lazily so the numpy helpers above work without PyTorch."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    def ch(n):
        return max(8, int(round(n * width / 8)) * 8)

    def conv(c_in, c_out, kernel=3, stride=1, groups=1, act=True):
        layers = [nn.Conv2d(c_in, c_out, kernel, stride, kernel // 2, groups=groups, bias=False),
                  nn.BatchNorm2d(c_out)]
        if act:
            layers.append(nn.ReLU6(inplace=True))
        return nn.Sequential(*layers)

    class InvertedResidual(nn.Module):
        def __init__(self, c_in, c_out, stride=1, expand=3):
            super().__init__()
            mid = c_in * expand
            self.skip = stride == 1 and c_in == c_out
            self.body = nn.Sequential(conv(c_in, mid, 1), conv(mid, mid, 3, stride, groups=mid),
                                      conv(mid, c_out, 1, act=False))

        def forward(self, x):
            return x + self.body(x) if self.skip else self.body(x)

    def stage(c_in, c_out, blocks):
        return nn.Sequential(InvertedResidual(c_in, c_out, 2),
                             *[InvertedResidual(c_out, c_out) for _ in range(blocks - 1)])

    class BallNet(nn.Module):
        """Encoder to stride 32, then a decoder back to stride 2 with skip connections.

        The early layers see all three frames at once, so motion is visible from the first
        convolution. Stride 2 is kept thin because it holds most of the activation memory.
        """

        def __init__(self):
            super().__init__()
            c2, c4, c8, c16, c32 = ch(16), ch(32), ch(48), ch(80), ch(128)
            self.stem = nn.Sequential(conv(3 * FRAMES, c2, 3, 2), conv(c2, c2, 3, groups=c2), conv(c2, c2, 1))
            self.s4 = nn.Sequential(conv(c2, c4, 3, 2), InvertedResidual(c4, c4, expand=2))
            self.s8 = stage(c4, c8, 2)
            self.s16 = stage(c8, c16, 3)
            self.s32 = stage(c16, c32, 2)
            self.l32, self.l16, self.l8 = conv(c32, c8, 1), conv(c16, c8, 1), conv(c8, c8, 1)
            self.m16, self.m8 = InvertedResidual(c8, c8, expand=2), InvertedResidual(c8, c8, expand=2)
            self.up4 = conv(c8, c4, 1)
            self.m4 = InvertedResidual(c4, c4, expand=2)
            self.up2 = conv(c4, c2, 1)
            self.head = nn.Sequential(conv(c2, c2, 3, groups=c2), conv(c2, c2, 1), nn.Conv2d(c2, 1, 1))
            nn.init.constant_(self.head[-1].bias, -6.0)

        def forward_logits(self, x):
            f2 = self.stem(x)
            f4 = self.s4(f2)
            f8 = self.s8(f4)
            f16 = self.s16(f8)
            f32 = self.s32(f16)
            up = F.interpolate
            p = self.m16(self.l16(f16) + up(self.l32(f32), scale_factor=2.0, mode="nearest"))
            p = self.m8(self.l8(f8) + up(p, scale_factor=2.0, mode="nearest"))
            p = self.m4(f4 + up(self.up4(p), scale_factor=2.0, mode="nearest"))
            p = f2 + up(self.up2(p), scale_factor=2.0, mode="nearest")
            return self.head(p)

        def forward(self, x):
            return torch.sigmoid(self.forward_logits(x))

    return BallNet()
