"""Draws one synthetic squash court scene for `synth_court.py`.

`synth_court.py` owns the camera and the labels. This module owns what the court looks like:
textured floor and walls warped into the camera view, the glass back wall and its fittings,
neighbouring courts, players, and lighting. Nothing here changes a label. Every surface is drawn
through the same pinhole camera that projects the landmarks.

Coordinates are court metres: x across the court, y from the front wall to the back wall, z up.
"""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import fit_court

# Floor geometry comes from the one court model, so the drawn lines and the labels cannot drift.
W_M, L_M, LINE_M = fit_court.W_M, fit_court.L_M, fit_court.LINE_M
SHORT_Y, SERVICE_Y, BOX_M = fit_court.SHORT_Y, fit_court.SVC_Y, fit_court.BOX
FRONT_OUT_Z, BACK_OUT_Z, SERVICE_Z, TIN_Z = 4.57, 2.13, 1.78, 0.48

_NEAR = 0.05   # metres in front of the camera to clip against
_PAD = 4       # texture border, so a warped plane has no dark fringe at its edge

# The painted floor lines. The floor's outer edge is the walls, which carry no painted line.
PAINTED_FLOOR_LINES_M = [
    ((0, SHORT_Y), (W_M, SHORT_Y)),
    ((W_M / 2, SHORT_Y), (W_M / 2, L_M)),
    ((BOX_M, SHORT_Y), (BOX_M, SERVICE_Y)), ((0, SERVICE_Y), (BOX_M, SERVICE_Y)),
    ((W_M - BOX_M, SHORT_Y), (W_M - BOX_M, SERVICE_Y)), ((W_M - BOX_M, SERVICE_Y), (W_M, SERVICE_Y)),
]

WOOD_FLOORS = {"maple", "aged_wood", "dark_wood", "gloss_seal"}


# --- Projection helpers ---------------------------------------------------------------------

def to_cam(pts3d, R, t):
    return (R @ np.asarray(pts3d, float).reshape(-1, 3).T + t.reshape(3, 1)).T


def proj_cam(pts_cam, K):
    z = np.where(np.abs(pts_cam[:, 2]) < 1e-9, 1e-9, pts_cam[:, 2])
    img = (K @ pts_cam.T).T
    return img[:, :2] / z.reshape(-1, 1)


def clip_poly_near(poly_cam):
    """Sutherland-Hodgman clip of a camera-space polygon against z >= _NEAR."""
    out = []
    n = len(poly_cam)
    for i in range(n):
        a, b = poly_cam[i], poly_cam[(i + 1) % n]
        a_in, b_in = a[2] >= _NEAR, b[2] >= _NEAR
        if a_in:
            out.append(a)
        if a_in != b_in:
            s = (_NEAR - a[2]) / (b[2] - a[2])
            out.append(a + s * (b - a))
    return np.array(out) if len(out) >= 3 else None


def clip_seg_near(a, b):
    if a[2] < _NEAR and b[2] < _NEAR:
        return None
    if a[2] < _NEAR:
        a = a + (_NEAR - a[2]) / (b[2] - a[2]) * (b - a)
    elif b[2] < _NEAR:
        b = b + (_NEAR - b[2]) / (a[2] - b[2]) * (a - b)
    return np.array([a, b])


class Camera:
    """A pinhole camera plus the canvas it draws on."""

    def __init__(self, K, R, t, eye, size):
        self.K, self.R, self.t, self.eye, self.size = K, R, t, np.asarray(eye, float), size

    def polygon(self, corners3d):
        """Image polygon of a 3D polygon, clipped at the near plane, or None when behind."""
        clipped = clip_poly_near(to_cam(corners3d, self.R, self.t))
        if clipped is None:
            return None
        pts = proj_cam(clipped, self.K)
        limit = 20 * max(self.size)
        return [tuple(np.clip(p, -limit, limit)) for p in pts]

    def segment(self, a, b):
        clipped = clip_seg_near(*to_cam([a, b], self.R, self.t))
        if clipped is None:
            return None
        p = proj_cam(clipped, self.K)
        limit = 20 * max(self.size)
        return [tuple(np.clip(p[0], -limit, limit)), tuple(np.clip(p[1], -limit, limit))]

    def point(self, p3d):
        cam = to_cam([p3d], self.R, self.t)[0]
        if cam[2] <= _NEAR:
            return None
        return proj_cam(cam[None], self.K)[0]

    def pixels_per_metre(self, p3d):
        cam = to_cam([p3d], self.R, self.t)[0]
        return self.K[0, 0] / max(cam[2], _NEAR)

    def fill(self, draw, corners3d, color):
        poly = self.polygon(corners3d)
        if poly is not None:
            draw.polygon(poly, fill=color)

    def line(self, draw, a, b, color, width):
        seg = self.segment(a, b)
        if seg is not None:
            draw.line([seg[0], seg[1]], fill=color, width=max(1, int(round(width))))

    def warp(self, canvas, texture, origin, u_axis, v_axis, size_m):
        """Paste `texture`, which covers `size_m` metres of the plane `origin + a*u + b*v`."""
        origin, u_axis, v_axis = (np.asarray(v, float) for v in (origin, u_axis, v_axis))
        a_len, b_len = size_m
        corners = [origin, origin + a_len * u_axis, origin + a_len * u_axis + b_len * v_axis,
                   origin + b_len * v_axis]
        poly = self.polygon(corners)
        if poly is None:
            return
        arr = np.pad(np.asarray(texture), ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode="edge")
        sa, sb = a_len / texture.size[0], b_len / texture.size[1]
        start = origin - _PAD * sa * u_axis - _PAD * sb * v_axis
        M = self.K @ np.column_stack([self.R @ u_axis * sa, self.R @ v_axis * sb, self.R @ start + self.t])
        mask = Image.new("L", canvas.size, 0)
        ImageDraw.Draw(mask).polygon(poly, fill=255)
        try:
            inverse = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            inverse = None
        if inverse is None or abs(inverse[2, 2]) < 1e-12:
            canvas.paste(tuple(int(c) for c in arr.reshape(-1, 3).mean(axis=0)), (0, 0), mask)
            return
        coeffs = tuple((inverse / inverse[2, 2]).reshape(-1)[:8])
        warped = Image.fromarray(arr).transform(canvas.size, Image.PERSPECTIVE, coeffs, Image.BILINEAR)
        canvas.paste(warped, (0, 0), mask)


def _soft(layer, radius, shrink=4):
    """Gaussian blur of a full-size layer, computed at reduced resolution."""
    small = layer.resize((max(1, layer.size[0] // shrink), max(1, layer.size[1] // shrink)), Image.BILINEAR)
    return small.filter(ImageFilter.GaussianBlur(radius / shrink)).resize(layer.size, Image.BILINEAR)


# --- Photo textures -------------------------------------------------------------------------

_LIBRARY = None


def texture_library():
    """CC0 photo textures from `fetch_cc0_textures.py`, by kind. Empty without `RALLYIQ_TEXTURES`,
    and the renderer then draws procedural surfaces."""
    global _LIBRARY
    if _LIBRARY is None:
        _LIBRARY = {"floor": [], "wall": [], "scene": []}
        root = os.environ.get("RALLYIQ_TEXTURES")
        if root:
            for kind, photos in _LIBRARY.items():
                for path in sorted(Path(root, kind).glob("*.jpg")):
                    photos.append(np.asarray(Image.open(path).convert("RGB")))
    return _LIBRARY


def _pick(rng, kind, chance):
    photos = texture_library()[kind]
    return photos[int(rng.integers(len(photos)))] if photos and rng.random() < chance else None


def _photo_surface(rng, photo, width, height, ppm, target_rgb, contrast):
    """Tile a photo texture over a `height` x `width` surface and recolour it toward `target_rgb`."""
    tile = max(8, int(rng.uniform(1.2, 4.0) * ppm))
    img = Image.fromarray(photo).resize((tile, tile), Image.BILINEAR)
    arr = np.rot90(np.asarray(img, dtype=np.float32), int(rng.integers(4)))
    if rng.random() < 0.5:
        arr = arr[:, ::-1]
    oy, ox = int(rng.integers(tile)), int(rng.integers(tile))
    arr = np.tile(arr, ((height + oy) // tile + 1, (width + ox) // tile + 1, 1))[oy:oy + height, ox:ox + width]
    return (arr - arr.mean(axis=(0, 1))) * contrast + np.array(target_rgb, np.float32)


# --- Textures -------------------------------------------------------------------------------

def _tint(rng, base, spread):
    return tuple(int(np.clip(base[i] + rng.integers(-spread, spread + 1), 0, 255)) for i in range(3))


def _smooth_noise(rng, width, height, cells, amplitude):
    """Low-frequency brightness noise, `height` x `width`."""
    small = rng.normal(0, amplitude, (max(2, cells), max(2, cells))).astype(np.float32)
    img = Image.fromarray(small).resize((width, height), Image.BICUBIC)
    return np.asarray(img)


def _to_image(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _paint_lines(rng, texture, segments_px, color, width_px):
    """Paint line segments onto a texture, with random fading where the paint has worn."""
    mask = Image.new("L", texture.size, 0)
    draw = ImageDraw.Draw(mask)
    for a, b in segments_px:
        draw.line([a, b], fill=255, width=max(2, int(round(width_px))))
    alpha = np.asarray(mask, dtype=np.float32) / 255.0 * rng.uniform(0.75, 1.0)
    if rng.random() < 0.5:
        wear = _smooth_noise(rng, texture.size[0], texture.size[1], int(rng.integers(4, 14)), 0.5)
        alpha *= np.clip(1.0 + wear * rng.uniform(0.3, 1.2), 0.15, 1.0)
    arr = np.asarray(texture, dtype=np.float32)
    arr = arr * (1 - alpha[..., None]) + np.array(color, np.float32) * alpha[..., None]
    return _to_image(arr)


def floor_texture(rng, floor_rgb, line_rgb, wood, ppm=56):
    """The floor, x across and y along the court, with planks and the painted lines."""
    w, h = int(W_M * ppm), int(L_M * ppm)
    arr = np.ones((h, w, 3), np.float32) * np.array(floor_rgb, np.float32)
    photo = _pick(rng, "floor", 0.75) if wood else None
    if photo is not None:
        arr = _photo_surface(rng, photo, w, h, ppm, floor_rgb, rng.uniform(0.5, 1.1))
    elif wood and rng.random() < 0.9:
        plank = rng.uniform(0.055, 0.11) * ppm
        column = (np.arange(w) / plank).astype(int)
        planks = column.max() + 1
        arr += rng.normal(0, rng.uniform(2, 11), planks)[column][None, :, None]
        board = rng.uniform(0.8, 2.4)
        rows = ((np.arange(h)[:, None] / ppm + rng.uniform(0, board, planks)[column][None, :]) / board).astype(int)
        arr += rng.normal(0, rng.uniform(1, 9), (rows.max() + 1, planks))[rows, column[None, :]][..., None]
        seams = np.diff(column, prepend=column[0]) != 0
        arr[:, seams] -= rng.uniform(3, 22)
        grain = rng.normal(0, rng.uniform(1, 5), (h // 6 + 1, w)).astype(np.float32)
        arr += np.repeat(grain, 6, axis=0)[:h][..., None]
    arr += _smooth_noise(rng, w, h, int(rng.integers(3, 9)), rng.uniform(2, 10))[..., None]
    segments = [((a[0] * ppm, a[1] * ppm), (b[0] * ppm, b[1] * ppm)) for a, b in PAINTED_FLOOR_LINES_M]
    if rng.random() < 0.08:  # a few painted sport floors also outline the court
        segments += [((0, 1), (w, 1)), ((1, 0), (1, h)), ((w - 2, 0), (w - 2, h))]
    return _paint_lines(rng, _to_image(arr), segments, line_rgb, LINE_M * ppm * rng.uniform(0.8, 1.3))


def wall_texture(rng, width_m, height_m, wall_rgb, marks, ppm=28):
    """Plaster with ball marks. Row 0 is floor level."""
    w, h = int(width_m * ppm), int(height_m * ppm)
    arr = np.ones((h, w, 3), np.float32) * np.array(wall_rgb, np.float32)
    photo = _pick(rng, "wall", 0.6)
    if photo is not None:
        arr = _photo_surface(rng, photo, w, h, ppm, wall_rgb, rng.uniform(0.15, 0.7))
    arr += _smooth_noise(rng, w, h, int(rng.integers(3, 8)), rng.uniform(2, 9))[..., None]
    if marks > 0:
        centre = (rng.uniform(0.25, 0.75) * w, rng.uniform(0.05, 0.45) * h)
        xs = np.clip(rng.normal(centre[0], w * rng.uniform(0.15, 0.45), marks), 0, w - 1).astype(int)
        ys = np.clip(np.abs(rng.normal(centre[1], h * rng.uniform(0.1, 0.3), marks)), 0, h - 1).astype(int)
        dots = np.zeros((h, w), np.float32)
        np.add.at(dots, (ys, xs), rng.uniform(40, 160, marks))
        blurred = _to_image(dots).filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.6)))
        arr -= np.asarray(blurred, dtype=np.float32)[..., None] * rng.uniform(0.5, 1.5)
    return _to_image(arr)


def front_wall_texture(rng, height_m, wall_rgb, line_rgb, ppm=28):
    texture = wall_texture(rng, W_M, height_m, wall_rgb, int(rng.integers(0, 900)), ppm)
    draw = ImageDraw.Draw(texture)
    if rng.random() < 0.7:  # the tin, a board below the lowest line
        board = _tint(rng, rng.choice([(235, 235, 232), (200, 60, 55), (150, 150, 155), (60, 80, 140)]), 20)
        draw.rectangle([0, 0, texture.size[0], int((TIN_Z - LINE_M) * ppm)], fill=board)
    segments = [((0, z * ppm), (texture.size[0], z * ppm)) for z in (TIN_Z, SERVICE_Z, FRONT_OUT_Z)]
    return _paint_lines(rng, texture, segments, line_rgb, LINE_M * ppm * rng.uniform(0.8, 1.4))


def side_wall_texture(rng, height_m, wall_rgb, line_rgb, ppm=28):
    """A side wall, x along the court (front wall at 0) and y up, with the sloping out line."""
    texture = wall_texture(rng, L_M, height_m, wall_rgb, int(rng.integers(0, 500)), ppm)
    segments = [((0, FRONT_OUT_Z * ppm), (L_M * ppm, BACK_OUT_Z * ppm))]
    return _paint_lines(rng, texture, segments, line_rgb, LINE_M * ppm * rng.uniform(0.8, 1.4))


# --- Scene pieces ---------------------------------------------------------------------------

def _draw_surroundings(rng, cam, draw):
    """What is visible past the court: the building floor, clutter, and the horizon."""
    ground = _tint(rng, rng.choice([(70, 72, 80), (110, 96, 84), (40, 44, 60), (120, 122, 126), (96, 60, 50)]), 18)
    cam.fill(draw, [(-14, -3, 0), (W_M + 14, -3, 0), (W_M + 14, L_M + 9, 0), (-14, L_M + 9, 0)], ground)
    for _ in range(int(rng.integers(0, 7))):  # posters, doors, benches, other bright or dark shapes
        x, y = rng.uniform(-9, W_M + 9), rng.uniform(-2, L_M + 6)
        if 0 < x < W_M and 0 < y < L_M:
            continue
        w, h, z = rng.uniform(0.3, 3.0), rng.uniform(0.3, 2.5), rng.uniform(0, 2.5)
        color = tuple(int(c) for c in rng.integers(20, 240, 3))
        if rng.random() < 0.5:
            cam.fill(draw, [(x, y, z), (x + w, y, z), (x + w, y, z + h), (x, y, z + h)], color)
        else:
            cam.fill(draw, [(x, y, z), (x, y + w, z), (x, y + w, z + h), (x, y, z + h)], color)


def _draw_court(rng, cam, canvas, textures, offset_x, ceiling_z, see_through):
    """One court's floor, walls, and ceiling. `offset_x` shifts it sideways for a neighbour."""
    eye = cam.eye
    planes = [("floor", (offset_x, 0, 0), (1, 0, 0), (0, 1, 0), (W_M, L_M))]
    planes.append(("front", (offset_x, 0, 0), (1, 0, 0), (0, 0, 1), (W_M, ceiling_z)))
    # A wall seen from outside is treated as glass: it would otherwise hide the floor it encloses.
    if eye[0] > offset_x and "left" not in see_through:
        planes.append(("side", (offset_x, 0, 0), (0, 1, 0), (0, 0, 1), (L_M, ceiling_z)))
    if eye[0] < offset_x + W_M and "right" not in see_through:
        planes.append(("side", (offset_x + W_M, 0, 0), (0, 1, 0), (0, 0, 1), (L_M, ceiling_z)))

    def depth(plane):
        _, origin, u, v, (a, b) = plane
        centre = np.array(origin, float) + np.array(u, float) * a / 2 + np.array(v, float) * b / 2
        return to_cam([centre], cam.R, cam.t)[0][2]

    draw = ImageDraw.Draw(canvas)
    cam.fill(draw, [(offset_x, 0, ceiling_z), (offset_x + W_M, 0, ceiling_z),
                    (offset_x + W_M, L_M, ceiling_z), (offset_x, L_M, ceiling_z)], textures["ceiling"])
    for _ in range(int(rng.integers(0, 7))):  # ceiling lights
        x, y = offset_x + rng.uniform(0.3, W_M - 1.5), rng.uniform(0.3, L_M - 1.5)
        w, h = rng.uniform(0.3, 1.3), rng.uniform(0.2, 1.3)
        z = ceiling_z - 0.02
        cam.fill(draw, [(x, y, z), (x + w, y, z), (x + w, y + h, z), (x, y + h, z)], (250, 250, int(rng.integers(215, 256))))
    for name, origin, u, v, size_m in sorted(planes, key=depth, reverse=True):
        cam.warp(canvas, textures[name], origin, u, v, size_m)


def _draw_floor_gloss(rng, cam, canvas):
    """Reflections of the lights and the front wall in a sealed floor."""
    poly = cam.polygon([(0, 0, 0), (W_M, 0, 0), (W_M, L_M, 0), (0, L_M, 0)])
    if poly is None:
        return
    layer = Image.new("L", canvas.size, 0)
    draw = ImageDraw.Draw(layer)
    for _ in range(int(rng.integers(1, 5))):
        centre = cam.point((rng.uniform(0.5, W_M - 0.5), rng.uniform(0.5, L_M - 0.5), 0))
        if centre is None:
            continue
        rx, ry = rng.uniform(0.04, 0.22) * canvas.size[0], rng.uniform(0.02, 0.12) * canvas.size[1]
        draw.ellipse([centre[0] - rx, centre[1] - ry, centre[0] + rx, centre[1] + ry], fill=int(rng.integers(40, 150)))
    layer = _soft(layer, rng.uniform(8, 30))
    mask = Image.new("L", canvas.size, 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    layer = Image.composite(layer, Image.new("L", canvas.size, 0), mask)
    canvas.paste(Image.new("RGB", canvas.size, (255, 255, 250)), (0, 0), layer)


def _draw_player(rng, cam, draw):
    """A standing or lunging figure: legs, torso, arms, head, and a racquet."""
    x, y = rng.uniform(0.4, W_M - 0.4), rng.uniform(1.5, L_M - 0.4)
    height = rng.uniform(1.5, 1.95)
    feet, head = cam.point((x, y, 0)), cam.point((x, y, height))
    if feet is None or head is None:
        return
    size = abs(feet[1] - head[1])
    if size < 12 or size > cam.size[1] * 1.6:
        return
    shirt = tuple(int(c) for c in rng.integers(10, 256, 3))
    shorts = tuple(int(c) for c in rng.integers(0, 256, 3))
    skin = tuple(int(c) for c in rng.choice([(224, 172, 140), (190, 140, 105), (120, 80, 55), (240, 200, 175)])
                 + rng.integers(-12, 13, 3))
    lean = rng.uniform(-0.25, 0.25) * size
    hip = (feet[0] + lean * 0.4, feet[1] - size * rng.uniform(0.42, 0.5))
    neck = (hip[0] + lean, feet[1] - size * 0.84)
    limb = max(2, int(size * rng.uniform(0.07, 0.11)))
    for side in (-1, 1):  # legs
        foot = (feet[0] + side * size * rng.uniform(0.04, 0.3), feet[1] + rng.uniform(-0.03, 0.03) * size)
        draw.line([hip, foot], fill=skin, width=limb)
        draw.ellipse([foot[0] - limb, foot[1] - limb * 0.6, foot[0] + limb, foot[1] + limb * 0.6],
                     fill=tuple(int(c) for c in rng.integers(0, 256, 3)))
    torso = max(3, int(size * rng.uniform(0.17, 0.25)))
    draw.line([hip, (hip[0], hip[1] - size * 0.1)], fill=shorts, width=torso)
    draw.line([(hip[0], hip[1] - size * 0.08), neck], fill=shirt, width=torso)
    for side in (-1, 1):  # arms
        hand = (neck[0] + side * size * rng.uniform(0.1, 0.4), neck[1] + size * rng.uniform(-0.15, 0.35))
        draw.line([(neck[0] + side * torso * 0.4, neck[1] + limb), hand], fill=skin, width=max(2, limb - 2))
        if side == 1:
            tip = (hand[0] + size * rng.uniform(-0.4, 0.4), hand[1] + size * rng.uniform(-0.4, 0.2))
            draw.line([hand, tip], fill=tuple(int(c) for c in rng.integers(0, 256, 3)), width=max(1, limb // 3))
    radius = size * 0.065
    centre = (neck[0], neck[1] - radius * 1.1)
    draw.ellipse([centre[0] - radius, centre[1] - radius, centre[0] + radius, centre[1] + radius], fill=skin)
    if rng.random() < 0.7:  # hair
        hair = tuple(int(c) for c in rng.integers(10, 120, 3))
        draw.pieslice([centre[0] - radius, centre[1] - radius, centre[0] + radius, centre[1] + radius], 180, 360, fill=hair)


def _draw_back_wall(rng, cam, canvas, line_rgb, wall_rgb):
    """The back wall between the camera and the court: glass with its fittings, or a solid wall."""
    eye = cam.eye
    if eye[1] <= L_M:
        return
    wall = [(0, L_M, 0), (W_M, L_M, 0), (W_M, L_M, BACK_OUT_Z), (0, L_M, BACK_OUT_Z)]
    if eye[2] > BACK_OUT_Z + 0.25 and rng.random() < 0.35:
        # A solid back wall, seen from a balcony above it.
        draw = ImageDraw.Draw(canvas)
        cam.fill(draw, wall, wall_rgb)
        cam.fill(draw, [(-0.3, L_M, BACK_OUT_Z), (W_M + 0.3, L_M, BACK_OUT_Z),
                        (W_M + 0.3, L_M + 0.4, BACK_OUT_Z), (-0.3, L_M + 0.4, BACK_OUT_Z)], _tint(rng, (90, 90, 95), 50))
        return
    if rng.random() < 0.08:
        return  # a camera mounted inside the court
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    glass = _tint(rng, rng.choice([(200, 230, 215), (225, 235, 240), (255, 255, 255)]), 15)
    cam.fill(draw, wall, glass + (int(rng.integers(4, 45)),))
    scale = cam.pixels_per_metre((W_M / 2, L_M, 1.0))
    frame = _tint(rng, rng.choice([(40, 45, 45), (120, 150, 135), (190, 195, 195), (230, 232, 230)]), 20)
    frame_alpha = int(rng.integers(110, 256))
    grey = int(rng.integers(30, 200))
    fitting = _tint(rng, (grey, grey, grey), 8)
    door_half = rng.uniform(0.38, 0.55)
    door_x = W_M / 2 + rng.uniform(-0.6, 0.6)
    joints = [door_x - door_half, door_x + door_half]
    panel = rng.uniform(0.9, 1.9)
    joints += list(np.arange(door_x - door_half - panel, 0.05, -panel))
    joints += list(np.arange(door_x + door_half + panel, W_M - 0.05, panel))
    if rng.random() < 0.6:
        joints += [0.0, W_M]
    fin = rng.uniform(0.0, 0.4) if rng.random() < 0.6 else 0.0
    for x in joints:
        if fin > 0 and abs(x - door_x) > door_half + 0.1:  # glass fins bracing the wall
            cam.fill(draw, [(x, L_M, 0), (x, L_M + fin, 0), (x, L_M + fin, BACK_OUT_Z), (x, L_M, BACK_OUT_Z)],
                     glass + (int(rng.integers(40, 150)),))
            cam.line(draw, (x, L_M + fin, 0), (x, L_M + fin, BACK_OUT_Z), frame + (frame_alpha,), scale * 0.02)
        cam.line(draw, (x, L_M, 0), (x, L_M, BACK_OUT_Z), frame + (frame_alpha,), scale * rng.uniform(0.012, 0.05))
        for z in (0.25, BACK_OUT_Z / 2, BACK_OUT_Z - 0.25):  # patch fittings and hinges
            if rng.random() < 0.6:
                s = rng.uniform(0.025, 0.07)
                cam.fill(draw, [(x - s, L_M, z - s), (x + s, L_M, z - s), (x + s, L_M, z + s), (x - s, L_M, z + s)],
                         fitting + (255,))
    top = line_rgb if rng.random() < 0.5 else frame
    cam.line(draw, (0, L_M, BACK_OUT_Z), (W_M, L_M, BACK_OUT_Z), top + (int(rng.integers(150, 256)),),
             scale * rng.uniform(0.03, 0.09))
    if rng.random() < 0.5:  # door head, lower than the wall on some courts
        z = rng.uniform(1.9, BACK_OUT_Z)
        cam.line(draw, (door_x - door_half, L_M, z), (door_x + door_half, L_M, z), frame + (frame_alpha,), scale * 0.03)
    if rng.random() < 0.8:  # door handle
        hx = door_x + door_half * rng.choice([-0.8, 0.8])
        cam.fill(draw, [(hx - 0.04, L_M, 0.9), (hx + 0.04, L_M, 0.9), (hx + 0.04, L_M, 1.2), (hx - 0.04, L_M, 1.2)],
                 fitting + (255,))
    if rng.random() < 0.5:  # floor channel that holds the glass
        z = rng.uniform(0.03, 0.14)
        cam.fill(draw, [(0, L_M, 0), (W_M, L_M, 0), (W_M, L_M, z), (0, L_M, z)], frame + (int(rng.integers(160, 256)),))
    reflections = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    rdraw = ImageDraw.Draw(reflections)
    for _ in range(int(rng.integers(0, 6))):  # the room behind the camera, reflected in the glass
        x0, y0 = rng.uniform(-0.1, 1.0) * canvas.size[0], rng.uniform(-0.1, 1.0) * canvas.size[1]
        w, h = rng.uniform(0.03, 0.5) * canvas.size[0], rng.uniform(0.03, 0.6) * canvas.size[1]
        color = tuple(int(c) for c in rng.integers(60, 256, 3)) + (int(rng.integers(15, 85)),)
        if rng.random() < 0.5:
            rdraw.rectangle([x0, y0, x0 + w, y0 + h], fill=color)
        else:
            rdraw.ellipse([x0, y0, x0 + w, y0 + h], fill=color)
    reflections = _soft(reflections, rng.uniform(2, 30))
    room = _pick(rng, "scene", 0.4)
    if room is not None:  # a real room, mirrored faintly in the glass
        mirror = Image.fromarray(room[:, ::-1]).resize(canvas.size, Image.BILINEAR).convert("RGBA")
        mirror.putalpha(int(rng.integers(10, 60)))
        reflections = Image.alpha_composite(mirror, reflections)
    canvas.paste(Image.alpha_composite(Image.alpha_composite(canvas.convert("RGBA"), reflections), layer).convert("RGB"))


def _draw_foreground(rng, canvas):
    """Things near the camera: spectators' heads, chair backs, a railing."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    width, height = canvas.size
    for _ in range(int(rng.integers(0, 3))):
        x, w = rng.uniform(0, 1) * width, rng.uniform(0.06, 0.22) * width
        top = rng.uniform(0.72, 0.98) * height
        color = tuple(int(c) for c in rng.integers(5, 120, 3)) + (255,)
        draw.ellipse([x, top, x + w, top + w * rng.uniform(0.9, 1.6)], fill=color)
    if rng.random() < 0.15:
        y = rng.uniform(0.8, 0.97) * height
        draw.rectangle([0, y, width, y + rng.uniform(0.01, 0.05) * height], fill=tuple(int(c) for c in rng.integers(10, 200, 3)) + (255,))


def _light(rng, canvas):
    """Uneven lighting, white balance, and exposure."""
    width, height = canvas.size
    gain = np.linspace(rng.uniform(0.75, 1.1), rng.uniform(0.85, 1.15), height, dtype=np.float32)[:, None]
    gain = np.broadcast_to(gain, (height, width)).copy()
    if rng.random() < 0.35:
        x = (np.arange(width, dtype=np.float32) / width - 0.5) ** 2
        y = (np.arange(height, dtype=np.float32) / height - 0.5) ** 2
        gain *= 1 - np.float32(rng.uniform(0.1, 0.5)) * 2 * (y[:, None] + x[None, :])
    arr = np.asarray(canvas, dtype=np.float32) * gain[..., None] * rng.uniform(0.9, 1.1, 3).astype(np.float32)
    gamma = rng.uniform(0.75, 1.3)
    table = [int(round(255 * (v / 255) ** gamma)) for v in range(256)] * 3
    return _to_image(arr).point(table)


def draw_scene(rng, width, height, K, R, t, eye, floor_rgb, line_rgb, wood):
    """Render the court as the camera sees it. Returns a PIL RGB image (before sensor effects)."""
    cam = Camera(K, R, t, eye, (width, height))
    ceiling_z = rng.uniform(5.0, 7.5)
    wall_rgb = _tint(rng, rng.choice([(236, 236, 232), (228, 228, 228), (240, 236, 222), (214, 222, 228)]), 10)
    side_rgb = wall_rgb if rng.random() < 0.7 else _tint(rng, wall_rgb, 18)
    textures = {
        "floor": floor_texture(rng, floor_rgb, line_rgb, wood),
        "front": front_wall_texture(rng, ceiling_z, wall_rgb, line_rgb),
        "side": side_wall_texture(rng, ceiling_z, side_rgb, line_rgb),
        "ceiling": _tint(rng, rng.choice([(208, 210, 214), (60, 62, 66), (238, 238, 236), (150, 140, 120)]), 14),
    }
    canvas = Image.new("RGB", (width, height), _tint(rng, rng.choice([(30, 32, 38), (120, 120, 124), (200, 200, 196)]), 20))
    backdrop = _pick(rng, "scene", 0.5)
    if backdrop is not None:  # the building around the court
        canvas = Image.fromarray(backdrop).resize((width, height), Image.BILINEAR)
    draw = ImageDraw.Draw(canvas)
    if backdrop is None or rng.random() < 0.5:
        _draw_surroundings(rng, cam, draw)

    gap = W_M + rng.uniform(0.1, 0.5)
    for side in (-1, 1):  # neighbouring courts share a wall with this one
        if rng.random() < 0.45:
            _draw_court(rng, cam, canvas, textures, side * gap, ceiling_z, see_through=())
    # A glass side wall shows the neighbouring court through it.
    see_through = tuple(name for name in ("left", "right") if rng.random() < 0.07)
    _draw_court(rng, cam, canvas, textures, 0.0, ceiling_z, see_through)
    if rng.random() < 0.6:
        _draw_floor_gloss(rng, cam, canvas)

    for _ in range(int(rng.integers(0, 3))):
        _draw_player(rng, cam, draw)
    _draw_back_wall(rng, cam, canvas, line_rgb, wall_rgb)
    _draw_foreground(rng, canvas)
    return _light(rng, canvas)
