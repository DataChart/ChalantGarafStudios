"""Render the Chalant Garaf portrait: a pixel-art giraffe in three-quarter view,
head turned 45 degrees, looking at the camera over a pair of sunglasses.

Usage: python tools/make_portrait.py assets/img
Writes portrait.svg (studio section), icon.svg (ribbon mark and favicon),
sky.png (the page's dithered dusk background) and, in the current directory
with --preview, portrait_preview.png (10x, for eyeballing).
Needs numpy and Pillow.
"""
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

N = 64
GROUND_TOP = 55
SKY = ['#160f2b', '#1d1438', '#261a49', '#33205c', '#46276b',
       '#5e2e75', '#7c3878', '#a04673', '#c95c62', '#ec8250']
SUN = ('#ffd27a', '#ffb25c', '#f08a4b')  # core, rim, scanline gaps
GROUND = ('#2b1840', '#1e1233')          # top edge, below
TREE = '#120a22'

# highlight, base, shadow
TAN = ('#ffe3a6', '#f4bf63', '#cf8f3e')
PATCH = ('#c46f2c', '#9f5422', '#76391a')
LINE = ('#fcebc4', '#f6dca8', '#d9b47a')
MUZZLE = ('#fbead0', '#e9cfa3', '#c4a374')
OUTLINE = '#2b140c'

BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0
ys, xs = np.mgrid[0:N, 0:N]


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def dithered_sky(width, height, horizon):
    out = np.zeros((height, width, 3), dtype=np.uint8)
    band = horizon / (len(SKY) - 1)
    for y in range(height):
        t = min(y, horizon - 0.01) / band
        i = int(t)
        for x in range(width):
            out[y, x] = rgb(SKY[i + 1] if t - i > BAYER[y % 4, x % 4] else SKY[i])
    return out


def ellipse(cx, cy, rx, ry, angle=0):
    a = math.radians(angle)
    dx, dy = xs - cx, ys - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return (u / rx) ** 2 + (v / ry) ** 2 <= 1.0


def poly(*pts):
    m = Image.new('L', (N, N), 0)
    ImageDraw.Draw(m).polygon(pts, fill=1)
    return np.array(m).astype(bool)


def shifted(mask, dy, dx):
    """The mask moved by (dy, dx); the canvas edge extends outward."""
    pad = max(abs(dy), abs(dx))
    p = np.pad(mask, pad, mode='edge')
    return p[pad - dy:pad - dy + N, pad - dx:pad - dx + N]


def edge_of(mask):
    inner = shifted(mask, 1, 0) & shifted(mask, -1, 0) & shifted(mask, 0, 1) & shifted(mask, 0, -1)
    return mask & ~inner


def shade(img, mask, tones, form=None):
    """Light from the upper left: bright on left/top edges, dark on right/bottom ones."""
    form = mask if form is None else form
    img[mask] = rgb(tones[1])
    img[mask & ~(shifted(form, 0, 2) & shifted(form, 2, 0))] = rgb(tones[0])
    img[mask & ~(shifted(form, 0, -2) & shifted(form, -2, 0))] = rgb(tones[2])


def put(img, color, *points):
    for x, y in points:
        img[y, x] = rgb(color)


def sprite(img, x0, y0, rows, colors):
    for y, row in enumerate(rows):
        for x, key in enumerate(row):
            if key != '.':
                img[y0 + y, x0 + x] = rgb(colors[key])


def draw_scene(img):
    for x, y, c in [(5, 5, '#ffffff'), (15, 11, '#cbbdf5'), (57, 6, '#ffffff'), (60, 21, '#cbbdf5'),
                    (47, 3, '#cbbdf5'), (7, 22, '#9d8fd0'), (55, 14, '#9d8fd0'), (12, 31, '#9d8fd0')]:
        put(img, c, (x, y))
    put(img, '#8f7fd0', (4, 5), (6, 5), (5, 4), (5, 6))

    dist = np.hypot(xs - 9, ys - 51)
    img[dist < 8] = rgb(SUN[1])
    img[dist < 6] = rgb(SUN[0])
    img[(dist < 8) & np.isin(ys, (47, 50, 53))] = rgb(SUN[2])

    img[GROUND_TOP:] = rgb(GROUND[1])
    img[GROUND_TOP] = rgb(GROUND[0])
    img[GROUND_TOP - 1, ::3] = rgb(GROUND[0])

    tree = ellipse(60, 44, 7, 2.2) | ((xs == 60) & (ys >= 44) & (ys < GROUND_TOP)) | poly((57, 45), (60, 48), (63, 45))
    img[tree] = rgb(TREE)


def draw_giraffe(img):
    neck = poly((33, 24), (45, 22), (49, 40), (54, 63), (28, 63), (33, 44))
    mane = poly((44, 18), (48, 21), (53, 41), (59, 63), (53, 63), (48, 40)) & ~neck
    skull = ellipse(33, 20, 11.5, 9.5, 12)
    snout = poly((22, 20), (43, 23), (39, 32), (31, 43), (17, 42), (20, 31))
    muzzle = ellipse(22.5, 42, 8.3, 6.2, -12)
    head = skull | snout | muzzle
    near_ear = ellipse(49.5, 14.5, 6.5, 2.7, -24)
    far_ear = ellipse(19.5, 13, 4.2, 1.9, 28)
    ears = near_ear | far_ear
    near_horn = poly((36, 12), (39, 12), (40, 4), (37, 4))
    far_horn = poly((27, 12), (30, 12), (29, 4), (27, 4))
    knobs = ellipse(38.5, 3.5, 2.8, 2) | ellipse(28, 3.5, 2.3, 2)

    # neck: reticulated patches from jittered voronoi seeds
    rng = np.random.default_rng(7)
    seeds = np.array([(gx + rng.uniform(-1.6, 1.6) + (3.5 if row % 2 else 0), gy + rng.uniform(-1.4, 1.4))
                      for row, gy in enumerate(range(20, 72, 7)) for gx in range(22, 66, 7)])
    near = np.sort(np.hypot(xs[..., None] - seeds[:, 0], ys[..., None] - seeds[:, 1]), axis=2)
    seam = near[..., 1] - near[..., 0] < 1.6

    img[mane] = rgb('#6e3416')
    img[mane & (ys % 3 == 0)] = rgb('#8f4a1c')
    shade(img, neck & ~seam, PATCH, neck)
    shade(img, neck & seam, LINE, neck)
    img[neck & shifted(head, 3, 2) & ~head] = rgb(PATCH[2])  # shadow cast by the jaw
    img[edge_of(neck | mane | head) & (neck | mane)] = rgb(OUTLINE)

    for ear, inner in ((far_ear, ellipse(19.5, 13, 2.2, .7, 28)), (near_ear, ellipse(50, 14.6, 4, 1.1, -24))):
        shade(img, ear, TAN)
        img[inner] = rgb('#e39a7a')
        img[edge_of(ear)] = rgb(OUTLINE)

    for horn in (far_horn, near_horn):
        shade(img, horn, ('#a8693a', '#a8693a', '#7a4421'))
        img[edge_of(horn)] = rgb(OUTLINE)
    img[knobs] = rgb('#5a2f1a')
    img[edge_of(knobs)] = rgb(OUTLINE)

    shade(img, head, TAN)
    # the near cheek turns away from the light: this plane is what reads as 45 degrees
    cheek = head & poly((39, 12), (47, 16), (44, 30), (32, 46), (30, 40), (36, 30))
    img[cheek] = rgb(TAN[2])
    img[head & poly((25, 24), (29, 24), (25, 37), (21, 37))] = rgb(TAN[0])
    muzzle_area = muzzle & (ys >= 37)
    shade(img, muzzle_area, MUZZLE, head)
    img[edge_of(head)] = rgb(OUTLINE)

    put(img, '#b8692a', (31, 13), (32, 13), (32, 14), (35, 15), (28, 14), (34, 12), (41, 26), (41, 27), (40, 27))
    put(img, '#5a2c14', (17, 40), (17, 41), (18, 40), (24, 40), (25, 40), (25, 41))
    put(img, '#8a5a34', *[(x, 45) for x in range(18, 26)], (26, 44), (27, 44), (28, 43))  # half smile

    # heavy-lidded eyes, pupils centred on the viewer
    eye = {'o': OUTLINE, 'l': '#b8692a', 'w': '#fff6e0', 'p': '#1a0b06', 'h': '#ffffff'}
    sprite(img, 33, 17, ['.lllllll.',
                         'ooooooooo',
                         'owwpppwwo',
                         'owwphpwwo',
                         'owwpppwwo',
                         '.ooooooo.'], eye)
    sprite(img, 22, 17, ['.lllll.',
                         'ooooooo',
                         'owpppwo',
                         'owphpwo',
                         'owpppwo',
                         '.ooooo.'], eye)


def draw_sunglasses(img):
    """Slid down the snout, so the eyes clear the top of the frame."""
    glass = {'f': '#0d0716', 'e': '#8f7fd0', 'g': '#33205c', 'd': '#1d1438', 'r': '#c95c62', 's': '#ec8250', 'h': '#ffe3a6'}
    for x in range(41, 48):  # temple arm, running back to the near ear
        y = round(27 - (x - 41) * 1.1)
        put(img, '#0d0716', (x, y), (x, y + 1))
    sprite(img, 30, 26, ['eeeeeeeeeeee.',
                         'fffffffffffff',
                         'fghhgggggggdf',
                         'fhhgggggggddf',
                         'fhggggggggddf',
                         'fgggggggrrddf',
                         '.fggrrrrssdf.',
                         '..fssssssdf..',
                         '...fffffff...'], glass)
    sprite(img, 16, 26, ['.eeeeeeeee',
                         'ffffffffff',
                         'fghhggggdf',
                         'fhhggggddf',
                         'fhgggggddf',
                         'fgggggrrdf',
                         '.fgrrrsdf.',
                         '..fsssdf..',
                         '...ffff...'], glass)
    put(img, '#8f7fd0', *[(x, 27) for x in range(26, 30)])
    put(img, '#0d0716', *[(x, 28) for x in range(26, 30)])


def to_svg(img, title=None):
    """Horizontal run-length rects, one path per colour."""
    h, w = img.shape[:2]
    runs = {}
    for y in range(h):
        x = 0
        while x < w:
            c, x0 = tuple(img[y, x]), x
            while x < w and tuple(img[y, x]) == c:
                x += 1
            runs.setdefault(c, []).append(f'M{x0} {y}h{x - x0}v1h-{x - x0}z')
    label = f' role="img" aria-labelledby="t"><title id="t">{title}</title>' if title else '>'
    paths = [f'<path fill="#{r:02x}{g:02x}{b:02x}" d="{"".join(d)}"/>' for (r, g, b), d in runs.items()]
    return '\n'.join([f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w * 8}" '
                      f'height="{h * 8}" shape-rendering="crispEdges"{label}', *paths, '</svg>']) + '\n'


def main():
    args = [a for a in sys.argv[1:] if a != '--preview']
    if len(args) != 1:
        sys.exit(__doc__)
    out = Path(args[0])

    img = dithered_sky(N, N, GROUND_TOP)
    draw_scene(img)
    draw_giraffe(img)
    draw_sunglasses(img)

    (out / 'portrait.svg').write_text(to_svg(img, 'Pixel-art giraffe looking at you over a pair of sunglasses'))
    (out / 'icon.svg').write_text(to_svg(img[1:49, 8:56]))
    Image.fromarray(dithered_sky(4, 180, 180)).save(out / 'sky.png', optimize=True)
    if '--preview' in sys.argv:
        Image.fromarray(img).resize((N * 10, N * 10), Image.NEAREST).save('portrait_preview.png')


if __name__ == '__main__':
    main()
