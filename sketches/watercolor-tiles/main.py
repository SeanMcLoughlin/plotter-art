"""
Watercolor tiles.

A tiled field (diamonds, scales, herringbone, ...) washed with a gradient
from a cool pair of pens to a warm pair (blue-green to red-yellow by
default), the whole thing fading out into the paper.
The point is to borrow watercolor's behavior with nothing but hatching
from four pens:

  * optical mixing -- the two pens of a pair are never mixed inks; they
                      are two hatch layers that sit side by side (each pen
                      at its own angle), or share one set of lines with
                      each line switching pen as the mix changes
  * bleeding       -- the gradient is warped by a smooth noise field, and
                      each tile either takes one flat color (wet-on-dry)
                      or lets the color drift across it (wet-in-wet,
                      `bleed`). Lines break where their density threshold
                      is crossed, which frays color edges
  * pooling        -- pigment collects at the rim of a drying wash; drawn
                      as inset rings along each tile's edge
  * granulation    -- fine noise breaks lines in thin areas, like dry
                      brush on cold-press paper
  * fade           -- an ink mask (radial, linear or vignette) with a
                      ragged edge thins the hatching; tiles near the edge
                      shrink into islands and drop out

Layers (plot in this order, light to dark):
  1  warm color 1 (default yellow)
  2  warm color 2 (default red)
  3  cool color 1 (default green)
  4  cool color 2 (default blue)
  5  outline (optional)

Run with:  uv run vsk run main.py
"""

import math

import numpy as np
import shapely
import vpype as vp
import vsketch
from contourpy import contour_generator
from shapely import affinity
from shapely.geometry import MultiPoint, Point, Polygon, box

PAGE_SIZES = ["9inx12in", "5.5inx8.5in", "a4", "a3", "letter", "11inx14in"]
TILINGS = [
    "diamond",
    "square",
    "hex",
    "triangle",
    "brick",
    "herringbone",
    "basketweave",
    "scales",
    "voronoi",
]
WARM_1, WARM_2, COOL_1, COOL_2, OUTLINE = 1, 2, 3, 4, 5
WASH = np.array([WARM_1, WARM_2, COOL_1, COOL_2])
# "cross" layering: hatch angle offset per pen. Pens that share a tile
# most often (the two cool pens, the two warm pens) sit 60 degrees apart.
PEN_ANGLE = np.array([90.0, 30.0, 60.0, 0.0])
GOLDEN = 0.6180339887498949
MIN_RUN = 2.5  # mm; shorter pen switches along a line get folded away
STEP = 0.3  # mm between samples along a stroke
FIELD_RES = 0.5  # mm per cell of the precomputed noise fields

# Params each seed nudges, as (name, spread at variation 1, relative).
# Relative spreads scale the value; the others add to it. Tiling type and
# size, hatch density and pens are never nudged.
VARIATION = [
    ("tiling_angle", 15.0, False),
    ("gradient_angle", 45.0, False),
    ("gradient_center", 0.15, False),
    ("gradient_width", 0.2, False),
    ("cool_mix", 0.2, False),
    ("warm_mix", 0.2, False),
    ("mix_variation", 0.15, False),
    ("mix_scale", 0.4, True),
    ("bleed", 0.25, False),
    ("bleed_warp", 0.5, True),
    ("bleed_scale", 0.4, True),
    ("tile_jitter", 0.03, False),
    ("value_jitter", 0.1, False),
    ("fade_angle", 40.0, False),
    ("fade_cx", 0.15, False),
    ("fade_cy", 0.15, False),
    ("fade_inner", 0.1, False),
    ("fade_outer", 0.1, False),
    ("fade_ragged", 0.08, False),
    ("ragged_scale", 0.4, True),
    ("dissolve", 0.15, False),
    ("fade_shrink", 0.15, False),
    ("hatch_angle", 25.0, False),
    ("angle_jitter", 4.0, False),
    ("settle", 0.2, False),
    ("gravity_angle", 25.0, False),
    ("pool_side", 0.2, False),
    ("granulation", 0.1, False),
    ("fray", 0.1, False),
]

# Columns of the field stack.
F_T, F_COOL, F_WARM, F_FADE, F_GRAN, F_FRAY, F_WOBX, F_WOBY = range(8)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def _vdc(k: np.ndarray) -> np.ndarray:
    """Base-2 van der Corput: an ordered-dither threshold per line index, so
    density 1/2 keeps every other line, 1/4 every fourth, and so on."""
    k = np.asarray(k, dtype=np.int64) % 65536
    out = np.zeros(k.shape)
    f = 0.5
    for _ in range(16):
        out += (k & 1) * f
        k = k >> 1
        f /= 2
    return out


def _runs(mask: np.ndarray, min_len: int = 2) -> list[tuple[int, int]]:
    """(start, stop) index pairs of the True runs in a 1D mask."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    starts = np.flatnonzero(d == 1)
    stops = np.flatnonzero(d == -1)
    return [(a, b) for a, b in zip(starts, stops) if b - a >= min_len]


def _despeckle(lab: np.ndarray, min_len: int) -> np.ndarray:
    """Fold runs of a label shorter than min_len into the run before them,
    so a line doesn't flicker between pens."""
    change = np.flatnonzero(lab[1:] != lab[:-1]) + 1
    if len(change) == 0:
        return lab
    lab = lab.copy()
    for a, b in zip(np.r_[0, change], np.r_[change, len(lab)]):
        if b - a < min_len:
            lab[a:b] = lab[a - 1] if a > 0 else lab[b] if b < len(lab) else lab[a]
    return lab


class Noise:
    """Smooth random field in about [-1, 1]: a few octaves of random plane
    waves. Cheap to evaluate on a grid, no extra dependencies."""

    def __init__(self, rng: np.random.Generator, scale: float, octaves: int = 3, waves: int = 8):
        k, ph, amp = [], [], []
        for o in range(octaves):
            ang = rng.uniform(0, 2 * math.pi, waves)
            mag = 2 * math.pi / (scale / 2**o) * rng.uniform(0.6, 1.4, waves)
            k.append(np.column_stack([np.cos(ang), np.sin(ang)]) * mag[:, None])
            ph.append(rng.uniform(0, 2 * math.pi, waves))
            amp.append(np.full(waves, 0.5**o))
        self.k = np.vstack(k)
        self.ph = np.concatenate(ph)
        self.amp = np.concatenate(amp)
        self.norm = 1 / math.sqrt((self.amp**2).sum() / 2)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        out = np.empty(len(p))
        for i in range(0, len(p), 100_000):
            c = p[i : i + 100_000]
            out[i : i + 100_000] = np.sin(c @ self.k.T + self.ph) @ self.amp
        return np.tanh(0.6 * out * self.norm)


# ----------------------------------------------------------------------
# Tilings. Each returns [(polygon, angle in degrees)] around the origin,
# covering radius R. `angle` is the tile's long axis, for hatch_align=tile.
# ----------------------------------------------------------------------


def _span(R: float, step: float) -> range:
    n = int(R / step) + 2
    return range(-n, n + 1)


def _diamond(R, s, aspect, rng):
    w, h = s, s * aspect
    out = []
    for j in _span(R, h / 2):
        for i in _span(R, w):
            cx, cy = i * w + (j % 2) * w / 2, j * h / 2
            out.append(
                (Polygon([(cx - w / 2, cy), (cx, cy - h / 2), (cx + w / 2, cy), (cx, cy + h / 2)]), 90.0)
            )
    return out


def _square(R, s, aspect, rng):
    w, h = s * aspect, s
    return [(box(i * w, j * h, (i + 1) * w, (j + 1) * h), 0.0) for j in _span(R, h) for i in _span(R, w)]


def _hex(R, s, aspect, rng):
    r = s / 2
    dx, dy = math.sqrt(3) * r, 1.5 * r
    ang = np.radians(np.arange(6) * 60 + 30)
    ring = np.column_stack([np.cos(ang), np.sin(ang)]) * r
    out = []
    for j in _span(R, dy):
        for i in _span(R, dx):
            c = np.array([i * dx + (j % 2) * dx / 2, j * dy])
            out.append((Polygon(ring + c), 90.0))
    return out


def _triangle(R, s, aspect, rng):
    h = s * math.sqrt(3) / 2
    out = []
    for j in _span(R, h):
        y0 = j * h
        for k in _span(R, s / 2):
            left = k * s / 2
            if (k + j) % 2 == 0:
                pts = [(left, y0), (left + s, y0), (left + s / 2, y0 + h)]
            else:
                pts = [(left, y0 + h), (left + s, y0 + h), (left + s / 2, y0)]
            out.append((Polygon(pts), 0.0))
    return out


def _brick(R, s, aspect, rng):
    L = s * aspect
    out = []
    for j in _span(R, s):
        off = (j % 2) * L / 2
        for i in _span(R, L):
            out.append((box(i * L + off, j * s, (i + 1) * L + off, (j + 1) * s), 0.0))
    return out


def _herringbone(R, s, aspect, rng):
    W, L = s, s * max(aspect, 1.5)
    out = []
    # One zigzag strip is H_j, V_j for j along (W, W); strips repeat by (L, -L).
    for n in _span(R * 1.5, L):
        for j in _span(R * 1.5, W):
            ox, oy = j * W + n * L, j * W - n * L
            if math.hypot(ox, oy) > R + 2 * L:
                continue
            out.append((box(ox, oy, ox + L, oy + W), 0.0))
            out.append((box(ox, oy + W, ox + W, oy + W + L), 90.0))
    # Turn so the zigzag runs horizontally, the classic floor look.
    return [(affinity.rotate(p, -45, origin=(0, 0)), a - 45) for p, a in out]


def _basketweave(R, s, aspect, rng):
    n = max(2, round(aspect))
    B = n * s
    out = []
    for bj in _span(R, B):
        for bi in _span(R, B):
            x0, y0 = bi * B, bj * B
            for k in range(n):
                if (bi + bj) % 2 == 0:
                    out.append((box(x0, y0 + k * s, x0 + B, y0 + (k + 1) * s), 0.0))
                else:
                    out.append((box(x0 + k * s, y0, x0 + (k + 1) * s, y0 + B), 90.0))
    return out


def _scales(R, s, aspect, rng):
    r = s / 2
    rows = list(_span(R, r))
    cols = list(_span(R, s))
    disks = {
        (i, j): Point(i * s + (j % 2) * r, j * r).buffer(r, quad_segs=16) for j in rows for i in cols
    }
    out = []
    # Lower rows (larger y, further down the page) lie on top.
    for (i, j), d in disks.items():
        cover = [
            disks[(i + di, j + dj)]
            for dj in (1, 2)
            for di in (-1, 0, 1)
            if (i + di, j + dj) in disks
        ]
        if cover:
            d = d.difference(shapely.union_all(cover))
        if not d.is_empty:
            out.append((d, 90.0))
    return out


def _voronoi(R, s, aspect, rng):
    pts = [
        (i * s + rng.uniform(-0.45, 0.45) * s, j * s + rng.uniform(-0.45, 0.45) * s)
        for j in _span(R, s)
        for i in _span(R, s)
    ]
    cells = shapely.get_parts(shapely.voronoi_polygons(MultiPoint(pts)))
    out = []
    for c in cells:
        with np.errstate(all="ignore"):
            rect = np.asarray(shapely.oriented_envelope(c).exterior.coords)
        e = np.diff(rect[:3], axis=0)
        long = e[np.argmax(np.hypot(e[:, 0], e[:, 1]))]
        out.append((c, math.degrees(math.atan2(long[1], long[0]))))
    return out


TILE_FUNCS = {
    "diamond": _diamond,
    "square": _square,
    "hex": _hex,
    "triangle": _triangle,
    "brick": _brick,
    "herringbone": _herringbone,
    "basketweave": _basketweave,
    "scales": _scales,
    "voronoi": _voronoi,
}


class Tile:
    def __init__(self, poly, angle, rng, sketch):
        self.poly = poly
        self.angle = angle
        c = np.array(poly.representative_point().coords)
        self.center = c[0]
        f = sketch._fields(c)[0]
        self.t, self.cool, self.warm, self.fade = f[F_T], f[F_COOL], f[F_WARM], f[F_FADE]
        # Per-tile character: each tile is its own wash.
        self.dt = rng.normal(0, sketch.tile_jitter)
        self.ink = 1 - sketch.value_jitter * rng.uniform()
        self.dangle = rng.uniform(-1, 1) * sketch.angle_jitter
        self.phase = rng.uniform(0, 1, 6)
        self.g0, self.g1 = self.center @ sketch.gravity - 1, self.center @ sketch.gravity + 1
        self.drop_u = rng.uniform()


class WatercolorTilesSketch(vsketch.SketchClass):
    # --- Page -------------------------------------------------------------
    page_size = vsketch.Param("9inx12in", choices=PAGE_SIZES)
    landscape = vsketch.Param(False)
    margin = vsketch.Param(15.0, min_value=0.0, max_value=60.0, step=1.0)
    # How far each seed (vsketch's Seed box / Randomize) nudges the color,
    # fade and wash params around their set values, 0..1. At 0 the params
    # are used exactly and the seed only reshuffles noise and tiles.
    variation = vsketch.Param(0.5, min_value=0.0, max_value=1.0, step=0.05)

    # --- Tiling -----------------------------------------------------------
    tiling = vsketch.Param("diamond", choices=TILINGS)
    tile_size = vsketch.Param(12.0, min_value=2.0, max_value=60.0, step=0.5)
    # Long side / short side (diamond, square, brick, herringbone; rounded
    # to the plank count for basketweave).
    tile_aspect = vsketch.Param(1.6, min_value=1.0, max_value=5.0, step=0.1)
    tiling_angle = vsketch.Param(0.0, min_value=-180.0, max_value=180.0, step=5.0)
    # "whole": keep tiles whose centre is inside the margin. "clip": cut to it.
    edge_mode = vsketch.Param("whole", choices=["whole", "clip"])
    # White paper left between tiles, mm. Halved under "line and wash",
    # where the ink line does the separating.
    gap = vsketch.Param(1.0, min_value=0.0, max_value=6.0, step=0.1)
    # Rounds tile corners, mm.
    soften = vsketch.Param(0.6, min_value=0.0, max_value=5.0, step=0.1)
    # Hand-drawn wobble of tile edges, mm.
    wobble = vsketch.Param(0.4, min_value=0.0, max_value=4.0, step=0.1)
    # "line and wash" only: each tile's wash is laid slightly off its true
    # place, mm, so it crosses the ink line on one side and pulls away on
    # the other.
    wash_offset = vsketch.Param(0.6, min_value=0.0, max_value=4.0, step=0.05)

    # --- Color ------------------------------------------------------------
    # Direction the wash runs from the cool pens to the warm pens.
    gradient_angle = vsketch.Param(-60.0, min_value=-180.0, max_value=180.0, step=5.0)
    gradient_center = vsketch.Param(0.5, min_value=0.0, max_value=1.0, step=0.01)
    # Width of the cool-to-warm transition, as a fraction of the drawing.
    gradient_width = vsketch.Param(0.5, min_value=0.0, max_value=1.5, step=0.01)
    # Share of color 1 (vs color 2) in the cool mix and in the warm mix.
    cool_mix = vsketch.Param(0.45, min_value=0.0, max_value=1.0, step=0.01)
    warm_mix = vsketch.Param(0.5, min_value=0.0, max_value=1.0, step=0.01)
    # How much the two mixes wander over the page, and how fast.
    mix_variation = vsketch.Param(0.5, min_value=0.0, max_value=1.0, step=0.01)
    mix_scale = vsketch.Param(70.0, min_value=5.0, max_value=300.0, step=5.0)

    # --- Bleed ------------------------------------------------------------
    # 0: each tile is one flat color (wet-on-dry). 1: color flows across
    # tiles as a continuous field (wet-in-wet).
    bleed = vsketch.Param(0.6, min_value=0.0, max_value=1.0, step=0.05)
    # Noise warp of the gradient, mm, and its feature size.
    bleed_warp = vsketch.Param(20.0, min_value=0.0, max_value=100.0, step=1.0)
    bleed_scale = vsketch.Param(60.0, min_value=5.0, max_value=300.0, step=5.0)
    # Random shift of each tile along the gradient (fraction of the page).
    tile_jitter = vsketch.Param(0.05, min_value=0.0, max_value=0.5, step=0.01)
    # Random lightening of each tile's wash.
    value_jitter = vsketch.Param(0.25, min_value=0.0, max_value=1.0, step=0.05)

    # --- Fade -------------------------------------------------------------
    fade_shape = vsketch.Param("radial", choices=["radial", "linear", "vignette", "none"])
    fade_angle = vsketch.Param(90.0, min_value=-180.0, max_value=180.0, step=5.0)
    fade_cx = vsketch.Param(0.45, min_value=0.0, max_value=1.0, step=0.01)
    fade_cy = vsketch.Param(0.4, min_value=0.0, max_value=1.0, step=0.01)
    # Fade runs from full ink at `fade_inner` to paper at `fade_outer`
    # (0 = centre / start, 1 = corner / end).
    fade_inner = vsketch.Param(0.35, min_value=0.0, max_value=1.5, step=0.01)
    fade_outer = vsketch.Param(0.95, min_value=0.0, max_value=1.5, step=0.01)
    fade_ragged = vsketch.Param(0.15, min_value=0.0, max_value=0.6, step=0.01)
    ragged_scale = vsketch.Param(45.0, min_value=5.0, max_value=300.0, step=5.0)
    # Chance a tile drops out entirely as the fade thins.
    dissolve = vsketch.Param(0.7, min_value=0.0, max_value=1.0, step=0.05)
    # Tiles shrink toward their centre as the fade thins.
    fade_shrink = vsketch.Param(0.35, min_value=0.0, max_value=1.0, step=0.05)

    # --- Hatching ---------------------------------------------------------
    # "dither": straight lines, density by dropping lines (ordered dither).
    # "flow":   lines spread apart where ink thins, so they bend and fan.
    hatch_style = vsketch.Param("flow", choices=["dither", "flow"])
    # "cross":      each pen hatches at its own angle, overlapping.
    # "interleave": one set of lines; each line switches pen with the mix.
    layering = vsketch.Param("interleave", choices=["cross", "interleave"])
    # "page": one angle everywhere. "tile": follows each tile's long axis.
    hatch_align = vsketch.Param("page", choices=["page", "tile"])
    hatch_angle = vsketch.Param(45.0, min_value=-90.0, max_value=90.0, step=5.0)
    angle_jitter = vsketch.Param(8.0, min_value=0.0, max_value=90.0, step=1.0)
    # Line spacing at full density, mm.
    spacing = vsketch.Param(0.6, min_value=0.2, max_value=5.0, step=0.05)
    # Overall ink load (1 = every line drawn at the dark end).
    ink = vsketch.Param(1.0, min_value=0.05, max_value=1.0, step=0.05)
    granulation = vsketch.Param(0.2, min_value=0.0, max_value=1.0, step=0.05)
    # "cross": scales the angle between pens (1 = 30/60/90 degree offsets).
    cross_spread = vsketch.Param(1.0, min_value=0.0, max_value=2.0, step=0.05)
    # Pigment settles toward the downhill edge of each tile while it dries:
    # 0 = even wash, 1 = uphill edge left bare. Gravity points down the page
    # at 90 degrees.
    settle = vsketch.Param(0.6, min_value=0.0, max_value=1.0, step=0.05)
    gravity_angle = vsketch.Param(90.0, min_value=-180.0, max_value=180.0, step=5.0)
    # How raggedly lines switch pen where colors meet (interleave, rings).
    fray = vsketch.Param(0.3, min_value=0.0, max_value=1.0, step=0.05)

    # --- Edges ------------------------------------------------------------
    # Pigment pooling at the rim of each tile: inset rings in the wash pens.
    edge_rings = vsketch.Param(1, min_value=0, max_value=6)
    edge_spacing = vsketch.Param(0.5, min_value=0.2, max_value=3.0, step=0.05)
    edge_strength = vsketch.Param(1.0, min_value=0.0, max_value=2.0, step=0.05)
    # 0: rings all round. 1: rings only on the downhill side of the tile.
    pool_side = vsketch.Param(0.6, min_value=0.0, max_value=1.0, step=0.05)
    # Ink outlines in a fifth pen.
    # "line and wash": one crisp line along the true tile edges (each shared
    #                  edge drawn once), with the loose washes floating inside.
    # "traced":        each tile's painted shape outlined (stained glass).
    outline = vsketch.Param("none", choices=["none", "line and wash", "traced"])
    # Ink is drawn only where the wash is at least this strong (0..1), so it
    # holds the core and breaks up before the colour does.
    outline_fade = vsketch.Param(0.6, min_value=0.0, max_value=1.0, step=0.05)

    # --- Pens -------------------------------------------------------------
    # Preview color of each pen layer (the plot uses whatever pen you load).
    # The wash runs from the cool pair to the warm pair.
    warm_color_1 = vsketch.Param("#e9b824")
    warm_color_2 = vsketch.Param("#d24a2c")
    cool_color_1 = vsketch.Param("#2f9a6c")
    cool_color_2 = vsketch.Param("#2b5fb4")
    outline_color = vsketch.Param("#222222")
    # Ink density multiplier per pen, e.g. to boost a pale ink.
    warm_gain_1 = vsketch.Param(1.0, min_value=0.0, max_value=2.0, step=0.05)
    warm_gain_2 = vsketch.Param(1.0, min_value=0.0, max_value=2.0, step=0.05)
    cool_gain_1 = vsketch.Param(1.0, min_value=0.0, max_value=2.0, step=0.05)
    cool_gain_2 = vsketch.Param(1.0, min_value=0.0, max_value=2.0, step=0.05)
    pen_width = vsketch.Param(0.35, min_value=0.1, max_value=2.0, step=0.05)
    outline_width = vsketch.Param(0.2, min_value=0.05, max_value=2.0, step=0.05)
    # "line and wash": each tile edge is its own hand stroke. It bows by
    # about `line_wobble` mm and runs past (or stops short of) the corners
    # by up to `line_overshoot` mm.
    line_wobble = vsketch.Param(0.3, min_value=0.0, max_value=3.0, step=0.05)
    line_overshoot = vsketch.Param(0.8, min_value=0.0, max_value=4.0, step=0.1)

    # ------------------------------------------------------------------

    def draw(self, vsk: vsketch.Vsketch) -> None:
        vsk.size(self.page_size, landscape=self.landscape, center=False)
        vsk.scale("mm")
        self.seed = np.random.randint(2**31 - 1)
        # Colors and pen widths only affect the preview, so changing them
        # (e.g. dragging in the color picker) reuses the last strokes.
        key = (self.seed, *(
            (k, v) for k, v in sorted(self.param_set.items())
            if "_color" not in k and k not in ("pen_width", "outline_width")
        ))
        cached_key, strokes = WatercolorTilesSketch._stroke_cache
        if cached_key == key:
            self.strokes = strokes
        else:
            self._compute(vsk)
            WatercolorTilesSketch._stroke_cache = (key, self.strokes)

        # Straight into the document (in px): much faster than vsk.polygon
        # for thousands of short strokes.
        px = 96 / 25.4
        for layer, lines in self.strokes.items():
            width = self.outline_width if layer == OUTLINE else self.pen_width
            vsk.penWidth(f"{width}mm", layer)
            if lines:
                lc = vp.LineCollection([(p[:, 0] + 1j * p[:, 1]) * px for p in lines])
                vsk.document.add(lc, layer)

        # Set colors here rather than in finalize(): the `vsk run` viewer
        # only runs finalize() on save, but it does honor layer metadata.
        colors = {
            WARM_1: self.warm_color_1,
            WARM_2: self.warm_color_2,
            COOL_1: self.cool_color_1,
            COOL_2: self.cool_color_2,
            OUTLINE: self.outline_color,
        }
        for lid, layer in vsk.document.layers.items():
            if lid in colors:
                layer.set_property(vp.METADATA_FIELD_COLOR, vp.Color(colors[lid]))

    _stroke_cache: tuple = (None, None)

    def _compute(self, vsk: vsketch.Vsketch) -> None:
        """All the geometry: fills self.strokes."""
        self._vary()
        rng = np.random.default_rng([self.seed, 0])
        self.page_w, self.page_h = self._page_mm(vsk)
        m = self.margin
        self.area = box(m, m, self.page_w - m, self.page_h - m)

        self._build_fields()
        ga = math.radians(self.gravity_angle)
        self.gravity = np.array([math.cos(ga), math.sin(ga)])
        self.gains = np.array([self.warm_gain_1, self.warm_gain_2, self.cool_gain_1, self.cool_gain_2])
        self.strokes: dict[int, list[np.ndarray]] = {l: [] for l in (*WASH, OUTLINE)}

        off_rng = np.random.default_rng([self.seed, 4])
        for poly, angle in self._tiles():
            tile = Tile(poly, angle, rng, self)
            a, r = off_rng.uniform(0, 2 * math.pi), off_rng.uniform(0.3, 1.0)
            tile.offset = self.wash_offset * r * np.array([math.cos(a), math.sin(a)])
            self._paint(tile)
        if self.outline == "line and wash":
            self._line_work()

    def _vary(self) -> None:
        """Nudge the VARIATION params by a seeded amount. Setting them on the
        instance shadows the class Params for this draw only."""
        rng = np.random.default_rng([self.seed, 2])
        params = self.get_params()
        for name, spread, relative in VARIATION:
            d = rng.uniform(-1, 1) * spread * self.variation
            v = getattr(self, name)
            v = v * (1 + d) if relative else v + d
            p = params[name]
            setattr(self, name, float(np.clip(v, p.min, p.max)))

    def finalize(self, vsk: vsketch.Vsketch) -> None:
        vsk.vpype("linemerge linesimplify reloop linesort")

    # ------------------------------------------------------------------
    # Fields: every smooth quantity is sampled once on a grid over the
    # page and bilinearly interpolated after that.
    # ------------------------------------------------------------------

    # Noise grids are the slow part, and most params don't touch them, so
    # they are kept between redraws while the seed and page stay the same.
    #
    # The viewer runs a new draw() on every param change without waiting for
    # the last one, so several can run at once in different threads. Each
    # cache entry is built locally and published with a single assignment,
    # so a draw never sees one half-written.
    _noise_cache: dict = {"page": None}
    _paper_cache: dict = {"page": None}

    def _noise(self, i: int, scale: float, paper: bool = False, **kw) -> np.ndarray:
        """Noise field number i (its own random stream) on the page grid.
        `paper` fields are the texture of the paper itself: the same for
        every seed, so a new seed doesn't rebuild them."""
        seed = 0 if paper else self.seed
        slot = "_paper_cache" if paper else "_noise_cache"
        page = (seed, self.nx, self.ny)
        cache = getattr(WatercolorTilesSketch, slot)
        if cache["page"] != page:
            cache = {"page": page}
            setattr(WatercolorTilesSketch, slot, cache)
        key = (i, scale, tuple(sorted(kw.items())))
        field = cache.get(key)
        if field is None:
            rng = np.random.default_rng([seed, 100 + i])
            field = cache[key] = self._sample_noise(Noise(rng, scale, **kw), scale)
        return field

    def _sample_noise(self, noise: Noise, scale: float) -> np.ndarray:
        """Evaluate noise on the page grid. Smooth (large-scale) noise is
        evaluated on a coarser grid, ~16 samples per feature, and upsampled,
        which is most of the cost saved on a new seed."""
        step = max(1, min(int(scale / 16 / FIELD_RES), 8))
        if step == 1:
            return noise(self.grid)
        # Coarse nodes sit on every step-th fine node and cover the page.
        cy = np.arange(0, self.ny + step, step)
        cx = np.arange(0, self.nx + step, step)
        CX, CY = np.meshgrid(cx * FIELD_RES, cy * FIELD_RES)
        coarse = noise(np.column_stack([CX.ravel(), CY.ravel()])).reshape(len(cy), len(cx))
        # Separable linear upsample to the fine grid.
        fy, fx = np.arange(self.ny) / step, np.arange(self.nx) / step
        iy, ix = fy.astype(np.int64), fx.astype(np.int64)
        ty, tx = (fy - iy)[:, None], (fx - ix)[None, :]
        rows = coarse[iy] * (1 - ty) + coarse[iy + 1] * ty
        return (rows[:, ix] * (1 - tx) + rows[:, ix + 1] * tx).ravel()

    def _build_fields(self) -> None:
        res = FIELD_RES
        nx, ny = self.nx, self.ny = int(self.page_w / res) + 2, int(self.page_h / res) + 2
        xs, ys = np.arange(nx) * res, np.arange(ny) * res
        X, Y = np.meshgrid(xs, ys)
        P = self.grid = np.column_stack([X.ravel(), Y.ravel()])
        x0, y0, x1, y1 = self.area.bounds
        w, h = x1 - x0, y1 - y0

        # Gradient coordinate, warped so the cool/warm boundary meanders.
        a = math.radians(self.gradient_angle)
        g = np.array([math.cos(a), math.sin(a)])
        corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) @ g
        warp = np.column_stack([self._noise(0, self.bleed_scale), self._noise(1, self.bleed_scale)])
        t = ((P + self.bleed_warp * warp) @ g - corners.min()) / np.ptp(corners)

        cool = self.cool_mix + self.mix_variation * self._noise(2, self.mix_scale)
        warm = self.warm_mix + self.mix_variation * self._noise(3, self.mix_scale)

        # Fade: r ~ 0 at the heart of the wash, ~1 at its far edge.
        if self.fade_shape == "radial":
            c = np.array([x0 + self.fade_cx * w, y0 + self.fade_cy * h])
            r = np.hypot(*(P - c).T) / (0.5 * math.hypot(w, h))
        elif self.fade_shape == "linear":
            fa = math.radians(self.fade_angle)
            fd = np.array([math.cos(fa), math.sin(fa)])
            fc = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) @ fd
            r = (P @ fd - fc.min()) / np.ptp(fc)
        elif self.fade_shape == "vignette":
            e = np.minimum.reduce([P[:, 0] - x0, x1 - P[:, 0], P[:, 1] - y0, y1 - P[:, 1]])
            r = 1 - np.clip(e, 0, None) / (0.5 * min(w, h))
        else:
            r = np.zeros(len(P))
        if self.fade_shape != "none":
            r = r + self.fade_ragged * self._noise(4, self.ragged_scale)
            fade = 1 - _smoothstep(self.fade_inner, self.fade_outer, r)
        else:
            fade = np.ones(len(P))

        # Granulation follows the paper's grain, which doesn't change with the seed.
        gran = self._noise(5, 3.0, paper=True, octaves=2, waves=10)
        fray = self._noise(6, 15.0)
        wob_x = self._noise(7, self.tile_size * 1.5)
        wob_y = self._noise(8, self.tile_size * 1.5)

        stack = [t, np.clip(cool, 0, 1), np.clip(warm, 0, 1), fade, gran, fray, wob_x, wob_y]
        self.field = np.stack(stack, axis=-1).reshape(ny, nx, len(stack)).astype(np.float32)

    def _fields(self, p: np.ndarray) -> np.ndarray:
        """Bilinear sample of all fields at points p (N, 2) -> (N, F)."""
        ny, nx, _ = self.field.shape
        fx = np.clip(p[:, 0] / FIELD_RES, 0, nx - 1.001)
        fy = np.clip(p[:, 1] / FIELD_RES, 0, ny - 1.001)
        ix, iy = fx.astype(np.int64), fy.astype(np.int64)
        tx, ty = (fx - ix)[:, None], (fy - iy)[:, None]
        f = self.field
        top = f[iy, ix] * (1 - tx) + f[iy, ix + 1] * tx
        bot = f[iy + 1, ix] * (1 - tx) + f[iy + 1, ix + 1] * tx
        return top * (1 - ty) + bot * ty

    def _density(self, p: np.ndarray, tile: Tile) -> tuple[np.ndarray, np.ndarray]:
        """Per-pen ink density (N, 4) in WASH order, and the field samples."""
        f = self._fields(p)
        b = self.bleed
        t = b * f[:, F_T] + (1 - b) * tile.t + tile.dt
        cool = b * f[:, F_COOL] + (1 - b) * tile.cool
        warm = b * f[:, F_WARM] + (1 - b) * tile.warm
        lo = self.gradient_center - self.gradient_width / 2
        hi = self.gradient_center + self.gradient_width / 2
        w = _smoothstep(lo, hi, t)
        mix = np.column_stack([w * warm, w * (1 - warm), (1 - w) * cool, (1 - w) * (1 - cool)])
        load = self.ink * tile.ink * f[:, F_FADE] * (1 - self.settle * (1 - self._downhill(p, tile)))
        return np.clip(mix * self.gains * load[:, None], 0, 1), f

    def _downhill(self, p: np.ndarray, tile: Tile) -> np.ndarray:
        """0 at the uphill edge of the tile, 1 at the downhill edge."""
        return np.clip((p @ self.gravity - tile.g0) / max(tile.g1 - tile.g0, 1e-6), 0, 1)

    def _pick(self, dens: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Choose a pen per point with probability proportional to its
        density, using r in [0, 1) as the dice."""
        tot = np.maximum(dens.sum(1, keepdims=True), 1e-9)
        cum = np.cumsum(dens / tot, axis=1)
        return WASH[(r[:, None] > cum[:, :-1]).sum(1)]

    def _dry(self, f: np.ndarray, dens: np.ndarray) -> np.ndarray:
        """Granulation mask: thin ink breaks up, full ink stays solid."""
        return 0.5 + 0.5 * f[:, F_GRAN] >= self.granulation * (1 - dens)

    # ------------------------------------------------------------------
    # Tiles
    # ------------------------------------------------------------------

    _tile_cache: dict = {"key": None}
    _raw_tile_cache: tuple = (None, None)

    def _tiles(self) -> list:
        """Tiles placed on the page, cached while the tiling params hold."""
        key = (
            # Only voronoi tiles are random; the rest survive a new seed.
            self.seed if self.tiling == "voronoi" else None,
            self.tiling, self.tile_size, self.tile_aspect, self.tiling_angle,
            self.edge_mode, self.area.bounds,
        )
        cache = WatercolorTilesSketch._tile_cache
        if cache["key"] != key:
            cache = WatercolorTilesSketch._tile_cache = {"key": key, "tiles": self._place_tiles()}
        # Edges are derived from these tiles, so they hang off the same entry.
        self._tile_entry = cache
        return cache["tiles"]

    def _edges(self) -> list[np.ndarray]:
        """Every tile edge once, corner to corner, as coordinate arrays."""
        cache = self._tile_entry
        if "edges" not in cache:
            rings = shapely.boundary(np.array([p for p, _ in cache["tiles"]], dtype=object))
            # Snapping collapses near-duplicate shared edges; union nodes the
            # rings and keeps each shared edge once, segment by segment;
            # line_merge joins those back up, stopping where tiles meet.
            rings = shapely.set_precision(rings, 0.05)
            parts = shapely.get_parts(shapely.line_merge(shapely.union_all(rings)))
            edges = [shapely.get_coordinates(p) for p in parts]
            cache["edges"] = edges
        return cache["edges"]

    def _raw_tiles(self, R: float) -> tuple[np.ndarray, np.ndarray]:
        """The tiling around the origin, before rotation and placement. This
        is the slow part (scales especially), and the seed's `variation`
        nudges tiling_angle, so it is cached apart from the placement."""
        key = (
            # Only voronoi tiles are random; the rest survive a new seed.
            self.seed if self.tiling == "voronoi" else None,
            self.tiling, self.tile_size, self.tile_aspect, R,
        )
        cached_key, raw = WatercolorTilesSketch._raw_tile_cache
        if cached_key != key:
            rng = np.random.default_rng([self.seed, 1])
            tiles = TILE_FUNCS[self.tiling](R, self.tile_size, self.tile_aspect, rng)
            raw = (np.array([p for p, _ in tiles], dtype=object), np.array([a for _, a in tiles]))
            WatercolorTilesSketch._raw_tile_cache = (key, raw)
        return raw

    def _place_tiles(self) -> list:
        x0, y0, x1, y1 = self.area.bounds
        R = 0.5 * math.hypot(x1 - x0, y1 - y0) + 2 * self.tile_size
        polys, angles = self._raw_tiles(R)
        a = math.radians(self.tiling_angle)
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        polys = shapely.transform(polys, lambda c: c @ rot.T + centre)
        if self.edge_mode == "clip":
            polys = shapely.intersection(polys, self.area)
            keep = ~shapely.is_empty(polys) & (shapely.area(polys) >= 0.5)
        else:
            keep = shapely.contains(self.area, shapely.centroid(polys))
        return list(zip(polys[keep], angles[keep] + self.tiling_angle))

    def _shape(self, tile: Tile):
        """The tile as painted: wobbled, inset by the gap and the fade,
        corners softened. May come back empty."""
        poly = tile.poly
        if self.wobble > 0:
            ext = np.asarray(shapely.segmentize(poly.exterior, 0.5).coords)
            f = self._fields(ext)
            ext = ext + self.wobble * f[:, [F_WOBX, F_WOBY]]
            poly = shapely.make_valid(Polygon(ext))
        if self.outline == "line and wash":
            poly = affinity.translate(poly, *tile.offset)
        gap = self.gap / 2 if self.outline == "line and wash" else self.gap
        inset = gap / 2 + self.fade_shrink * (1 - tile.fade) * self.tile_size / 2
        poly = poly.buffer(-(inset + self.soften), join_style="mitre")
        if self.soften > 0 and not poly.is_empty:
            poly = poly.buffer(self.soften, quad_segs=6)
        return poly

    def _paint(self, tile: Tile) -> None:
        # The fade thins the wash; near its edge tiles drop out at random.
        if tile.fade <= 0.01 or tile.fade < self.dissolve * tile.drop_u:
            return
        poly = self._shape(tile)
        if poly.is_empty or poly.area < 0.2:
            return
        g = shapely.get_coordinates(poly) @ self.gravity
        tile.g0, tile.g1 = g.min(), g.max()

        base = self.hatch_angle + (tile.angle if self.hatch_align == "tile" else 0) + tile.dangle
        if self.layering == "cross":
            for i in range(4):
                angle = base + PEN_ANGLE[i] * self.cross_spread
                self._hatch(poly, tile, angle, tile.phase[i], pen=i)
        else:
            self._hatch(poly, tile, base, tile.phase[4], pen=None)

        self._rings(poly, tile)
        if self.outline == "traced":
            self._outline(poly, tile)

    # ------------------------------------------------------------------
    # Strokes
    # ------------------------------------------------------------------

    def _hatch(self, poly, tile: Tile, angle: float, phase: float, pen: int | None) -> None:
        """Fill poly with lines for one pen (pen = column index) or, with
        pen=None, with lines in all pens chosen point by point."""

        def dens_of(p):
            d, f = self._density(p, tile)
            return (d[:, pen] if pen is not None else d.sum(1)), d, f

        a = math.radians(angle)
        u = np.array([math.cos(a), math.sin(a)])
        n = np.array([-u[1], u[0]])
        if self.hatch_style == "dither":
            paths, keys = self._parallel(poly, u, n)
            if not paths:
                return
            # Ordered dither: line k survives where density beats its threshold.
            tau = (_vdc(keys) + phase) % 1.0
        else:
            paths = self._flow(poly, u, n, phase, lambda p: dens_of(p)[0])
            if not paths:
                return
            tau = None
        pts = np.vstack(paths)
        split = np.cumsum([len(p) for p in paths])[:-1]
        own, d, f = dens_of(pts)
        if tau is not None:
            thr = np.repeat(tau, [len(p) for p in paths])
            keep = own * (1 + self.granulation * f[:, F_GRAN]) > thr
        else:
            keep = (own > 0.01) & self._dry(f, own)
        if pen is not None:
            layers = np.full(len(pts), WASH[pen])
        else:
            r = np.repeat((np.arange(len(paths)) * GOLDEN + phase) % 1.0, [len(p) for p in paths])
            layers = self._pick(d, (r + self.fray * f[:, F_FRAY]) % 1.0)
        for xy, k, l in zip(paths, np.split(keep, split), np.split(layers, split)):
            if pen is None:
                l = _despeckle(l, int(MIN_RUN / STEP))
            self._emit(xy, k, l, closed=False)

    def _parallel(self, poly, u, n):
        """Page-aligned parallel lines (spacing apart, indexed from the page
        origin) clipped to poly and sampled every STEP mm."""
        ext = shapely.get_coordinates(poly)
        pu, pn = ext @ u, ext @ n
        sp = self.spacing
        ks = np.arange(math.ceil(pn.min() / sp), math.floor(pn.max() / sp) + 1)
        if len(ks) == 0:
            return [], np.array([])
        a = ks[:, None] * sp * n + (pu.min() - 1) * u
        b = ks[:, None] * sp * n + (pu.max() + 1) * u
        lines = shapely.linestrings(np.stack([a, b], axis=1))
        return self._clip(lines, poly, ks)

    def _flow(self, poly, u, n, phase, dens_fn):
        """Lines as level sets of the running integral of density across the
        hatch direction: spacing = spacing / density, so lines fan out where
        the ink thins and bunch where it pools."""
        ext = shapely.get_coordinates(poly)
        pu, pn = ext @ u, ext @ n
        res = min(max(self.spacing / 2, 0.15), 0.5)
        us = np.arange(pu.min() - res, pu.max() + 2 * res, res)
        vs = np.arange(pn.min() - res, pn.max() + 2 * res, res)
        if len(us) < 2 or len(vs) < 2:
            return []
        U, V = np.meshgrid(us, vs)
        P = U.reshape(-1, 1) * u + V.reshape(-1, 1) * n
        D = dens_fn(P).reshape(U.shape)
        F = (np.cumsum(D, axis=0) - D / 2) * res / self.spacing + phase
        levels = np.arange(math.ceil(F.min()), math.floor(F.max()) + 1)
        gen = contour_generator(us, vs, F, line_type="Separate")
        lines = []
        for lv in levels:
            for seg in gen.lines(lv):
                if len(seg) >= 2:
                    lines.append(seg[:, :1] * u + seg[:, 1:2] * n)
        if not lines:
            return []
        paths, _ = self._clip([shapely.LineString(l) for l in lines], poly, np.arange(len(lines)))
        return paths

    def _clip(self, lines, poly, keys):
        inter = shapely.intersection(np.asarray(lines, dtype=object), poly)
        parts, idx = shapely.get_parts(inter, return_index=True)
        is_line = shapely.get_type_id(parts) == 1
        parts, idx = parts[is_line], idx[is_line]
        parts = shapely.segmentize(parts, STEP)
        paths, out_keys = [], []
        for g, i in zip(parts, idx):
            c = shapely.get_coordinates(g)
            if len(c) >= 2:
                paths.append(c)
                out_keys.append(keys[i])
        return paths, np.array(out_keys)

    def _rings(self, poly, tile: Tile) -> None:
        """Edge darkening: pigment pooled along the rim of the wash."""
        if self.edge_rings == 0 or self.edge_strength == 0:
            return
        for j in range(self.edge_rings):
            g = poly if j == 0 else poly.buffer(-j * self.edge_spacing, join_style="mitre")
            if g.is_empty:
                break
            for ring in shapely.get_parts(shapely.get_rings(shapely.get_parts(g))):
                xy = shapely.get_coordinates(shapely.segmentize(ring, STEP))
                if len(xy) < 3:
                    continue
                xy = xy[:-1]
                d, f = self._density(xy, tile)
                tot = d.sum(1)
                # Pigment pools mostly on the downhill side.
                pool = 1 - self.pool_side * (1 - self._downhill(xy, tile))
                keep = (tot * pool * self.edge_strength > j / self.edge_rings + 0.05) & self._dry(f, tot)
                r = (tile.phase[5] + j * GOLDEN + self.fray * f[:, F_FRAY]) % 1.0
                pens = _despeckle(self._pick(d, r), int(MIN_RUN / STEP))
                self._emit(xy, keep, pens, closed=True)

    def _ink_keep(self, f: np.ndarray) -> np.ndarray:
        """Where the ink line survives: solid in the strong wash, breaking
        into dashes around `outline_fade`, gone below it."""
        o = _smoothstep(self.outline_fade - 0.15, self.outline_fade + 0.15, f[:, F_FADE])
        return (0.5 + 0.5 * f[:, F_GRAN] < o) & (f[:, F_FADE] > 0.02)

    def _hand_strokes(self) -> list[np.ndarray]:
        """Tile edges as hand-drawn strokes: each one bows a little and runs
        past or stops short of its corners, so the drawing isn't ruled."""
        rng = np.random.default_rng([self.seed, 3])
        out = []
        for c in self._edges():
            if len(c) < 2:
                continue
            c = c.copy()
            for end, nxt in ((0, 1), (-1, -2)):
                d = c[end] - c[nxt]
                n = math.hypot(*d)
                if n > 1e-9:
                    c[end] = c[end] + d / n * rng.uniform(-0.4, 1.0) * self.line_overshoot
            c = shapely.get_coordinates(shapely.segmentize(shapely.LineString(c), STEP))
            seg = np.hypot(*np.diff(c, axis=0).T)
            s = np.concatenate([[0], np.cumsum(seg)]) / max(seg.sum(), 1e-9)
            chord = c[-1] - c[0]
            normal = np.array([-chord[1], chord[0]]) / max(math.hypot(*chord), 1e-9)
            bow = rng.normal(0, self.line_wobble) * np.sin(math.pi * s)
            out.append(c + bow[:, None] * normal)
        return out

    def _line_work(self) -> None:
        strokes = self._hand_strokes()
        if not strokes:
            return
        xy = np.vstack(strokes)
        idx = np.repeat(np.arange(len(strokes)), [len(p) for p in strokes])
        keep = self._ink_keep(self._fields(xy))
        split = np.flatnonzero(np.diff(idx)) + 1
        for p, k in zip(np.split(xy, split), np.split(keep, split)):
            self._emit(p, k, np.full(len(p), OUTLINE), closed=False)

    def _outline(self, poly, tile: Tile) -> None:
        for ring in shapely.get_parts(shapely.get_rings(shapely.get_parts(poly))):
            xy = shapely.get_coordinates(shapely.segmentize(ring, STEP))[:-1]
            f = self._fields(xy)
            keep = self._ink_keep(f)
            self._emit(xy, keep, np.full(len(xy), OUTLINE), closed=True)

    def _emit(self, xy: np.ndarray, keep: np.ndarray, layers: np.ndarray, closed: bool) -> None:
        """Split a sampled line into kept runs per pen layer."""
        for layer in np.unique(layers[keep]):
            m = keep & (layers == layer)
            if closed and m.all():
                self.strokes[int(layer)].append(np.vstack([xy, xy[:1]]))
                continue
            for a, b in _runs(m, min_len=3):
                self.strokes[int(layer)].append(xy[a:b])

    @staticmethod
    def _page_mm(vsk: vsketch.Vsketch) -> tuple[float, float]:
        w, h = vsk.document.page_size
        px_per_mm = 96 / 25.4
        return w / px_per_mm, h / px_per_mm


if __name__ == "__main__":
    WatercolorTilesSketch.display()
