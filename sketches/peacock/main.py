"""
Peacock feather.

One eyed tail feather, built barb by barb the way the real thing is. A
curved rachis (shaft) runs up the page at a slight tilt. Hundreds of barbs
leave it on both sides as long flowing strokes, curving, fluttering and
gathering into loose locks. Barbules (little ticks drawn in the same
stroke) are optional; by default the barbs carry the drawing, packed
closer through the eye.

The eye isn't drawn as rings. Each barb changes pen as it passes through
the nested, off-centre zones of the eye (violet core, blue, copper, green,
a violet arc on top, green-gold fringe), and every barb crosses a boundary
at a slightly different point, which gives the eye its soft, frayed edges
and lets colours fade into each other like a halftone. Outside the eye the
greens shimmer between yellow-green, green and turquoise along a smooth
noise field, standing in for iridescence. The left and right barbules of a
barb pick their pens on their own, so colours mix where zones meet, and
the side facing the light goes a pen lighter, the side away a pen darker.

Several feathers can fan out from one base; front feathers hide the back
ones behind their eyes.

Layers (plot in this order, light to dark):
  1  yellow-green
  2  copper
  3  turquoise
  4  green
  5  blue
  6  violet
  7  brown (rachis, shadows)

Run with:  uv run vsk run main.py
"""

import math

import numpy as np
import vpype as vp
import vsketch

PAGE_SIZES = ["9inx12in", "11inx14in", "5.5inx8.5in", "a4", "a3", "letter"]
YGREEN, COPPER, TURQ, GREEN, BLUE, VIOLET, BROWN = 1, 2, 3, 4, 5, 6, 7
LAYERS = (YGREEN, COPPER, TURQ, GREEN, BLUE, VIOLET, BROWN)
# Pen a barbule moves to on the side of its barb facing the light, and on
# the side facing away (indexed by pen; 0 = no pen).
LIGHTER = np.array([0, YGREEN, COPPER, TURQ, YGREEN, TURQ, BLUE, BROWN])
DARKER = np.array([0, GREEN, COPPER, GREEN, BROWN, VIOLET, VIOLET, BROWN])

# Eye zones, inside out, in units of `eye_size`, relative to the eye centre
# (x across the rachis, y along it toward the tip):
#   centre x, centre y, radius x, radius y, left pen, right pen,
#   barbule length, barbule density.
# Each ring is a little higher than the one inside it, so the eye sits
# low in its bronze surround, like the real one. The violet arc is the
# green ring's size but higher, so it only shows as a crescent on top.
ZONES = [
    (0.04, -0.27, 0.22, 0.16, VIOLET, BLUE, 1.25, 1.0),  # deep core
    (0.00, -0.20, 0.38, 0.30, VIOLET, VIOLET, 1.2, 1.0),  # core (kidney)
    (0.00, -0.15, 0.52, 0.44, BLUE, TURQ, 1.15, 0.95),  # blue
    (0.00, -0.03, 0.67, 0.68, COPPER, COPPER, 1.05, 0.85),  # bronze
    (0.00, 0.02, 0.80, 0.86, COPPER, YGREEN, 1.0, 0.85),  # bronze, green cast
    (0.00, 0.06, 0.90, 0.98, GREEN, GREEN, 1.0, 0.9),  # green ring
    (0.00, 0.16, 0.90, 0.98, VIOLET, BLUE, 1.0, 0.9),  # violet arc
    (0.00, 0.12, 0.99, 1.09, YGREEN, GREEN, 1.0, 0.85),  # green-gold fringe
]
CORE = 1  # index of the kidney zone, which gets a notch at the top
OUTER = len(ZONES)

# Params each seed nudges, as (name, spread at variation 1, relative).
# Relative spreads scale the value; the others add to it.
VARIATION = [
    ("tilt", 10.0, False),
    ("bend", 0.06, False),
    ("eye_size", 0.15, True),
    ("herl_start", 0.06, False),
    ("herl_width", 0.2, True),
    ("vane_width", 0.12, False),
    ("vane_height", 0.15, False),
    ("eye_angle", 6.0, False),
    ("herl_angle", 8.0, False),
    ("eye_curl", 8.0, False),
    ("herl_curl", 12.0, False),
    ("waviness", 3.0, False),
    ("wave_length", 0.3, True),
    ("eye_clump", 0.15, False),
    ("herl_clump", 0.15, False),
    ("herl_gaps", 0.12, False),
    ("fringe", 0.05, False),
    ("strays", 0.05, False),
    ("flutter", 5.0, False),
    ("hooks", 0.06, False),
    ("hook_angle", 30.0, False),
    ("color_blend", 0.03, False),
    ("shimmer_scale", 0.3, True),
    ("shimmer_bias", 0.15, False),
    ("tip_gradient", 0.2, False),
    ("light_angle", 40.0, False),
    ("fan_spread", 5.0, False),
    ("length_jitter", 0.1, False),
    ("stagger", 0.1, False),
]


def _smooth(e0: float, e1: float, x):
    t = np.clip((np.asarray(x, dtype=float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) index pairs of the True runs in a 1D mask."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _merge(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Join batches of strokes, each (points, split indices between
    strokes), into one batch."""
    parts = [(p, b) for p, b in parts if len(p)]
    if not parts:
        return np.empty((0, 2)), np.empty(0, dtype=int)
    sizes = np.array([len(p) for p, _ in parts])
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    bounds = np.concatenate([np.r_[o, b + o] for o, (_, b) in zip(offsets, parts)])[1:]
    return np.vstack([p for p, _ in parts]), bounds


def _clip(pts: np.ndarray, bounds: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep only the points where `keep` is set, breaking strokes at the
    gaps and dropping any left with fewer than two points."""
    if keep.all():
        return pts, bounds
    first = np.zeros(len(pts), bool)
    first[0] = True
    first[bounds] = True
    start = keep & (first | ~np.roll(keep, 1))
    sid = np.cumsum(start)[keep]
    pts = pts[keep]
    sizes = np.diff(np.r_[0, np.flatnonzero(np.diff(sid)) + 1, len(pts)])
    good = np.repeat(sizes >= 2, sizes)
    pts, sid = pts[good], sid[good]
    return pts, np.flatnonzero(np.diff(sid)) + 1


class ValueNoise:
    """Smooth 2D value noise, a couple of octaves, roughly 0..1."""

    def __init__(self, rng: np.random.Generator, n: int = 256):
        self.n = n
        self.g = rng.random((n, n))

    def _octave(self, x, y):
        xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = x - xi, y - yi
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        n, g = self.n, self.g
        a = g[xi % n, yi % n]
        b = g[(xi + 1) % n, yi % n]
        c = g[xi % n, (yi + 1) % n]
        d = g[(xi + 1) % n, (yi + 1) % n]
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy

    def __call__(self, x, y):
        v = 0.65 * self._octave(x, y) + 0.35 * self._octave(2.1 * x + 17.3, 2.1 * y + 5.1)
        # Stretch toward 0..1 (averaging octaves squeezes the range).
        return np.clip((v - 0.5) * 1.7 + 0.5, 0, 1)


class PeacockSketch(vsketch.SketchClass):
    # --- Page -------------------------------------------------------------
    page_size = vsketch.Param("9inx12in", choices=PAGE_SIZES)
    margin = vsketch.Param(14.0, min_value=0.0, max_value=50.0, step=1.0)
    # Scale the feather to fill the page inside the margin.
    fit = vsketch.Param(True)
    # How far each seed (vsketch's Seed box / Randomize) nudges the shape,
    # colour and light params around their set values, 0..1. At 0 the
    # params are used exactly. Density and pen params are never nudged.
    variation = vsketch.Param(0.5, min_value=0.0, max_value=1.0, step=0.05)

    # --- Shape ------------------------------------------------------------
    # Degrees clockwise; positive leans the tip right.
    tilt = vsketch.Param(14.0, min_value=-45.0, max_value=45.0, step=1.0)
    # Bow of the rachis, as a fraction of its length.
    bend = vsketch.Param(-0.07, min_value=-0.3, max_value=0.3, step=0.01)
    feather_length = vsketch.Param(230.0, min_value=60.0, max_value=500.0, step=5.0)
    # Roughly the half-height of the bronze oval, mm (before fitting).
    eye_size = vsketch.Param(46.0, min_value=10.0, max_value=100.0, step=1.0)
    # Where the loose lower barbs start, as a fraction of the rachis.
    herl_start = vsketch.Param(0.16, min_value=0.0, max_value=0.8, step=0.01)
    # Half-width of the loose lower barbs, in eye sizes.
    herl_width = vsketch.Param(1.5, min_value=0.2, max_value=3.0, step=0.05)
    # Half-width / half-height of the eye's whole vane, in eye sizes.
    vane_width = vsketch.Param(1.22, min_value=1.0, max_value=2.5, step=0.02)
    vane_height = vsketch.Param(1.55, min_value=1.0, max_value=2.5, step=0.02)

    # --- Barbs ------------------------------------------------------------
    # Spacing of barbs along the rachis, mm, on each side.
    barb_spacing = vsketch.Param(2.0, min_value=0.5, max_value=6.0, step=0.1)
    # Closer spacing through the eye, so its colour comes from the barbs
    # themselves rather than barbules.
    eye_barb_spacing = vsketch.Param(0.9, min_value=0.3, max_value=6.0, step=0.05)
    # Angle the barbs leave the rachis at, degrees.
    eye_angle = vsketch.Param(36.0, min_value=5.0, max_value=80.0, step=1.0)
    herl_angle = vsketch.Param(32.0, min_value=5.0, max_value=80.0, step=1.0)
    # How much barbs turn along their length, degrees; negative turns toward
    # the tip, positive droops outward.
    eye_curl = vsketch.Param(-14.0, min_value=-60.0, max_value=60.0, step=1.0)
    herl_curl = vsketch.Param(20.0, min_value=-60.0, max_value=60.0, step=1.0)
    # Ripple that runs through neighbouring barbs together: amplitude in
    # degrees, wavelength along each barb and across barbs, mm.
    waviness = vsketch.Param(4.0, min_value=0.0, max_value=20.0, step=0.5)
    wave_length = vsketch.Param(45.0, min_value=5.0, max_value=200.0, step=1.0)
    wave_drift = vsketch.Param(60.0, min_value=5.0, max_value=500.0, step=1.0)
    # Pull of barb tips together into locks (0..1).
    eye_clump = vsketch.Param(0.3, min_value=0.0, max_value=1.0, step=0.05)
    herl_clump = vsketch.Param(0.75, min_value=0.0, max_value=1.0, step=0.05)
    # Fraction of lower barbs left out, opening gaps between the locks.
    herl_gaps = vsketch.Param(0.2, min_value=0.0, max_value=0.9, step=0.05)
    # Ragged edge: how far barbs over- and undershoot the outline.
    fringe = vsketch.Param(0.12, min_value=0.0, max_value=0.5, step=0.01)
    # Chance a barb runs on as a long stray strand.
    strays = vsketch.Param(0.08, min_value=0.0, max_value=0.5, step=0.01)
    # Each barb wandering on its own, degrees, growing toward its tip and
    # damped in the eye. Enough of it and neighbours cross.
    flutter = vsketch.Param(6.0, min_value=0.0, max_value=45.0, step=0.5)
    # Wavelength of the flutter along a barb, mm.
    flutter_scale = vsketch.Param(40.0, min_value=5.0, max_value=200.0, step=1.0)
    # Chance a barb's tip curls over into a hook, and how far, degrees.
    hooks = vsketch.Param(0.06, min_value=0.0, max_value=1.0, step=0.01)
    hook_angle = vsketch.Param(80.0, min_value=0.0, max_value=270.0, step=5.0)

    # --- Barbules ---------------------------------------------------------
    # Where barbs get barbules. With one pen width they plot as heavy as
    # the barbs, and each is a 180-degree turn that wears fibre tips, so
    # they're off by default.
    barbules = vsketch.Param("none", choices=["none", "eye", "everywhere"])
    # Barbules alternate sides, so each side gets one every two spacings.
    barbule_spacing = vsketch.Param(0.6, min_value=0.2, max_value=3.0, step=0.05)
    barbule_length = vsketch.Param(2.0, min_value=0.0, max_value=5.0, step=0.05)
    # Angle between barbule and barb, degrees.
    barbule_angle = vsketch.Param(33.0, min_value=5.0, max_value=90.0, step=1.0)
    # Barbules of the loose lower barbs, relative to the eye's.
    herl_barbule_length = vsketch.Param(1.3, min_value=0.0, max_value=2.0, step=0.05)
    herl_barbule_density = vsketch.Param(0.45, min_value=0.0, max_value=1.0, step=0.05)

    # --- Colour -----------------------------------------------------------
    # How jagged the colour boundaries of the eye are (per barb).
    eye_jitter = vsketch.Param(0.035, min_value=0.0, max_value=0.2, step=0.005)
    # How colours meet. "layer": across the boundary, barbs are drawn in
    # both pens, overlapping, so translucent inks mix on the paper.
    # "interleave": each barb switches pen at its own point, for opaque
    # inks that don't mix (gel, metallic, on black paper).
    blend = vsketch.Param("layer", choices=["layer", "interleave"])
    # Width of the band where colours meet, in eye sizes.
    color_blend = vsketch.Param(0.06, min_value=0.0, max_value=0.4, step=0.01)
    # Size of the shimmer patches outside the eye, mm.
    shimmer_scale = vsketch.Param(28.0, min_value=3.0, max_value=200.0, step=1.0)
    # Bias of the shimmer: more turquoise (+) or more yellow-green (-).
    shimmer_bias = vsketch.Param(0.0, min_value=-0.5, max_value=0.5, step=0.05)
    # Dither the shimmer per barb, so patch edges become gradients.
    shimmer_dither = vsketch.Param(0.35, min_value=0.0, max_value=1.0, step=0.05)
    # Colour drift along each barb outside the eye: positive makes tips
    # yellower and bases bluer.
    tip_gradient = vsketch.Param(0.3, min_value=-1.0, max_value=1.0, step=0.05)
    rachis_width = vsketch.Param(2.2, min_value=0.3, max_value=6.0, step=0.1)
    # Pen of the shaft's shadow side and groove; the lit side is copper.
    rachis_pen = vsketch.Param("brown", choices=["brown", "copper", "green"])
    # How broken the shaft's fibres are toward its lit side (0 = solid).
    rachis_fibres = vsketch.Param(0.6, min_value=0.0, max_value=1.0, step=0.05)

    # --- Light ------------------------------------------------------------
    # Where the light comes from, degrees on the page (0 right, 90 top).
    light_angle = vsketch.Param(135.0, min_value=-180.0, max_value=180.0, step=5.0)
    # How strongly barbules on the lit side of a barb move to a lighter pen
    # and those on the shadow side to a darker one (0..1).
    shading = vsketch.Param(0.35, min_value=0.0, max_value=1.0, step=0.05)
    # Darken the bases of the barbs below the eye, near the shaft.
    base_shadow = vsketch.Param(0.4, min_value=0.0, max_value=1.0, step=0.05)

    # --- Bouquet ----------------------------------------------------------
    feathers = vsketch.Param(1, min_value=1, max_value=7)
    # Degrees between neighbouring feathers, fanning out from the base.
    fan_spread = vsketch.Param(16.0, min_value=0.0, max_value=60.0, step=1.0)
    # How much shorter than `feather_length` a feather can be (fraction).
    length_jitter = vsketch.Param(0.25, min_value=0.0, max_value=0.6, step=0.05)
    # How far feathers slide down along their shaft, so the eyes sit at
    # different heights (fraction of the length).
    stagger = vsketch.Param(0.2, min_value=0.0, max_value=0.6, step=0.05)
    # Front feathers hide the back ones behind their eyes.
    occlusion = vsketch.Param(True)

    # --- Pens -------------------------------------------------------------
    draw_ygreen = vsketch.Param(True)
    draw_copper = vsketch.Param(True)
    draw_turquoise = vsketch.Param(True)
    draw_green = vsketch.Param(True)
    draw_blue = vsketch.Param(True)
    draw_violet = vsketch.Param(True)
    draw_brown = vsketch.Param(True)
    color_ygreen = vsketch.Param("#9cc43a")
    color_copper = vsketch.Param("#b0705c")
    color_turquoise = vsketch.Param("#14a6c8")
    color_green = vsketch.Param("#0c8a50")
    color_blue = vsketch.Param("#2846b8")
    color_violet = vsketch.Param("#4b2482")
    color_brown = vsketch.Param("#5b3b22")
    pen_width = vsketch.Param(0.4, min_value=0.1, max_value=2.0, step=0.05)

    # ------------------------------------------------------------------

    def draw(self, vsk: vsketch.Vsketch) -> None:
        vsk.size(self.page_size, landscape=False)
        vsk.scale("mm")
        page_w, page_h = self._page_mm(vsk)
        avail_w, avail_h = page_w - 2 * self.margin, page_h - 2 * self.margin

        # vsketch seeds numpy's global generator from its own seed before
        # draw(), so this is reproducible per seed.
        self._seed = int(np.random.randint(0, 2**31 - 1))
        self._vary()

        scale = 1.0
        if self.fit:
            # Size from the barbs alone (cheap); barbules overhang by at
            # most about their length.
            lo, hi = self._outline_bounds()
            pad = 2.0 if self.barbules == "none" else 3 * self.barbule_length
            scale = min((avail_w - pad) / (hi[0] - lo[0]), (avail_h - pad) / (hi[1] - lo[1]))
        strokes = self._build(scale)
        allpts = np.vstack([pts for pts, _ in strokes.values() if len(pts)])
        lo, hi = allpts.min(axis=0), allpts.max(axis=0)
        shift = np.array([page_w, page_h]) / 2 - (lo + hi) / 2
        box_lo = np.array([self.margin, self.margin])
        box_hi = np.array([page_w - self.margin, page_h - self.margin])

        enabled = {
            YGREEN: self.draw_ygreen,
            COPPER: self.draw_copper,
            TURQ: self.draw_turquoise,
            GREEN: self.draw_green,
            BLUE: self.draw_blue,
            VIOLET: self.draw_violet,
            BROWN: self.draw_brown,
        }
        px_per_mm = 96 / 25.4
        for layer in LAYERS:
            vsk.penWidth(f"{self.pen_width}mm", layer)
            pts, bounds = strokes[layer]
            if not enabled[layer] or not len(pts):
                continue
            pts = pts + shift
            inside = np.all((pts >= box_lo) & (pts <= box_hi), axis=1)
            pts, bounds = _clip(pts, bounds, inside)
            if not len(pts):
                continue
            z = (pts[:, 0] + 1j * pts[:, 1]) * px_per_mm
            # Straight into the document: one vsk.polygon() call per stroke
            # is slow with thousands of strokes.
            vsk.document.add(vp.LineCollection(np.split(z, bounds)), layer)

        # Set colors here rather than in finalize(): the `vsk run` viewer
        # only runs finalize() on save, but it does honor layer metadata.
        colors = {
            YGREEN: self.color_ygreen,
            COPPER: self.color_copper,
            TURQ: self.color_turquoise,
            GREEN: self.color_green,
            BLUE: self.color_blue,
            VIOLET: self.color_violet,
            BROWN: self.color_brown,
        }
        for lid, layer in vsk.document.layers.items():
            if lid in colors:
                layer.set_property(vp.METADATA_FIELD_COLOR, vp.Color(colors[lid]))

    def finalize(self, vsk: vsketch.Vsketch) -> None:
        vsk.vpype("linesimplify -t 0.02mm linesort")

    # ------------------------------------------------------------------
    # Feather
    # ------------------------------------------------------------------

    def _vary(self) -> None:
        """Nudge the VARIATION params by a seeded amount. Setting them on the
        instance shadows the class Params for this draw only."""
        rng = np.random.default_rng(self._seed + 2)
        params = self.get_params()
        for name, spread, relative in VARIATION:
            d = rng.uniform(-1, 1) * spread * self.variation
            v = getattr(self, name)
            v = v * (1 + d) if relative else v + d
            p = params[name]
            setattr(self, name, float(np.clip(v, p.min, p.max)))

    def _layout(self) -> list[dict]:
        """Seed, size and placement of each feather, back to front."""
        if self.feathers == 1:
            return [{"seed": self._seed, "size": 1.0, "tilt": self.tilt, "drop": 0.0, "dx": 0.0}]
        rng = np.random.default_rng(self._seed + 1)
        n = self.feathers
        specs = []
        for i in range(n):
            specs.append(
                {
                    "seed": self._seed + 1000 * i,
                    "size": 1 - self.length_jitter * rng.random(),
                    "tilt": self.tilt
                    + self.fan_spread * (i - (n - 1) / 2)
                    + rng.normal(0, 0.15 * self.fan_spread),
                    "drop": self.stagger * rng.random() * self.feather_length,
                    "dx": rng.normal(0, 3.0),
                }
            )
        return [specs[i] for i in rng.permutation(n)]

    def _setup(self, scale: float, spec: dict) -> None:
        """Seed, size and place everything for one feather. `scale` sizes
        the whole bouquet; pen-scale details (barbule length and spacing)
        stay put."""
        self.rng = rng = np.random.default_rng(spec["seed"])
        self.noise = ValueNoise(rng)
        self.Lr = self.feather_length * scale * spec["size"]
        self.H = self.eye_size * scale * spec["size"]
        # The rachis ends a little above the eye's centre.
        self.y_eye = self.Lr - 0.55 * self.H
        self.eye_c = self._rachis(np.array([self.y_eye / self.Lr]))[0][0]
        self.eye_up = self._rachis(np.array([self.y_eye / self.Lr]))[1][0]
        self.eye_right = np.array([self.eye_up[1], -self.eye_up[0]])

        a = math.radians(spec["tilt"])
        self._rot = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        self._offset = np.array([spec["dx"], 0.0]) * scale
        self._drop = spec["drop"] * scale
        # Light, as a direction toward it in this feather's local frame.
        la = math.radians(self.light_angle)
        self.light = self._rot.T @ np.array([math.cos(la), math.sin(la)])

    def _to_page(self, pts: np.ndarray) -> np.ndarray:
        """Local frame (y up) -> page (y down), tilted clockwise and placed."""
        pts = pts - np.array([0.0, self._drop])
        return (pts @ self._rot.T) * np.array([1.0, -1.0]) + self._offset

    def _page_dir(self, v: np.ndarray) -> np.ndarray:
        return (self._rot @ v) * np.array([1.0, -1.0])

    def _outline_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Page-orientation bounds of the barbs and rachis at scale 1."""
        pts = []
        for spec in self._layout():
            self._setup(1.0, spec)
            local = [self._rachis(np.linspace(0, 1, 50))[0]]
            for side in (-1, 1):
                b = self._barbs(side)
                local.append(b["pts"][np.arange(b["pts"].shape[1]) < b["n"][:, None]])
            pts.append(self._to_page(np.vstack(local)))
        pts = np.vstack(pts)
        return pts.min(axis=0), pts.max(axis=0)

    def _build(self, scale: float) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """All strokes per layer, in page orientation but not yet centred,
        as (all points, split indices between strokes)."""
        feathers = []
        for spec in self._layout():
            self._setup(scale, spec)
            # Per layer, a list of (points, split indices) batches.
            self.strokes: dict[int, list] = {k: [] for k in LAYERS}
            for side in (-1, 1):
                self._barbules(self._barbs(side), side)
            self._draw_rachis()
            layers = {
                k: _merge([(self._to_page(p), b) for p, b in parts])
                for k, parts in self.strokes.items()
            }
            # The eye's vane, a little inside its ragged edge, hides what's
            # behind it.
            occluder = (
                self._to_page((self.eye_c + 0.15 * self.H * self.eye_up)[None])[0],
                self._page_dir(self.eye_right) / (0.92 * self.vane_width * self.H),
                self._page_dir(self.eye_up) / (0.92 * self.vane_height * self.H),
            )
            feathers.append((layers, occluder))

        out = {}
        for k in LAYERS:
            parts = []
            for i, (layers, _) in enumerate(feathers):
                pts, bounds = layers[k]
                if self.occlusion:
                    for _, (c, u, v) in feathers[i + 1 :]:
                        d = pts - c
                        hidden = (d @ u) ** 2 + (d @ v) ** 2 < 1
                        pts, bounds = _clip(pts, bounds, ~hidden)
                parts.append((pts, bounds))
            out[k] = _merge(parts)
        return out

    def _rachis(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points and unit tangents of the rachis at t in 0..1 (base..tip),
        in the feather's local frame (y up, base at the origin)."""
        L, b = self.Lr, self.bend
        pts = np.column_stack([b * L * t * t, L * t])
        tan = np.column_stack([2 * b * L * t, np.full_like(t, L)])
        return pts, tan / np.linalg.norm(tan, axis=1, keepdims=True)

    def _eye_coords(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = p - self.eye_c
        return d @ self.eye_right / self.H, d @ self.eye_up / self.H

    def _inside_vane(self, p: np.ndarray, reach) -> np.ndarray:
        """Inside the feather's outline, scaled by `reach` (per point): the
        eye's oval vane, joined to the loose lower barbs."""
        ex, ey = self._eye_coords(p)
        vane = (ex / self.vane_width) ** 2 + ((ey - 0.15) / self.vane_height) ** 2 < reach**2
        y0 = self.herl_start * self.Lr
        wh = (
            self.herl_width
            * self.H
            * _smooth(y0, y0 + 0.3 * self.Lr, p[:, 1])
            * (1 - _smooth(self.y_eye - 0.4 * self.H, self.y_eye + 0.6 * self.H, p[:, 1]))
        )
        lateral = np.abs(p[:, 0] - self.bend * p[:, 1] ** 2 / self.Lr)
        return vane | (lateral < wh * reach)

    def _barbs(self, side: int) -> dict:
        """Barbs on one side (-1 left, +1 right), base to tip, all at once:
        `pts` (barb, sample, xy) padded past each barb's length `n`, plus
        per-barb `eyeness`, zone `edge`s and `dither`."""
        rng, H = self.rng, self.H
        y0 = self.herl_start * self.Lr
        # Spacing eases from `barb_spacing` to `eye_barb_spacing` toward
        # the eye: place barbs where the running count of spacings crosses
        # a whole number (half a spacing apart on the two sides).
        yy = np.linspace(y0, self.Lr - 0.3, 4000)
        sp = self.barb_spacing + (self.eye_barb_spacing - self.barb_spacing) * _smooth(
            self.y_eye - 2.2 * H, self.y_eye - 1.0 * H, yy
        )
        count = np.concatenate([[0.0], np.cumsum(np.diff(yy) / sp[1:])])
        ys = np.interp(np.arange(0.5 if side > 0 else 0.0, count[-1], 1.0), count, yy)
        ys = ys + rng.uniform(-0.3, 0.3, len(ys)) * np.interp(ys, yy, sp)
        ys = np.clip(ys, 0, self.Lr - 0.3)
        nb = len(ys)

        eyeness = _smooth(self.y_eye - 2.2 * H, self.y_eye - 1.0 * H, ys)
        gap = rng.random(nb) < self.herl_gaps * (1 - eyeness)
        # Barbs near the tip fan upward to close the top of the oval. The
        # last ones go a little past straight up, so the two sides cross
        # over the tip instead of leaving a bare V between them.
        tip = _smooth(self.y_eye - 0.3 * H, self.Lr, ys)
        ang = (self.herl_angle + (self.eye_angle - self.herl_angle) * eyeness) * (1 - 1.08 * tip)
        curl = (self.herl_curl + (self.eye_curl - self.herl_curl) * eyeness) * (1 - tip)
        # Small per-barb wander; bigger would make neighbours cross.
        ang += rng.normal(0, 0.6, nb)
        curl += rng.normal(0, 1.5, nb)
        phase = 2 * math.pi * ys / self.wave_drift + (0.0 if side < 0 else 1.7)
        reach = 1 + rng.uniform(-1, 0.6, nb) * self.fringe
        stray = rng.random(nb) < self.strays
        reach *= np.where(stray, 1 + rng.uniform(0.1, 0.3, nb), 1.0)
        # Each barb has two colour channels; where they differ the barb is
        # drawn in both pens. `edge` moves each zone boundary per channel,
        # `dither` the shimmer thresholds.
        jag = self.eye_jitter * rng.normal(0, 1, (nb, 1, len(ZONES)))
        u = rng.uniform(0, 1, (nb, 2, len(ZONES)))
        du = rng.uniform(0, 1, (nb, 2))
        if self.blend == "layer":
            # Channel 0 carries the inner colour a little further out,
            # channel 1 brings the outer colour a little further in: both
            # pens overlap across the band, by a different amount per barb.
            edge = jag + self.color_blend * np.stack([u[:, 0], -u[:, 1]], axis=1)
            dither = 0.5 * np.stack([-du[:, 0], du[:, 1]], axis=1)
        else:
            # One switch point per barb, shared by both channels.
            edge = jag + self.color_blend * (2 * u[:, :1] - 1)
            dither = np.repeat(du[:, :1] - 0.5, 2, axis=1)
        edge = np.broadcast_to(edge, (nb, 2, len(ZONES)))
        shade = rng.uniform(0.15, 1.0, (nb, 2))
        # Flutter: two slow wobbles per barb with their own wavelength and
        # phase, so it's independent of the neighbours.
        fl_k = 2 * math.pi / (self.flutter_scale * rng.uniform(0.6, 1.5, (nb, 2, 1)))
        fl_p = rng.uniform(0, 2 * math.pi, (nb, 2, 1))
        fl_a = rng.normal(0, 1, (nb, 2, 1)) * np.array([1.0, 0.5])[:, None]
        hooked = rng.random(nb) < self.hooks
        # Hooks mostly fall back over toward the tip of the feather.
        hook = np.radians(self.hook_angle) * rng.uniform(0.5, 1.0, nb)
        hook *= np.where(rng.random(nb) < 0.75, -1.0, 1.0) * hooked

        step = 0.4
        s = np.arange(0, 3.0 * H, step)
        heading = (
            np.radians(ang)[:, None]
            + np.radians(curl)[:, None] * np.minimum(s / (1.2 * H), 1.5)
            + math.radians(self.waviness)
            * _smooth(0, 8, s)
            * np.sin(2 * math.pi * s / self.wave_length - phase[:, None])
        )
        wobble = (fl_a * np.sin(fl_k * s + fl_p)).sum(axis=1)
        heading += (
            math.radians(self.flutter)
            * (1 - 0.7 * eyeness)[:, None]
            * _smooth(0, 1.2 * H, s)
            * wobble
        )
        p0, t0 = self._rachis(ys / self.Lr)

        def trace(heading):
            # Positive heading turns away from the rachis on either side.
            c, sn = np.cos(-side * heading), np.sin(-side * heading)
            tx, ty = t0[:, 0:1], t0[:, 1:2]
            d = np.stack([c * tx - sn * ty, sn * tx + c * ty], axis=-1) * step
            return p0[:, None, :] + np.concatenate(
                [np.zeros((nb, 1, 2)), np.cumsum(d[:, :-1], axis=1)], axis=1
            )

        pts = trace(heading)
        inside = self._inside_vane(pts.reshape(-1, 2), np.repeat(reach, len(s)))
        inside = inside.reshape(nb, len(s))
        inside[:, :3] = True
        n = np.where(inside.all(axis=1), len(s), np.argmin(inside, axis=1))
        if hooked.any():
            # Curl the last third of hooked barbs, keeping their length.
            frac = s / ((n[:, None] - 1) * step)
            pts = trace(heading + hook[:, None] * _smooth(0.65, 1.0, frac))
        ok = ~gap & (n >= 6)
        barbs = {
            "pts": pts[ok],
            "n": n[ok],
            "eyeness": eyeness[ok],
            "tip": tip[ok],
            "edge": edge[ok],
            "dither": dither[ok],
            "shade": shade[ok],
        }
        self._clump(barbs)
        return barbs

    def _clump(self, barbs: dict) -> None:
        """Pull neighbouring barbs' outer ends together into locks."""
        pts, n = barbs["pts"], barbs["n"]
        nb, ns = pts.shape[:2]
        if nb == 0:
            return
        # Runs of 3-8 neighbours; each follows the one in its middle.
        sizes = self.rng.integers(3, 9, nb)
        ends = np.cumsum(sizes)
        group = np.searchsorted(ends, np.arange(nb), side="right")
        first = ends[group] - sizes[group]
        lead = first + (np.minimum(ends[group], nb) - first) // 2

        j = np.arange(ns)
        f = np.minimum(j / (n[:, None] - 1), 1.0)
        strength = self.herl_clump + (self.eye_clump - self.herl_clump) * barbs["eyeness"]
        # Locks at the tip would pull the fan apart at the top.
        strength = strength * (1 - 0.8 * barbs["tip"])
        w = strength[:, None] * _smooth(0.3, 1.0, f)
        # The lead barb the same distance out (all barbs are sampled at the
        # same step, so that's the same index; it runs parallel, so this
        # doesn't drag barbs sideways), shifted to this barb's base so locks
        # don't slide barbs along the rachis.
        target = pts[lead[:, None], np.minimum(j, n[lead][:, None] - 1)]
        target = target + (pts[:, :1] - pts[lead, :1]) * (1 - _smooth(0.0, 1.0, f))[..., None]
        barbs["pts"] = pts + w[..., None] * (target - pts)

    # ------------------------------------------------------------------
    # Colour
    # ------------------------------------------------------------------

    def _zone(self, ex: np.ndarray, ey: np.ndarray, shift: np.ndarray) -> np.ndarray:
        """Eye zone of each point (len(ZONES) = outside the eye); `shift`
        (point, zone) moves each zone's boundary in or out."""
        zone = np.full(len(ex), OUTER)
        for k in range(len(ZONES) - 1, -1, -1):
            cx, cy, rx, ry = ZONES[k][:4]
            dx, dy = (ex - cx) / rx, (ey - cy) / ry
            rho = np.hypot(dx, dy)
            edge = 1 + shift[:, k]
            if k == CORE:
                # Kidney: a notch where the rachis enters the top.
                phi = np.arctan2(dy, dx)
                edge = edge * (1 - 0.15 * np.exp(-(((phi - math.pi / 2) / 0.5) ** 2)))
            zone[rho < edge] = k
        return zone

    def _shimmer(self, p, ey, noise: ValueNoise, eyeness, f, dither) -> np.ndarray:
        """Iridescent green outside the eye: yellow-green, green or turquoise."""
        n = noise(p[:, 0] / self.shimmer_scale, p[:, 1] / self.shimmer_scale)
        # Bluer above and around the eye, yellower down in the loose barbs,
        # drifting along each barb, and dithered per barb so neighbouring
        # barbs change colour at different points.
        v = n + self.shimmer_bias + 0.25 * _smooth(-0.5, 1.2, ey) - 0.18 * (1 - eyeness)
        v += self.tip_gradient * (0.5 - f) + self.shimmer_dither * dither
        return np.where(v < 0.32, YGREEN, np.where(v < 0.7, GREEN, TURQ))

    # ------------------------------------------------------------------
    # Strokes
    # ------------------------------------------------------------------

    def _stations(self, barbs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Resample every barb at the barbule spacing. Returns the stations
        of all barbs end to end, each station's barb, and each barb's
        first station."""
        pts, n = barbs["pts"], barbs["n"]
        valid = np.arange(pts.shape[1]) < n[:, None]
        seg = np.linalg.norm(np.diff(pts, axis=1), axis=2) * valid[:, 1:]
        s = np.concatenate([np.zeros((len(pts), 1)), np.cumsum(seg, axis=1)], axis=1)
        length = s[np.arange(len(pts)), n - 1]
        m = np.maximum(2, np.ceil(length / self.barbule_spacing).astype(int) + 1)

        # One long increasing arc length across all barbs (with a gap
        # between barbs), so a single interp resamples them all.
        offset = np.concatenate([[0], np.cumsum(length + 1)[:-1]])
        xp = (s + offset[:, None])[valid]
        fp = pts[valid]
        bid = np.repeat(np.arange(len(pts)), m)
        start = np.concatenate([[0], np.cumsum(m)[:-1]])
        local = np.arange(m.sum()) - start[bid]
        t = local * (length / (m - 1))[bid] + offset[bid]
        st = np.column_stack([np.interp(t, xp, fp[:, 0]), np.interp(t, xp, fp[:, 1])])
        return st, bid, start

    def _barbules(self, barbs: dict, side: int) -> None:
        """Comb strokes for every barb on one side: ticks either side, one
        stroke per run of the same pen."""
        st, bid, start = self._stations(barbs)
        m = np.diff(np.append(start, len(st)))
        if not len(st):
            return
        # Too-short barbs draw nothing.
        drop = (m < 3)[bid]
        last_i = start + m - 1
        is_first = np.zeros(len(st), bool)
        is_first[start] = True
        is_last = np.zeros(len(st), bool)
        is_last[last_i] = True
        idx = np.arange(len(st)) - start[bid]
        f = idx / (m[bid] - 1)

        # Central differences, one-sided at each barb's ends.
        nxt = np.where(is_last, np.arange(len(st)), np.arange(len(st)) + 1)
        prv = np.where(is_first, np.arange(len(st)), np.arange(len(st)) - 1)
        nxt = np.minimum(nxt, len(st) - 1)
        tan = st[nxt] - st[prv]
        tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-12

        e = barbs["eyeness"][bid]
        ex, ey = self._eye_coords(st)
        herl_len = self.herl_barbule_length + (1 - self.herl_barbule_length) * e
        herl_den = self.herl_barbule_density + (1 - self.herl_barbule_density) * e
        pens, lens, dens = [], [], None
        for k in (0, 1):
            zone = self._zone(ex, ey, barbs["edge"][bid, k])
            pen = self._shimmer(st, ey, self.noise, e, f, barbs["dither"][bid, k])
            ln = 0.9 * herl_len
            dn = 0.9 * herl_den
            for z, (*_, pl, pr, zl, zd) in enumerate(ZONES):
                msk = zone == z
                pen[msk] = (pl, pr)[k]
                ln[msk], dn[msk] = zl, zd
            if self.barbules == "none":
                ln = np.zeros_like(ln)
            elif self.barbules == "eye":
                ln = np.where(zone == OUTER, 0.0, ln)
            # Copper at the base of the loose lower barbs, on one channel
            # (so layered over the green).
            if k == (side > 0):
                pen[(f < 0.12) & (zone == OUTER) & (e < 0.8)] = COPPER
            # Light and shadow. With barbules, those on the side of the barb
            # facing the light go a pen lighter and those facing away a pen
            # darker; without, whole barbs on the side of the feather facing
            # the light do. Each barb has its own threshold, so the shift
            # dithers across barbs. Bases of the lower barbs sit in the
            # shaft's shadow.
            if self.barbules == "none":
                facing = np.full(len(st), side * (self.eye_right @ self.light))
            else:
                sgn = 1 if k == 0 else -1
                facing = np.column_stack([-sgn * tan[:, 1], sgn * tan[:, 0]]) @ self.light
            lit = self.shading * facing - self.base_shadow * (
                1 - _smooth(0.0, 0.35, f)
            ) * (1 - e)
            u = barbs["shade"][bid, 0]
            pen = np.where(lit > u, LIGHTER[pen], np.where(lit < -u, DARKER[pen], pen))
            pen[drop] = 0
            pens.append(pen)
            lens.append(ln)
            dens = dn if dens is None else np.minimum(dens, dn)

        # Thin out stations to the zone density (deterministic dither,
        # restarting on each barb).
        acc = np.cumsum(dens)
        acc -= (acc[start] - dens[start])[bid]
        keep = np.floor(acc) > np.floor(acc - dens)
        keep |= is_first | is_last
        # Alternate sides from one kept station to the next.
        ck = np.cumsum(keep)
        odd = ((ck - (ck[start] - keep[start])[bid]) % 2).astype(bool)

        taper = _smooth(0.0, 0.06, f) * (1 - 0.85 * _smooth(0.75, 1.0, f))
        beta = math.radians(self.barbule_angle)
        jl = self.rng.uniform(0.8, 1.15, (2, len(st)))
        ticks = []
        for k, sgn in enumerate((1, -1)):  # left of the barb, then right
            c, s = math.cos(sgn * beta), math.sin(sgn * beta)
            d = np.column_stack([c * tan[:, 0] - s * tan[:, 1], s * tan[:, 0] + c * tan[:, 1]])
            ticks.append(st + d * (self.barbule_length * lens[k] * taper * jl[k])[:, None])
        tick_pt = np.where(odd[:, None], ticks[1], ticks[0])
        # Each station gives up to three vertices: the station, then (if it
        # has a barbule) out to the barbule tip and back.
        trio = np.stack([st, tick_pt, st], axis=1).reshape(-1, 2)

        for pen in LAYERS:
            on0, on1 = pens[0] == pen, pens[1] == pen
            on = on0 | on1
            if not on.any():
                continue
            prev_on = np.roll(on, 1) & ~is_first
            run_start = on & ~prev_on
            # A run carries on to the next station, so strokes in
            # different pens meet.
            included = on | prev_on
            tick = on & keep & np.where(odd, on1 & (lens[1] > 0), on0 & (lens[0] > 0))
            mask = np.column_stack([included, tick, tick]).ravel()
            sid = np.repeat(np.cumsum(run_start), 3)[mask]
            verts = trio[mask]
            bounds = np.flatnonzero(np.diff(sid)) + 1
            # Drop single-vertex strokes.
            sizes = np.diff(np.concatenate([[0], bounds, [len(verts)]]))
            if (sizes < 2).any():
                good = np.repeat(sizes >= 2, sizes)
                verts, sid = verts[good], sid[good]
                bounds = np.flatnonzero(np.diff(sid)) + 1
            self.strokes[pen].append((verts, bounds))

    def _draw_rachis(self) -> None:
        """The shaft as fibres running its length. The shadow edge and a
        groove down the middle are continuous and dark; toward the lit edge
        the fibres break up more and turn copper, so the highlight is made
        of gaps. Inner fibres wander a little, all of them converge to the
        tip as the shaft narrows, and the bare quill is paler."""
        dark = {"brown": BROWN, "copper": COPPER, "green": GREEN}[self.rachis_pen]
        rng = self.rng
        n = max(50, int(self.Lr / 0.5))
        step = self.Lr / (n - 1)
        t = np.linspace(0, 1, n)
        pts, tan = self._rachis(t)
        nrm = np.column_stack([tan[:, 1], -tan[:, 0]])
        w = self.rachis_width * (1 - t) ** 0.8 + 0.25
        # Which edge (+1 along nrm, -1 against it) faces the light.
        lit_side = 1.0 if nrm[n // 2] @ self.light >= 0 else -1.0
        quill = 1 - _smooth(self.herl_start - 0.05, self.herl_start + 0.02, t)
        n_fib = max(3, int(math.ceil(self.rachis_width / 0.3)) + 1) | 1  # odd: has a centre
        for c in np.linspace(-0.5, 0.5, n_fib):
            lit = 2 * c * lit_side  # -1 shadow edge .. +1 lit edge
            solid = lit < -0.99 or abs(c) < 1e-9
            if solid:
                keep = np.ones(n, bool)
            else:
                # Long runs on the shadow side, short broken ones toward
                # the light (and on the quill).
                run = 80 * (1 - self.rachis_fibres) + 4 + 60 * (1 - (lit + 1) / 2) ** 2
                keep = np.zeros(n, bool)
                i, on = int(rng.integers(0, 20)), rng.random() < 0.7
                while i < n:
                    if on:
                        length = rng.exponential(run / (1 + 2 * quill[i]))
                    else:
                        length = rng.uniform(0.5, 1.0 + 4 * self.rachis_fibres)
                    k = max(1, int(length / step))
                    keep[i : i + k] = on
                    i, on = i + k, not on
            off = np.full(n, c)
            if abs(c) < 0.49:
                # Wander, but stay inside the shaft.
                off = off + 0.07 * np.sin(
                    2 * math.pi * t * self.Lr / rng.uniform(30, 90) + rng.uniform(0, 2 * math.pi)
                )
                off = np.clip(off, -0.47, 0.47)
            line = pts + nrm * (off * w)[:, None]
            pen = COPPER if lit > 0.2 and not solid else dark
            self.strokes[pen].append(_clip(line, np.empty(0, dtype=int), keep))

    @staticmethod
    def _page_mm(vsk: vsketch.Vsketch) -> tuple[float, float]:
        w, h = vsk.document.page_size
        px_per_mm = 96 / 25.4
        return w / px_per_mm, h / px_per_mm


if __name__ == "__main__":
    PeacockSketch.display()
