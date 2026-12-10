"""
Peacock pen test sheet.

A small sheet to plot with the pens you're considering, before committing
to a full feather. Same seven layers as main.py, plus labels on layer 8.

  Overprint matrix  every pair of pens. Below the diagonal, both pens draw
                    the same lines (layered: do translucent inks mix?).
                    Above it, they alternate lines (interleaved: do they
                    blend by eye?). The diagonal is each pen alone.
  Gradients         three colour transitions from the feather, done three
                    ways: a hard switch, `blend = interleave` and
                    `blend = layer`.
  Barbules          barbs with no barbules and with barbules at three
                    angles, to see whether ticks read as hairs or wedges.
  Line spacing      one pen at several spacings, to see where lines start
                    to bleed into a solid fill.

Plot layers 1-7 in order (light to dark), then layer 8 (labels) with any
pen.

Run with:  uv run vsk run swatches.py
"""

import math

import numpy as np
import vpype as vp
import vsketch

YGREEN, COPPER, TURQ, GREEN, BLUE, VIOLET, BROWN, LABEL = 1, 2, 3, 4, 5, 6, 7, 8
PENS = (YGREEN, COPPER, TURQ, GREEN, BLUE, VIOLET, BROWN)
# The feather's main colour transitions.
GRADIENTS = [(GREEN, TURQ), (BLUE, VIOLET), (COPPER, GREEN)]


class PeacockSwatchesSketch(vsketch.SketchClass):
    page_size = vsketch.Param("5.5inx8.5in", choices=["5.5inx8.5in", "letter", "a5", "a4"])
    # Spacing of the fill lines in the matrix and gradients, mm.
    spacing = vsketch.Param(0.8, min_value=0.3, max_value=3.0, step=0.05)
    barbule_length = vsketch.Param(2.0, min_value=0.5, max_value=5.0, step=0.1)
    color_ygreen = vsketch.Param("#9cc43a")
    color_copper = vsketch.Param("#b0705c")
    color_turquoise = vsketch.Param("#14a6c8")
    color_green = vsketch.Param("#0c8a50")
    color_blue = vsketch.Param("#2846b8")
    color_violet = vsketch.Param("#4b2482")
    color_brown = vsketch.Param("#5b3b22")
    color_label = vsketch.Param("#111111")
    pen_width = vsketch.Param(0.4, min_value=0.1, max_value=2.0, step=0.05)

    def draw(self, vsk: vsketch.Vsketch) -> None:
        vsk.size(self.page_size, landscape=False)
        vsk.scale("mm")
        self.rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))
        for layer in (*PENS, LABEL):
            vsk.penWidth(f"{self.pen_width}mm", layer)

        self._label("Peacock pen test", 12, 13, size=4.0)
        self._matrix(22, 24, cell=11.0, gap=1.5)
        self._gradients(12, 122)
        self._barbules(12, 172)
        self._spacing_ladder(76, 172)

        colors = {
            YGREEN: self.color_ygreen,
            COPPER: self.color_copper,
            TURQ: self.color_turquoise,
            GREEN: self.color_green,
            BLUE: self.color_blue,
            VIOLET: self.color_violet,
            BROWN: self.color_brown,
            LABEL: self.color_label,
        }
        for lid, layer in vsk.document.layers.items():
            if lid in colors:
                layer.set_property(vp.METADATA_FIELD_COLOR, vp.Color(colors[lid]))

    def finalize(self, vsk: vsketch.Vsketch) -> None:
        vsk.vpype("linesort")

    # ------------------------------------------------------------------

    def _line(self, pen: int, pts) -> None:
        pts = np.asarray(pts, dtype=float)
        self.vsk.stroke(pen)
        self.vsk.polygon(pts[:, 0], pts[:, 1])

    def _label(self, text: str, x: float, y: float, size: float = 2.2, align="left") -> None:
        self.vsk.stroke(LABEL)
        self.vsk.text(text, x, y, size=size, mode="transform", align=align)

    def _rows(self, y: float, h: float) -> np.ndarray:
        return np.arange(y + self.spacing / 2, y + h, self.spacing)

    def _matrix(self, x0: float, y0: float, cell: float, gap: float) -> None:
        step = cell + gap
        for i, pen in enumerate(PENS):
            self._label(str(pen), x0 + i * step + cell / 2, y0 - 2.5, align="center")
            self._label(str(pen), x0 - 3.5, y0 + i * step + cell / 2, align="center")
        for r, row_pen in enumerate(PENS):
            for c, col_pen in enumerate(PENS):
                x, y = x0 + c * step, y0 + r * step
                for j, ly in enumerate(self._rows(y, cell)):
                    seg = [(x, ly), (x + cell, ly)]
                    if r == c:
                        self._line(row_pen, seg)
                    elif r > c:
                        # Layered: both pens on every line.
                        self._line(row_pen, seg)
                        self._line(col_pen, seg)
                    else:
                        # Interleaved: alternate lines.
                        self._line(row_pen if j % 2 == 0 else col_pen, seg)
        y = y0 + len(PENS) * step + 2
        self._label("below diagonal: layered (both pens, same lines)", x0, y)
        self._label("above: interleaved (alternate lines)", x0, y + 3.5)

    def _gradients(self, x0: float, y0: float) -> None:
        width, height, gap, band = 34.0, 7.0, 4.0, 8.0
        methods = ["hard", "interleave", "layer"]
        for g, (a, b) in enumerate(GRADIENTS):
            x = x0 + g * (width + gap)
            self._label(f"{a} > {b}", x + width / 2, y0, align="center")
            for m, method in enumerate(methods):
                y = y0 + 4 + m * (height + 5)
                if g == 0:
                    self._label(method, x, y, size=1.8)
                mid = x + width / 2
                for ly in self._rows(y + 1.5, height):
                    if method == "hard":
                        a_end = b_start = mid
                    elif method == "interleave":
                        a_end = b_start = mid + band * (self.rng.random() - 0.5) * 2
                    else:
                        # Each line carries A past the middle and starts B
                        # before it, by its own amount: they overlap.
                        a_end = mid + band * self.rng.random()
                        b_start = mid - band * self.rng.random()
                    self._line(a, [(x, ly), (a_end, ly)])
                    self._line(b, [(b_start, ly), (x + width, ly)])

    def _barbules(self, x0: float, y0: float) -> None:
        length = 40.0
        for i, angle in enumerate([None, 20.0, 33.0, 45.0]):
            y = y0 + i * 8.5
            self._label("none" if angle is None else f"{angle:.0f} deg", x0, y - 2.5, size=1.8)
            if angle is None:
                self._line(GREEN, [(x0, y), (x0 + length, y)])
                continue
            # Comb as in main.py: out along a barbule and back, alternating
            # sides, one stroke.
            a = math.radians(angle)
            seq = []
            for j, x in enumerate(np.arange(x0, x0 + length, 0.6)):
                seq.append((x, y))
                sgn = 1 if j % 2 else -1
                seq.append((x + self.barbule_length * math.cos(a), y + sgn * self.barbule_length * math.sin(a)))
                seq.append((x, y))
            seq.append((x0 + length, y))
            self._line(GREEN, seq)

    def _spacing_ladder(self, x0: float, y0: float) -> None:
        length = 50.0
        for i, sp in enumerate([0.4, 0.6, 0.9, 1.2]):
            y = y0 + i * 8.5
            self._label(f"{sp} mm", x0, y - 2.5, size=1.8)
            for ly in np.arange(y - 1.5, y + 3.0, sp):
                self._line(BLUE, [(x0, ly), (x0 + length, ly)])


if __name__ == "__main__":
    PeacockSwatchesSketch.display()
