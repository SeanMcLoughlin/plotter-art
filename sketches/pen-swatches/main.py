"""
Pen swatches.

A test sheet for every pen in available_pens.toml (repo root), to plot,
scan, and read back with read_swatches.py, which writes each pen's real
color on paper into the toml.

Each pen gets its own layer (named after the pen) and a cell with:
  * a solid patch: read by read_swatches.py for the pen's color
  * a tint ladder: hatching at three spacings, to see how the pen tones
  * a single line and a pair of lines 0.5 mm apart, to judge line width
Labels and the four corner marks are on layer 99: plot it last, with a
dark pen. The top-left mark is bigger, so the reader knows which way up
the scan is.

Run with:  uv run vsk run main.py
"""

import math
import sys
from pathlib import Path

import numpy as np
import shapely
import vpype as vp
import vsketch

sys.path.insert(0, str(Path(__file__).parent))
import importlib

import layout  # noqa: E402

# `vsk run` reloads this file on save but not layout.py; pick up its edits too.
importlib.reload(layout)

LABELS = 99


class PenSwatchesSketch(vsketch.SketchClass):
    page_size = vsketch.Param("9inx12in", choices=list(layout.PAGES), random=False, description=(
        "Paper for the sheet. Pass the same size to read_swatches.py.\n\n"
        "Larger pages fit more columns of pens."
    ))
    solid_spacing = vsketch.Param(0.25, min_value=0.1, max_value=1.0, step=0.05, random=False, description=(
        "Line spacing of each pen's solid patch, mm. It should be below the "
        "pen's line width so the patch plots as solid ink, which is what the "
        "scan reader measures.\n\n"
        "Small: solid, but slow and can wet the paper.\n"
        "Large: stripes; the reading then mixes ink and paper."
    ))
    pen_width = vsketch.Param(0.35, min_value=0.1, max_value=2.0, step=0.05, random=False, description=(
        "Line width used for the preview only, mm."
    ))

    def draw(self, vsk: vsketch.Vsketch) -> None:
        page_w, page_h = layout.PAGES[self.page_size]
        vsk.size(f"{page_w}mmx{page_h}mm", landscape=False, center=False)
        vsk.scale("mm")
        pens = layout.load_pens()
        cells = layout.cells(pens, page_w, page_h)

        vsk.stroke(LABELS)
        vsk.text(
            "Pen swatches - plot each layer with its pen, then layer 99 (labels, "
            "corner marks) with a dark pen",
            layout.MARGIN + layout.FIDUCIAL_TL + 4, layout.MARGIN + 6,
            size=2.6, mode="transform",
        )
        for cx, cy, side in layout.fiducials(page_w, page_h):
            self._fill(LABELS, cx - side / 2, cy - side / 2, side, side, 0.25)

        for cell in cells:
            vsk.stroke(LABELS)
            lx, ly = cell.at(1.0, layout.LABEL_Y)
            vsk.text(layout.label(cell.pen), lx, ly, size=2.2 * cell.k, mode="transform")
            self._fill(cell.layer, *cell.box(layout.PATCH), self.solid_spacing)
            x, y, side = layout.LADDER
            for i, spacing in enumerate(layout.LADDER_SPACINGS):
                bx, by, bw, bh = cell.box((x + i * (side + 2.0), y, side, side))
                self._hatch45(cell.layer, bx, by, bw, spacing)
            x0, ya = cell.at(layout.LINES_X, layout.LINES_Y[0])
            x1, _ = cell.at(layout.LINES_X + 32.5, 0)
            _, yb = cell.at(0, layout.LINES_Y[1])
            self._line(cell.layer, [(x0, ya), (x1, ya)])
            self._line(cell.layer, [(x0, yb), (x1, yb)])
            self._line(cell.layer, [(x0, yb + 0.5), (x1, yb + 0.5)])

        for cell in cells:
            layer = vsk.document.layers.get(cell.layer)
            if layer is None:
                continue
            # vpype reads a layer's number from the first number in its name,
            # so the layer number leads ("88/41 Blue" alone would become 88).
            layer.set_property(vp.METADATA_FIELD_NAME, f"{cell.layer} - {layout.label(cell.pen)}")
            layer.set_property(vp.METADATA_FIELD_COLOR, vp.Color(cell.pen.get("hex", "#888888")))
            layer.set_property(vp.METADATA_FIELD_PEN_WIDTH, self.pen_width * 96 / 25.4)
        labels = vsk.document.layers.get(LABELS)
        if labels is not None:
            labels.set_property(vp.METADATA_FIELD_NAME, f"{LABELS} - labels and corner marks")
            labels.set_property(vp.METADATA_FIELD_COLOR, vp.Color("#111111"))

    def finalize(self, vsk: vsketch.Vsketch) -> None:
        vsk.vpype("linesort")

    # ------------------------------------------------------------------

    def _line(self, layer: int, pts) -> None:
        pts = np.asarray(pts, dtype=float)
        self.vsk.stroke(layer)
        self.vsk.polygon(pts[:, 0], pts[:, 1])

    def _fill(self, layer: int, x: float, y: float, w: float, h: float, spacing: float) -> None:
        """Back-and-forth horizontal lines: one stroke, so the pen stays down."""
        ys = np.arange(y + spacing / 2, y + h, spacing)
        pts = []
        for i, yy in enumerate(ys):
            a, b = (x, x + w) if i % 2 == 0 else (x + w, x)
            pts += [(a, yy), (b, yy)]
        self._line(layer, pts)

    def _hatch45(self, layer: int, x: float, y: float, side: float, spacing: float) -> None:
        square = shapely.box(x, y, x + side, y + side)
        d = spacing * math.sqrt(2)
        for c in np.arange(-side + d / 2, side, d):
            seg = square.intersection(
                shapely.LineString([(x + c, y), (x + c + side, y + side)])
            )
            if not seg.is_empty and seg.length > 0:
                self._line(layer, np.asarray(seg.coords))


if __name__ == "__main__":
    PenSwatchesSketch.display()
