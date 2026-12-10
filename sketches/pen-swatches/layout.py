"""
Swatch sheet geometry, shared by the sheet (main.py) and the scan reader
(read_swatches.py), so the reader knows where every patch was drawn.

All units are mm, origin at the page's top-left, y down.
"""

import math
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pens  # noqa: E402  (repo root: reads available_pens.toml)

PENS_FILE = pens.PENS_FILE

PAGES = {
    "9inx12in": (228.6, 304.8),
    "letter": (215.9, 279.4),
    "a4": (210.0, 297.0),
    "11inx14in": (279.4, 355.6),
    "a3": (297.0, 420.0),
}

MARGIN = 12.0
FIDUCIAL = 6.0  # corner mark side
FIDUCIAL_TL = 9.0  # the top-left mark is bigger, to tell which way up a scan is
TITLE_H = 8.0

# Inside a cell, before scaling to the cell height (reference cell is 24 mm).
REF_CELL_H = 24.0
LABEL_Y = 3.0
PATCH = (1.0, 5.5, 19.0, 9.5)  # x, y, w, h of the solid patch read from the scan
LADDER_SPACINGS = (0.6, 1.0, 1.6)  # tint patches, mm between lines
LADDER = (22.0, 5.5, 9.5)  # x, y, side of the first tint patch (2 mm apart)
LINES_X = 22.0  # single and paired lines, under the ladder
LINES_Y = (18.0, 20.5)
BLANK = (1.0, 18.0, 19.0, 4.0)  # paper left blank, read as the paper's white


@dataclass
class Cell:
    pen: dict
    layer: int
    x: float
    y: float
    w: float
    h: float
    k: float  # scale from the reference cell

    def at(self, x: float, y: float) -> tuple[float, float]:
        return self.x + x * self.k, self.y + y * self.k

    def box(self, rect) -> tuple[float, float, float, float]:
        x, y, w, h = rect
        x0, y0 = self.at(x, y)
        return x0, y0, w * self.k, h * self.k


def load_pens() -> list[dict]:
    """Pens from available_pens.toml, skipping dry ones."""
    return pens.load()


def label(pen: dict) -> str:
    tip = f"  {pen['model_tip_mm']:g} mm" if "model_tip_mm" in pen else ""
    return pens.name(pen) + tip


def fiducials(page_w: float, page_h: float) -> list[tuple[float, float, float]]:
    """Corner marks (centre x, centre y, side), clockwise from top-left."""
    m = MARGIN
    return [
        (m + FIDUCIAL_TL / 2, m + FIDUCIAL_TL / 2, FIDUCIAL_TL),
        (page_w - m - FIDUCIAL / 2, m + FIDUCIAL / 2, FIDUCIAL),
        (page_w - m - FIDUCIAL / 2, page_h - m - FIDUCIAL / 2, FIDUCIAL),
        (m + FIDUCIAL / 2, page_h - m - FIDUCIAL / 2, FIDUCIAL),
    ]


def cells(pens: list[dict], page_w: float, page_h: float) -> list[Cell]:
    """One cell per pen, in rows of 2 to 4 columns between the corner marks."""
    x0, x1 = MARGIN, page_w - MARGIN
    y0 = MARGIN + FIDUCIAL_TL + TITLE_H
    y1 = page_h - MARGIN - FIDUCIAL - 3
    cols = max(2, min(4, int((x1 - x0) // 62)))
    rows = max(1, math.ceil(len(pens) / cols))
    w = (x1 - x0) / cols
    h = (y1 - y0) / rows
    k = min(1.0, h / REF_CELL_H, w / 62)
    return [
        Cell(pen, i + 1, x0 + (i % cols) * w, y0 + (i // cols) * h, w, h, k)
        for i, pen in enumerate(pens)
    ]
