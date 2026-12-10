"""
Read each pen's color from a scan or photo of the plotted swatch sheet, and
write it into available_pens.toml.

    uv run python read_swatches.py SCAN [--page 9inx12in] [--write]

SCAN can be any image (PNG, JPEG, or HEIC on macOS). A flatbed scan is best;
a photo works if it's evenly lit and the whole sheet is in frame. The sheet
may be rotated or seen at an angle: the four corner marks fix that.

Colors are measured relative to the paper (blank paper reads as white), so
they describe the ink on that paper. Without --write, the readings are only
printed.

Plot and read with the same available_pens.toml: the reader finds each pen's
cell by its position in the list.
"""

import argparse
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import layout  # noqa: E402


def load_image(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".heic", ".heif"):
        # Pillow can't read HEIC; macOS's sips can convert it.
        tmp = Path(tempfile.mkdtemp()) / "scan.png"
        subprocess.run(["sips", "-s", "format", "png", str(path), "--out", str(tmp)],
                       check=True, capture_output=True)
        path = tmp
    return np.asarray(Image.open(path).convert("RGB")).astype(float)


def find_marks(img: np.ndarray, page_w: float, page_h: float) -> np.ndarray:
    """Image positions of the corner marks, in page order (clockwise from the
    page's top-left), from dark, square, solid blobs nearest each image
    corner. The biggest of the four is the page's top-left."""
    gray = img.mean(axis=2)
    h, w = gray.shape
    paper = np.percentile(gray, 90)
    dark = gray < 0.45 * paper
    lab, n = ndimage.label(dark)
    if n == 0:
        raise SystemExit("No dark marks found: is the labels layer plotted?")
    # Expected side if the sheet filled the image; photos show it smaller.
    side = layout.FIDUCIAL * max(w, h) / max(page_w, page_h)
    areas = ndimage.sum(dark, lab, np.arange(1, n + 1))
    cands = []
    for i, sl in enumerate(ndimage.find_objects(lab)):
        bh, bw = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if not (0.3 * side < max(bh, bw) < 2.5 * side):
            continue
        if not 0.75 < bw / bh < 1.33 or areas[i] / (bw * bh) < 0.6:
            continue
        cands.append(i + 1)
    if len(cands) < 4:
        raise SystemExit(f"Found {len(cands)} corner marks, need 4: is the whole sheet in frame?")
    centres = np.array(ndimage.center_of_mass(dark, lab, cands))[:, ::-1]  # (x, y)
    picks = []
    for cx, cy in ((0, 0), (w, 0), (w, h), (0, h)):  # image corners, clockwise
        picks.append(int(np.argmin(np.hypot(centres[:, 0] - cx, centres[:, 1] - cy))))
    if len(set(picks)) < 4:
        raise SystemExit("Couldn't tell the four corner marks apart.")
    k = int(np.argmax([areas[cands[p] - 1] for p in picks]))
    picks = picks[k:] + picks[:k]
    return centres[picks]


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 projective map taking the 4 src points onto the 4 dst points."""
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); rhs.append(u)
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y]); rhs.append(v)
    h = np.linalg.solve(np.array(rows), np.array(rhs))
    return np.append(h, 1).reshape(3, 3)


def sample(img: np.ndarray, H: np.ndarray, box, inset: float = 0.2, n: int = 12) -> np.ndarray:
    """Median color over a grid inside a page-space box (x, y, w, h)."""
    x, y, bw, bh = box
    gx = np.linspace(x + inset * bw, x + (1 - inset) * bw, n)
    gy = np.linspace(y + inset * bh, y + (1 - inset) * bh, max(3, n // 2))
    pts = np.array([(a, b, 1.0) for b in gy for a in gx]) @ H.T
    px = np.clip((pts[:, 0] / pts[:, 2]).round().astype(int), 0, img.shape[1] - 1)
    py = np.clip((pts[:, 1] / pts[:, 2]).round().astype(int), 0, img.shape[0] - 1)
    return np.median(img[py, px], axis=0)


def read(scan: Path, page: str) -> list[tuple[dict, str, float]]:
    """(pen, measured hex, ink contrast against the paper) per pen."""
    page_w, page_h = layout.PAGES[page]
    img = load_image(scan)
    marks = find_marks(img, page_w, page_h)
    H = homography(np.array([(x, y) for x, y, _ in layout.fiducials(page_w, page_h)]), marks)
    cells = layout.cells(layout.load_pens(), page_w, page_h)
    paper = np.median([sample(img, H, c.box(layout.BLANK)) for c in cells], axis=0)
    out = []
    for c in cells:
        rgb = np.clip(sample(img, H, c.box(layout.PATCH)) / paper * 255, 0, 255)
        contrast = float(np.abs(255 - rgb).max() / 255)
        out.append((c.pen, "#%02x%02x%02x" % tuple(int(round(v)) for v in rgb), contrast))
    return out


def write(results, path: Path = layout.PENS_FILE) -> int:
    """Put measured colors into the toml, keeping its layout and comments."""
    text = path.read_text()
    blocks = re.split(r"(?m)^(?=\[\[pens\]\])", text)
    by_key = {(p.get("code") or p["color"]): hx for p, hx, _ in results}
    done = 0
    for i, block in enumerate(blocks):
        if not block.startswith("[[pens]]"):
            continue
        m = re.search(r'(?m)^code\s*=\s*"([^"]*)"', block) or re.search(r'(?m)^color\s*=\s*"([^"]*)"', block)
        if not m or m.group(1) not in by_key:
            continue
        line = f'hex = "{by_key[m.group(1)]}"  # measured'
        if re.search(r"(?m)^hex\s*=", block):
            block = re.sub(r"(?m)^hex\s*=.*$", line, block)
        else:
            block = re.sub(r'(?m)^(color\s*=.*)$', lambda mm: mm.group(1) + "\n" + line, block, count=1)
        blocks[i] = block
        done += 1
    path.write_text("".join(blocks))
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan", type=Path)
    ap.add_argument("--page", default="9inx12in", choices=list(layout.PAGES))
    ap.add_argument("--write", action="store_true", help="update available_pens.toml")
    args = ap.parse_args()
    results = read(args.scan, args.page)
    for pen, hx, contrast in results:
        flag = "  <- barely any ink: not plotted, or pen dry?" if contrast < 0.05 else ""
        print(f"{pen.get('code', ''):8s} {pen['color']:28s} {hx}  (was {pen.get('hex', '-')}){flag}")
    if args.write:
        print(f"Updated {write(results)} pens in {layout.PENS_FILE}")


if __name__ == "__main__":
    main()
