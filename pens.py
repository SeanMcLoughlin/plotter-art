"""
The pens in available_pens.toml, for any sketch:

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
    import pens

    for pen in pens.load():
        print(pens.name(pen), pen.get("hex"), pens.side(pen))

Each pen is its [[pens]] entry merged with its model's fields, prefixed
"model_" (e.g. pen["model_tip_mm"]). Dry pens are skipped.
"""

import colorsys
import tomllib
from pathlib import Path

PENS_FILE = Path(__file__).resolve().parent / "available_pens.toml"


def load(path: Path = PENS_FILE, include_dry: bool = False) -> list[dict]:
    """Pens in file order, or [] if the file doesn't exist."""
    if not path.exists():
        return []
    with open(path, "rb") as fp:
        data = tomllib.load(fp)
    models = data.get("models", {})
    out = []
    for pen in data.get("pens", []):
        if pen.get("status", "good") == "dry" and not include_dry:
            continue
        model = models.get(pen["model"], {})
        out.append({**{f"model_{k}": v for k, v in model.items()}, **pen})
    return out


def name(pen: dict) -> str:
    """Short unique name, e.g. "88/41 Blue"."""
    return " ".join(p for p in (pen.get("code", ""), pen["color"]) if p)


def side(pen: dict) -> str:
    """"warm", "cool" or "neutral" (too little color to be either), from the
    pen's hex: reds, oranges, yellows and pinks are warm; greens, blues and
    violets are cool."""
    hx = pen.get("hex")
    if not hx:
        return "neutral"
    r, g, b = (int(hx[i:i + 2], 16) / 255 for i in (1, 3, 5))
    if max(r, g, b) - min(r, g, b) < 0.12:
        return "neutral"
    hue = colorsys.rgb_to_hls(r, g, b)[0] * 360
    return "warm" if hue < 75 or hue >= 300 else "cool"
