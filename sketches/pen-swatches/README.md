# plotter-pen-swatches

A test sheet for every pen in `available_pens.toml` (repo root), and a
reader that measures each pen's real color from a scan of the plotted sheet
and writes it back into the toml.

## 1. Plot the sheet

```sh
uv run vsk run main.py                 # preview
uv run vsk save main.py -n swatches    # SVG into output/
```

Each pen has its own layer, named after it (e.g. `1 - 88/41 Blue 0.4 mm`).
Plot each layer with its pen, then layer 99 (labels and corner marks) with a
dark pen. Each pen's cell has:

- a solid patch, which the reader measures
- a tint ladder: hatching at 0.6, 1.0 and 1.6 mm, to see how the pen tones
- a single line and a pair 0.5 mm apart, to judge line width (record it as
  `line_mm` on the model if it differs from the tip size)

To split the SVG into one file per pen:

```sh
uv run vpype read output/swatches.svg forlayer write "output/swatches_layer%_lid%.svg" end
```

## 2. Read the colors

Scan the sheet (best) or photograph it flat and evenly lit, with all four
corner marks in frame. Rotation and perspective don't matter.

```sh
uv run python read_swatches.py scan.jpg              # print the readings
uv run python read_swatches.py scan.jpg --write      # and update available_pens.toml
```

Pass `--page` if the sheet wasn't 9x12 in. Colors are measured relative to
the paper, so blank paper reads as white. `--write` replaces each pen's
`hex` and marks it `# measured`; nothing else in the file changes. A pen
flagged "barely any ink" wasn't plotted or is drying out.

Plot and read with the same pen list: the reader finds each pen's cell by its
position in `available_pens.toml`, so don't add, remove or reorder pens in
between. Pens marked `status = "dry"` are left off the sheet.
