# plotter-art

Pen plotter sketches in a uv workspace.

## Run a sketch

```sh
cd sketches/<name>
uv run vsk run main.py      # interactive viewer
uv run vsk save main.py     # SVG into output/
```

## Add a sketch

```sh
uv init --app sketches/<name>
cd sketches/<name> && uv add vsketch numpy "pyside6<6.10"
```

## Pens

`available_pens.toml` lists every pen available for plotting (brand,
model, tip size, color code and name, and how the ink looks on paper).
Sketches read it through `pens.py`:

```python
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
import pens

for pen in pens.load():
    pens.name(pen), pen.get("hex"), pens.side(pen)  # "88/41 Blue", "#...", "cool"
```

`sketches/pen-swatches` plots a test sheet of every pen and reads the real
colors back from a scan into the toml.

## vsketch fork

The workspace uses [a fork of vsketch](https://github.com/SeanMcLoughlin/vsketch/tree/color-param)
(1.2.0 plus viewer improvements), set in `pyproject.toml` under `[tool.uv.sources]`:

- **Color picker:** any string param whose value is a `#rrggbb` color gets a
  swatch that opens a color dialog and updates the sketch live.
- **Descriptions:** `vsketch.Param(..., description="...")` is shown as a
  tooltip on the parameter's name and input. Blank lines start paragraphs,
  newlines break lines, and a short `label:` at the start of a line is bold.
- **Reset buttons:** each parameter has a reset button that restores its
  declared default. It is greyed out while the parameter is at its default.
- **Temperature:** a Temperature setting next to the seed decides how much
  Randomize changes the parameters. Each parameter changes with probability
  equal to the temperature, moving that fraction of the way from the value
  you set by hand toward a sample of its distribution. The new values are
  written into the sliders, temperature 0 restores your values, a lock
  toggle per parameter keeps it fixed, and Keep adopts the current values.
  Distributions default to a bounded number's whole range, all of a
  choice's options, or 50/50 for checkboxes (unbounded numbers and text are
  never randomized). Override them per parameter with `random=False`,
  `vsketch.Range(lo, hi, log=True)`, a list of options, or
  `vsketch.Custom(fn)`. `vsk save --temperature T` does the same from the
  command line.
- **Groups:** `vsketch.Param(..., group="Tiling")` puts a parameter in a
  collapsible section of the panel. Sections appear in the order their first
  parameter is declared, stay collapsed across reloads, and show how many of
  their parameters are locked. An **Unlock all** button at the top unlocks
  every locked parameter.
- **Likes you can reload:** LIKE! also writes the parameters to a `.json`
  next to the SVG. The Configs box has a **Load file...** button that loads a
  config, or any vsketch SVG (the parameters are embedded in it), restoring
  the parameters it was made with. Parameters the sketch no longer has are
  ignored.
- **One redraw at a time:** changes made while a redraw runs are merged into
  one follow-up redraw, so fast changes don't pile up or leave a stale
  drawing showing.

Sketches that pass `description=`, `random=` or `group=` need the fork;
stock vsketch rejects those arguments.
