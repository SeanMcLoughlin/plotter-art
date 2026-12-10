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
- **One redraw at a time:** changes made while a redraw runs are merged into
  one follow-up redraw, so fast changes don't pile up or leave a stale
  drawing showing.

Sketches that pass `description=` need the fork; stock vsketch rejects
the argument.
