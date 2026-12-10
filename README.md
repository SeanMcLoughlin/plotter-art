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
(1.2.0 plus one change, set in `pyproject.toml` under `[tool.uv.sources]`).
In the viewer, any string param whose value is a `#rrggbb` color gets a
color picker that updates the sketch live. Sketches don't depend on it:
under stock vsketch the same params are plain text boxes.
