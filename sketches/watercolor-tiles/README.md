# plotter-watercolor-tiles

A tiled field washed with a gradient from a cool pair of pens to a warm pair
(blue-green to red-yellow by default) that fades
out into the paper. It's an experiment in getting watercolor behavior out of
four pens and hatching.

```sh
uv run vsk run main.py      # interactive viewer with parameter sliders
uv run vsk save main.py     # write an SVG to output/
```

Compare hatching approaches side by side:

```sh
uv run vsk save main.py -p hatch_style dither,flow -p layering cross,interleave
```

## Parameter groups

The panel's parameters are in collapsible sections: Page and scale, Tiling,
Tile shape, Gradient and mix, Bleed, Fade, Hatching, Texture and settling,
Rims and outline, and Pens. Collapse what you're not tuning; a section's
header shows how many of its parameters are locked, and **Unlock all** at the
top of the panel unlocks them all.

## Seeds and temperature

Randomizing is done by the repo's vsketch fork (see the top-level README):
the Temperature next to the seed sets how much Randomize changes the
parameters, and the new values show up in the sliders. This sketch only
says how each parameter may vary, with `random=` on its Param:

- Never: page, margin, scale, hatch spacing and ink, outline mode, pen
  colors, gains and widths.
- Log ranges for sizes (`tile_size` 6 to 30 mm) and noise scales.
- Narrower ranges where the full slider range is mostly unusable (gaps,
  wobble, fade edges, rims, jitter).
- `fade_shape` never randomizes to `none`.

Everything else (tiling, gradient, angles, mixes, hatch style) uses its
whole range or all its options. Each parameter's tooltip ends with its
distribution. From the command line:

```sh
uv run vsk save main.py --seed 0..8 --temperature 0.5
```

## Page size and scale

The composition's sizes (tile size, gaps, margin, noise features) are tuned
for a 9x12 in page. With `scale_with_page` on (the default) they follow the
page's short side, so a 5.5x8.5 in page shows the same composition,
smaller. `scale` zooms the composition on top of that. Pen-sized
settings (hatch spacing, rims, ink strokes) keep their size, since the
pens don't change. `edge_mode = inside` (the default) only draws tiles
that fit entirely inside the margin.

## Pens and layers

The four wash pens and the outline pen are dropdowns of the pens in
`available_pens.toml` (repo root). The preview shows each pen's color, and
each layer is named after its pen, so the SVG says which pen to load:

| Layer | Pen | Default |
|-------|-----|---------|
| 1 | warm pen 1 | 88/44 Yellow |
| 2 | warm pen 2 | 88/40 Red |
| 3 | cool pen 1 | 88/36 Emerald green |
| 4 | cool pen 2 | 88/41 Blue |
| 5 | outline pen (optional) | 88/46 Black |

Randomize picks warm pens for the warm slots and cool pens for the cool
ones (by hue; greys, black and very muted pens are never picked, though you
can still choose them). Measure your pens' real colors with
`sketches/pen-swatches` so the preview matches the plot. Changing
`available_pens.toml` takes effect when `main.py` reloads (save or `touch`
it).

Plot light pens first. To split the SVG into one file per pen:

```sh
uv run vpype read output/main.svg forlayer write "output/main_layer%_lid%.svg" end
```

## Tilings

| Tiling | |
|---|---|
| `diamond`, `square`, `hex`, `triangle` | regular grids |
| `brick`, `herringbone`, `basketweave` | planks |
| `scales` | overlapping fish scales |
| `voronoi` | random organic cells, new for every seed |
| `penrose` | Penrose P3 thick and thin rhombs, from deflating Robinson triangles. Aperiodic: it never repeats, but five-fold stars and suns recur |
| `pinwheel` | Conway-Radin pinwheel: 1:2 right triangles, each split into five smaller copies. Aperiodic, with triangles turned to endlessly many directions (more visible at small tile sizes) |
| `cairo` | Cairo pentagons: pairs form hexagons that cross at right angles |
| `rhombille` | hexagons split into three rhombs, reading as stacked cubes. Try `hatch_align = tile` |
| `sunflower` | Voronoi cells of golden-angle seeds, packed in interlocking spirals like a sunflower head. `hatch_align = tile` hatches around the spirals |

`tile_aspect` is the long side over the short side for diamond, square,
brick and herringbone. For basketweave it is rounded to the number of
planks per block. `tiling_angle` rotates the whole tiling. `hatch_align =
tile` lays each tile's hatching along its long axis, which suits
herringbone, basketweave, rhombille, pinwheel and sunflower.

## How the watercolor effects work

| Watercolor effect      | Plotter version | Params |
|------------------------|-----------------|--------|
| Mixed pigments         | There are no mixed inks. The two pens of each pair mix optically: either each pen hatches at its own angle (`cross`) or the pens share one set of lines and each line switches pen as the mix changes (`interleave`). | `layering`, `cool_mix`, `warm_mix`, `mix_variation`, `cross_spread` |
| Bleeding / wet-in-wet  | The cool-to-warm gradient is warped by smooth noise. Tiles either take one flat color (`bleed` 0, wet-on-dry) or let color drift across them (`bleed` 1). Each tile is also nudged along the gradient. | `bleed`, `bleed_warp`, `bleed_scale`, `tile_jitter` |
| Uneven wash            | Each tile is lightened at random. Pigment settles to the downhill side of a tile (`gravity_angle`), so `flow` hatching fans open on the uphill side. | `value_jitter`, `settle`, `gravity_angle` |
| Pooled edges           | Inset rings along each tile's rim, mostly on its downhill side. | `edge_rings`, `edge_spacing`, `edge_strength`, `pool_side` |
| Granulation            | Fine noise breaks up lines where the ink is thin. | `granulation` |
| Fade to paper          | An ink mask (radial, linear or vignette) with a ragged noise edge. It thins the hatching, shrinks tiles into islands and drops them at random. | `fade_*`, `ragged_scale`, `dissolve`, `fade_shrink` |
| White resist / hand edges | Paper gaps between tiles, rounded corners and wobbly edges. | `gap`, `soften`, `wobble` |
| Line and wash          | One crisp ink line along the true tile edges, each shared edge drawn once. The loose washes float inside without quite meeting it. The ink holds the core of the wash and breaks into dashes before the color fades. | `outline`, `outline_fade`, `outline_width`, `outline_pen`, `line_wobble`, `line_overshoot`, `wash_offset` |

Hatch styles:

- **dither**: straight parallel lines. Density comes from an ordered dither
  over line indices, so half density keeps every other line. Lines end
  where the density drops below their threshold, which frays the edges.
- **flow**: lines are level sets of the running integral of ink density
  across the hatch direction, so spacing is `spacing / density`. Lines
  bunch where ink pools and fan out and bend where it thins.

Outline modes (`outline`, layer 5):

- **line and wash**: an ink drawing with watercolor loosely laid in.
  Each tile edge is its own hand stroke: it bows slightly (`line_wobble`)
  and runs past or stops short of the corners (`line_overshoot`). Each
  wash is laid a little off the drawing (`wash_offset`), so color kisses
  or crosses the line on one side and pulls away on the other. `gap` is
  halved in this mode. Use a
  fine pen (0.1–0.2 mm). Black is bold, while sepia or dark grey sits
  more quietly with the colors. Lower `outline_fade` to carry the ink
  further into the fade.
- **traced**: each painted tile shape outlined. Neighbors get double lines,
  and with a small `gap` they merge into a heavy, stained-glass lattice.

`cool_mix` and `warm_mix` set the share of pen 1 within each pair.
Changing a pen redraws in a few milliseconds, because the strokes are
reused.

`spacing` is the line pitch at full density. Keep it at least about 2× the
pen width, or fine liners bleed into solid color. `*_gain_*` boosts a weak ink
such as yellow.

## Performance

At default settings a param tweak redraws in about 0.04 s, a new seed in
about 0.06 s, and a color change in under 0.01 s.

- The strokes (hatching, rims, outlines) come from compiled kernels in
  `wash.py` (numba). `main.py` prepares tiles and fields as flat arrays.
  The kernels run in parallel chunks of tiles on threads. The first run
  after a change to `wash.py` compiles them, which takes about 4 s, and
  then they are cached in `__pycache__`.
- Tile shapes (wobble, inset, rounded corners) are one vectorized shapely
  call over all tiles.
- Noise is evaluated on grids. Each wave splits into a row term and a
  column term, so the sines are only taken along one row and one column.
  Smooth fields use coarse grids and are upsampled. Granulation is the
  paper's grain, so it is the same for every seed and built once.
- Noise fields, tile geometry (before rotation and placement) and strokes
  (keyed by every param except colors and pen widths) are cached between
  redraws. Each cache entry is published with a single assignment, so
  concurrent draws never see one half-written.
