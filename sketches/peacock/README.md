# plotter-peacock

A peacock tail feather (or a fan of them), drawn barb by barb in seven
pens. It sits in portrait, tilted a little off vertical.

```sh
uv run vsk run main.py      # interactive viewer with parameter sliders
uv run vsk save main.py     # write an SVG to output/
```

## How it works

- **Rachis.** A gently bowed shaft. `bend` sets the bow and `tilt` the lean.
  It is filled with a few lines in one stroke, tapering to the tip.
- **Barbs.** Barbs leave the rachis on both sides every `barb_spacing` mm and
  curve as they go out (`*_angle`, `*_curl`). Near the tip they fan upward to
  close the top of the oval. A ripple runs through neighbouring barbs together
  (`waviness`, `wave_length`, `wave_drift`), so they flow without crossing.
  Each barb stops at the feather's outline: the eye's oval vane
  (`vane_width`, `vane_height`) joined to the loose lower barbs
  (`herl_width`). `fringe` and `strays` make that edge ragged. Neighbouring
  barbs gather into locks (`*_clump`), and `herl_gaps` opens gaps in the
  lower part. On top of that, each barb flutters on its own (`flutter`,
  `flutter_scale`), enough to cross its neighbours if turned up, and a few
  curl over at the tip (`hooks`, `hook_angle`).
- **Barbs are plain lines by default.** With one pen width, barbules plot as
  heavy as the barbs, and each one is a 180° turn that wears fibre tips.
  So the barbs carry the drawing, as long flowing strokes, and the eye
  gets its colour from barbs packed closer together (`eye_barb_spacing`).
- **Barbules (optional).** `barbules` = `eye` or `everywhere` adds a comb
  of barbules, alternating sides. The pen goes out along a barbule, back
  to the barb and on to the next, so a whole barb is still one stroke per
  colour.
- **The eye.** It's made of the barbs themselves, not drawn as rings. Every
  barbule takes its pen from the zone it sits in: deep violet core
  (kidney-shaped, notched where the rachis enters), blue, copper, green
  ring, a violet arc over the top, green-gold fringe. The zones are
  nested, off-centre ovals (`ZONES` in `main.py`). Each barb's boundaries
  are jittered (`eye_jitter`) and its left and right barbules switch pens
  independently, so the edges come out soft and frayed.
- **Gradients.** Where two colours meet (eye boundaries, shimmer patches),
  `blend` picks how:
  - `layer` (default): across a band `color_blend` wide, barbs are drawn
    in both pens, overlapping by a different amount per barb. Translucent
    inks (most fineliners) mix on the paper, so this gives real blended
    colour.
  - `interleave`: each barb switches pen at its own point in the band.
    For opaque inks (gel, metallic, on black paper) that don't mix. Up
    close it reads as a speckled edge, and only blends from a distance.

  The on-screen preview can't show ink mixing: overlapping lines show as
  whichever pen is on top. Plot `swatches.py` to see the real thing.
  `shimmer_dither` sets how wide the shimmer bands are, and
  `tip_gradient` drifts colour along each barb.
- **Iridescence.** Outside the eye, smooth noise picks yellow-green, green
  or turquoise (`shimmer_scale`, `shimmer_bias`). The mix leans bluer around
  the eye and yellower lower down, and the base of each lower barb is copper.
- **Light.** Barbs on the side of the feather facing `light_angle` (or,
  with barbules, barbules on the side of each barb facing it) move a pen
  lighter (green → yellow-green, blue → turquoise), and those facing away
  a pen darker (green → brown, blue → violet). Each barb has its own
  threshold, so the effect dithers across barbs. `shading` sets the
  strength, and `base_shadow` darkens the barb bases near the shaft.
- **Shaft.** Fibres running its length: a continuous dark shadow edge and
  groove, with the rest breaking up and turning copper toward the lit
  side (`rachis_fibres`), so the highlight is made of gaps.
- **Bouquet.** `feathers` fans several feathers out from one base. Each
  one gets its own seed, a length up to `length_jitter` shorter, a lean
  `fan_spread` degrees from its neighbour, and a slide down its shaft
  (`stagger`), so the eyes sit at different heights. With `occlusion`, a
  feather in front hides what's behind its eye. Loose barbs stay
  see-through, as in a real bunch.

`fit` scales the feather to fill the page inside `margin`. Barbule length
and spacing are in page millimetres and are not scaled, so on a smaller
page raise `barb_spacing` to keep it from filling in.

## Test sheet

`swatches.py` is a small sheet (5.5×8.5 in) to plot with the pens you're
considering before committing to a full feather:

```sh
uv run vsk run swatches.py
```

- **Overprint matrix**: every pair of pens. Below the diagonal both pens
  draw the same lines (do they mix?), above it they alternate lines (do
  they blend by eye?).
- **Gradients**: three of the feather's colour transitions, each as a
  hard switch, `interleave` and `layer`.
- **Barbules**: no barbules, and barbules at 20°, 33° and 45°.
- **Line spacing**: one pen from 0.4 to 1.2 mm apart, to see where lines
  bleed into solid. Use it to set `eye_barb_spacing`.

It uses the same layers as the feather, plus labels on layer 8.

## Layers

| Layer | Pen          |
|-------|--------------|
| 1     | yellow-green |
| 2     | copper       |
| 3     | turquoise    |
| 4     | green        |
| 5     | blue         |
| 6     | violet       |
| 7     | brown        |

Plot them in order, light to dark, without moving the paper. The rachis
pen (`rachis_pen`) can move the shaft onto the copper or green layer.
The brown layer also carries the darkest shadow barbules. To split into one SVG per pen:

```sh
uv run vpype read output/main.svg forlayer write "output/main_layer%_lid%.svg" end
```

## Tuning tips

- Barbules only read as hairs once they clear the barb. With pen width
  `w`, a barbule stays merged with its barb for about `w / sin(angle)` mm.
  Within that distance the two lines overlap and the ink fills in as a
  little wedge. Keep `barbule_length` well beyond that distance. The
  defaults (33°, 2 mm) give about 1.3 mm of free hair with a 0.4 mm pen.
  With a finer pen you can lower the angle and get a softer, more
  feathery look.
- Density is the main lever. If the eye floods into solid colour, raise
  `barb_spacing` or `barbule_spacing`, or shorten `barbule_length`.
- Set the `color_*` params from swatches of your real pens so the preview
  matches.
- The seed is vsketch's own (the viewer's Seed box and Randomize button,
  or `--seed` on `vsk save`, stored as `__seed__` in saved configs). Each
  seed also nudges the shape, colour and light params around their set
  values, so Randomize gives a noticeably different feather each time.
  `variation` sets how far (0 = use the params exactly). Barb and barbule
  density and pen settings are never nudged. See `VARIATION` in `main.py`.
  To compare seeds side by side: `uv run vsk save main.py --seed 0..8`.
