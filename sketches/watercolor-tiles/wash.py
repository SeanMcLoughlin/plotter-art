"""
Compiled stroke generation for watercolor-tiles.

Kept in its own module (not main.py) because vsketch loads sketches as
dynamic modules, which numba can't cache compiled code for. main.py
reloads it on every run, so `vsk run` picks up edits here too.

Everything works on flat arrays:

  * Fields: the (ny, nx, C) float32 stack from main.py, sampled bilinearly.
  * Polygons: rings of vertices (each closed, last point = first), with
    `ring_off[r]:ring_off[r + 1]` the vertices of ring r and
    `tile_ring[i]:tile_ring[i + 1]` the rings of tile i.
  * Polylines: points with `off[k]:off[k + 1]` the points of line k.
  * Output strokes: (pts, starts, lays, cnt). Stroke k is
    pts[starts[k]:starts[k] + length] in pen layer lays[k]; cnt holds
    (points used, strokes used, overflow flag). On overflow the kernel
    keeps counting, so the caller can retry with exact sizes.

The kernels release the GIL, so main.py runs chunks of tiles on threads.
"""

import math

import numpy as np
from numba import njit

# Field channels (match main.py).
F_T, F_COOL, F_WARM, F_FADE, F_GRAN, F_FRAY = 0, 1, 2, 3, 4, 5
N_DENS_CH = 4  # channels the density needs (T, COOL, WARM, FADE)
N_CH = 6  # channels the strokes need (+ GRAN, FRAY)

GOLDEN = 0.6180339887498949
OUTLINE = 5

# Global params, `gp`.
G_BLEED = 0
G_LO = 1
G_HI = 2
G_INK = 3
G_GAIN = 4  # 4..7, one per wash pen
G_SETTLE = 8
G_GX = 9
G_GY = 10
G_GRAN = 11
G_FRAY = 12
G_SPACING = 13
G_STEP = 14
G_RES = 15
G_EDGE_STRENGTH = 16
G_EDGE_RINGS = 17
G_POOL_SIDE = 18
G_OUTLINE_FADE = 19
G_DESPECKLE = 20
G_FLOW = 21
G_CROSS = 22
N_GP = 23

# Tile params, `tp` columns.
T_T, T_COOL, T_WARM, T_DT, T_INK, T_G0, T_G1 = 0, 1, 2, 3, 4, 5, 6
N_TP = 7

# Polyline kinds.
K_RING, K_TRACED, K_LINE = 0, 1, 2


@njit(cache=True, nogil=True)
def _smooth(e0, e1, x):
    t = (x - e0) / max(e1 - e0, 1e-6)
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


@njit(cache=True, nogil=True)
def _frac(x):
    return x - math.floor(x)


@njit(cache=True, nogil=True)
def _vdc(k):
    """Base-2 van der Corput threshold for line index k."""
    k = k % 65536
    out = 0.0
    f = 0.5
    for _ in range(16):
        out += (k & 1) * f
        k >>= 1
        f *= 0.5
    return out


@njit(cache=True, nogil=True)
def _sample(field, res, x, y, f, nch):
    ny, nx, _ = field.shape
    fx = min(max(x / res, 0.0), nx - 1.001)
    fy = min(max(y / res, 0.0), ny - 1.001)
    ix = int(fx)
    iy = int(fy)
    tx = fx - ix
    ty = fy - iy
    for c in range(nch):
        a = field[iy, ix, c] * (1 - tx) + field[iy, ix + 1, c] * tx
        b = field[iy + 1, ix, c] * (1 - tx) + field[iy + 1, ix + 1, c] * tx
        f[c] = a * (1 - ty) + b * ty


@njit(cache=True, nogil=True)
def _density(gp, tp, i, x, y, f, d):
    """Per-pen ink density at (x, y) in tile i into d[0..3]; returns the
    downhill position (0 uphill edge, 1 downhill edge)."""
    b = gp[G_BLEED]
    t = b * f[F_T] + (1 - b) * tp[i, T_T] + tp[i, T_DT]
    cool = b * f[F_COOL] + (1 - b) * tp[i, T_COOL]
    warm = b * f[F_WARM] + (1 - b) * tp[i, T_WARM]
    w = _smooth(gp[G_LO], gp[G_HI], t)
    g0 = tp[i, T_G0]
    g1 = tp[i, T_G1]
    dh = (x * gp[G_GX] + y * gp[G_GY] - g0) / max(g1 - g0, 1e-6)
    dh = min(max(dh, 0.0), 1.0)
    load = gp[G_INK] * tp[i, T_INK] * f[F_FADE] * (1 - gp[G_SETTLE] * (1 - dh))
    d[0] = w * warm
    d[1] = w * (1 - warm)
    d[2] = (1 - w) * cool
    d[3] = (1 - w) * (1 - cool)
    for k in range(4):
        d[k] = min(max(d[k] * gp[G_GAIN + k] * load, 0.0), 1.0)
    return dh


@njit(cache=True, nogil=True)
def _pick(d, r):
    """Pen layer (1..4) chosen with probability proportional to density,
    with r in [0, 1) as the dice."""
    tot = max(d[0] + d[1] + d[2] + d[3], 1e-9)
    cum = 0.0
    idx = 0
    for k in range(3):
        cum += d[k] / tot
        if r > cum:
            idx += 1
    return idx + 1


@njit(cache=True, nogil=True)
def _dry(gp, f, dens):
    """Granulation: thin ink breaks up, full ink stays solid."""
    return 0.5 + 0.5 * f[F_GRAN] >= gp[G_GRAN] * (1 - dens)


@njit(cache=True, nogil=True)
def _ink_keep(gp, f):
    of = gp[G_OUTLINE_FADE]
    o = _smooth(of - 0.15, of + 0.15, f[F_FADE])
    return (0.5 + 0.5 * f[F_GRAN] < o) and (f[F_FADE] > 0.02)


@njit(cache=True, nogil=True)
def _despeckle(lab, n, min_len):
    """Fold runs shorter than min_len into the run before them, so a line
    doesn't flicker between pens."""
    i = 0
    while i < n:
        j = i
        while j < n and lab[j] == lab[i]:
            j += 1
        if j - i < min_len and not (i == 0 and j == n):
            v = lab[i - 1] if i > 0 else lab[j]
            for k in range(i, j):
                lab[k] = v
        i = j


@njit(cache=True, nogil=True)
def _put(px, py, a, b, lay, close, pts, starts, lays, cnt):
    n = b - a + (1 if close else 0)
    p0 = cnt[0]
    s0 = cnt[1]
    if p0 + n <= pts.shape[0] and s0 < lays.shape[0]:
        for k in range(a, b):
            pts[p0 + k - a, 0] = px[k]
            pts[p0 + k - a, 1] = py[k]
        if close:
            pts[p0 + n - 1, 0] = px[a]
            pts[p0 + n - 1, 1] = py[a]
        starts[s0] = p0
        lays[s0] = lay
    else:
        cnt[2] = 1
    cnt[0] += n
    cnt[1] += 1


@njit(cache=True, nogil=True)
def _emit(px, py, keep, lay, n, closed, pts, starts, lays, cnt):
    """Write the kept runs of a sampled line, split where the pen changes.
    Runs shorter than 3 points are dropped. A closed line kept whole in one
    pen is written closed."""
    if closed and n >= 2:
        whole = True
        for k in range(n):
            if not keep[k] or lay[k] != lay[0]:
                whole = False
                break
        if whole:
            _put(px, py, 0, n, lay[0], True, pts, starts, lays, cnt)
            return
    i = 0
    while i < n:
        if not keep[i]:
            i += 1
            continue
        j = i + 1
        while j < n and keep[j] and lay[j] == lay[i]:
            j += 1
        if j - i >= 3:
            _put(px, py, i, j, lay[i], False, pts, starts, lays, cnt)
        i = j


# ----------------------------------------------------------------------
# Polygon scanlines (in a hatch frame: a along the hatch, b across it)
# ----------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _crossings(A, B, ring_off, r0, r1, v0, value, out):
    """Sorted `A` coordinates where the polygon's edges cross B == value."""
    nc = 0
    for r in range(r0, r1):
        s = ring_off[r] - v0
        e = ring_off[r + 1] - v0
        for k in range(s, e - 1):
            b0 = B[k]
            b1 = B[k + 1]
            if (b0 <= value) != (b1 <= value):
                out[nc] = A[k] + (value - b0) / (b1 - b0) * (A[k + 1] - A[k])
                nc += 1
    out[:nc].sort()
    return nc


@njit(cache=True, nogil=True)
def _inside(A, B, ring_off, r0, r1, v0, a, b):
    """Even-odd point-in-polygon for (a, b) in the hatch frame."""
    c = False
    for r in range(r0, r1):
        s = ring_off[r] - v0
        e = ring_off[r + 1] - v0
        for k in range(s, e - 1):
            b0 = B[k]
            b1 = B[k + 1]
            if (b0 <= b) != (b1 <= b):
                if a < A[k] + (b - b0) / (b1 - b0) * (A[k + 1] - A[k]):
                    c = not c
    return c


# ----------------------------------------------------------------------
# Hatching
# ----------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _line(field, gp, tp, i, pen, px, py, n, tau, r0, flow, pts, starts, lays, cnt):
    """Gate and colour one clipped hatch line of n points, then emit it.
    pen >= 0: that pen only ("cross"); pen < 0: pens picked point by point
    ("interleave") using r0 as this line's base dice."""
    f = np.empty(N_CH)
    d = np.empty(4)
    keep = np.empty(n, dtype=np.bool_)
    lay = np.empty(n, dtype=np.int64)
    res = gp[G_RES]
    for k in range(n):
        _sample(field, res, px[k], py[k], f, N_CH)
        _density(gp, tp, i, px[k], py[k], f, d)
        if pen >= 0:
            own = d[pen]
            lay[k] = pen + 1
        else:
            own = d[0] + d[1] + d[2] + d[3]
            lay[k] = _pick(d, _frac(r0 + gp[G_FRAY] * f[F_FRAY]))
        if flow:
            keep[k] = own > 0.01 and _dry(gp, f, own)
        else:
            keep[k] = own * (1 + gp[G_GRAN] * f[F_GRAN]) > tau
    if pen < 0:
        _despeckle(lay, n, int(gp[G_DESPECKLE]))
    _emit(px, py, keep, lay, n, False, pts, starts, lays, cnt)


@njit(cache=True, nogil=True)
def _dither(field, gp, tp, i, pen, phase, ux, uy, pu, pn, ring_off, r0, r1, v0,
            pts, starts, lays, cnt):
    """Straight lines every `spacing`, indexed from the page origin; line k
    survives where density beats its ordered-dither threshold."""
    sp = gp[G_SPACING]
    step = gp[G_STEP]
    nx_, ny_ = -uy, ux
    buf = np.empty(pu.shape[0])
    piece = 0
    for k in range(math.ceil(pn.min() / sp), math.floor(pn.max() / sp) + 1):
        v = k * sp
        nc = _crossings(pu, pn, ring_off, r0, r1, v0, v, buf)
        tau = _frac(_vdc(k) + phase)
        for c in range(0, nc - 1, 2):
            ua = buf[c]
            L = buf[c + 1] - ua
            if L <= 1e-9:
                continue
            m = int(math.ceil(L / step))
            px = np.empty(m + 1)
            py = np.empty(m + 1)
            for s in range(m + 1):
                u = ua + L * s / m
                px[s] = u * ux + v * nx_
                py[s] = u * uy + v * ny_
            _line(field, gp, tp, i, pen, px, py, m + 1, tau,
                  _frac(piece * GOLDEN + phase), False, pts, starts, lays, cnt)
            piece += 1


@njit(cache=True, nogil=True)
def _flow(field, gp, tp, i, pen, phase, ux, uy, pu, pn, ring_off, r0, r1, v0,
          pts, starts, lays, cnt):
    """Lines as level sets of the running integral of density across the
    hatch: spacing = spacing / density, so lines fan out where ink thins.
    Density never goes negative, so each level is a function v(u): found
    column by column, then clipped to the polygon."""
    sp = gp[G_SPACING]
    step = gp[G_STEP]
    fres = gp[G_RES]
    res = min(max(sp / 2, 0.15), 0.5)
    nx_, ny_ = -uy, ux
    umin = pu.min() - res
    vmin = pn.min() - res
    nu = int(math.ceil((pu.max() + 2 * res - umin) / res))
    nv = int(math.ceil((pn.max() + 2 * res - vmin) / res))
    if nu < 2 or nv < 2:
        return

    # Running integral F[v, u] of the density across the hatch.
    f = np.empty(N_CH)
    d = np.empty(4)
    F = np.empty((nv, nu))
    for ju in range(nu):
        u = umin + ju * res
        acc = 0.0
        for jv in range(nv):
            v = vmin + jv * res
            x = u * ux + v * nx_
            y = u * uy + v * ny_
            _sample(field, fres, x, y, f, N_DENS_CH)
            _density(gp, tp, i, x, y, f, d)
            own = d[pen] if pen >= 0 else d[0] + d[1] + d[2] + d[3]
            acc += own
            F[jv, ju] = (acc - own / 2) * res / sp + phase

    # Where each column is inside the polygon.
    nvert = pu.shape[0]
    colc = np.empty((nu, nvert))
    coln = np.empty(nu, dtype=np.int64)
    for ju in range(nu):
        coln[ju] = _crossings(pn, pu, ring_off, r0, r1, v0, umin + ju * res, colc[ju])

    lo = math.ceil(F.min())
    hi = math.floor(F.max())
    cv = np.empty(nu)  # v of the level per column (nan where it doesn't reach)
    piece = 0
    for level in range(lo, hi + 1):
        for ju in range(nu):
            if F[0, ju] > level or F[nv - 1, ju] < level:
                cv[ju] = np.nan
                continue
            jv = 0
            while F[jv, ju] < level:
                jv += 1
            if jv == 0:
                cv[ju] = vmin
            else:
                f0 = F[jv - 1, ju]
                f1 = F[jv, ju]
                t = (level - f0) / (f1 - f0) if f1 > f0 else 0.0
                cv[ju] = vmin + (jv - 1 + t) * res

        ju = 0
        while ju < nu:
            if np.isnan(cv[ju]):
                ju += 1
                continue
            # A run of columns where the level exists: one contour line.
            je = ju
            while je + 1 < nu and not np.isnan(cv[je + 1]):
                je += 1
            # Resample it every STEP and mark which points are inside.
            total = 1
            for j in range(ju, je):
                seg = math.hypot(res, cv[j + 1] - cv[j])
                total += max(1, int(math.ceil(seg / step)))
            au = np.empty(total)
            av = np.empty(total)
            ins = np.empty(total, dtype=np.bool_)
            q = 0
            prev_in = False
            for j in range(ju, je + 1):
                inj = False
                for c in range(coln[j]):
                    if colc[j, c] <= cv[j]:
                        inj = not inj
                if j > ju:
                    seg = math.hypot(res, cv[j] - cv[j - 1])
                    m = max(1, int(math.ceil(seg / step)))
                    for s in range(1, m):
                        t = s / m
                        au[q] = umin + (j - 1 + t) * res
                        av[q] = cv[j - 1] + t * (cv[j] - cv[j - 1])
                        ins[q] = inj and prev_in
                        q += 1
                au[q] = umin + j * res
                av[q] = cv[j]
                ins[q] = inj
                q += 1
                prev_in = inj

            # Each inside run is a hatch line; pull its ends onto the edge.
            a = 0
            while a < q:
                if not ins[a]:
                    a += 1
                    continue
                b = a
                while b + 1 < q and ins[b + 1]:
                    b += 1
                if b > a:
                    n = b - a + 1
                    px = np.empty(n)
                    py = np.empty(n)
                    for s in range(n):
                        px[s] = au[a + s]
                        py[s] = av[a + s]
                    if a > 0:
                        _to_edge(pu, pn, ring_off, r0, r1, v0, px, py, 0, au[a - 1], av[a - 1])
                    if b + 1 < q:
                        _to_edge(pu, pn, ring_off, r0, r1, v0, px, py, n - 1, au[b + 1], av[b + 1])
                    for s in range(n):
                        uu = px[s]
                        vv = py[s]
                        px[s] = uu * ux + vv * nx_
                        py[s] = uu * uy + vv * ny_
                    _line(field, gp, tp, i, pen, px, py, n, 0.0,
                          _frac(piece * GOLDEN + phase), True, pts, starts, lays, cnt)
                    piece += 1
                a = b + 1
            ju = je + 1


@njit(cache=True, nogil=True)
def _to_edge(pu, pn, ring_off, r0, r1, v0, au, av, k, ou, ov):
    """Move point k (inside) toward the outside point (ou, ov) until it sits
    on the polygon edge, by bisection."""
    iu, iv = au[k], av[k]
    for _ in range(8):
        mu = (iu + ou) / 2
        mv = (iv + ov) / 2
        if _inside(pu, pn, ring_off, r0, r1, v0, mu, mv):
            iu, iv = mu, mv
        else:
            ou, ov = mu, mv
    au[k] = iu
    av[k] = iv


@njit(cache=True, nogil=True)
def hatch(t0, t1, field, gp, tp, angles, phases, rings, ring_off, tile_ring,
          pts, starts, lays, cnt):
    """Hatch tiles t0..t1 into the output buffers."""
    cross = gp[G_CROSS] > 0
    flow = gp[G_FLOW] > 0
    for i in range(t0, t1):
        r0 = tile_ring[i]
        r1 = tile_ring[i + 1]
        if r1 <= r0:
            continue
        v0 = ring_off[r0]
        v1 = ring_off[r1]
        if v1 - v0 < 4:
            continue
        pu = np.empty(v1 - v0)
        pn = np.empty(v1 - v0)
        for q in range(4 if cross else 1):
            a = angles[i, q]
            ux = math.cos(a)
            uy = math.sin(a)
            for k in range(v0, v1):
                pu[k - v0] = rings[k, 0] * ux + rings[k, 1] * uy
                pn[k - v0] = -rings[k, 0] * uy + rings[k, 1] * ux
            pen = q if cross else -1
            phase = phases[i, q] if cross else phases[i, 4]
            if flow:
                _flow(field, gp, tp, i, pen, phase, ux, uy, pu, pn, ring_off, r0, r1, v0,
                      pts, starts, lays, cnt)
            else:
                _dither(field, gp, tp, i, pen, phase, ux, uy, pu, pn, ring_off, r0, r1, v0,
                        pts, starts, lays, cnt)


# ----------------------------------------------------------------------
# Rings and ink lines
# ----------------------------------------------------------------------


@njit(cache=True, nogil=True)
def polylines(k0, k1, field, gp, tp, phases, line_pts, off, ptile, pj, kind,
              pts, starts, lays, cnt):
    """Edge rings (pooled pigment), traced outlines and line-and-wash ink
    lines k0..k1. Rings and traced outlines are closed (their last point
    repeats the first and is dropped); ink lines are open."""
    f = np.empty(N_CH)
    d = np.empty(4)
    res = gp[G_RES]
    rings = gp[G_EDGE_RINGS]
    for li in range(k0, k1):
        a = off[li]
        b = off[li + 1]
        kd = kind[li]
        if kd == K_RING and b - a < 3:
            continue
        if kd != K_LINE:
            b -= 1
        n = b - a
        if n < 2:
            continue
        px = line_pts[a:b, 0].copy()
        py = line_pts[a:b, 1].copy()
        keep = np.empty(n, dtype=np.bool_)
        lay = np.empty(n, dtype=np.int64)
        i = ptile[li]
        j = pj[li]
        for k in range(n):
            _sample(field, res, px[k], py[k], f, N_CH)
            if kd == K_RING:
                dh = _density(gp, tp, i, px[k], py[k], f, d)
                tot = d[0] + d[1] + d[2] + d[3]
                # Pigment pools mostly on the downhill side.
                pool = 1 - gp[G_POOL_SIDE] * (1 - dh)
                keep[k] = (tot * pool * gp[G_EDGE_STRENGTH] > j / rings + 0.05) and _dry(gp, f, tot)
                lay[k] = _pick(d, _frac(phases[i, 5] + j * GOLDEN + gp[G_FRAY] * f[F_FRAY]))
            else:
                keep[k] = _ink_keep(gp, f)
                lay[k] = OUTLINE
        if kd == K_RING:
            _despeckle(lay, n, int(gp[G_DESPECKLE]))
        _emit(px, py, keep, lay, n, kd != K_LINE, pts, starts, lays, cnt)
