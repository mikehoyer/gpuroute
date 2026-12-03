"""Via-to-SMD-pad spacing (solder-wicking prevention).

A tented via (LPI, IPC-4761 Type I-b) whose annulus comes within a few tenths of a millimetre of an SMD pad has no
mask web left between the pad's mask opening (pad + expansion) and the via tent: the tent breaks at the edge of the
opening and the joint's solder wicks down the barrel. Because KiCad's DRC does not test same-net via-to-pad spacing,
the router enforces that a via's copper edge stays >= gap from the copper edge of every SMD pad (any net), with a
dog-bone neck between pad and via.

Default gap = rule fanout.clear.via_own_smd (FO-CLR-2, 0.25 mm), overridable per problem via rules.via_pad_gap
(route.py --param via_pad_gap=...). Exempt: deliberate via-in-pad (via centre inside the pad, e.g. filled and capped
Type VII thermal vias in an exposed pad) and through-hole pads.
"""
from functools import lru_cache
import math

import numpy as np

from . import geom


@lru_cache(maxsize=1)
def default_gap():
    from .rules import load
    return float(load('fanout').v('fanout.clear.via_own_smd'))


def _pt_prim_dist(x, y, pts, r):
    n = len(pts)
    if n == 1:
        return math.hypot(x - pts[0][0], y - pts[0][1]) - r
    m = n if n > 2 else n - 1
    d = math.inf
    for i in range(m):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        if L2 <= 0.0:
            di = math.hypot(x - ax, y - ay)
        else:
            t = ((x - ax) * dx + (y - ay) * dy) / L2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            di = math.hypot(x - (ax + t * dx), y - (ay + t * dy))
        if di < d:
            d = di
    if n >= 3:
        inside = False
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            if y1 == y2:
                continue
            if (y >= min(y1, y2)) and (y < max(y1, y2)):
                if x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                    inside = not inside
        if inside:
            d = -d
    return d - r


def gap_of(prob_d):
    g = prob_d.get('rules', {}).get('via_pad_gap')
    return float(g) if g is not None and g >= 0 else default_gap()


def smd_pads(prob_d):
    """[(pad index, layer, pts, r)] of SMD pads (kind smd / conn)."""
    out = []
    for k, p in enumerate(prob_d['pads']):
        if p['kind'] not in ('smd', 'conn'):
            continue
        for L in p['layers']:
            s = p['shape'] or p['shapes'][L]
            out.append((k, L, np.asarray(s['pts'], float), float(s['r'])))
    return out


def _via_layer_set(prob_d, v):
    if v.get('layers'):
        return set(v['layers'])
    span = v.get('span')
    if span and len(span) >= 2:
        names = [l['name'] for l in prob_d.get('layers', [])]
        if span[0] in names and span[-1] in names:
            a, b = names.index(span[0]), names.index(span[-1])
            lo, hi = (a, b) if a <= b else (b, a)
            return set(names[lo:hi + 1])
        return set(span)
    return set()


def violations(prob_d, vias, gap=None):
    """vias: [dict(pos, diameter, layers or span, net, ...)] -> [(via index, pad index, edge distance mm, vip)] for
    every via whose copper edge is closer than gap to an SMD pad's copper on a layer the via has; vip = the via centre
    lies inside the pad (deliberate via-in-pad, exempt)."""
    gap = gap_of(prob_d) if gap is None else gap
    pads = [(k, L, pts.tolist(), r) for (k, L, pts, r) in smd_pads(prob_d)]
    bb = [geom.bbox(pts, r) for (_, _, pts, r) in pads]
    out = []
    for vi, v in enumerate(vias):
        x, y = v['pos']
        rv = v['diameter'] / 2
        lays = _via_layer_set(prob_d, v)
        best = None
        for (k, L, pts, r), b in zip(pads, bb):
            if lays and L not in lays:
                continue
            if x < b[0] - rv - gap or x > b[2] + rv + gap or y < b[1] - rv - gap or y > b[3] + rv + gap:
                continue
            d = _pt_prim_dist(x, y, pts, r)
            if d - rv < gap - 1e-6:
                vip = d <= 0
                if best is None or (not vip and (best[3] or d - rv < best[2])):
                    best = (vi, k, round(d - rv, 4), vip)
        if best is not None:
            out.append(best)
    return out


def exempt(prob_d, vpos, d_edge):
    """Return the exemption reason when a via matches an entry in the physics sidecar's 'via_pad_exempt' list
    ([{"pos": [x, y], "min_gap": mm, "reason": "..."}], board mm) within 0.02 mm and edge gap >= min_gap; else None."""
    for e in (prob_d.get('physics') or {}).get('via_pad_exempt', []):
        if abs(vpos[0] - e['pos'][0]) <= 0.02 and abs(vpos[1] - e['pos'][1]) <= 0.02 and \
                d_edge >= float(e.get('min_gap', 0.0)) - 1e-6:
            return e.get('reason', 'exempt')
    return None


def block_mask(grid, prob_d, rv, gap, layers=None):
    """[ny, nx] bool: via centres (radius rv) whose copper edge would be closer than gap to an SMD pad on `layers`."""
    m = np.zeros((grid.ny, grid.nx), bool)
    lay_set = set(layers) if layers is not None else None
    for (_, L, pts, r) in smd_pads(prob_d):
        if lay_set is not None and L not in lay_set:
            continue
        i0, j0, i1, j1 = grid.window(*geom.bbox(pts, r + rv + gap + 0.1))
        if i1 <= i0 or j1 <= j0:
            continue
        X, Y = grid.coords(i0, j0, i1, j1)
        m[j0:j1, i0:i1] |= geom.prim_dist(X, Y, pts, r) < rv + gap
    return m
