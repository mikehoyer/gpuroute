"""Via-to-SMD-pad spacing (solder wicking; 25 Oct 2026, owner: "too close to the pad and will suck in solder").

A tented via (LPI, IPC-4761 Type I-b) whose annulus comes within a few tenths of a millimetre of an SMD pad has no
mask web left between the pad's mask opening (pad + expansion) and the via tent: the tent breaks at the edge of the
opening and the joint's solder wicks down the barrel. KiCad's DRC does not test same-net via-to-pad spacing, so the
router has to: a via's copper edge stays >= gap from the copper edge of every SMD pad (any net), with a dog-bone
neck between pad and via.

gap = rule fanout.clear.via_own_smd (FO-CLR-2, 0.25 mm: mask expansion 0.05 + dam 0.10 + registration 0.05 +
0.05 margin; pcb-design-guides §9.6 / CT p.17-20, DFM p.60-66), overridable per problem with rules.via_pad_gap
(route.py --param via_pad_gap=...). Exempt: deliberate via-in-pad (a via centred inside the pad: thermal vias in an
exposed pad, filled and capped Type VII), through-hole pads (not SMD).
"""
import numpy as np

from . import geom


def default_gap():
    from .rules import load
    return float(load('fanout').v('fanout.clear.via_own_smd'))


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


def violations(prob_d, vias, gap=None):
    """vias: [dict(pos, diameter, layers or span, net, ...)] -> [(via index, pad index, edge distance mm, vip)] for
    every via whose copper edge is closer than gap to an SMD pad's copper on a layer the via has; vip = the via centre
    lies inside the pad (deliberate via-in-pad, exempt)."""
    gap = gap_of(prob_d) if gap is None else gap
    pads = smd_pads(prob_d)
    bb = [geom.bbox(pts, r) for (_, _, pts, r) in pads]
    out = []
    for vi, v in enumerate(vias):
        x, y = v['pos']
        rv = v['diameter'] / 2
        lays = set(v.get('layers') or v.get('span') or ())
        best = None
        for (k, L, pts, r), b in zip(pads, bb):
            if lays and L not in lays:
                continue
            if x < b[0] - rv - gap or x > b[2] + rv + gap or y < b[1] - rv - gap or y > b[3] + rv + gap:
                continue
            d = float(geom.prim_dist(np.array([x]), np.array([y]), pts, r)[0])
            if d - rv < gap - 1e-6:
                vip = d <= 0
                if best is None or (not vip and (best[3] or d - rv < best[2])):
                    best = (vi, k, round(d - rv, 4), vip)
        if best is not None:
            out.append(best)
    return out


def exempt(prob_d, vpos, d_edge):
    """26 Oct 2026: the reason when a via is on the owner-approved exemption list (physics sidecar 'via_pad_exempt':
    [{"pos": [x, y], "min_gap": mm, "reason": "..."}], board mm), it sits within 0.02 mm of the listed position and its
    copper edge is still >= min_gap from the pad; else None. Narrow on purpose: one listed via, one floor."""
    for e in (prob_d.get('physics') or {}).get('via_pad_exempt', []):
        if abs(vpos[0] - e['pos'][0]) <= 0.02 and abs(vpos[1] - e['pos'][1]) <= 0.02 and \
                d_edge >= float(e.get('min_gap', 0.0)) - 1e-6:
            return e.get('reason', 'exempt')
    return None


def block_mask(grid, prob_d, rv, gap):
    """[ny, nx] bool: via centres (radius rv) whose copper edge would be closer than gap to an SMD pad (any net)."""
    m = np.zeros((grid.ny, grid.nx), bool)
    for (_, _, pts, r) in smd_pads(prob_d):
        i0, j0, i1, j1 = grid.window(*geom.bbox(pts, r + rv + gap + 0.1))
        if i1 <= i0 or j1 <= j0:
            continue
        X, Y = grid.coords(i0, j0, i1, j1)
        m[j0:j1, i0:i1] |= geom.prim_dist(X, Y, pts, r) < rv + gap
    return m
