#!/usr/bin/env python3
"""Fanout / escape generator: dog-bones, via-in-pad and plane vias written into problem.json before routing.

    python3 -m gpuroute.fanout problem.json out.json [--ref U1 ...] [--fab jlc_std] [--md report.md] [--png dir]
        [--rules-override x.json] [--signals plane|all|none] [--solution fanout_sol.json]
    python3 -m gpuroute.fanout prune out.json routed_solution.json fanout_kept.json   (after routing: drop the
        signal escapes the router did not use; import fanout_kept.json with import_solution.py --also)

For every selected part (default: every part whose pads classify as bga / rows / chip with something to fan out):
1. classify the pads (gpuroute.fanout.classify): `bga` (2-D grid), `rows` (QFN / QFP / SOIC / fine-pitch connector:
   rows of elongated pads, plus an exposed pad), `chip` (two-pad passive), else `other` (left alone).
2. decide per pin what it needs (plan): `plane` (net owns an inner plane: dedicated via), `via` (signal pin that
   must change layer: BGA rings beyond the surface-escapable ones, or a crossing found by the escape-order pass),
   `top` (escapes on its own layer, left to the router), `done` (pre-routed copper already on the pad), `skip`
   (no net / single-pad net).
3. place the via of every `plane` / `via` pin: the cheapest legal option of the fab profile, by exact geometry
   against all copper of the problem (physroute.Legal: clearance matrices, pad local clearance, hole clearance,
   hole-to-hole, edge, rule areas, plane zones) plus the via-to-SMD-pad rule. Strategy by class:
   - bga: dog-bone to the interstitial site in the quadrant direction (rule fanout.bga.direction), else via-in-pad
     (IPC-4761 Type VII) when the profile allows it, else a smaller via of the profile;
   - rows: neck straight out of the pad's outer end, then 45 degrees to the via (staggered automatically);
   - chip: outboard beside the pad (decoupling rule: the cap sits between its via and the IC pin).
   Exposed pads get a thermal via array (rule fanout.ep.*).
4. emit the escape necks and vias as locked copper (tracks / vias with `src` = 'fanout:<ref>.<pin>') into a copy of
   the problem. The router treats them like any pre-route (pad + neck + via = one island).

All values come from gpuroute/rules/fanout.json (`R.v(key)`), cited in the report. Deterministic: parts, pins and
candidates are visited in sorted order; no hash-ordered iteration.
"""
import argparse
import bisect
import copy
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

from . import geom
from . import rules as rules_mod
from .model import poly_poly_dist
from .physroute import Legal



# ====================================================================== fast scalar geometry (pure Python)
def _pt_seg(x, y, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 <= 0.0:
        return math.hypot(x - ax, y - ay)
    t = ((x - ax) * dx + (y - ay) * dy) / L2
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return math.hypot(x - ax - t * dx, y - ay - t * dy)


def _inside(x, y, pts):
    ins = False
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            if x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                ins = not ins
    return ins


def _bdist(x, y, pts, closed=True):
    n = len(pts)
    if n == 1:
        return math.hypot(x - pts[0][0], y - pts[0][1])
    m = n if closed and n > 2 else n - 1
    return min(_pt_seg(x, y, pts[i][0], pts[i][1], pts[(i + 1) % n][0], pts[(i + 1) % n][1]) for i in range(m))


def pt_prim(x, y, pts, r):
    """Signed distance from a point to the primitive (pts, r) (same contract as geom.prim_dist, scalar)."""
    d = _bdist(x, y, pts)
    if len(pts) >= 3 and _inside(x, y, pts):
        d = -d
    return d - r


def region_dist(x, y, reg):
    """(inside, distance to the boundary) of a {outer, holes} region."""
    ins = _inside(x, y, reg['outer'])
    d = _bdist(x, y, reg['outer'])
    for h in reg.get('holes', []):
        if _inside(x, y, h):
            ins = False
        d = min(d, _bdist(x, y, h))
    return ins, d


def _bb(pts, r=0.0):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r


# ====================================================================== pad geometry helpers
def pad_layer(p):
    return p['layers'][0] if len(p['layers']) == 1 else None


def pad_shape(p, L=None):
    s = p['shape'] or p['shapes'][L or p['layers'][0]]
    return np.asarray(s['pts'], float).reshape(-1, 2), float(s['r'])


def pad_extent(p):
    """(centre, size along x, size along y, long axis unit vector, half long, half short) of an SMD pad."""
    pts, r = pad_shape(p)
    x0, y0, x1, y1 = geom.bbox(pts, r)
    c = np.array(p['pos'], float)
    sx, sy = x1 - x0, y1 - y0
    if sx >= sy:
        ax = np.array([1.0, 0.0])
        return c, sx, sy, ax, sx / 2, sy / 2
    return c, sx, sy, np.array([0.0, 1.0]), sy / 2, sx / 2


# ====================================================================== classification
class Part:
    def __init__(self, ref, pads, idx):
        self.ref, self.pads, self.idx = ref, pads, idx      # idx = indices into problem['pads']
        self.kind = 'other'
        self.pitch = None
        self.layer = None
        self.center = None
        self.rows = []        # rows: dict(axis, normal, pads=[k...] (sorted along axis), pitch)
        self.grid = None      # bga: dict(k -> (i, j)), nx, ny, x0, y0
        self.ep = []          # exposed / thermal pads (k)
        self.ignored = []     # mechanical / mounting pads (k)
        self.note = ''


def classify(ref, pads, idx, R):
    """Pads of one footprint (SMD, one outer layer) -> Part. Pure geometry, no names."""
    P = Part(ref, pads, idx)
    smd = [k for k, p in enumerate(pads) if p['kind'] in ('smd', 'conn') and pad_layer(p) and p['num'] != '']
    if not smd:
        P.note = 'no numbered SMD pads'
        return P
    layers = sorted({pad_layer(pads[k]) for k in smd})
    if len(layers) != 1:
        P.note = f'SMD pads on {layers}'
        return P
    P.layer = layers[0]
    ext = {k: pad_extent(pads[k]) for k in smd}
    C = np.array([ext[k][0] for k in smd])
    P.center = C.mean(0)
    if len(smd) == 2:
        a, b = ext[smd[0]], ext[smd[1]]
        d = float(np.linalg.norm(a[0] - b[0]))
        if d <= R.v('fanout.chip.max_span'):
            P.kind, P.pitch = 'chip', round(d, 4)
            P.rows = [dict(axis=(b[0] - a[0]) / d, pads=smd)]
            return P
    # exposed pad: much larger than the median pad, near the centre
    areas = {k: ext[k][1] * ext[k][2] for k in smd}
    med = float(np.median(list(areas.values())))
    ep = [k for k in smd if areas[k] > R.v('fanout.ep.area_ratio') * med and len(smd) > 4]
    sig = [k for k in smd if k not in ep]
    # mechanical pads (connector hold-downs): unusually large among the rest and off the rows: handled by the
    # row clustering (a pad that joins no row of >= 3 is ignored)
    P.ep = ep
    if len(sig) < 3:
        P.note = 'too few pads'
        return P
    Cs = np.array([ext[k][0] for k in sig])
    # nearest-neighbour pitch
    d = np.hypot(Cs[:, None, 0] - Cs[None, :, 0], Cs[:, None, 1] - Cs[None, :, 1])
    np.fill_diagonal(d, np.inf)
    nn = np.min(d, 1)
    pitch = float(np.median(nn))
    P.pitch = round(pitch, 4)
    aspect = np.array([max(ext[k][1], ext[k][2]) / max(1e-9, min(ext[k][1], ext[k][2])) for k in sig])
    # ---- BGA: round / square lands on a 2-D grid with interior sites occupied
    if np.median(aspect) < R.v('fanout.bga.max_aspect'):
        x0, y0 = Cs[:, 0].min(), Cs[:, 1].min()
        gi = np.rint((Cs[:, 0] - x0) / pitch).astype(int)
        gj = np.rint((Cs[:, 1] - y0) / pitch).astype(int)
        err = np.hypot(Cs[:, 0] - (x0 + gi * pitch), Cs[:, 1] - (y0 + gj * pitch))
        nx, ny = gi.max() + 1, gj.max() + 1
        if float(err.max()) < 0.1 * pitch and nx >= 3 and ny >= 3:
            ring = np.minimum(np.minimum(gi, gj), np.minimum(nx - 1 - gi, ny - 1 - gj))
            if (ring >= 1).sum() > 0:
                P.kind = 'bga'
                P.grid = dict(ij={k: (int(gi[n]), int(gj[n])) for n, k in enumerate(sig)}, nx=int(nx), ny=int(ny),
                              x0=float(x0), y0=float(y0),
                              ring={k: int(ring[n]) for n, k in enumerate(sig)})
                P.center = np.array([x0 + (nx - 1) * pitch / 2, y0 + (ny - 1) * pitch / 2])
                return P
    # ---- rows: pads in lines, long axis across the line
    rows = []
    used = set()
    for horiz in (True, False):
        # a horizontal row (pads along x) has pads whose long axis is y
        cand = [k for k in sig if (abs(ext[k][3][1]) > 0.5) == horiz and ext[k][4] > 1.2 * ext[k][5]]
        key = (lambda k: ext[k][0][1]) if horiz else (lambda k: ext[k][0][0])
        along = (lambda k: ext[k][0][0]) if horiz else (lambda k: ext[k][0][1])
        cand.sort(key=lambda k: (round(key(k), 3), along(k)))
        groups = []
        for k in cand:
            if groups and abs(key(k) - key(groups[-1][-1])) < 0.05:
                groups[-1].append(k)
            else:
                groups.append([k])
        for g in groups:
            g.sort(key=along)
            # split at gaps > 1.6 pitch (two connectors on one line, QFN sides)
            seg = [g[0]]
            for k in g[1:]:
                if along(k) - along(seg[-1]) > 1.6 * pitch:
                    if len(seg) >= 3:
                        rows.append((horiz, seg))
                    seg = [k]
                else:
                    seg.append(k)
            if len(seg) >= 3:
                rows.append((horiz, seg))
    for horiz, seg in rows:
        used.update(seg)
        ax = np.array([1.0, 0.0]) if horiz else np.array([0.0, 1.0])
        c = np.mean([ext[k][0] for k in seg], 0)
        rp = float(np.median(np.diff([float(ext[k][0] @ ax) for k in seg])))
        P.rows.append(dict(axis=ax, pads=seg, center=c, pitch=round(rp, 4), horiz=horiz))
    if not P.rows:
        P.note = 'no grid / rows'
        return P
    # outward normal of each row: away from the nearest facing parallel row within 6 mm whose extent overlaps
    # (the other row of a connector, the opposite side of a QFP); else away from the part's centre
    for r in P.rows:
        n = np.array([-r['axis'][1], r['axis'][0]])
        best = None
        for o in P.rows:
            if o is r or o['horiz'] != r['horiz']:
                continue
            off = float((o['center'] - r['center']) @ n)
            lo_r = min(float(ext[k][0] @ r['axis']) for k in r['pads'])
            hi_r = max(float(ext[k][0] @ r['axis']) for k in r['pads'])
            lo_o = min(float(ext[k][0] @ r['axis']) for k in o['pads'])
            hi_o = max(float(ext[k][0] @ r['axis']) for k in o['pads'])
            if abs(off) < 6.0 and min(hi_r, hi_o) - max(lo_r, lo_o) > 0 and (best is None or abs(off) < abs(best)):
                best = off
        if best is None:
            best = float((P.center - r['center']) @ n)
        r['normal'] = -n if best > 0 else n
    P.ignored = [k for k in sig if k not in used]
    P.kind = 'rows'
    return P


# ====================================================================== nets / destinations
def plane_nets(prob_d):
    """net id -> sorted plane layers on which the net has a zone (inner planes)."""
    pl = {l['name'] for l in prob_d['layers'] if l['type'] == 'plane'}
    out = defaultdict(set)
    for z in prob_d['zones']:
        for L in z['layers']:
            if L in pl and z['net'] > 0:
                out[z['net']].add(L)
    return {k: sorted(v) for k, v in out.items()}


def touches_fixed(prob_d, p, L):
    """The pad already has same-net locked copper (track / via) on it."""
    pts, r = pad_shape(p, L)
    for t in prob_d['tracks']:
        if t['net'] == p['net'] and t['layer'] == L and poly_poly_dist(pts, r, [t['a'], t['b']], t['width'] / 2) <= 1e-6:
            return True
    for v in prob_d['vias']:
        if v['net'] == p['net'] and L in v['layers'] and poly_poly_dist(pts, r, [v['pos']], v['diameter'] / 2) <= 1e-6:
            return True
    return False


# ====================================================================== escape ordering (crossing minimisation)
def lis_indices(keys):
    """Indices of one longest strictly increasing subsequence of keys (patience sorting, O(n log n)); ties broken
    toward the earliest elements so the result is deterministic."""
    tails, tails_i, prev = [], [], [-1] * len(keys)
    for i, k in enumerate(keys):
        j = bisect.bisect_left(tails, k)
        if j == len(tails):
            tails.append(k)
            tails_i.append(i)
        else:
            tails[j] = k
            tails_i[j] = i
        prev[i] = tails_i[j - 1] if j > 0 else -1
    out = []
    i = tails_i[-1] if tails_i else -1
    while i >= 0:
        out.append(i)
        i = prev[i]
    return out[::-1]


def crossings(keys):
    """Number of crossing pairs (inversions) among escapes leaving in this order toward destinations sorted by key."""
    n = 0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            n += keys[i] > keys[j]
    return n


def layer_chains(keys, n_layers):
    """Split escapes (in row order, destination keys) into n_layers crossing-free chains, greedily by repeated
    LIS: chain 0 (the pins' own layer, no via) gets the largest crossing-free subset. Returns chain index per escape
    (n_layers - 1 for whatever is left: those still cross somewhere and the router resolves it)."""
    left = list(range(len(keys)))
    chain = [n_layers - 1] * len(keys)
    for c in range(n_layers - 1):
        if not left:
            break
        sub = lis_indices([keys[i] for i in left])
        keep = {left[s] for s in sub}
        for i in keep:
            chain[i] = c
        left = [i for i in left if i not in keep]
    return chain


def dest_key(origin, axis, normal, dest):
    """Angle of the destination seen from the row centre, measured from -axis through +normal (0..2 pi): escapes
    leaving the row in increasing order along the axis do not cross when these keys increase too."""
    v = np.asarray(dest, float) - origin
    x, y = float(v @ axis), float(v @ normal)
    a = math.atan2(y, -x)       # 0 at -axis, pi/2 at +normal, pi at +axis
    return a % (2 * math.pi)


# ====================================================================== prefilter fields
class NetField:
    """Distance from every cell of a window to the nearest copper of any net but one, on a fine grid: d1 / n1 =
    nearest copper and its net, d2 = nearest copper of a net other than n1. excl(net) = d1 where n1 != net else d2.
    Used only as a conservative prefilter (threshold minus the cell's half diagonal); every accepted candidate is
    re-checked exactly (via_legal / track_ok)."""

    def __init__(self, x0, y0, x1, y1, g):
        self.x0, self.y0, self.g = x0, y0, g
        self.nx = int(math.ceil((x1 - x0) / g)) + 1
        self.ny = int(math.ceil((y1 - y0) / g)) + 1
        self.d1 = np.full((self.ny, self.nx), np.inf)
        self.d2 = np.full((self.ny, self.nx), np.inf)
        self.n1 = np.full((self.ny, self.nx), -9, np.int64)

    def add(self, net, pts, r, reach=1.5):
        bx0, by0, bx1, by1 = _bb(pts, r + reach)
        i0 = max(0, int(math.floor((bx0 - self.x0) / self.g)))
        j0 = max(0, int(math.floor((by0 - self.y0) / self.g)))
        i1 = min(self.nx, int(math.ceil((bx1 - self.x0) / self.g)) + 1)
        j1 = min(self.ny, int(math.ceil((by1 - self.y0) / self.g)) + 1)
        if i0 >= i1 or j0 >= j1:
            return
        X, Y = np.meshgrid(self.x0 + np.arange(i0, i1) * self.g, self.y0 + np.arange(j0, j1) * self.g)
        d = geom.prim_dist(X, Y, pts, r)
        d1, d2, n1 = self.d1[j0:j1, i0:i1], self.d2[j0:j1, i0:i1], self.n1[j0:j1, i0:i1]
        same = n1 == net
        np.minimum(d1, np.where(same, d, np.inf), out=d1)
        closer = (~same) & (d < d1)
        d2[closer] = d1[closer]
        d1[closer] = d[closer]
        n1[closer] = net
        other = (~same) & (~closer) & (d < d2)
        d2[other] = d[other]

    def excl(self, net, x, y):
        """Vectorised lookup at points (x, y): distance to the nearest copper not of `net` (inf outside)."""
        i = np.rint((np.asarray(x) - self.x0) / self.g).astype(np.int64)
        j = np.rint((np.asarray(y) - self.y0) / self.g).astype(np.int64)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        ic, jc = np.clip(i, 0, self.nx - 1), np.clip(j, 0, self.ny - 1)
        v = np.where(self.n1[jc, ic] != net, self.d1[jc, ic], self.d2[jc, ic])
        return np.where(ok, v, np.inf)


# ====================================================================== fanout engine
class Fanout:
    def __init__(self, prob_d, R=None, fab=None, signals='plane', log=print):
        self.d = prob_d
        self.R = R or rules_mod.load('fanout')
        self.fab = fab or self.R.v('fanout.fab.default')
        self.prof = self.R.profiles[self.fab]
        self.signals = signals
        self.log = log
        self.L = Legal(prob_d, dict(tracks=[], vias=[]))
        self.nets = {n['id']: n for n in prob_d['nets']}
        self.planes = plane_nets(prob_d)
        self.layers = [l['name'] for l in prob_d['layers']]
        self.routable = [l['name'] for l in prob_d['layers'] if l['routable']]
        self.by_net = defaultdict(list)
        for k, p in enumerate(prob_d['pads']):
            if p['net'] > 0:
                self.by_net[p['net']].append(k)
        self.tracks, self.vias, self.rows = [], [], []
        self.pin = {}           # (ref, num) -> dict(need, status, via, option, ...)
        self.smd_pads = [(p['net'], pad_shape(p, L)[0].tolist(), pad_shape(p, L)[1], L, p['ref'])
                         for p in prob_d['pads'] if p['kind'] in ('smd', 'conn') for L in p['layers']]
        self._sb = defaultdict(list)
        for it in self.smd_pads:
            x0, y0, x1, y1 = geom.bbox(it[1], it[2])
            for i in range(math.floor(x0) - 1, math.floor(x1) + 2):
                for j in range(math.floor(y0) - 1, math.floor(y1) + 2):
                    self._sb[(i, j)].append(it)
        self._reach = self.L._reach
        self._prep_fast()
        self._cur_kind = None
        self.parts = []
        self.row_order = None      # None: choose per dense part (choose_row_order)
        self._cmin = float(min(np.min(self.L.P.cmat), np.min(self.L.P.cmat_pad)))
        nw = self.R.v('fanout.neck.width')
        self.neck_w = max(nw, prob_d['rules'].get('min_track_width', 0.0))

    # ------------------------------------------------------------ legality
    def via_smd_ok(self, net, pos, d, own_ref, floor=False, span_layers=None):
        """Via pad edge to every other-net SMD pad >= fanout.clear.via_smd (floor value at fine pitch, logged), and
        to own-net SMD pads of other pins >= fanout.clear.via_own_smd (the via must not sit on a pad)."""
        need = self.vsmd(floor)
        own = self.R.v('fanout.clear.via_own_smd')
        if self._cur_kind == 'bga' and 'bga_via_land' in self.prof:
            own = min(own, self.prof['bga_via_land'])     # opt-in BGA profiles (vias reported for fill)
        lset = set(span_layers) if span_layers is not None else None
        x, y = pos
        seen = set()
        for i in range(int(x) - 2, int(x) + 3):
            for j in range(int(y) - 2, int(y) + 3):
                for it in self._sb.get((i, j), ()):
                    if id(it) in seen:
                        continue
                    seen.add(id(it))
                    n2, pts, r, L, ref = it
                    if lset is not None and L not in lset:
                        continue
                    dd = pt_prim(x, y, pts, r) - d / 2
                    if n2 != net or n2 <= 0:
                        if dd < need - 1e-9:
                            return False
                    elif dd < own - 1e-9:
                        return False
        return True

    def vsmd(self, floor):
        """Via pad to other-net SMD pad: rule fanout.clear.via_smd, or the profile's BGA-land value inside a BGA field
        (opt-in profiles that carry `bga_via_land` relax the default 0.25 / 0.18 clearance)."""
        if self._cur_kind == 'bga' and 'bga_via_land' in self.prof:
            return self.prof['bga_via_land']
        need = self.R.v('fanout.clear.via_smd')
        return need['floor'] if floor else need['use']

    def via_ok(self, net, pos, opt, own_ref, floor=False, vip=False, span_layers=None):
        # anchor=pos: a fanout via may sit inside another net's outer-layer pour (the pour refills around it); the
        # Legal pour test exists for post-route stitching, where splitting a finished pour is the risk
        need_plane = net if net in self.planes else None
        if vip:
            return self._vip_ok(net, pos, opt, span_layers=span_layers)
        if not self.via_smd_ok(net, pos, opt['pad'], own_ref, floor, span_layers=span_layers):      # cheap test first
            return False
        return self.via_legal(net, pos, opt['pad'], opt['drill'], need_plane, span_layers=span_layers)

    def _prep_fast(self):
        """Plain-list copies of the problem's copper / holes / outline / rule areas / plane zones for via_legal."""
        d = self.d
        self._lidx = {L: idx for idx, L in enumerate(self.layers)}
        self._full_pmask = (1 << len(self.layers)) - 1
        self._cu = defaultdict(lambda: defaultdict(list))     # layer -> bucket -> (net, pts, r, ispad, lc, smd)
        for L in self.layers:
            for c in self.L.P.copper(L):
                pts = [list(map(float, q)) for q in c['pts']]
                it = (c['net'], pts, float(c['r']), c['kind'] in ('pad', 'graphic'), float(c['lc']), c.get('smd', False))
                x0, y0, x1, y1 = _bb(pts, it[2])
                for i in range(int(math.floor(x0)), int(math.floor(x1)) + 1):
                    for j in range(int(math.floor(y0)), int(math.floor(y1)) + 1):
                        self._cu[L][(i, j)].append(it)
        self._holes = defaultdict(list)
        for h in self.L.P.holes():
            pts = [list(map(float, q)) for q in h['pts']]
            it = (h['net'], pts, float(h['r']), int(h.get('phys_mask', self._full_pmask)))
            x0, y0, x1, y1 = _bb(pts, it[2])
            for i in range(int(math.floor(x0)), int(math.floor(x1)) + 1):
                for j in range(int(math.floor(y0)), int(math.floor(y1)) + 1):
                    self._holes[(i, j)].append(it)
        self._outline = d['outline']
        self._keep = [(reg, _bb(reg['outer'])) for k in d['keepouts'] if k['no_vias'] for reg in k['outline']]
        pl = {l['name'] for l in d['layers'] if l['type'] == 'plane'}
        self._pzones = defaultdict(lambda: defaultdict(list))   # net -> layer -> regions
        for z in d['zones']:
            for L in z['layers']:
                if L in pl:
                    self._pzones[z['net']][L] += z['outline']
        self._plane_layers = sorted(pl)
        self._fv = []          # fanout vias placed so far: (net, x, y, r, rh, pmask)

    def _near(self, buckets, x, y, reach):
        seen = set()
        for i in range(int(math.floor(x - reach)), int(math.floor(x + reach)) + 1):
            for j in range(int(math.floor(y - reach)), int(math.floor(y + reach)) + 1):
                for it in buckets.get((i, j), ()):
                    if id(it) not in seen:
                        seen.add(id(it))
                        yield it

    def via_legal(self, net, pos, dia, drill, need_plane, in_pad=False, span_layers=None):
        """Exact via legality (the same tests as physroute.Legal.via_ok, scalar and bucketed; outer-layer pours of
        other nets are allowed: the pour refills around a fanout via). Fixed copper of the problem + fanout so far."""
        x, y = pos
        r, rh = dia / 2, drill / 2
        Rr = self.d['rules']
        P = self.L.P
        cls = P.nets[net]['cclass']
        m = 0.005
        check_layers = list(span_layers) if span_layers is not None else self.layers
        pmask = sum(1 << self._lidx[L] for L in check_layers if L in self._lidx)
        for L in check_layers:
            for (n2, pts, r2, ispad, lc, smd) in self._near(self._cu[L], x, y, r + self._reach):
                d_raw = pt_prim(x, y, pts, r2)
                dd = d_raw - r
                if n2 == net and n2 > 0:
                    if smd and dd < 0 and not in_pad:
                        return False
                    continue
                c2 = P.nets[n2]['cclass'] if n2 in P.nets else 0
                need = max(float((P.cmat_pad if ispad else P.cmat)[cls, c2]), lc)
                if dd < need + m:
                    return False
                if n2 != net and d_raw - rh < Rr['hole_clearance'] + m:
                    return False
        for (n2, pts, r2, hmask) in self._near(self._holes, x, y, rh + self._reach):
            if not (pmask & hmask):
                continue
            if pt_prim(x, y, pts, r2) - rh < Rr['hole_to_hole'] + m:
                return False
        for (n2, vx, vy, vr, vrh, vmask) in self._fv:
            if not (pmask & vmask):
                continue
            dd = math.hypot(x - vx, y - vy)
            if dd - rh - vrh < Rr['hole_to_hole'] + m:
                return False
            if n2 != net:
                c2 = P.nets[n2]['cclass']
                if dd - r - vr < float(P.cmat[cls, c2]) + m or dd - rh - vr < Rr['hole_clearance'] + m:
                    return False
        ok = False
        for reg in self._outline:
            ins, db = region_dist(x, y, reg)
            if ins and db >= r + Rr.get('via_edge_clearance', Rr['edge_clearance']):
                ok = True
        if not ok:
            return False
        for reg, bb in self._keep:
            if bb[0] - r <= x <= bb[2] + r and bb[1] - r <= y <= bb[3] + r:
                ins, db = region_dist(x, y, reg)
                if ins or db < r:
                    return False
        if need_plane is not None:
            lset = set(check_layers)
            owned = [L for L in self._plane_layers if L in lset and self._pzones[need_plane].get(L)]
            if not owned:
                return False
            for L in owned:
                ok_p = False
                for reg in self._pzones[need_plane].get(L, []):
                    ins, db = region_dist(x, y, reg)
                    if ins and db >= r + 0.3:
                        ok_p = True
                        break
                if not ok_p:
                    return False
        return True

    def _vip_ok(self, net, pos, opt, span_layers=None):
        """Via in its own pad (Type VII, or a thermal via in an exposed pad): the via may overlap its own pad; every
        other test of via_legal applies (other-net copper on spanned layers, holes, edge, rule areas, plane)."""
        return self.via_legal(net, pos, opt['pad'], opt['drill'], net if net in self.planes else None,
                              in_pad=True, span_layers=span_layers)

    def neck_ok(self, net, L, pts):
        for a, b in zip(pts, pts[1:]):
            if not self.L.track_ok(net, L, a, b, self.neck_w):
                return False
        return True

    def _target_span(self, net, L, kind, opt, ring_idx=None):
        """Resolve (span, layers, via_type) for a fanout via, using blind/microvia spans when HDI is enabled."""
        span = [self.layers[0], self.layers[-1]]
        vlays = list(self.layers)
        vkind = kind
        if len(self.layers) < 4:
            return span, vlays, vkind
        vtypes = self.d.get('via_types') or []
        is_hdi = bool(self.prof.get('hdi'))
        if not vtypes and not is_hdi:
            return span, vlays, vkind

        lidx = {nm: idx for idx, nm in enumerate(self.layers)}
        iL = lidx.get(L, 0)
        plane_set_all = set(self._plane_layers)
        plane_ls = [pl for z in self.d.get('zones', []) if z.get('net') == net
                    for pl in z.get('layers', []) if pl in lidx and pl in plane_set_all]
        other_sig = sorted([nm for nm in self.routable if nm != L and nm in lidx],
                           key=lambda nm: abs(lidx[nm] - iL))
        target_L = None
        if net in self.planes:
            if plane_ls:
                target_L = min(plane_ls, key=lambda pl: abs(lidx[pl] - iL))
        elif other_sig:
            slot = min(max(0, ring_idx), len(other_sig) - 1) if ring_idx is not None else 0
            target_L = other_sig[slot]

        if vtypes:
            p_vts = [vt for vt in vtypes if vt.get('kind') in ('microvia', 'blind') and L in (vt.get('span') or [])]
            if p_vts:
                routable_ls = set(self.routable)
                plane_set = set(plane_ls)
                ordered_vts = sorted(p_vts, key=lambda x: abs(lidx.get(x['span'][-1], 0) - lidx.get(x['span'][0], 0)))
                chosen = None
                if target_L is not None:
                    for vt in ordered_vts:
                        a, b = lidx.get(vt['span'][0], 0), lidx.get(vt['span'][-1], len(self.layers) - 1)
                        lo, hi = (a, b) if a <= b else (b, a)
                        sub = self.layers[lo:hi + 1]
                        if target_L in sub:
                            chosen = (vt, sub)
                            break
                if chosen is None and not is_hdi:
                    for vt in ordered_vts:
                        a, b = lidx.get(vt['span'][0], 0), lidx.get(vt['span'][-1], len(self.layers) - 1)
                        lo, hi = (a, b) if a <= b else (b, a)
                        sub = self.layers[lo:hi + 1]
                        if net in self.planes:
                            if any(pl in plane_set for pl in sub):
                                chosen = (vt, sub)
                                break
                        elif (kind == 'vip' or vt.get('kind') == 'microvia') and any(rl in routable_ls and rl != L for rl in sub):
                            chosen = (vt, sub)
                            break
                if chosen is not None:
                    vt, sub = chosen
                    return [sub[0], sub[-1]], sub, vt.get('kind', kind)

        if is_hdi and target_L is not None:
            a, b = iL, lidx[target_L]
            lo, hi = (a, b) if a <= b else (b, a)
            sub = self.layers[lo:hi + 1]
            if len(sub) < len(self.layers):
                vkind = 'microvia' if (opt.get('microvia') and len(sub) <= 3) else 'blind'
                return [sub[0], sub[-1]], sub, vkind
        return span, vlays, vkind

    def commit(self, ref, num, net, L, path, pos, opt, kind, ring_idx=None):
        src = f'fanout:{ref}.{num}'
        for a, b in zip(path, path[1:]):
            if math.dist(a, b) < 1e-6:
                continue
            t = dict(net=net, layer=L, a=[round(a[0], 6), round(a[1], 6)], b=[round(b[0], 6), round(b[1], 6)],
                     width=round(self.neck_w, 6), locked=True, src=src)
            self.tracks.append(t)
            self.L.add_track(net, L, t['a'], t['b'], t['width'])
            it = (net, [t['a'], t['b']], t['width'] / 2, False, 0.0, False)
            if hasattr(self, 'f_cu'):
                self.f_cu.add(net, it[1], it[2])
            x0, y0, x1, y1 = _bb(it[1], it[2])
            for i in range(int(math.floor(x0)), int(math.floor(x1)) + 1):
                for j in range(int(math.floor(y0)), int(math.floor(y1)) + 1):
                    self._cu[L][(i, j)].append(it)
        span, vlays, vkind = self._target_span(net, L, kind, opt, ring_idx=ring_idx)
        v = dict(net=net, pos=[round(pos[0], 6), round(pos[1], 6)], diameter=opt['pad'], drill=opt['drill'],
                 layers=vlays, span=span, locked=True, src=src, via_type=vkind)
        self.vias.append(v)
        self.L.add_via(net, v['pos'], opt['pad'], opt['drill'])
        vmask = sum(1 << self._lidx[ly] for ly in vlays if ly in self._lidx)
        self._fv.append((net, v['pos'][0], v['pos'][1], opt['pad'] / 2, opt['drill'] / 2, vmask))
        if hasattr(self, 'f_cu'):
            self.f_cu.add(net, [v['pos']], opt['pad'] / 2)

    def options(self):
        """Through-via options of the fab profile, cheapest first (ties: larger first)."""
        return sorted(self.prof['vias'], key=lambda o: (o['cost'], -o['pad']))

    # ------------------------------------------------------------ planning
    def need(self, part, k):
        p = part.pads[k]
        net = p['net']
        if net <= 0 or len(self.by_net[net]) < 2 and net not in self.planes:
            return 'skip'
        if touches_fixed(self.d, p, part.layer):
            return 'done'
        if net in self.planes:
            return 'plane'
        return 'top'

    def dest(self, part, k):
        """Nearest pad of the same net outside this part (the escape's direction), else None."""
        p = part.pads[k]
        best, bd = None, 1e18
        for j in self.by_net[p['net']]:
            q = self.d['pads'][j]
            if q['ref'] == part.ref:
                continue
            dd = math.dist(q['pos'], p['pos'])
            if dd < bd:
                best, bd = q['pos'], dd
        return best

    def plan_rows(self, part, need):
        """Escape order per row: signal pins whose destinations would make their escapes cross on the pins' layer
        go to the next routable layer through a via (min crossing chains, layer_chains)."""
        if self.signals == 'none':
            return
        nl = len(self.routable)
        for r in part.rows:
            sig = [k for k in r['pads'] if need[k] == 'top' and self.dest(part, k) is not None]
            if len(sig) < 2:
                continue
            keys = [dest_key(r['center'], r['axis'], r['normal'], self.dest(part, k)) for k in sig]
            ch = layer_chains(keys, nl)
            r['crossings_before'] = crossings(keys)
            r['crossings_after'] = sum(crossings([keys[i] for i in range(len(sig)) if ch[i] == c]) for c in range(nl))
            for i, k in enumerate(sig):
                if ch[i] > 0 or self.signals == 'all':
                    need[k] = 'via'

    def plan_bga(self, part, need):
        """Surface escape for the outer rings that fit the channels, vias for the rest (layers by ring)."""
        g = part.grid
        pad_d = np.median([min(pad_extent(part.pads[k])[1:3]) for k in g['ij']])
        cl = self.R.v('fanout.bga.trace_space')
        n_s = max(0, int(math.floor((part.pitch - pad_d - cl + 1e-9) / (self.neck_w + cl))))
        part.surface_rings = 1 + n_s if n_s >= 1 else 1
        part.channel_traces = n_s
        # On fine-pitch HDI BGAs (<= 0.65 mm), keep ring 0 on the outer layer even with signals='all'
        # so ring-0 vias never form an impassable inner-layer via wall blocking ring 1 / ring 2 escapes.
        fine_hdi = bool(self.prof.get('hdi')) and part.pitch <= 0.65
        for k, rg in g['ring'].items():
            if need[k] == 'top':
                if rg >= part.surface_rings or (self.signals == 'all' and not (fine_hdi and rg == 0)):
                    need[k] = 'via'

    # ------------------------------------------------------------ via placement per class
    def _try_bga_vip(self, part, p, net, c, ring_idx):
        vip = self.prof.get('vip')
        if not (vip and vip.get('allowed')):
            return None
        land = min(pad_extent(p)[1:3])
        probe_span = self._target_span(net, part.layer, 'vip-type-vii', {'microvia': True}, ring_idx=ring_idx)[1]
        # Allow laser microvia on 1-2 dielectric spans (<= 3 layers) and stacked 2+N+2 microvias (<= 4 layers)
        short_span = len(probe_span) <= 3 and len(probe_span) < len(self.layers)
        stacked_span = bool(self.prof.get('hdi')) and len(probe_span) <= 4 and len(probe_span) < len(self.layers)
        vv = sorted(vip['vias'], key=lambda o: (
            o['pad'] > land + 1e-6,
            not (o.get('microvia') and short_span),
            -o['pad'] if o['pad'] <= land + 1e-6 else o['pad'],
            o['drill'],
        ))
        pos = tuple(c)
        for opt in vv:
            if opt.get('microvia') and not (short_span or stacked_span):
                continue
            _, vlays, _ = self._target_span(net, part.layer, 'vip-type-vii', opt, ring_idx=ring_idx)
            if self.via_ok(net, pos, opt, part.ref, vip=True, span_layers=vlays):
                self.commit(part.ref, p['num'], net, part.layer, [pos], pos, opt, 'vip-type-vii',
                            ring_idx=ring_idx)
                return dict(status='via-in-pad', option=opt['name'], floor=False)
        return None

    def place_bga(self, part, k, need_k):
        p = part.pads[k]
        net = p['net']
        c = np.array(p['pos'], float)
        dmode = self.R.v('fanout.bga.direction')
        sx = 1.0 if c[0] >= part.center[0] else -1.0
        sy = 1.0 if c[1] >= part.center[1] else -1.0
        if dmode == 'toward':
            sx, sy = -sx, -sy
        dirs = [(sx, sy), (sx, -sy), (-sx, sy), (-sx, -sy)]
        h = part.pitch / 2
        ring_idx = None if need_k == 'plane' else max(0, part.grid['ring'][k] - part.surface_rings)
        # On fine-pitch HDI BGAs (<= 0.60 mm), try concentric VIPPO first to keep routing channels clear
        if bool(self.prof.get('hdi')) and part.pitch <= 0.60:
            res = self._try_bga_vip(part, p, net, c, ring_idx)
            if res is not None:
                return res
        for floor in (False, True):
            for opt in self.options():
                _, vlays, _ = self._target_span(net, part.layer, 'through', opt, ring_idx=ring_idx)
                for dx, dy in dirs:
                    pos = (c[0] + dx * h, c[1] + dy * h)
                    if (self.via_ok(net, pos, opt, part.ref, floor, span_layers=vlays)
                            and self.neck_ok(net, part.layer, [tuple(c), pos])):
                        self.commit(part.ref, p['num'], net, part.layer, [tuple(c), pos], pos, opt, 'through',
                                    ring_idx=ring_idx)
                        return dict(status='dogbone', option=opt['name'], floor=floor, dir=(dx, dy))
        res = self._try_bga_vip(part, p, net, c, ring_idx)
        if res is not None:
            return res
        return dict(status='failed')

    def row_tiers(self, part, row, need):
        """Staggered via tiers for a row: K tiers so that K / P_v(K) vias per mm cover the row's via density, with
        P_v(K) = via pad + (K - 1) necks + K spaces (the vias of the nearest tier must let K - 1 necks pass).
        Returns {pad index: preferred outward distance}: via-pins in row order go to tiers 0, 1, .., K-1, 0, ..."""
        ks = [k for k in row['pads'] if need[k] in ('plane', 'via')]
        if len(ks) < 2:
            return {k: 0.0 for k in ks}
        span = max(1e-6, (len(row['pads']) - 1) * row['pitch'] + row['pitch'])
        dens = len(ks) / span
        opt = self.options()[0]
        s_ = self.R.v('fanout.bga.trace_space')
        K = 1
        while K < 4 and K / (opt["pad"] + (K - 1) * self.neck_w + K * s_) < 1.25 * dens:
            K += 1
        # If two consecutive via-pins have surface-escape pins between them and sit too close for those
        # surface traces to pass between their via pads on the same tier, stagger them across >= 2 tiers.
        if K < 2:
            pos_in_row = {p_idx: idx for idx, p_idx in enumerate(row['pads'])}
            for ka, kb in zip(ks, ks[1:]):
                m = pos_in_row[kb] - pos_in_row[ka] - 1
                if m > 0:
                    c2c = (pos_in_row[kb] - pos_in_row[ka]) * row['pitch']
                    need_c2c = opt['pad'] + m * self.neck_w + (m + 1) * (s_ + 0.015)
                    if c2c < need_c2c:
                        K = 2
                        break
        step = opt['pad'] + s_ + 0.05
        return {k: (i % K) * step for i, k in enumerate(ks)}

    def place_row(self, part, row, k, need_k, s_pref=0.0):
        """Neck straight out of the pad's outer end, optional 45-degree jog sideways, via at the end. s_pref: the
        tier distance (row_tiers) this pin should land near."""
        p = part.pads[k]
        net = p['net']
        c, sx, sy, ax, hl, hs = pad_extent(p)
        n = row['normal']
        t = row['axis']
        E = c + n * hl                                    # pad's outer end
        step = self.R.v('fanout.rows.search_step')
        max_out = self.R.v('fanout.rows.max_out')
        max_lat = self.R.v('fanout.rows.max_lateral')
        cand = []
        for opt in self.options():
            s0 = opt['pad'] / 2 + self.R.v('fanout.clear.via_own_smd')
            ns = int(round(max_out / step))
            nlat = int(round(max_lat / step))
            for i in range(ns + 1):
                s = s0 + i * step
                for jl in range(-nlat, nlat + 1):
                    lat = jl * step
                    if abs(lat) > s - s0 + 1e-9:          # 45-degree jog must fit in the outward run
                        continue
                    cost = abs(s - s0 - s_pref) + 0.4 * abs(lat) + opt['cost'] + 0.01 * s
                    cand.append((round(cost, 6), opt['cost'], i, abs(jl), jl, opt['name'], s, lat))
        cand.sort()
        opts = {o['name']: o for o in self.options()}
        CA = np.array([(s_, lat) for (_, _, _, _, jl, oname, s_, lat) in cand]).reshape(-1, 2)
        RR = np.array([opts[c_[5]]['pad'] / 2 for c_ in cand])
        PX = E[0] + n[0] * CA[:, 0] + t[0] * CA[:, 1]
        PY = E[1] + n[1] * CA[:, 0] + t[1] * CA[:, 1]
        for floor in (False, True):
            keep = self.pre_ok(net, PX, PY, RR, floor) if len(cand) else []
            for q in np.nonzero(keep)[0]:
                (_, _, _, _, jl, oname, s, lat) = cand[q]
                opt = opts[oname]
                pos = (float(PX[q]), float(PY[q]))
                J = E + n * (s - abs(lat))
                path = [tuple(c), tuple(J), pos] if abs(lat) > 1e-9 else [tuple(c), pos]
                if not self.pre_path(net, path, self.neck_w):
                    continue
                if not self.via_ok(net, pos, opt, part.ref, floor):
                    continue
                # neck: centre -> straight out to s - |lat| -> 45 degrees -> via
                if self.neck_ok(net, part.layer, path):
                    self.commit(part.ref, p['num'], net, part.layer, path, pos, opt, 'through')
                    return dict(status='dogbone', option=oname, floor=floor, out=round(s, 3), lateral=round(lat, 3))
        return dict(status='failed')

    def place_chip(self, part, k):
        """Outboard first (along the part axis, beyond the pad: the cap stays between the pin and its via), then
        beside the pad on either side."""
        p = part.pads[k]
        net = p['net']
        c, sx, sy, ax, hl, hs = pad_extent(p)
        other = [j for j in part.rows[0]['pads'] if j != k][0]
        a = c - np.array(part.pads[other]['pos'], float)
        a /= np.linalg.norm(a)
        side = np.array([-a[1], a[0]])
        half_a = float(abs(sx * a[0]) + abs(sy * a[1])) / 2
        half_s = float(abs(sx * side[0]) + abs(sy * side[1])) / 2
        order = self.R.v('fanout.chip.via_side')
        for floor in (False, True):
            for opt in self.options():
                gap = self.R.v('fanout.clear.via_own_smd') + opt['pad'] / 2
                cands = {'outboard': [c + a * (half_a + gap + i * 0.05) for i in range(8)],
                         'side': [c + side * sg * (half_s + gap + i * 0.05) for i in range(6) for sg in (1, -1)]}
                for mode in order:
                    for pos in cands[mode]:
                        pos = tuple(pos)
                        if self.via_ok(net, pos, opt, part.ref, floor) and self.neck_ok(net, part.layer,
                                                                                        [tuple(c), pos]):
                            self.commit(part.ref, p['num'], net, part.layer, [tuple(c), pos], pos, opt, 'through')
                            return dict(status='dogbone', option=opt['name'], floor=floor, side=mode)
        return dict(status='failed')

    def place_ep(self, part, k):
        """Thermal via array in an exposed pad of a plane net (in-pad vias allowed in thermal pads)."""
        p = part.pads[k]
        if p['net'] not in self.planes:
            return []
        c, sx, sy, ax, hl, hs = pad_extent(p)
        tv = self.R.v('fanout.ep.thermal_via')
        inset = self.R.v('fanout.ep.inset')
        opt = dict(name='thermal', drill=tv['drill'], pad=tv['pad'], cost=0)
        pitch = tv['pitch']
        bx, by = sx - 2 * inset - opt['pad'], sy - 2 * inset - opt['pad']
        nx = max(1, int(math.floor(bx / pitch + 1e-9)) + 1)
        ny = max(1, int(math.floor(by / pitch + 1e-9)) + 1)
        out = []
        for j in range(ny):
            for i in range(nx):
                pos = (c[0] + (i - (nx - 1) / 2) * pitch, c[1] + (j - (ny - 1) / 2) * pitch)
                if self._vip_ok(p['net'], pos, opt):
                    self.commit(part.ref, p['num'], p['net'], part.layer, [pos], pos, opt, 'thermal-in-pad')
                    out.append(pos)
        return out

    # ------------------------------------------------------------ prefilter
    def build_fields(self, part, reach):
        pts = np.array([q for p in part.pads if p['layers'] for q in pad_shape(p)[0]])
        x0, y0 = pts.min(0) - reach
        x1, y1 = pts.max(0) + reach
        g = self.R.v('fanout.prefilter.grid')
        self.f_cu = NetField(x0, y0, x1, y1, g)
        self.f_smd = NetField(x0, y0, x1, y1, g)
        box = (x0 - 2, y0 - 2, x1 + 2, y1 + 2)
        for L in self.layers:
            for b, items in self._cu[L].items():
                if not (box[0] - 1 <= b[0] <= box[2] and box[1] - 1 <= b[1] <= box[3]):
                    continue
                for it in items:
                    if id(it) in self._seen:
                        continue
                    self._seen.add(id(it))
                    self.f_cu.add(it[0], it[1], it[2])
                    if it[5]:
                        self.f_smd.add(it[0], it[1], it[2])
        for (n2, vx, vy, vr, vrh, _) in self._fv:
            self.f_cu.add(n2, [[vx, vy]], vr)
        self._seen = set()

    def pre_ok(self, net, X, Y, r, floor):
        """Vectorised prefilter of via centres: other-net copper beyond the smallest clearance in the problem, other
        net SMD pads beyond the via-to-SMD rule (half-diagonal tolerance)."""
        tol = self.f_cu.g * 0.75
        need = self.vsmd(floor)
        return ((self.f_cu.excl(net, X, Y) - r >= self._cmin - tol) &
                (self.f_smd.excl(net, X, Y) - r >= need - tol))

    def pre_path(self, net, path, w):
        tol = self.f_cu.g * 0.75
        for a, b in zip(path, path[1:]):
            n = max(2, int(math.dist(a, b) / (self.f_cu.g * 2)) + 1)
            u = np.linspace(0, 1, n)
            X = a[0] + u * (b[0] - a[0])
            Y = a[1] + u * (b[1] - a[1])
            if np.any(self.f_cu.excl(net, X, Y) - w / 2 < self._cmin - tol):
                return False
        return True

    def choose_row_order(self, ref):
        """Dense rows parts: try both pin orders on a scratch copy of the current state; keep the one with the fewest
        unescaped plane pins, then the fewest unescaped pins (ties: far-first)."""
        best = None
        for order in ('far-first', 'plane-first'):
            t = Fanout(self.apply(), self.R, self.fab, self.signals, log=lambda s: None)
            t.row_order = order
            t.run([ref])
            fp = sum(1 for v in t.pin.values() if v.get('status') == 'failed' and v['need'] == 'plane')
            fa = sum(1 for v in t.pin.values() if v.get('status') == 'failed')
            if best is None or (fp, fa) < best[0]:
                best = ((fp, fa), order)
        return best[1]

    # ------------------------------------------------------------ driver
    def run(self, refs=None):
        byref = defaultdict(list)
        for k, p in enumerate(self.d['pads']):
            byref[p['ref']].append(k)
        sel = sorted(refs) if refs else sorted(byref)
        parts = self.parts = []
        for ref in sel:
            # pads in a canonical order (number, position): the result must not depend on the problem's list order
            idx = sorted(byref[ref], key=lambda k: (self.d['pads'][k]['num'], self.d['pads'][k]['pos'],
                                                    self.d['pads'][k]['layers']))
            pads = [self.d['pads'][k] for k in idx]
            part = classify(ref, pads, idx, self.R)
            parts.append(part)
            if part.kind == 'other':
                continue
            need = {k: self.need(part, k) for k in range(len(pads))}
            if part.kind == 'rows':
                self.plan_rows(part, need)
            elif part.kind == 'bga':
                self.plan_bga(part, need)
            part.need = need
            self._cur_kind = part.kind
            self._seen = set()
            self.build_fields(part, self.R.v('fanout.rows.max_out') + 1.5)
            res = {}
            if part.kind == 'bga':
                for k in sorted(part.grid['ij'], key=lambda k: (part.grid['ring'][k], part.grid['ij'][k])):
                    if need[k] in ('plane', 'via'):
                        res[k] = self.place_bga(part, k, need[k])
            elif part.kind == 'rows':
                order = self.row_order
                nvia = sum(1 for k in need if need[k] in ('plane', 'via'))
                if order is None and nvia >= self.R.v('fanout.rows.trial_min'):
                    order = self.choose_row_order(ref)
                for r in part.rows:
                    tier = self.row_tiers(part, r, need)
                    if order == 'plane-first':      # plane pins have no alternative to a via
                        key = lambda k: (need[k] != 'plane', -tier[k], r['pads'].index(k))  # noqa: E731
                    else:                           # far tiers first: long necks straight, near vias fill in
                        key = lambda k: (-tier[k], r['pads'].index(k))  # noqa: E731
                    for k in sorted(tier, key=key):
                        res[k] = self.place_row(part, r, k, need[k], tier[k])
                part.order = order or 'far-first'
            elif part.kind == 'chip':
                for k in part.rows[0]['pads']:
                    if need[k] == 'plane':
                        res[k] = self.place_chip(part, k)
            for k in part.ep:
                pos = self.place_ep(part, k)
                if pos:
                    res[k] = dict(status='thermal-array', n=len(pos))
            part.res = res
            for k in range(len(pads)):
                self.pin[(ref, pads[k]['num'] or f'#{k}')] = dict(need=need[k], **res.get(k, {}))
        self.parts = parts
        return parts

    def apply(self):
        """A copy of the problem with the fanout copper added as locked items (sorted like export.py's lists)."""
        out = copy.deepcopy(self.d)
        out['tracks'] = out['tracks'] + self.tracks
        out['vias'] = out['vias'] + self.vias
        out['tracks'].sort(key=lambda t: (t['net'], t['layer'], t['a'], t['b'], json.dumps(t, sort_keys=True)))
        out['vias'].sort(key=lambda v: (v['net'], v['pos'], json.dumps(v, sort_keys=True)))
        out.setdefault('fanout', []).append(dict(fab=self.fab, signals=self.signals, summary=self.summary()))
        return out

    def solution(self):
        """The fanout copper as a gpuroute-solution (kicad/import_solution.py puts it on the board; merge it with the
        router's solution through import_solution.py --also)."""
        name = {n['id']: n['name'] for n in self.d['nets']}
        return dict(format='gpuroute-solution', version=1, source='gpuroute.fanout',
                    tracks=[dict(net_name=name[t['net']], layer=t['layer'], a=t['a'], b=t['b'], width=t['width'],
                                 src=t['src']) for t in self.tracks],
                    vias=[dict(net_name=name[v['net']], pos=v['pos'], diameter=v['diameter'], drill=v['drill'],
                               span=v['span'], src=v['src'], via_type=v['via_type']) for v in self.vias],
                    unrouted=[], conflicts={}, stats={})

    def summary(self):
        s = dict(parts={}, vias=len(self.vias), tracks=len(self.tracks))
        for part in self.parts:
            if part.kind == 'other' or not hasattr(part, 'res'):
                continue
            st = defaultdict(int)
            for k, r in part.res.items():
                st[r['status'] + ('(floor)' if r.get('floor') else '')] += 1
            nd = defaultdict(int)
            for k, v in part.need.items():
                nd[v] += 1
            e = dict(kind=part.kind, pitch=part.pitch, need=dict(sorted(nd.items())), result=dict(sorted(st.items())))
            if part.kind == 'bga':
                e['surface_rings'] = part.surface_rings
                e['channel_traces'] = part.channel_traces
                e['layers_estimate'] = self.bga_layers(part)
            if part.kind == 'rows':
                e['rows'] = [dict(n=len(r['pads']), pitch=r['pitch'], crossings_before=r.get('crossings_before'),
                                  crossings_after=r.get('crossings_after')) for r in part.rows]
            s['parts'][part.ref] = e
        return s

    def bga_layers(self, part):
        """Signal layers a full escape needs (rule fanout.bga.rows_per_layer): the surface takes surface_rings,
        every further layer 1 + traces per via channel rings; plane-pin balls do not count."""
        g = part.grid
        rings = max(g['ring'].values()) + 1
        sig_rings = sorted({g['ring'][k] for k in g['ij'] if part.need[k] in ('via', 'top')})
        if not sig_rings:
            return 0
        deepest = sig_rings[-1] + 1
        opt = self.options()[0]
        cl = self.R.v('fanout.bga.trace_space')
        n_v = max(0, int(math.floor((part.pitch - opt['pad'] - cl + 1e-9) / (self.neck_w + cl))))
        left = max(0, deepest - part.surface_rings)
        return 1 + int(math.ceil(left / (1 + n_v))) if left else 1

    def report_md(self, title='gpuroute fanout'):
        R = self.R
        s = [f'# {title}', '', f'Fab profile: `{self.fab}` ({self.prof.get("title", "")}); neck width '
             f'{self.neck_w:.3f} mm ({R.cite("fanout.neck.width")}); via to SMD pad {R.v("fanout.clear.via_smd")} '
             f'({R.cite("fanout.clear.via_smd")}).', '',
             '| part | class | pitch | pins: need | result | notes |', '|---|---|---|---|---|---|']
        sm = self.summary()['parts']
        for ref, e in sm.items():
            notes = ''
            if e['kind'] == 'bga':
                notes = (f"surface rings {e['surface_rings']} ({e['channel_traces']} trace(s) per channel), "
                         f"signal layers needed {e['layers_estimate']}")
            if e['kind'] == 'rows':
                notes = '; '.join(f"row {r['n']} @ {r['pitch']}: crossings {r['crossings_before']} -> "
                                  f"{r['crossings_after']}" for r in e['rows'] if r['crossings_before'] is not None)
            s.append(f"| {ref} | {e['kind']} | {e['pitch']} | {e['need']} | {e['result']} | {notes} |")
        fails = [f'{k[0]}.{k[1]}' for k, v in sorted(self.pin.items()) if v.get('status') == 'failed']
        s += ['', f'Vias added: {len(self.vias)}, neck segments: {len(self.tracks)}.',
              f'Unescaped pins ({len(fails)}): {", ".join(fails) if fails else "none"}.']
        return '\n'.join(s) + '\n'


# ====================================================================== after routing
def prune(prob_d, sol, log=print):
    """The fanout copper of a fanned-out problem, minus the signal escapes the router did not use: a fanout via of a
    non-plane net with no routed track ending on it on a layer other than its neck's layer is a dangling stub
    (KiCad via_dangling); it and its neck are dropped. Returns a gpuroute-solution of the kept fanout copper."""
    names = {n['id']: n['name'] for n in prob_d['nets']}
    pl = plane_nets(prob_d)
    by_src = defaultdict(lambda: dict(tracks=[], vias=[]))
    for t in prob_d['tracks']:
        if str(t.get('src', '')).startswith('fanout:'):
            by_src[t['src']]['tracks'].append(t)
    for v in prob_d['vias']:
        if str(v.get('src', '')).startswith('fanout:'):
            by_src[v['src']]['vias'].append(v)
    ends = defaultdict(list)          # (net, layer) -> [(end point, half width)]
    for t in sol['tracks']:
        for e in (t['a'], t['b']):
            ends[(t['net_name'], t['layer'])].append((e, t['width'] / 2))
    keep_t, keep_v, dropped, vias_only = [], [], [], []
    routable = {l['name'] for l in prob_d['layers'] if l['routable']}
    for src in sorted(by_src):
        g = by_src[src]
        neck_layers = {t['layer'] for t in g['tracks']}
        state = 'used'
        bridges = []
        for v in g['vias']:
            if v['net'] in pl or v.get('via_type') == 'thermal-in-pad':
                continue
            # inside a pour of its own net (a --pour-net rail): the zone fill connects it
            if any(z['net'] == v['net'] and region_dist(v['pos'][0], v['pos'][1], reg)[0]
                   for z in prob_d['zones'] for reg in z['outline']):
                continue
            nm = names[v['net']]
            # router copper touching the via disk (a track may end anywhere on it) or the neck, per layer
            at = defaultdict(list)
            for L in v['layers']:
                if L in routable:
                    for e, hw in ends[(nm, L)]:
                        if math.dist(e, v['pos']) <= v['diameter'] / 2 + hw + 1e-3:
                            at[L].append(e)
            on_neck = any(_pt_seg(e[0], e[1], t['a'][0], t['a'][1], t['b'][0], t['b'][1]) <= t['width'] / 2 + hw + 1e-3
                          for t in g['tracks'] for e, hw in ends[(nm, t['layer'])])
            if not at and not on_neck:
                state = 'unused'           # nothing reached the escape: drop via and neck
            elif not (set(at) - neck_layers):
                # the router continued on the neck's layer: drop the via, bridge its centre to the track ends that
                # landed on the via disk so nothing is cut off
                state = 'same-layer'
                w = min((t['width'] for t in g['tracks']), default=v['diameter'])
                for L, es in sorted(at.items()):
                    for e in es:
                        if math.dist(e, v['pos']) > 1e-6:
                            bridges.append(dict(net=v['net'], layer=L, a=v['pos'], b=[round(e[0], 6), round(e[1], 6)],
                                                width=w, locked=True, src=src))
        if state == 'used':
            keep_t += g['tracks']
            keep_v += g['vias']
        elif state == 'same-layer':
            keep_t += g['tracks'] + bridges
            vias_only.append(src)
        else:
            dropped.append(src)
    log(f'fanout prune: {len(dropped)} unused signal escapes dropped ({", ".join(s[7:] for s in dropped[:20])}); '
        f'{len(vias_only)} vias dropped where the route stayed on the neck layer ({", ".join(s[7:] for s in vias_only[:20])})')
    return dict(format='gpuroute-solution', version=1, source='gpuroute.fanout prune',
                tracks=[dict(net_name=names[t['net']], layer=t['layer'], a=t['a'], b=t['b'], width=t['width'],
                             src=t['src']) for t in keep_t],
                vias=[dict(net_name=names[v['net']], pos=v['pos'], diameter=v['diameter'], drill=v['drill'],
                           span=v['span'], src=v['src'], via_type=v['via_type']) for v in keep_v],
                unrouted=[], conflicts={}, stats=dict(dropped=dropped, vias_dropped=vias_only))


# ====================================================================== rendering
def render_clusters(prob_d, fo, ref, path, gap=4.0, margin=1.5):
    """One image per cluster of fanned-out pins (a footprint with two connectors far apart gives two images):
    path, or path_a.png, path_b.png, ... Returns the written paths."""
    pts = [p['pos'] for p in prob_d['pads'] if p['ref'] == ref and p['layers'] and
           fo.pin.get((p['ref'], p['num']), {}).get('need') in ('plane', 'via')]
    pts += [v['pos'] for v in fo.vias if v['src'].startswith(f'fanout:{ref}.')]
    if not pts:
        return []
    pts = sorted(pts)
    par = list(range(len(pts)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            if math.dist(pts[a], pts[b]) <= gap:
                par[find(a)] = find(b)
    comp = defaultdict(list)
    for a in range(len(pts)):
        comp[find(a)].append(pts[a])
    groups = sorted(comp.values(), key=lambda g: min(g))
    out = []
    for n, g in enumerate(groups):
        a = np.array(g)
        box = (a[:, 0].min() - margin, a[:, 1].min() - margin, a[:, 0].max() + margin, a[:, 1].max() + margin)
        p_ = path if len(groups) == 1 else path.replace('.png', f'_{chr(97 + n)}.png')
        render(prob_d, fo, ref, p_, box=box)
        out.append(p_)
    return out


def render(prob_d, fo, ref, path, margin=1.5, box=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon
    pads = [p for p in prob_d['pads'] if p['ref'] == ref and p['layers']]
    pts = np.array([q for p in pads for q in pad_shape(p)[0]])
    mine_v = [v for v in fo.vias if v['src'].startswith(f'fanout:{ref}.')]
    mine_t = [t for t in fo.tracks if t['src'].startswith(f'fanout:{ref}.')]
    allp = np.vstack([pts] + [np.array([v['pos']]) for v in mine_v]) if mine_v else pts
    x0, y0 = allp.min(0) - margin
    x1, y1 = allp.max(0) + margin
    if box is not None:
        x0, y0, x1, y1 = box
    fig, ax = plt.subplots(figsize=(8, 8 * (y1 - y0) / max(1e-6, x1 - x0) + 0.6), dpi=130)
    col = {'plane': '#2e7d32', 'via': '#1565c0', 'top': '#9e9e9e', 'done': '#6d4c41', 'skip': '#e0e0e0'}
    for p in prob_d['pads']:
        if not p['layers']:
            continue
        q, r = pad_shape(p)
        if not (x0 - 1 < p['pos'][0] < x1 + 1 and y0 - 1 < p['pos'][1] < y1 + 1):
            continue
        need = fo.pin.get((p['ref'], p['num']), {}).get('need', 'skip') if p['ref'] == ref else 'skip'
        fc = col.get(need, '#e0e0e0') if p['ref'] == ref else '#bdbdbd'
        st = fo.pin.get((p['ref'], p['num']), {}).get('status')
        ec = '#d50000' if st == 'failed' else 'none'
        if len(q) == 1:
            ax.add_patch(Circle(q[0], r, fc=fc, ec=ec, lw=1.2, alpha=0.9))
        elif len(q) == 2:
            ax.add_patch(Polygon(_capsule(q, r), closed=True, fc=fc, ec=ec, lw=1.2, alpha=0.9))
        else:
            ax.add_patch(Polygon(_offset_poly(q, r), closed=True, fc=fc, ec=ec, lw=1.2, alpha=0.9))
    for t in prob_d['tracks']:
        if (x0 < t['a'][0] < x1 and y0 < t['a'][1] < y1) or (x0 < t['b'][0] < x1 and y0 < t['b'][1] < y1):
            ax.add_patch(Polygon(_capsule(np.array([t['a'], t['b']]), t['width'] / 2), closed=True,
                                 fc='#ffcc80' if t['layer'] == prob_d['layers'][0]['name'] else '#90caf9', ec='none'))
    for t in mine_t:
        ax.add_patch(Polygon(_capsule(np.array([t['a'], t['b']]), t['width'] / 2), closed=True, fc='#e65100',
                             ec='none'))
    for v in prob_d['vias'] + mine_v:
        if x0 < v['pos'][0] < x1 and y0 < v['pos'][1] < y1:
            new = v in mine_v
            ax.add_patch(Circle(v['pos'], v['diameter'] / 2, fc='#ff6f00' if new else '#a1887f', ec='k', lw=0.4))
            ax.add_patch(Circle(v['pos'], v['drill'] / 2, fc='white', ec='none'))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_aspect('equal')
    ax.set_xlabel('x (mm)')
    ax.set_ylabel('y (mm, KiCad frame, down)')
    e = fo.summary()['parts'].get(ref, {})
    ax.set_title(f"{ref}: {e.get('kind')} pitch {e.get('pitch')} mm, profile {fo.fab}\n"
                 f"need {e.get('need')}\nresult {e.get('result')}", fontsize=8)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker='s', ls='', color=c, label=k) for k, c in col.items() if k != 'skip']
    hs += [Line2D([], [], marker='o', ls='', color='#ff6f00', mec='k', label='new via'),
           Line2D([], [], color='#e65100', lw=3, label='neck (locked)'),
           Line2D([], [], marker='s', ls='', mfc='none', mec='#d50000', label='failed')]
    ax.legend(handles=hs, fontsize=7, loc='upper right', framealpha=0.85)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _capsule(q, r, n=12):
    a, b = np.asarray(q[0], float), np.asarray(q[-1], float)
    d = b - a
    L = np.linalg.norm(d)
    ang = math.atan2(d[1], d[0]) if L > 0 else 0.0
    pts = []
    for i in range(n + 1):
        t = ang + math.pi / 2 + math.pi * i / n
        pts.append(b + r * np.array([math.cos(t - math.pi), math.sin(t - math.pi)]))
    for i in range(n + 1):
        t = ang - math.pi / 2 + math.pi * i / n
        pts.append(a + r * np.array([math.cos(t + math.pi), math.sin(t + math.pi)]))
    return np.array(pts)


def _offset_poly(q, r, n=6):
    if r <= 0:
        return q
    out = []
    m = len(q)
    for i in range(m):
        p0, p1, p2 = q[i - 1], q[i], q[(i + 1) % m]
        a0 = math.atan2(p1[1] - p0[1], p1[0] - p0[0]) - math.pi / 2
        a1 = math.atan2(p2[1] - p1[1], p2[0] - p1[0]) - math.pi / 2
        if a1 < a0:
            a1 += 2 * math.pi
        for k in range(n + 1):
            t = a0 + (a1 - a0) * k / n
            out.append(p1 + r * np.array([math.cos(t), math.sin(t)]))
    return np.array(out)


# ====================================================================== CLI
def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'prune':
        if len(sys.argv) < 5:
            raise SystemExit('usage: python3 -m gpuroute.fanout prune problem_fanned.json solution.json fanout_kept.json')
        with open(sys.argv[2]) as f:
            d = json.load(f)
        with open(sys.argv[3]) as f:
            sol = json.load(f)
        with open(sys.argv[4], 'w') as f:
            json.dump(prune(d, sol, log=lambda s: print(s, file=sys.stderr)), f)
        return 0
    ap = argparse.ArgumentParser(description='Rules-driven SMD, BGA, QFN, and fine-pitch connector fanout generator.')
    ap.add_argument('problem', help='input problem.json path')
    ap.add_argument('out', help='output problem.json path with fanout copper embedded')
    ap.add_argument('--ref', action='append', default=[],
                    help='limit fanout to specific reference designator(s) (repeatable)')
    ap.add_argument('--fab', default=None,
                    help='fab capability profile from gpuroute/rules/fab.json (e.g. jlc_std, jlc_bga, jlc_vip)')
    ap.add_argument('--signals', default='plane', choices=('plane', 'all', 'none'),
                    help="plane: plane pins + signal pins the escape-order pass sends to another layer (default); "
                         "all: every signal pin that can get a via; none: plane pins only")
    ap.add_argument('--rules-override', help='JSON file overriding fanout rule entries')
    ap.add_argument('--md', help='write Markdown fanout report to this path')
    ap.add_argument('--png', help='directory for one zoom image per fanned-out part')
    ap.add_argument('--solution', help='also write the fanout copper as a gpuroute solution.json (for KiCad import)')
    a = ap.parse_args()
    with open(a.problem) as f:
        d = json.load(f)
    R = rules_mod.load('fanout', a.rules_override)
    fo = Fanout(d, R, a.fab, a.signals, log=lambda s: print(s, file=sys.stderr))
    fo.run(a.ref or None)
    out = fo.apply()
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=None, separators=(',', ':'))
    if a.solution:
        with open(a.solution, 'w') as f:
            json.dump(fo.solution(), f)
    md = fo.report_md()
    if a.md:
        with open(a.md, 'w') as f:
            f.write(md)
    print(md)
    if a.png:
        os.makedirs(a.png, exist_ok=True)
        for part in fo.parts:
            if part.kind != 'other' and part.res:
                render_clusters(d, fo, part.ref, os.path.join(a.png, f'fanout_{part.ref}.png'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
