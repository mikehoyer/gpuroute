#!/usr/bin/env python3
"""Congestion-aware placer (first version): global-routing demand map on the GPU, quadratic global placement of the
movable parts, then legalisation with routing channels sized from the demand.

    python3 -m gpuroute.placer problem.json placed.json [--sidecar board.placement.json] [--movable REGEX]
        [--backend hip|cuda|numpy] [--bin 0.5] [--assign-sides] [--png DIR]

The problem needs the footprints section (kicad/export.py --footprints). Rules: gpuroute/rules/placement.json
(PL-PLACER-*, spacing / edge / side rules shared with the checker). Steps:
1. movable parts: --movable regex on references, else the sidecar's "movable" list, else every small passive /
   small discrete (classes of PL-SIDE-2) that is not locked, has no pad on locked copper (pre-routes stay attached)
   and does not sit inside another part's courtyard hole (parts under a can stay put).
2. global placement: minimise the squared length of the nets' clique edges (weight 1 / (k - 1)) with the fixed parts'
   pins as anchors plus a weak pull to the start position (place.placer.anchor); sparse solve, x and y separately.
3. demand map (demand()): RUDY boxes + probabilistic L-routes of each net's minimum spanning tree, accumulated on
   the GPU in 64-bit fixed point (csrc/gpu_place.cu; numpy reference gives the identical integers); capacity per bin
   and direction = routable layers x bin / track pitch, less the pad copper in the bin.
4. legalisation: parts in decreasing size order, each to the free spot nearest its global position (window sums on
   a 0.05 mm occupancy grid per side), inside its own free region (keep-out walls: an isolation band is never
   jumped), with its courtyard grown by the routing channel the demand around it asks for (PL-SPACE-7).
Output: the problem with the movable parts' pads and footprint records moved (and a `placement` section with the
moves); route it directly with gpuroute.route. Deterministic: sorted orders, exact integer demand sums, scipy direct
solves.
"""
import argparse
import ctypes as C
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

from . import geom
from . import rules as rules_mod
from .model import poly_poly_dist
from .placecheck import Placement

FIX = 1 << 20
i32p, i64p = C.POINTER(C.c_int32), C.POINTER(C.c_int64)


# ====================================================================== GPU library
_LIBS = {}


def _lib(backend):
    if backend not in _LIBS:
        from .gpu import build_lib
        L = C.CDLL(build_lib(backend, 'gpu_place.cu', 'gpuroute_place'))
        L.gpl_boxes.restype = C.c_int
        L.gpl_boxes.argtypes = [C.c_int, i32p, i64p, C.c_int, C.c_int, i64p]
        L.gpl_segs.restype = C.c_int
        L.gpl_segs.argtypes = [C.c_int, i32p, i64p, C.c_int, C.c_int, i64p, i64p]
        dev = int(os.environ.get('GPUROUTE_DEVICE', '0'))
        if L.gpl_device_count() <= dev or L.gpl_set_device(dev):
            raise RuntimeError(f'{backend}: no GPU device {dev}')
        _LIBS[backend] = L
    return _LIBS[backend]


def resolve_backend(backend):
    if backend != 'auto':
        return backend
    for b in ('hip', 'cuda'):
        try:
            _lib(b)
            return b
        except Exception:
            pass
    return 'numpy'


def accumulate(boxes, bw, segs, sw, nx, ny, backend):
    """RUDY boxes [n, 4] (i0, j0, i1, j1) with int64 weights bw, L-route runs [m, 4] (axis, k, a0, a1) with weights sw
    -> (R, H, V) int64 maps [ny, nx]."""
    boxes = np.ascontiguousarray(boxes, np.int32).reshape(-1, 4)
    segs = np.ascontiguousarray(segs, np.int32).reshape(-1, 4)
    bw = np.ascontiguousarray(bw, np.int64)
    sw = np.ascontiguousarray(sw, np.int64)
    R = np.zeros((ny, nx), np.int64)
    H = np.zeros((ny, nx), np.int64)
    V = np.zeros((ny, nx), np.int64)
    if backend in ('hip', 'cuda'):
        L = _lib(backend)
        p = lambda a, t: a.ctypes.data_as(t)  # noqa: E731
        if L.gpl_boxes(len(boxes), p(boxes, i32p), p(bw, i64p), nx, ny, p(R, i64p)):
            raise RuntimeError('gpl_boxes failed')
        if L.gpl_segs(len(segs), p(segs, i32p), p(sw, i64p), nx, ny, p(H, i64p), p(V, i64p)):
            raise RuntimeError('gpl_segs failed')
        return R, H, V
    for (i0, j0, i1, j1), w in zip(boxes, bw):
        i0, j0, i1, j1 = max(0, i0), max(0, j0), min(nx, i1), min(ny, j1)
        if i1 > i0 and j1 > j0:
            R[j0:j1, i0:i1] += w
    for (ax, k, a0, a1), w in zip(segs, sw):
        if ax == 0 and 0 <= k < ny:
            H[k, max(0, a0):min(nx, a1)] += w
        elif ax == 1 and 0 <= k < nx:
            V[max(0, a0):min(ny, a1), k] += w
    return R, H, V


# ====================================================================== nets and demand
def mst_edges(pts):
    """Prim's minimum spanning tree over points (Manhattan), deterministic (lowest index on ties)."""
    n = len(pts)
    if n < 2:
        return []
    P = np.asarray(pts, float)
    used = np.zeros(n, bool)
    used[0] = True
    best = np.abs(P - P[0]).sum(1)
    par = np.zeros(n, int)
    out = []
    for _ in range(n - 1):
        d = np.where(used, np.inf, best)
        k = int(np.argmin(d))
        out.append((int(par[k]), k))
        used[k] = True
        nd = np.abs(P - P[k]).sum(1)
        upd = (~used) & (nd < best)
        best = np.where(upd, nd, best)
        par = np.where(upd, k, par)
    return out


class Demand:
    """Bin grid over the board, demand and capacity maps."""

    def __init__(self, prob_d, bin_mm, track_pitch, skip_nets=()):
        self.d = prob_d
        self.bin = bin_mm
        xs = [p[0] for r in prob_d['outline'] for p in r['outer']]
        ys = [p[1] for r in prob_d['outline'] for p in r['outer']]
        self.x0, self.y0 = min(xs), min(ys)
        self.nx = int(math.ceil((max(xs) - self.x0) / bin_mm)) + 1
        self.ny = int(math.ceil((max(ys) - self.y0) / bin_mm)) + 1
        self.pitch = track_pitch
        self.nl = sum(1 for l in prob_d['layers'] if l['routable'])
        pl = {l['name'] for l in prob_d['layers'] if l['type'] == 'plane'}
        self.plane_nets = {z['net'] for z in prob_d['zones'] if z['net'] > 0 and set(z['layers']) & pl}
        self.skip = set(skip_nets) | self.plane_nets
        self.cap = self.capacity()

    def ij(self, x, y):
        return (np.floor((np.asarray(x) - self.x0) / self.bin).astype(np.int64),
                np.floor((np.asarray(y) - self.y0) / self.bin).astype(np.int64))

    def capacity(self):
        """Tracks per bin and direction: routable layers x bin / pitch, minus the share of each bin covered by fixed
        pad copper on that layer (pads block tracks; through pads block every layer)."""
        g = 0.1
        sub = max(1, int(round(self.bin / g)))
        fine = np.zeros((self.ny * sub, self.nx * sub), np.float64)
        routable = [l['name'] for l in self.d['layers'] if l['routable']]
        for p in self.d['pads']:
            ls = [L for L in p['layers'] if L in routable]
            if not ls:
                continue
            s = p['shape'] or p['shapes'][ls[0]]
            x0, y0, x1, y1 = geom.bbox(s['pts'], s['r'])
            i0, i1 = int((x0 - self.x0) / g), int(math.ceil((x1 - self.x0) / g))
            j0, j1 = int((y0 - self.y0) / g), int(math.ceil((y1 - self.y0) / g))
            fine[max(0, j0):max(0, j1), max(0, i0):max(0, i1)] += len(ls)
        blk = np.minimum(fine.reshape(self.ny, sub, self.nx, sub).mean((1, 3)), self.nl)
        return np.maximum(0.0, (self.nl - blk) * self.bin / self.pitch)

    def nets(self, pin_xy):
        """net -> list of pin points from pin_xy (pad index -> (x, y))."""
        out = defaultdict(list)
        for k, p in enumerate(self.d['pads']):
            if p['net'] > 0 and p['net'] not in self.skip and p['layers']:
                out[p['net']].append(pin_xy[k])
        return {n: v for n, v in sorted(out.items()) if len(v) >= 2}

    def run(self, pin_xy, backend='numpy'):
        boxes, bw, segs, sw = [], [], [], []
        b = self.bin
        hpwl = 0.0
        for n, pts in self.nets(pin_xy).items():
            P = np.asarray(pts, float)
            x0, y0 = P.min(0)
            x1, y1 = P.max(0)
            hpwl += (x1 - x0) + (y1 - y0)
            w, h = max(x1 - x0, b), max(y1 - y0, b)
            i0, j0 = self.ij(x0, y0)
            i1, j1 = self.ij(x1, y1)
            # RUDY: wire length (w + h) spread over the box, per bin = (w + h) / (w h) * b^2 mm of track
            boxes.append((int(i0), int(j0), int(i1) + 1, int(j1) + 1))
            bw.append(int(round((w + h) / (w * h) * b * b / self.pitch * FIX)))
            for a, c in mst_edges(P):
                (ia, ja), (ic, jc) = self.ij(*P[a]), self.ij(*P[c])
                ia, ja, ic, jc = int(ia), int(ja), int(ic), int(jc)
                half = FIX // 2
                lo_i, hi_i = min(ia, ic), max(ia, ic)
                lo_j, hi_j = min(ja, jc), max(ja, jc)
                # L1: horizontal at ja then vertical at ic; L2: vertical at ia then horizontal at jc
                segs += [(0, ja, lo_i, hi_i + 1), (1, ic, lo_j, hi_j + 1), (1, ia, lo_j, hi_j + 1),
                         (0, jc, lo_i, hi_i + 1)]
                sw += [half] * 4
        R, H, V = accumulate(boxes, bw, segs, sw, self.nx, self.ny, backend)
        Rf, Hf, Vf = R / FIX, H / FIX, V / FIX
        cap_dir = self.cap / 2.0
        # pin bins: a bin mostly covered by pads is where wires END (pin access), not where they pass; it is left
        # out of the congestion figures (its capacity would otherwise read as ~0)
        full = self.nl * b / self.pitch
        valid = self.cap >= 0.25 * full
        oh = np.where(valid, np.maximum(0.0, Hf - cap_dir), 0.0)
        ov = np.where(valid, np.maximum(0.0, Vf - cap_dir), 0.0)
        cong = np.where(valid, (Hf + Vf) / np.maximum(self.cap, 1e-9), 0.0)
        return dict(R=R, H=H, V=V, rudy=Rf, h=Hf, v=Vf, cong=cong, valid=valid, overflow=float(oh.sum() + ov.sum()),
                    max_cong=float(cong.max()) if cong.size else 0.0,
                    p95_cong=float(np.percentile(cong[valid], 95)) if valid.any() else 0.0,
                    hpwl=hpwl, bins_over=int((valid & ((Hf > cap_dir) | (Vf > cap_dir))).sum()))


# ====================================================================== geometry of a part move
def rot_pt(x, y, deg):
    """KiCad RotatePoint (y down): x' = x cos + y sin, y' = y cos - x sin."""
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return x * c + y * s, y * c - x * s


def move_part(prob_d, ref, new_pos, drot=0.0):
    """Move a part's pads and footprint record: rotate by drot about its position, then translate to new_pos."""
    fp = [f for f in prob_d['footprints'] if f['ref'] == ref][0]
    ox, oy = fp['pos']
    nx_, ny_ = new_pos

    def tf(p):
        x, y = rot_pt(p[0] - ox, p[1] - oy, drot)
        return [round(nx_ + x, 6), round(ny_ + y, 6)]
    for p in prob_d['pads']:
        if p['ref'] != ref:
            continue
        p['pos'] = tf(p['pos'])
        if p['shape']:
            p['shape']['pts'] = [tf(q) for q in p['shape']['pts']]
        if p['shapes']:
            for s in p['shapes'].values():
                s['pts'] = [tf(q) for q in s['pts']]
        if p['hole']:
            p['hole']['pts'] = [tf(q) for q in p['hole']['pts']]
        if drot:
            p['spoke_angle'] = round((p['spoke_angle'] + drot) % 180.0, 3)
    for r in fp['courtyard']:
        r['outer'] = [tf(q) for q in r['outer']]
        r['holes'] = [[tf(q) for q in h] for h in r.get('holes', [])]
    xs = [q[0] for r in fp['courtyard'] for q in r['outer']] or [fp['bbox'][0], fp['bbox'][2]]
    ys = [q[1] for r in fp['courtyard'] for q in r['outer']] or [fp['bbox'][1], fp['bbox'][3]]
    if fp['courtyard']:
        fp['bbox'] = [min(xs), min(ys), max(xs), max(ys)]
    else:
        c = tf([(fp['bbox'][0] + fp['bbox'][2]) / 2, (fp['bbox'][1] + fp['bbox'][3]) / 2])
        hw, hh = (fp['bbox'][2] - fp['bbox'][0]) / 2, (fp['bbox'][3] - fp['bbox'][1]) / 2
        if drot % 180:
            hw, hh = hh, hw
        fp['bbox'] = [c[0] - hw, c[1] - hh, c[0] + hw, c[1] + hh]
    fp['pos'] = [round(nx_, 6), round(ny_, 6)]
    fp['rot'] = round((fp['rot'] + drot) % 360.0, 4)


# ====================================================================== placer
class Placer:
    def __init__(self, prob_d, sidecar=None, R=None, backend='auto', log=print):
        import copy
        self.d = copy.deepcopy(prob_d)
        self.R = R or rules_mod.load('placement')
        self.side = sidecar or {}
        self.log = log
        self.backend = resolve_backend(backend)
        self.PL = Placement(self.d, self.R, self.side, log=log)
        cl = float(np.min(self.d['clearance']['matrix']))
        tw = min(n['track_width'] for n in self.d['nets'] if n['id'] > 0) if len(self.d['nets']) > 1 else 0.15
        self.track = (tw, cl)
        self.D = Demand(self.d, self.R.v('place.placer.bin')['bin'], tw + cl)

    # ------------------------------------------------------------ selection
    def movable(self, regex=None):
        PL = self.PL
        if regex:
            rx = re.compile(regex)
            return sorted(r for r, P in PL.parts.items() if rx.fullmatch(r) and P.pads and P.cls != 'mechanical')
        if self.side.get('movable'):
            return sorted(self.side['movable'])
        ok_cls = set(self.R.v('place.side.bottom_ok_classes'))
        fixed = set(self.side.get('fixed', []))
        locked_cu = [(t['net'], t['layer'], [t['a'], t['b']], t['width'] / 2) for t in self.d['tracks'] if t.get('locked')]
        locked_cu += [(v['net'], None, [v['pos']], v['diameter'] / 2) for v in self.d['vias'] if v.get('locked')]
        out = []
        for ref, P in sorted(PL.parts.items()):
            if P.cls not in ok_cls or P.fp.get('locked') or ref in fixed or not P.pads:
                continue
            touch = False
            for p in P.pads:
                if not p['layers']:
                    continue
                s = p['shape'] or p['shapes'][p['layers'][0]]
                for (n, L, pts, r) in locked_cu:
                    if n == p['net'] and (L is None or L in p['layers']) and \
                            abs(pts[0][0] - p['pos'][0]) < 15 and poly_poly_dist(s['pts'], s['r'], pts, r) <= 1e-6:
                        touch = True
                        break
                if touch:
                    break
            if touch:
                continue
            inside = any(Q is not P and Q.court_holes and any(
                geom.inside_polygon(np.array([P.center[0]]), np.array([P.center[1]]), h)[0] for h in Q.court_holes)
                for Q in PL.parts.values())
            if not inside:
                out.append(ref)
        return out

    # ------------------------------------------------------------ decoupling owners
    def decap_owners(self, mov):
        """Movable caps between a power net and a reference net -> (pad index of the cap's power pad, pad index of the
        IC power pin it serves) (PL-DECAP-1: the cap belongs at that pin). Matching, nearest pairs first: every IC
        power pin takes one high-frequency cap (<= place.placer.decap_hf_max F) at any distance before a pin takes
        a second; bulk caps only go to a pin within place.placer.decap_reach of their start."""
        from .placecheck import parse_value
        PL = self.PL
        pads = self.d['pads']
        ics = {r for r, P in PL.parts.items() if P.cls in ('ic', 'bga', 'leadless') or
               (r.startswith('U') and len(P.pads) >= 4 and not P.connector)}
        reach = self.R.v('place.placer.decap_reach')
        hf = self.R.v('place.placer.decap_hf_max')
        caps = {}
        for r in mov:
            if not r.startswith('C'):
                continue
            ks = [k for k, p in enumerate(pads) if p['ref'] == r and p['layers']]
            if len(ks) != 2:
                continue
            kinds = [PL.kind(pads[k]['net']) for k in ks]
            if sorted(kinds) != ['ground', 'power']:
                continue
            caps[r] = ks[kinds.index('power')]
        pins = [k for k, p in enumerate(pads) if p['ref'] in ics and p['layers'] and p['net'] > 0 and
                PL.kind(p['net']) == 'power']
        pairs = []
        for r, kp in caps.items():
            v = parse_value(PL.parts[r].fp['value']) or 0.0
            for ko in pins:
                if pads[ko]['net'] != pads[kp]['net']:
                    continue
                dd = math.dist(pads[ko]['pos'], pads[kp]['pos'])
                if v <= hf or dd <= reach:
                    pairs.append((dd, r, ko))
        pairs.sort()
        out, load = {}, defaultdict(int)
        for rnd in (0, 1):
            for dd, r, ko in pairs:
                if r in out or (rnd == 0 and load[ko] > 0):
                    continue
                out[r] = (caps[r], ko)
                load[ko] += 1
        return out

    # ------------------------------------------------------------ pins
    def pin_xy(self):
        return [tuple(p['pos']) for p in self.d['pads']]

    def demand(self):
        return self.D.run(self.pin_xy(), self.backend)

    # ------------------------------------------------------------ global placement
    def global_place(self, mov):
        """Quadratic placement (clique model, fixed pins as anchors, weak pull to the start); x and y separately.
        Each movable part is one point (its footprint position); its pins keep their offsets."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import spsolve
        idx = {r: k for k, r in enumerate(mov)}
        fps = {f['ref']: f for f in self.d['footprints']}
        anchor = self.R.v('place.placer.anchor')
        n = len(mov)
        if n == 0:
            return {}
        rows, cols, vals = [], [], []
        bx, by = np.zeros(n), np.zeros(n)
        diag = np.zeros(n)
        by_net = defaultdict(list)
        for k, p in enumerate(self.d['pads']):
            if p['net'] > 0 and p['net'] not in self.D.skip and p['layers']:
                by_net[p['net']].append(k)
        dec = self.decap_owners(mov)
        dec_nets = {self.d['pads'][kp]['net'] for kp, ko in dec.values()}
        def edge(ka, kb, w):
            """w ((xa + oa) - (xb + ob))^2 between pads ka and kb (movable parts: footprint position + offset)."""
            pa, pb = self.d['pads'][ka], self.d['pads'][kb]
            ma, mb = idx.get(pa['ref']), idx.get(pb['ref'])
            if ma is None and mb is None or ma == mb:
                return
            oa = np.subtract(pa['pos'], fps[pa['ref']]['pos'])
            ob = np.subtract(pb['pos'], fps[pb['ref']]['pos'])
            if ma is not None and mb is not None:
                diag[ma] += w
                diag[mb] += w
                rows.extend([ma, mb])
                cols.extend([mb, ma])
                vals.extend([-w, -w])
                bx[ma] += w * (ob[0] - oa[0])
                by[ma] += w * (ob[1] - oa[1])
                bx[mb] += w * (oa[0] - ob[0])
                by[mb] += w * (oa[1] - ob[1])
            else:
                m, o, q = (ma, oa, pb['pos']) if ma is not None else (mb, ob, pa['pos'])
                diag[m] += w
                bx[m] += w * (q[0] - o[0])
                by[m] += w * (q[1] - o[1])

        for net, ks in sorted(by_net.items()):
            if len(ks) < 2 or len(ks) > 40:
                continue
            if net in dec_nets and len(ks) > 4:
                # a distributed rail: its caps are tied to their own pins below, not to the rail's centroid
                continue
            w = 1.0 / (len(ks) - 1)
            for a in range(len(ks)):
                for b in range(a + 1, len(ks)):
                    edge(ks[a], ks[b], w)
        wd = self.R.v('place.placer.decap_weight')
        for r, (kp, ko) in sorted(dec.items()):
            edge(kp, ko, wd)
        for r, k in idx.items():
            diag[k] += anchor
            bx[k] += anchor * fps[r]['pos'][0]
            by[k] += anchor * fps[r]['pos'][1]
        A = coo_matrix((np.r_[vals, diag], (np.r_[rows, np.arange(n)], np.r_[cols, np.arange(n)])), shape=(n, n)).tocsc()
        X = spsolve(A, bx)
        Y = spsolve(A, by)
        return {r: (float(X[k]), float(Y[k])) for r, k in idx.items()}

    # ------------------------------------------------------------ legalisation
    def occupancy(self, mov, g):
        """Per side: blocked cells (fixed parts' courtyards, edge band, keep-outs that forbid pads), and region labels
        of the free space with keep-outs as walls."""
        from scipy import ndimage
        xs = [p[0] for r in self.d['outline'] for p in r['outer']]
        ys = [p[1] for r in self.d['outline'] for p in r['outer']]
        x0, y0 = min(xs), min(ys)
        nx = int(math.ceil((max(xs) - x0) / g)) + 1
        ny = int(math.ceil((max(ys) - y0) / g)) + 1
        X, Y = np.meshgrid(x0 + np.arange(nx) * g, y0 + np.arange(ny) * g)
        inside = np.zeros((ny, nx), bool)
        dist = np.full((ny, nx), np.inf)
        for reg in self.d['outline']:
            dd, ins, db = geom.poly_region_dist(X, Y, reg)
            inside |= ins
            dist = np.minimum(dist, db)
        edge = self.R.v('place.edge.part')['small']
        base = ~inside | (dist < edge)
        walls = np.zeros((ny, nx), bool)
        for k in self.d['keepouts']:
            if not (k['no_pads'] or (k['no_tracks'] and k['no_vias'] and k['no_pour'])):
                continue
            for reg in k['outline']:
                dd, ins, db = geom.poly_region_dist(X, Y, reg)
                walls |= ins
        occ = {}
        lab = {}
        for sd in ('F', 'B'):
            o = base | walls
            for r, P in self.PL.parts.items():
                if r in mov:
                    continue
                if P.side != sd and not P.tht:
                    continue
                for c in P.court:
                    i0 = max(0, min(nx, int((c[:, 0].min() - x0) / g)))
                    i1 = max(i0, min(nx, int(math.ceil((c[:, 0].max() - x0) / g)) + 1))
                    j0 = max(0, min(ny, int((c[:, 1].min() - y0) / g)))
                    j1 = max(j0, min(ny, int(math.ceil((c[:, 1].max() - y0) / g)) + 1))
                    if i1 <= i0 or j1 <= j0:
                        continue
                    sub = geom.inside_polygon(X[j0:j1, i0:i1], Y[j0:j1, i0:i1], c)
                    o[j0:j1, i0:i1] |= sub
                    # axis-aligned rectangle courtyards: the polygon test misses the boundary cells
                    if len(c) == 4 and len(set(np.round(c[:, 0], 4))) <= 2 and len(set(np.round(c[:, 1], 4))) <= 2:
                        o[j0:j1, i0:i1] = True
            # fixed copper of other parts / pre-routes on this side's outer layer (and every via): a moved part's
            # courtyard must not land on it (its pads would short a pre-route)
            Lname = self.d['layers'][0]['name'] if sd == 'F' else self.d['layers'][-1]['name']
            grow = float(np.max(self.d['clearance']['matrix']))
            cu = [([t['a'], t['b']], t['width'] / 2) for t in self.d['tracks'] if t['layer'] == Lname]
            cu += [([v['pos']], v['diameter'] / 2) for v in self.d['vias']]
            for pts, r in cu:
                bx0, by0, bx1, by1 = geom.bbox(pts, r + grow)
                i0, i1 = max(0, int((bx0 - x0) / g)), min(nx, int(math.ceil((bx1 - x0) / g)) + 1)
                j0, j1 = max(0, int((by0 - y0) / g)), min(ny, int(math.ceil((by1 - y0) / g)) + 1)
                if i1 > i0 and j1 > j0:
                    o[j0:j1, i0:i1] |= geom.prim_dist(X[j0:j1, i0:i1], Y[j0:j1, i0:i1], pts, r) <= grow
            occ[sd] = o
            lab[sd] = ndimage.label(~(base | walls))[0]
        return dict(x0=x0, y0=y0, nx=nx, ny=ny, g=g, occ=occ, lab=lab)

    def legalise(self, mov, target, margins, assign_sides=False):
        g = self.R.v('place.placer.grid')
        O = self.occupancy(mov, g)
        x0, y0, nx, ny = O['x0'], O['y0'], O['nx'], O['ny']
        fps = {f['ref']: f for f in self.d['footprints']}
        moves = {}
        dec = self.decap_owners(mov)
        # decoupling caps first (closest to their pins), then larger parts first
        order = sorted(mov, key=lambda r: (r not in dec, -self.PL.parts[r].area, r))
        max_move = self.R.v('place.placer.max_move')
        for r in order:
            P = self.PL.parts[r]
            fp = fps[r]
            tx, ty = target[r]
            ci, cj = int(round((fp['pos'][0] - x0) / g)), int(round((fp['pos'][1] - y0) / g))
            sides = [P.side]
            if assign_sides:
                # rule-based side assignment (PL-SIDE-*): current side first when it is allowed
                allowed, _ = self.PL.allowed_sides(P)
                sides = ([P.side] if P.side in allowed else []) + [s_ for s_ in allowed if s_ != P.side]
            best = None
            for sd in sides:
                lab = O['lab'][sd][min(ny - 1, max(0, cj)), min(nx - 1, max(0, ci))]
                o = O['occ'][sd].astype(np.int32)
                sat = np.zeros((ny + 1, nx + 1), np.int32)
                sat[1:, 1:] = o.cumsum(0).cumsum(1)
                for drot in (0.0, 90.0):
                    c = np.vstack(P.court)
                    cx, cy = fp['pos']
                    pts = np.array([rot_pt(q[0] - cx, q[1] - cy, drot) for q in c])
                    m = margins.get(r, 0.0)
                    hx0, hx1 = pts[:, 0].min() - m, pts[:, 0].max() + m
                    hy0, hy1 = pts[:, 1].min() - m, pts[:, 1].max() + m
                    wi = int(math.ceil((hx1 - hx0) / g)) + 1
                    hj = int(math.ceil((hy1 - hy0) / g)) + 1
                    if wi > nx or hj > ny:
                        continue
                    win = sat[hj:, wi:] - sat[:-hj, wi:] - sat[hj:, :-wi] + sat[:-hj, :-wi]
                    jj, ii = np.nonzero(win == 0)
                    if not len(jj):
                        continue
                    # window (ii, jj) covers cells ii..ii+wi-1: part position = window corner - (hx0, hy0)
                    px = x0 + ii * g - hx0
                    py = y0 + jj * g - hy0
                    pi = np.clip(np.rint((px - x0) / g).astype(int), 0, nx - 1)
                    pj = np.clip(np.rint((py - y0) / g).astype(int), 0, ny - 1)
                    same = O['lab'][sd][pj, pi] == lab
                    if lab > 0 and same.any():
                        px, py, ii, jj = px[same], py[same], ii[same], jj[same]
                    near = (px - fp['pos'][0]) ** 2 + (py - fp['pos'][1]) ** 2 <= max_move ** 2
                    if r in dec:
                        # High-frequency decoupling caps assigned by decap_owners() may travel across the board to
                        # reach their IC power pin (PL-DECAP-1).
                        near |= (px - tx) ** 2 + (py - ty) ** 2 <= max_move ** 2
                    if not near.any():
                        continue
                    px, py, ii, jj = px[near], py[near], ii[near], jj[near]
                    d2 = (px - tx) ** 2 + (py - ty) ** 2 + (0.5 if sd != P.side else 0.0) + (0.01 if drot else 0.0)
                    k = int(np.argmin(d2))
                    cand = (float(d2[k]), sd, drot, float(px[k]), float(py[k]), int(ii[k]), int(jj[k]), wi, hj)
                    if best is None or cand[0] < best[0]:
                        best = cand
            if best is None:
                self.log(f'placer: no legal spot for {r}; left in place')
                continue
            _, sd, drot, px, py, ii, jj, wi, hj = best
            O['occ'][sd][jj:jj + hj, ii:ii + wi] = True
            moves[r] = dict(pos=(round(px, 4), round(py, 4)), drot=drot, side=sd, margin=round(margins.get(r, 0.0), 3))
        return moves

    def margins(self, mov, dm):
        """Routing channel per movable part: tracks over capacity in the bins under its target, as width
        n x (w + s) on each side (capped by place.placer.max_channel)."""
        w, s = self.track
        cap = self.R.v('place.placer.max_channel')
        out = {}
        over = np.where(dm['valid'], np.maximum(0.0, dm['h'] + dm['v'] - self.D.cap), 0.0)
        for r in mov:
            P = self.PL.parts[r]
            x0, y0, x1, y1 = P.bb
            i0, j0 = self.D.ij(x0, y0)
            i1, j1 = self.D.ij(x1, y1)
            i0, j0 = max(0, int(i0) - 1), max(0, int(j0) - 1)
            i1, j1 = min(self.D.nx, int(i1) + 2), min(self.D.ny, int(j1) + 2)
            ntr = float(over[j0:j1, i0:i1].max()) if i1 > i0 and j1 > j0 else 0.0
            out[r] = min(cap, math.ceil(ntr) * (w + s) / 2.0) + self.dfa_margin(P)
        return out

    def dfa_margin(self, P):
        """Extra courtyard growth so abutting courtyards still give the DFA chip-to-chip pad gap (PL-SPACE-3): the
        table value minus the part's own courtyard excess (one-sided, so any pair meets the larger part's value)."""
        tab = self.R.v('place.space.chip_a')
        size = next((k for k in ('0201', '0402', '0603', '0805', '1206') if f'_{k}_' in P.fp['lib']), None)
        if size is None:
            return 0.0
        exc = min(P.pad_bb[0] - P.bb[0], P.pad_bb[1] - P.bb[1], P.bb[2] - P.pad_bb[2], P.bb[3] - P.pad_bb[3])
        return max(0.0, tab[size] - max(0.0, exc))

    def run(self, regex=None, assign_sides=False):
        mov = self.movable(regex)
        self.log(f'placer: {len(mov)} movable parts, backend {self.backend}')
        before = self.demand()
        tgt = self.global_place(mov)
        # demand at the global positions (parts moved without legality) sizes the channels
        import copy
        trial = copy.deepcopy(self.d)
        fps = {f['ref']: f for f in trial['footprints']}
        for r, (x, y) in tgt.items():
            move_part(trial, r, (x, y))
        pin = [tuple(p['pos']) for p in trial['pads']]
        mid = self.D.run(pin, self.backend)
        marg = self.margins(mov, mid)
        moves = self.legalise(mov, tgt, marg, assign_sides)
        for r, m in sorted(moves.items()):
            P = self.PL.parts[r]
            if m['side'] != P.side:
                self.flip(r, m['side'])
            move_part(self.d, r, m['pos'], m['drot'])
        self.PL = Placement(self.d, self.R, self.side, log=lambda s: None)
        after = self.demand()
        self.d['placement'] = dict(movable=mov, moves={r: dict(m, pos=list(m['pos'])) for r, m in sorted(moves.items())},
                                   backend=self.backend,
                                   before=dict((k, before[k]) for k in ('hpwl', 'overflow', 'max_cong', 'p95_cong', 'bins_over')),
                                   after=dict((k, after[k]) for k in ('hpwl', 'overflow', 'max_cong', 'p95_cong', 'bins_over')))
        return before, after, moves

    def flip(self, ref, side):
        """Move a part to the other side: mirror its pads about its own vertical axis and change their layer."""
        matches = [f for f in self.d['footprints'] if f['ref'] == ref]
        if not matches:
            raise KeyError(f'unknown footprint {ref!r}')
        fp = matches[0]
        cx = fp['pos'][0]
        a, b = self.d['layers'][0]['name'], self.d['layers'][-1]['name']
        swap_l = lambda L: b if L == a else (a if L == b else L)  # noqa: E731
        mir = lambda q: [round(2 * cx - q[0], 6), q[1]]  # noqa: E731
        for p in self.d['pads']:
            if p['ref'] != ref:
                continue
            p['pos'] = mir(p['pos'])
            p['layers'] = [swap_l(L) for L in p['layers']]
            if p['shape']:
                p['shape']['pts'] = [mir(q) for q in p['shape']['pts']]
            if p.get('shapes'):
                p['shapes'] = {swap_l(L): dict(sh, pts=[mir(q) for q in sh['pts']]) for L, sh in p['shapes'].items()}
            if p.get('hole'):
                p['hole']['pts'] = [mir(q) for q in p['hole']['pts']]
        for r in fp['courtyard']:
            r['outer'] = [mir(q) for q in r['outer']]
            if r.get('holes'):
                r['holes'] = [[mir(q) for q in h] for h in r['holes']]
        if fp.get('bbox'):
            bx0, by0, bx1, by1 = fp['bbox']
            fp['bbox'] = [round(2 * cx - bx1, 6), by0, round(2 * cx - bx0, 6), by1]
        fp['side'] = side


def render_maps(dm_before, dm_after, D, path, title=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ext = [D.x0, D.x0 + D.nx * D.bin, D.y0 + D.ny * D.bin, D.y0]
    vmax = max(1.5, float(np.percentile(np.r_[dm_before['cong'].ravel(), dm_after['cong'].ravel()], 99.5)))
    fig, axs = plt.subplots(2, 1, figsize=(10, 8), dpi=120)
    for ax, dm, t in ((axs[0], dm_before, 'before'), (axs[1], dm_after, 'after')):
        im = ax.imshow(dm['cong'], extent=ext, cmap='magma', vmin=0, vmax=vmax, interpolation='nearest')
        ax.set_title(f"{title} {t}: HPWL {dm['hpwl']:.0f} mm, overflow {dm['overflow']:.1f} tracks, "
                     f"bins over {dm['bins_over']}, p95 {dm['p95_cong']:.2f}", fontsize=9)
        ax.set_xlabel('x (mm)')
        ax.set_ylabel('y (mm)')
        cb = fig.colorbar(im, ax=ax, fraction=0.025)
        cb.set_label('demand / capacity (tracks / tracks)')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Congestion-driven, DFM- and physics-aware PCB component placer.')
    ap.add_argument('problem', help='input problem.json path (exported with --footprints)')
    ap.add_argument('out', help='output problem.json path with updated component positions')
    ap.add_argument('--sidecar', help='placement sidecar JSON path (keepouts, fixed/movable parts, height limits)')
    ap.add_argument('--movable', help='comma-separated list of movable reference designators')
    ap.add_argument('--backend', default='auto', choices=('auto', 'cpu', 'cuda', 'hip'),
                    help='congestion solver backend (default: auto)')
    ap.add_argument('--assign-sides', action='store_true',
                    help='allow automatic top/bottom side assignment for movable parts')
    ap.add_argument('--png', help='directory to save before/after routing congestion heatmaps')
    a = ap.parse_args()
    with open(a.problem) as f:
        d = json.load(f)
    if a.sidecar:
        with open(a.sidecar) as f:
            side = json.load(f)
    else:
        side = None
    pl = Placer(d, side, backend=a.backend, log=lambda s: print(s, file=sys.stderr))
    before, after, moves = pl.run(a.movable, a.assign_sides)
    with open(a.out, 'w') as f:
        json.dump(pl.d, f, separators=(',', ':'))
    for k in ('hpwl', 'overflow', 'max_cong', 'p95_cong', 'bins_over'):
        print(f'{k}: {before[k]:.3f} -> {after[k]:.3f}')
    if a.png:
        os.makedirs(a.png, exist_ok=True)
        render_maps(before, after, pl.D, os.path.join(a.png, 'congestion.png'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
