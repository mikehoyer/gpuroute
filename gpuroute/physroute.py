"""Physics in the router (docs/physics-aware-routing.md, section 2.2).

1. Cost profiles: static extra cost fields per (net, width variant), added to the history term of every lateral step
   (cost = len x factor x (1 + hist + extra) x (1 + pres x cnt)), so the unchanged CPU / GPU searches see them:
   - reference margin (S6): fast / diff / rf nets pay `ref_cost` where the reference plane under the routing layer
     extends less than 3W + W/2 beyond the centre line, `ref_void_cost` where there is no plane;
   - switch-node keep-away (S9): sensitive nets pay `sw_cost` within 3 W_sw of switch-node copper;
   - pair / RF keep-away (S4): other signal nets pay `pair_keep_cost` within 0.76 mm of fixed pair / RF tracks;
   - neck limit (C5): the neck-down variant of a current net pays `neck_far_cost` beyond `neck_max_mm` from its
     own pads.
2. Post-route passes on a solution (exact geometry, independent of the grid): current via arrays (C6) and GND return
   vias (S7). Every candidate is checked against all fixed and routed copper with the problem's clearance matrices,
   pad local clearances, hole clearance, hole-to-hole, board edge, rule areas and plane zones; candidates are tried in
   a fixed order, so the result is deterministic.
"""
import math
import re
from collections import defaultdict

import numpy as np

from . import geom
from .model import poly_poly_dist
from .physics import Physics, SENSITIVE
from .raster import Raster


# ====================================================================== cost profiles
def _dist_cells(mask, maxc):
    """Euclidean distance (cells) from every True cell to the nearest False cell, capped at maxc."""
    try:
        from scipy.ndimage import distance_transform_edt
        return np.minimum(distance_transform_edt(mask), maxc)
    except ImportError:
        d = np.where(mask, np.float32(maxc), np.float32(0))
        for _ in range(int(math.ceil(maxc)) + 1):
            p = np.pad(d, 1, constant_values=0)
            n = np.minimum.reduce([p[1:-1, :-2] + 1, p[1:-1, 2:] + 1, p[:-2, 1:-1] + 1, p[2:, 1:-1] + 1,
                                   p[:-2, :-2] + 1.4142, p[:-2, 2:] + 1.4142, p[2:, :-2] + 1.4142,
                                   p[2:, 2:] + 1.4142])
            d = np.where(mask, np.minimum(d, n), 0)
        return d


def build_profiles(router, log=print):
    """-> dict(extra=float32 [nprof-1, nr, ny, nx], net_prof={net: (p_v0, p_v1)}, names=[...]) or None."""
    M = router.m
    P = M.prob
    if not P.d.get('physics'):
        return None
    ph = Physics(P.d)
    D = ph.defaults
    G = M.grid
    Rr = Raster(G.x0, G.y0, G.nx, G.ny, G.g, ss=1)
    win = Rr.full()
    kinds = {n: ph.kind(P.nets[n]['name']) for n in M.route_nets}
    fields = {}          # key -> float32 [nr, ny, nx]

    # ---- reference-plane margin per routing layer (cells)
    plane_layers = [l['name'] for l in P.layers if l['type'] == 'plane']
    margin = {}
    need_max = max([D['ref_margin_w'] * P.nets[n]['track_width'] + P.nets[n]['track_width'] / 2
                    for n in M.route_nets if kinds[n] in ('fast', 'diff', 'rf')] + [0.0])
    if need_max > 0:
        for li, L in enumerate(M.rl):
            refs = ph.ref_planes(L)
            if not refs or refs[0] not in plane_layers:
                continue
            RL = refs[0]
            m = Rr.blank(win)
            zn = set()
            for z in P.d['zones']:
                if RL in z['layers'] and z['net'] > 0:
                    Rr.add_polys(m, win, z['outline'])
                    zn.add(z['net'])
            if not m.any():
                continue
            zcl = max([z['clearance'] for z in P.d['zones'] if RL in z['layers']] + [0.2])
            for p in P.d['pads']:
                if p['hole'] and p['net'] not in zn:
                    s = p['shape'] or (p['shapes'] or {}).get(RL)
                    if s:
                        Rr.add_prim(m, win, s['pts'], s['r'] + zcl, value=False)
                    else:
                        Rr.add_prim(m, win, p['hole']['pts'], p['hole']['r'] + 0.25, value=False)
            for v in P.d['vias']:
                if v['net'] not in zn:
                    Rr.add_prim(m, win, [v['pos']], v['diameter'] / 2 + zcl, value=False)
            for k in P.d['keepouts']:
                if k['no_pour'] and RL in k['layers']:
                    Rr.add_polys(m, win, k['outline'], value=False)
            margin[li] = _dist_cells(m, need_max / G.g + 2) * G.g
        log(f'physics: reference-plane margin fields on {sorted(M.rl[li] for li in margin)}')

    def ref_field(w):
        key = ('ref', round(w, 3))
        if key not in fields:
            f = np.zeros((M.nr, G.ny, G.nx), np.float32)
            need = D['ref_margin_w'] * w + w / 2
            for li, mg in margin.items():
                f[li] = np.where(mg <= 0, D['ref_void_cost'], np.where(mg < need, D['ref_cost'], 0.0))
            fields[key] = f
        return key

    # ---- keep-away fields around fixed copper of aggressor nets
    def keep_field(key, nets_, keep_of, cost, tracks_only=False):
        if key in fields:
            return key
        f = np.zeros((M.nr, G.ny, G.nx), np.float32)
        for li, L in enumerate(M.rl):
            m = Rr.blank(win)
            for c in P.copper(L):
                if c['net'] not in nets_ or (tracks_only and c['kind'] != 'track'):
                    continue
                Rr.add_prim(m, win, c['pts'], c['r'] + keep_of(c))
            f[li] = m * np.float32(cost)
        fields[key] = f
        return key

    sw_nets = {n for n in P.nets if n > 0 and ph.kind(P.nets[n]['name']) == 'switch'}
    pair_nets = {n for n in P.nets if n > 0 and ph.kind(P.nets[n]['name']) in ('diff', 'rf')}
    xtal_nets = {n for n in P.nets if n > 0 and ph.role(P.nets[n]['name']) == 'crystal'}
    has_pair_tracks = any(t['net'] in pair_nets for t in P.d['tracks'])

    # Precompute unshielded layer groups (routable layers with no intervening plane layer) for crystal quiet zones.
    plane_set = set(plane_layers)
    l_order = ph.layer_order
    unshielded = {}
    for li, L in enumerate(M.rl):
        targets = [li]
        if L in l_order:
            idx_l = l_order.index(L)
            for lj, L2 in enumerate(M.rl):
                if lj == li or L2 not in l_order:
                    continue
                idx_2 = l_order.index(L2)
                lo, hi = min(idx_l, idx_2), max(idx_l, idx_2)
                if not any(l_order[k] in plane_set for k in range(lo + 1, hi)):
                    targets.append(lj)
        unshielded[li] = targets

    def xtal_field(w):
        key = ('xtal', round(w, 6))
        if key not in fields:
            f = np.zeros((M.nr, G.ny, G.nx), np.float32)
            masks = [Rr.blank(win) for _ in range(M.nr)]
            rad = float(D.get('xtal_keep_mm', 1.0)) + w / 2
            # 1) Mask every fixed copper primitive of crystal nets (pads + any pre-routed tracks)
            xtal_pads = defaultdict(list)       # (li, net) -> [(x, y)]
            xtal_fp_pts = defaultdict(list)     # (li, ref) -> [(x, y)]
            for li, L in enumerate(M.rl):
                for c in P.copper(L):
                    if c['net'] in xtal_nets:
                        for lj in unshielded[li]:
                            Rr.add_prim(masks[lj], win, c['pts'], c['r'] + rad)
                        if c['kind'] == 'pad':
                            cx = sum(p[0] for p in c['pts']) / len(c['pts'])
                            cy = sum(p[1] for p in c['pts']) / len(c['pts'])
                            xtal_pads[(li, c['net'])].append((cx, cy))
                for p in P.d['pads']:
                    if L in p['layers'] and p.get('ref', '').startswith('Y') and p['ref'][1:].isdigit():
                        xtal_fp_pts[(li, p['ref'])].append(tuple(p['pos']))
            # 2) Mask each Y* crystal footprint body so fast traces never thread between its pads
            for (li, _ref), pts in xtal_fp_pts.items():
                if len(pts) >= 2:
                    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                    box = [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]]
                    for lj in unshielded[li]:
                        Rr.add_prim(masks[lj], win, box, rad)
            # 3) Mask short straight-line corridors between crystal-net pads (<= 10 mm) where XTAL traces will route
            for (li, _nid), pts in xtal_pads.items():
                for i_p in range(len(pts)):
                    for j_p in range(i_p + 1, len(pts)):
                        if math.hypot(pts[i_p][0] - pts[j_p][0], pts[i_p][1] - pts[j_p][1]) <= 10.0:
                            for lj in unshielded[li]:
                                Rr.add_prim(masks[lj], win, [list(pts[i_p]), list(pts[j_p])], rad)
            cost = np.float32(D.get('xtal_cost', 4.0))
            for li in range(M.nr):
                f[li] = masks[li] * cost
            fields[key] = f
        return key

    def neck_field(net):
        key = ('neck', net)
        if key not in fields:
            f = np.zeros((M.nr, G.ny, G.nx), np.float32)
            for li, L in enumerate(M.rl):
                m = Rr.blank(win)
                for c in P.copper(L):
                    if c['net'] == net and c['kind'] in ('pad', 'via'):
                        Rr.add_prim(m, win, c['pts'], c['r'] + D['neck_max_mm'])
                f[li] = np.where(m, 0.0, D['neck_far_cost'])
            fields[key] = f
        return key

    # ---- thermal (T1): keep other nets' tracks out of the spreading copper around hot parts (their pours stay whole)
    hot = {}          # ref -> (nets of the part, [(li, pts, r)])
    for ref, pa in sorted(ph.parts.items()):
        if (pa.get('power_w') or 0) * pa.get('to_board', 1.0) < D['hot_min_w']:
            continue
        cu = []
        nets_ = set()
        for p in P.d['pads']:
            if p['ref'] != ref:
                continue
            nets_.add(p['net'])
            for L in p['layers']:
                if L in M.rl:
                    s_ = p['shape'] or p['shapes'][L]
                    cu.append((M.rl.index(L), s_['pts'], s_['r']))
        if cu:
            hot[ref] = (nets_, cu)

    def hot_field(refs):
        key = ('hot',) + tuple(refs)
        if key not in fields:
            f = np.zeros((M.nr, G.ny, G.nx), np.float32)
            masks = [Rr.blank(win) for _ in range(M.nr)]
            for ref in refs:
                for (li, pts, r) in hot[ref][1]:
                    Rr.add_prim(masks[li], win, pts, r + D['hot_keep_mm'])
            for li in range(M.nr):
                f[li] = masks[li] * np.float32(D['hot_cost'])
            fields[key] = f
        return key

    combos = {}
    net_prof = {}
    stats = defaultdict(int)
    for n in M.route_nets:
        k = kinds[n]
        w = P.nets[n]['track_width']
        base = []
        if k in ('fast', 'diff', 'rf') and margin:
            base.append(ref_field(w))
            stats['ref'] += 1
        if k in SENSITIVE and sw_nets and D['sw_cost'] > 0:
            base.append(keep_field(('sw', round(w, 6)), sw_nets, lambda c, w=w: D['sw_keep_w'] * max(2 * c['r'], 0.5) + w / 2,
                                   D['sw_cost']))
            stats['sw'] += 1
        if k in ('signal', 'fast') and has_pair_tracks and D['pair_keep_cost'] > 0:
            base.append(keep_field(('pair', round(w, 6)), pair_nets, lambda c, w=w: D['pair_keep_mm'] + w / 2,
                                   D['pair_keep_cost'], tracks_only=True))
            stats['pair'] += 1
        if k in ('fast', 'diff', 'rf', 'switch') and xtal_nets and n not in xtal_nets and D.get('xtal_cost', 0) > 0:
            base.append(xtal_field(w))
            stats['xtal'] += 1
        refs = tuple(sorted(hot))      # own nets too: they must enter the zone anyway, but not wander in it
        if refs and D['hot_cost'] > 0:
            base.append(hot_field(refs))
            stats['hot'] += 1
        neck = list(base)
        if ph.current(P.nets[n]['name']) > 0 and D['neck_far_cost'] > 0:
            neck.append(neck_field(n))
            stats['neck'] += 1
        ids = []
        for combo in (tuple(base), tuple(neck)):
            if not combo:
                ids.append(0)
                continue
            if combo not in combos:
                combos[combo] = len(combos) + 1
            ids.append(combos[combo])
        if any(ids):
            net_prof[n] = tuple(ids)
    if not combos:
        return None
    extra = np.zeros((len(combos), M.nr, G.ny, G.nx), np.float32)
    xtal_profiles = {}
    sw_profiles = {}
    for combo, idx in combos.items():
        for key in combo:
            extra[idx - 1] += fields[key]
            if isinstance(key, tuple) and key[0] == 'xtal':
                xtal_profiles[idx] = (key[1], float(D.get('xtal_cost', 4.0)), fields[key] > 0)
            elif isinstance(key, tuple) and key[0] == 'sw':
                sw_profiles[idx] = (key[1], float(D.get('sw_cost', 6.0)), fields[key] > 0)
    log(f'physics: {len(combos)} cost profiles for {len(net_prof)} nets (reference {stats["ref"]}, switch keep '
        f'{stats["sw"]}, pair keep {stats["pair"]}, xtal keep {stats["xtal"]}, neck limit {stats["neck"]}, '
        f'hot-part copper {stats["hot"]}: {sorted(hot)})')
    hints = []
    unm = ph.d.get('unmatched_nets') or []
    if unm:
        hints.append(f'sidecar nets unmatched on board: {unm[:6]}' + (f' (+{len(unm) - 6})' if len(unm) > 6 else ''))
    if pair_nets and stats['pair'] == 0 and not has_pair_tracks:
        hints.append(f'pair keep=0 ({len(pair_nets)} diff/rf nets have no pre-existing fixed tracks; '
                     f'coupled diff-pair routing handles unrouted pairs)')
    if pair_nets and stats['ref'] == 0 and not margin:
        hints.append(f'reference=0 ({len(pair_nets)} diff/rf nets, no solid plane layers found in stackup/zones)')
    if not sw_nets and any(k == 'switch' for k in (v.get('kind') for v in (ph.d.get('nets') or {}).values())):
        hints.append('switch keep=0 (no matching board nets classified as kind="switch")')
    elif sw_nets and stats['sw'] == 0:
        hints.append(f'switch keep=0 ({len(sw_nets)} switch nets found, 0 sensitive routable nets in {SENSITIVE})')
    if hints:
        log('physics hint: ' + '; '.join(hints))
    out = dict(extra=extra, net_prof=net_prof, names=[list(map(str, c)) for c in combos])
    if xtal_profiles or sw_profiles:
        out.update(
            extra_base=extra.copy(),
            xtal_nets=sorted(xtal_nets),
            sw_nets=sorted(sw_nets),
            xtal_profiles=xtal_profiles,
            sw_profiles=sw_profiles,
            xtal_keep_mm=float(D.get('xtal_keep_mm', 1.0)),
            sw_keep_w=float(D.get('sw_keep_w', 3.0)),
            unshielded=unshielded,
        )
    return out


def stamp_routed_keepaway(router):
    """Update dynamic xtal & switch-node keep-away cost profiles with actual routed track segments (all layers),
    then sync to router._hist_buf and GPU. Idempotent (recomputes from extra_base)."""
    phys = router.phys
    if not phys or not (phys.get('xtal_profiles') or phys.get('sw_profiles')):
        return False
    M = router.m
    G = M.grid
    Rr = Raster(G.x0, G.y0, G.nx, G.ny, G.g, ss=1)
    win = Rr.full()
    extra = phys['extra']
    extra[:] = phys['extra_base']
    changed = False

    # 1) Dynamic crystal routed tracks (on their layer + any unshielded layer)
    xtal_profs = phys.get('xtal_profiles') or {}
    if xtal_profs:
        xsegs = []
        for n in phys.get('xtal_nets', ()):
            if n in router.routes and router.routes[n]:
                xsegs += router.net_geometry(n)[0]
        if xsegs:
            unsh = phys['unshielded']
            keep_mm = phys['xtal_keep_mm']
            for idx, (w_net, cost, static_m) in xtal_profs.items():
                masks = [Rr.blank(win) for _ in range(M.nr)]
                for (li, x1, y1, x2, y2, w_s) in xsegs:
                    rad = w_s / 2.0 + keep_mm + w_net / 2.0
                    for lj in unsh.get(li, (li,)):
                        Rr.add_prim(masks[lj], win, [[x1, y1], [x2, y2]], rad)
                for li in range(M.nr):
                    add = masks[li] & (~static_m[li])
                    if add.any():
                        extra[idx - 1, li] += add * np.float32(cost)
                        changed = True

    # 2) Dynamic switch-node routed tracks (same layer)
    sw_profs = phys.get('sw_profiles') or {}
    if sw_profs:
        ssegs = []
        for n in phys.get('sw_nets', ()):
            if n in router.routes and router.routes[n]:
                ssegs += router.net_geometry(n)[0]
        if ssegs:
            sw_k = phys['sw_keep_w']
            for idx, (w_net, cost, static_m) in sw_profs.items():
                masks = [Rr.blank(win) for _ in range(M.nr)]
                for (li, x1, y1, x2, y2, w_s) in ssegs:
                    rad = w_s / 2.0 + sw_k * max(w_s, 0.5) + w_net / 2.0
                    Rr.add_prim(masks[li], win, [[x1, y1], [x2, y2]], rad)
                for li in range(M.nr):
                    add = masks[li] & (~static_m[li])
                    if add.any():
                        extra[idx - 1, li] += add * np.float32(cost)
                        changed = True

    if changed:
        router.hist_changed()
    return changed


# ====================================================================== exact legality
class Legal:
    """Exact clearance checks of new vias / stubs against all copper of a problem + solution."""

    def __init__(self, prob, sol):
        from .problem import Problem
        self.P = prob if hasattr(prob, 'cmat') else Problem(prob)
        P = self.P
        self.layers = P.layer_names
        self.nid = {n['name']: n['id'] for n in P.d['nets']}
        self.R = P.rules
        from .viapad import gap_of
        self.via_pad_gap = gap_of(P.d)
        self.items = defaultdict(list)          # layer -> [(net, pts, r, kind, lc, smd)]
        self.holes = []                          # (net, pts, r, npth)
        self.bk = defaultdict(lambda: _Bucket(1.0))
        self.hb = _Bucket(1.0)
        for L in self.layers:
            for c in P.copper(L):
                self._add(L, c['net'], np.asarray(c['pts'], float).reshape(-1, 2), c['r'], c['kind'], c['lc'],
                          c.get('smd', False))
        for h in P.holes():
            self._addhole(h['net'], np.asarray(h['pts'], float).reshape(-1, 2), h['r'], h['kind'] == 'npth')
        for t in sol['tracks']:
            self._add(t['layer'], self.nid[t['net_name']], np.array([t['a'], t['b']], float), t['width'] / 2,
                      'track', 0.0, False)
        for v in sol['vias']:
            self.add_via(self.nid[v['net_name']], v['pos'], v['diameter'], v['drill'])
        self.outline = P.d['outline']
        self.keep = [k for k in P.d['keepouts'] if k['no_vias']]
        self.keep_t = [k for k in P.d['keepouts'] if k['no_tracks']]
        self.zones = P.d['zones']
        self.plane_layers = {l['name'] for l in P.layers if l['type'] == 'plane'}
        max_c = float(max(P.cmat.max(), P.cmat_pad.max())) if P.cmat.size else 0.0
        max_lc = max([p['local_clearance'] for p in P.d['pads']] + [0.0])
        self._reach = max(max_c, max_lc, self.via_pad_gap, self.R['hole_clearance'], self.R['hole_to_hole'], 0.5) + 0.1

    def _add(self, L, net, pts, r, kind, lc, smd):
        it = (net, pts, r, kind, lc, smd)
        self.items[L].append(it)
        self.bk[L].add(geom.bbox(pts, r), it)

    def _addhole(self, net, pts, r, npth):
        it = (net, pts, r, npth)
        self.holes.append(it)
        self.hb.add(geom.bbox(pts, r), it)

    def add_via(self, net, pos, d, drill):
        for L in self.layers:
            self._add(L, net, np.array([pos], float), d / 2, 'via', 0.0, False)
        self._addhole(net, np.array([pos], float), drill / 2, False)

    def add_track(self, net, layer, a, b, w):
        self._add(layer, net, np.array([a, b], float), w / 2, 'track', 0.0, False)

    def clear(self, na, nb, pad):
        P = self.P
        ca, cb = P.nets[na]['cclass'], P.nets[nb]['cclass'] if nb in P.nets else 0
        m = P.cmat_pad if pad else P.cmat
        return float(m[ca, cb])

    @staticmethod
    def _seg_ring_dist(pts, ring):
        from .model import seg_seg
        a0, a1 = pts[0], pts[1]
        n = len(ring)
        best = math.inf
        for i in range(n):
            d = seg_seg(a0, a1, ring[i], ring[(i + 1) % n])
            if d < best:
                best = d
        return best

    def _region_clear(self, pts, r, reg, need_inside=False):
        X, Y = pts[:, 0], pts[:, 1]
        d, ins, db = geom.poly_region_dist(X, Y, reg)
        if need_inside:
            if not np.all(ins) or float(np.min(db)) < r:
                return False
            if len(pts) >= 2:
                for ring in [reg['outer']] + list(reg.get('holes', [])):
                    if self._seg_ring_dist(pts, ring) < r - 1e-9:
                        return False
            return True
        if float(np.min(d)) < r:
            return False
        if len(pts) >= 2:
            if self._seg_ring_dist(pts, reg['outer']) < r - 1e-9:
                return False
        return True

    def _edge_ok(self, pts, r, via=False):
        ec = self.R.get('via_edge_clearance', self.R['edge_clearance']) if via else self.R['edge_clearance']
        for reg in self.outline:
            if self._region_clear(pts, r + ec, reg, need_inside=True):
                return True
        return False

    def copper_ok(self, net, L, pts, r, margin=0.005, no_smd=False, allow_own_smd=False):
        bb = geom.bbox(pts, r + self._reach)
        for (n2, q, r2, kind, lc, smd) in self.bk[L].near(bb):
            d = poly_poly_dist(pts, r, q, r2)
            # no_smd (a via): its copper >= via_pad_gap from every SMD pad, own net included (viapad.py),
            # unless allow_own_smd=True for deliberate Type VII thermal via-in-pad inside an exposed pad.
            if n2 == net and n2 > 0:
                if no_smd and smd and not allow_own_smd and d < self.via_pad_gap - 1e-9:
                    return False
                continue
            need = max(self.clear(net, n2, kind in ('pad', 'graphic')), lc) if n2 > 0 else max(
                self.clear(net, 0, kind in ('pad', 'graphic')), lc)
            if no_smd and smd:
                need = max(need, self.via_pad_gap)
            if d < need + margin:
                return False
        # copper to existing holes (NPTH mounting holes or other-net PTH/via drills)
        hc = self.R['hole_clearance'] + margin
        for (n2, q, r2, npth) in self.hb.near(bb):
            if (npth or n2 != net) and poly_poly_dist(pts, r, q, r2) < hc:
                return False
        return True

    def via_ok(self, net, pos, d, drill, need_plane_net=None, anchor=None, allow_own_smd=False):
        pts = np.array([pos], float)
        R = self.R
        for L in self.layers:
            if not self.copper_ok(net, L, pts, d / 2, no_smd=True, allow_own_smd=allow_own_smd):
                return False
        for (n2, q, r2, npth) in self.hb.near(geom.bbox(pts, d / 2 + self._reach)):
            dd = poly_poly_dist(pts, drill / 2, q, r2)
            if dd < R['hole_to_hole'] + 0.005:
                return False
            if (npth or n2 != net) and poly_poly_dist(pts, d / 2, q, r2) < R['hole_clearance'] + 0.005:
                return False
        # hole to other-net copper
        for L in self.layers:
            for (n2, q, r2, kind, lc, smd) in self.bk[L].near(geom.bbox(pts, drill / 2 + self._reach)):
                if n2 != net and poly_poly_dist(pts, drill / 2, q, r2) < R['hole_clearance'] + 0.005:
                    return False
        if not self._edge_ok(pts, d / 2, via=True):
            return False
        for k in self.keep:
            for reg in k['outline']:
                if float(geom.poly_region_dist(pts[:, 0], pts[:, 1], reg)[0][0]) < d / 2:
                    return False
        # plane layers: well inside a zone of the plane net on every plane layer that net owns
        if need_plane_net is not None:
            owned = {L for z in self.zones if z['net'] == need_plane_net
                     for L in z['layers'] if L in self.plane_layers}
            if not owned:
                return False
            for L in owned:
                ok = False
                for z in self.zones:
                    if L in z['layers'] and z['net'] == need_plane_net:
                        for reg in z['outline']:
                            dist, ins, db = geom.poly_region_dist(pts[:, 0], pts[:, 1], reg)
                            if bool(ins[0]) and float(db[0]) >= d / 2 + 0.3:
                                ok = True
                if not ok:
                    return False
        # outer-layer pours of other nets: a new via there cuts an antipad into them (could split them): avoid, unless
        # it sits beside an existing via (anchor) whose clearance hole the pour already has.
        # Full-board internal power pours (In2/In3 marked type='signal') naturally take antipads around through-vias.
        if anchor is not None and math.dist(anchor, pos) <= 1.0:
            return True
        outer_layers = (self.layers[0], self.layers[-1])
        for z in self.zones:
            if z['net'] in (net, 0) or z.get('teardrop'):
                continue
            for L in z['layers']:
                if L in self.plane_layers or L not in outer_layers:
                    continue
                for reg in z['outline']:
                    dist, ins, db = geom.poly_region_dist(pts[:, 0], pts[:, 1], reg)
                    if bool(ins[0]):
                        return False
        return True

    def track_ok(self, net, L, a, b, w):
        pts = np.array([a, b], float)
        if not self.copper_ok(net, L, pts, w / 2):
            return False
        for (n2, q, r2, npth) in self.hb.near(geom.bbox(pts, w / 2 + self._reach)):
            if n2 != net and poly_poly_dist(pts, w / 2, q, r2) < self.R['hole_clearance'] + 0.005:
                return False
        if not self._edge_ok(pts, w / 2):
            return False
        for k in self.keep_t:
            if L in k['layers']:
                for reg in k['outline']:
                    if not self._region_clear(pts, w / 2, reg, need_inside=False):
                        return False
        return True


class _Bucket:
    def __init__(self, c):
        self.c = c
        self.b = defaultdict(list)

    def add(self, bb, it):
        c = self.c
        for i in range(int(math.floor(bb[0] / c)), int(math.floor(bb[2] / c)) + 1):
            for j in range(int(math.floor(bb[1] / c)), int(math.floor(bb[3] / c)) + 1):
                self.b[(i, j)].append(it)

    def near(self, bb):
        c = self.c
        seen = set()
        for i in range(int(math.floor(bb[0] / c)), int(math.floor(bb[2] / c)) + 1):
            for j in range(int(math.floor(bb[1] / c)), int(math.floor(bb[3] / c)) + 1):
                for it in self.b.get((i, j), ()):
                    if id(it) not in seen:
                        seen.add(id(it))
                        yield it


# ====================================================================== post-route passes
def _attached_layers(via, tracks, pads_by_net, net, outer):
    lays = set()
    for t in tracks:
        for e in (t['a'], t['b']):
            if math.dist(e, via['pos']) <= via['diameter'] / 2 + 1e-3:
                lays.add(t['layer'])
    for p in pads_by_net.get(net, []):
        for L in p['layers']:
            if L in outer:
                s = p['shape'] or p['shapes'][L]
                if float(geom.prim_dist(np.array(via['pos'][0]), np.array(via['pos'][1]), s['pts'], s['r'])) <= \
                        via['diameter'] / 2:
                    lays.add(L)
    return lays


def add_return_vias(prob_d, sol, log=print):
    """S7: a GND (reference-net) via within `return_via_gap` (pad edge) of every reference-changing signal via;
    two for a pair's via, outside the pair. Adds to sol['vias'] (net of the plane under the via). Returns stats."""
    ph = Physics(prob_d)
    D = ph.defaults
    LG = Legal(prob_d, sol)
    P = LG.P
    layers = P.layer_names
    outer = (layers[0], layers[-1])
    plane_layers = {l['name'] for l in P.layers if l['type'] == 'plane'}
    refnets = sorted({z['net'] for z in prob_d['zones'] if z['net'] > 0 and set(z['layers']) & plane_layers})
    if not refnets:
        return dict(added=0, needed=0, failed=0)
    scope = ('signal', 'fast', 'diff', 'rf') if D['return_via_scope'] == 'signal' else ('fast', 'diff', 'rf')
    nid = {n['name']: n['id'] for n in prob_d['nets']}
    tracks_by = defaultdict(list)
    for t in prob_d['tracks']:
        tracks_by[t['net']].append(dict(a=t['a'], b=t['b'], layer=t['layer']))
    for t in sol['tracks']:
        tracks_by[nid[t['net_name']]].append(dict(a=t['a'], b=t['b'], layer=t['layer']))
    pads_by = defaultdict(list)
    for p in prob_d['pads']:
        pads_by[p['net']].append(p)
    allv = [dict(net=v['net'], pos=v['pos'], diameter=v['diameter'], drill=v['drill']) for v in prob_d['vias']]
    allv += [dict(net=nid[v['net_name']], pos=v['pos'], diameter=v['diameter'], drill=v['drill']) for v in sol['vias']]
    ref_vias = [v for v in allv if v['net'] in refnets]
    ref_via_size = {n['id']: (n['via_diameter'], n['via_drill']) for n in prob_d['nets'] if n['id'] in refnets}
    # pair partners (for 'outside the pair')
    partner = {}
    for n in prob_d['nets']:
        a = ph.net(n['name'])
        if a.get('pair') in nid:
            partner[n['id']] = nid[a['pair']]
    added, needed, failed, fails, far = 0, 0, 0, [], 0
    todo = []
    for v in sorted(allv, key=lambda v: (v['net'], v['pos'])):
        n = v['net']
        if n <= 0 or ph.kind(P.nets[n]['name']) not in scope:
            continue
        lays = _attached_layers(v, tracks_by[n], pads_by, n, outer)
        refs = {tuple(ph.ref_planes(L)) for L in lays}
        if len(lays) < 2 or len(refs) < 2:
            continue
        todo.append((v, {pl for r in refs for pl in r}))
    for v, ref_layers in todo:
        n = v['net']
        k = ph.kind(P.nets[n]['name'])
        need = 2 if k == 'diff' else 1
        # reference net under the via: the plane zone that contains it on its reference layers
        rnet = None
        for z in prob_d['zones']:
            if z['net'] in refnets and (set(z['layers']) & (ref_layers or plane_layers)):
                for reg in z['outline']:
                    if bool(geom.poly_region_dist(np.array([v['pos'][0]]), np.array([v['pos'][1]]), reg)[1][0]):
                        rnet = z['net']
                        break
            if rnet:
                break
        if rnet is None:
            needed += 1
            failed += 1
            fails.append(f"{P.nets[n]['name']} ({v['pos'][0]:.2f}, {v['pos'][1]:.2f}): no reference plane under it")
            continue
        rv_d, rv_h = ref_via_size[rnet]
        rnet_vias = [g for g in ref_vias if g['net'] == rnet]
        have = sum(1 for g in rnet_vias
                   if math.dist(g['pos'], v['pos']) - g['diameter'] / 2 - v['diameter'] / 2 <= D['return_via_gap'] + 1e-6)
        needed += 1
        if have >= need:
            continue
        away = None
        if n in partner:
            pv = [u for u in allv if u['net'] == partner[n]]
            if pv:
                q = min(pv, key=lambda u: math.dist(u['pos'], v['pos']))['pos']
                dx, dy = v['pos'][0] - q[0], v['pos'][1] - q[1]
                L_ = math.hypot(dx, dy)
                if L_ > 1e-6:
                    away = (dx / L_, dy / L_)
        got, got_near = 0, 0
        cl = LG.clear(rnet, n, False)
        # Try rings out to return_via_gap first; if none fits, fall back to return_via_max unless one already exists.
        near_max = sum(1 for g in rnet_vias if math.dist(g['pos'], v['pos']) - g['diameter'] / 2 - v['diameter'] / 2
                       <= D['return_via_max'] + 1e-6)
        for gap in np.arange(max(cl, 0.15), D['return_via_max'] + 1e-9, 0.05):
            if have + got >= need:
                break
            if gap > D['return_via_gap'] + 1e-9 and near_max + got >= need:
                break
            rho = v['diameter'] / 2 + rv_d / 2 + gap
            angs = [a for a in range(0, 360, 15)]
            if away is not None:
                base = math.degrees(math.atan2(away[1], away[0]))
                angs = sorted(angs, key=lambda a: abs(((a - base + 180) % 360) - 180))
                angs = [a for a in angs if abs(((a - base + 180) % 360) - 180) <= 75]
            for a in angs:
                if have + got >= need:
                    break
                pos = (round(v['pos'][0] + rho * math.cos(math.radians(a)), 4),
                       round(v['pos'][1] + rho * math.sin(math.radians(a)), 4))
                if LG.via_ok(rnet, pos, rv_d, rv_h, need_plane_net=rnet, anchor=v['pos']):
                    sol['vias'].append(dict(net_name=P.nets[rnet]['name'], pos=list(pos), diameter=rv_d, drill=rv_h,
                                            span=[layers[0], layers[-1]], physics='return'))
                    LG.add_via(rnet, pos, rv_d, rv_h)
                    ref_vias.append(dict(net=rnet, pos=pos, diameter=rv_d, drill=rv_h))
                    got += 1
                    got_near += gap <= D['return_via_gap'] + 1e-9
                    added += 1
        if have + got_near >= need:
            continue
        if near_max + got >= need:
            far += 1
        else:
            failed += 1
            fails.append(f"{P.nets[n]['name']} ({v['pos'][0]:.2f}, {v['pos'][1]:.2f}): {have + got} of {need}")
    log(f'physics: return vias: {needed} reference-changing signal vias, {added} GND vias added, {failed} without '
        f'one within {D["return_via_gap"]} mm' + (f' ({far} only within {D["return_via_max"]} mm)' if far else ''))
    return dict(added=added, needed=needed, failed=failed, fails=fails, far=far)


def expand_via_arrays(prob_d, sol, log=print):
    """Replace every routed via of a net with ``via_array`` (physics.prepare) by its k x k array of single vias
    centred on the footprint, joined by stubs (via-pad width) on every routable layer."""
    nets = {n['name']: n for n in prob_d['nets'] if n.get('via_array')}
    if not nets:
        return dict(expanded=0)
    routable = [l['name'] for l in prob_d['layers'] if l['routable']]
    ends = defaultdict(list)          # (net, layer, pos) -> unit directions of the tracks leaving that point
    for t in sol['tracks']:
        for e, o in ((t['a'], t['b']), (t['b'], t['a'])):
            dx, dy = o[0] - e[0], o[1] - e[1]
            ln = math.hypot(dx, dy)
            if ln > 1e-9:
                ends[(t['net_name'], t['layer'], round(e[0], 4), round(e[1], 4))].append((dx / ln, dy / ln))
    out_v, out_t, n_exp = [], [], 0
    for v in sol['vias']:
        n = nets.get(v['net_name'])
        if n is None or v.get('physics'):
            out_v.append(v)
            continue
        A = n['via_array']
        k, p, d1 = A['k'], A['pitch'], A['diameter']
        grid = [(i, j) for j in range(k) for i in range(k)][:A['n']]
        pos = {g: [round(v['pos'][0] + (g[0] - (k - 1) / 2) * p, 4), round(v['pos'][1] + (g[1] - (k - 1) / 2) * p, 4)]
               for g in grid}
        for g in grid:
            out_v.append(dict(net_name=v['net_name'], pos=pos[g], diameter=d1, drill=v['drill'], span=v.get('span'),
                              physics='array'))
        links = [(a_, b_) for a_ in grid for b_ in grid if a_ < b_ and abs(a_[0] - b_[0]) + abs(a_[1] - b_[1]) == 1]
        center_on_via = any(math.hypot(pos[g][0] - v['pos'][0], pos[g][1] - v['pos'][1]) <= 1e-6 for g in grid)
        for L in routable:
            dirs = ends.get((v['net_name'], L, round(v['pos'][0], 4), round(v['pos'][1], 4)), [])
            split_link = None
            spoke_mid = None
            if dirs and not center_on_via and links:
                # Connect v['pos'] orthogonally to the best via-array link midpoint (splitting that link) so every
                # junction is 90/180 degrees with no 45-degree acute corners at the array vias.
                cands = []
                for a_, b_ in links:
                    mid = [round(0.5 * (pos[a_][0] + pos[b_][0]), 4), round(0.5 * (pos[a_][1] + pos[b_][1]), 4)]
                    dx, dy = mid[0] - v['pos'][0], mid[1] - v['pos'][1]
                    ln = math.hypot(dx, dy)
                    if ln > 1e-6:
                        worst = min(math.degrees(math.acos(max(-1.0, min(1.0, (dx * ux + dy * uy) / ln))))
                                    for ux, uy in dirs)
                        cands.append((worst, -ln, (a_, b_), mid))
                if cands:
                    cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    _, _, split_link, spoke_mid = cands[0]
            for a_, b_ in links:
                if split_link == (a_, b_):
                    out_t.append(dict(net_name=v['net_name'], layer=L, a=pos[a_], b=spoke_mid, width=d1, physics='array'))
                    out_t.append(dict(net_name=v['net_name'], layer=L, a=spoke_mid, b=pos[b_], width=d1, physics='array'))
                else:
                    out_t.append(dict(net_name=v['net_name'], layer=L, a=pos[a_], b=pos[b_], width=d1, physics='array'))
            if spoke_mid is not None:
                out_t.append(dict(net_name=v['net_name'], layer=L, a=list(v['pos']), b=spoke_mid, width=d1,
                                  physics='array'))
            elif dirs and not center_on_via:
                def worst(g):
                    dx, dy = pos[g][0] - v['pos'][0], pos[g][1] - v['pos'][1]
                    ln = math.hypot(dx, dy) or 1.0
                    return min(math.degrees(math.acos(max(-1.0, min(1.0, (dx * ux + dy * uy) / ln)))) for ux, uy in dirs)
                g = max(grid, key=lambda g: (worst(g), -g[1], -g[0]))
                if math.hypot(pos[g][0] - v['pos'][0], pos[g][1] - v['pos'][1]) > 1e-9:
                    out_t.append(dict(net_name=v['net_name'], layer=L, a=list(v['pos']), b=pos[g], width=d1,
                                      physics='array'))
        n_exp += 1
    sol['vias'] = out_v
    sol['tracks'] += out_t
    log(f'physics: via arrays: {n_exp} layer changes expanded')
    return dict(expanded=n_exp)


def add_current_vias(prob_d, sol, log=print):
    """C6: every routed via of a current net becomes an array of vias_needed(I) vias, each joined to the original by
    stubs of the net's width on every routable layer. Returns stats."""
    ph = Physics(prob_d)
    LG = Legal(prob_d, sol)
    P = LG.P
    layers = P.layer_names
    routable = P.routable or [layers[0], layers[-1]]
    nid = {n['name']: n['id'] for n in prob_d['nets']}
    added, short, groups = 0, [], 0
    vias = list(sol['vias'])
    for v in sorted(vias, key=lambda v: (v['net_name'], v['pos'])):
        if v.get('physics'):
            continue
        name = v['net_name']
        n = nid[name]
        if ph.current(name) <= 0:
            continue
        need = ph.vias_needed(name, v['drill'])
        have = 1 + sum(1 for u in sol['vias'] if u['net_name'] == name and u is not v and
                       math.dist(u['pos'], v['pos']) < 1.5)
        groups += 1
        if have >= need:
            continue
        w = max(P.nets[n]['track_width'], v['diameter'])
        rho = max(2 * v['drill'], v['drill'] + P.rules['hole_to_hole'] + 0.01)
        got = 0
        for ring in (1.0, 2.0):
            for a in range(0, 360, 30):
                if have + got >= need:
                    break
                pos = (round(v['pos'][0] + ring * rho * math.cos(math.radians(a)), 4),
                       round(v['pos'][1] + ring * rho * math.sin(math.radians(a)), 4))
                if not LG.via_ok(n, pos, v['diameter'], v['drill'], anchor=v['pos']):
                    continue
                if not all(LG.track_ok(n, L, v['pos'], pos, w) for L in routable):
                    continue
                sol['vias'].append(dict(net_name=name, pos=list(pos), diameter=v['diameter'], drill=v['drill'],
                                        span=[layers[0], layers[-1]], physics='current'))
                for L in routable:
                    sol['tracks'].append(dict(net_name=name, layer=L, a=list(v['pos']), b=list(pos), width=w,
                                              physics='current'))
                    LG.add_track(n, L, v['pos'], pos, w)
                LG.add_via(n, pos, v['diameter'], v['drill'])
                got += 1
                added += 1
        if have + got < need:
            short.append(f"{name} ({v['pos'][0]:.2f}, {v['pos'][1]:.2f}): {have + got} of {need}")
    log(f'physics: current vias: {groups} transitions of current nets, {added} vias added, {len(short)} short')
    return dict(added=added, groups=groups, short=short)


def add_thermal_vias(prob_d, sol, max_board_c=None, backend='auto', th_pitch=0.5, log=print):
    """T2/T3 closed-loop thermal via stitching pass guided by the 3-D steady-state thermal solver.

    1. Solves the 3-D board thermal field (identical physics to `signoff.solve_thermal`).
    2. Places legally-checked Type VII thermal vias inside declared exposed pads (`parts.<REF>.ep`)
       meeting T2 counts and extra cooling when a part exceeds `target_c`.
    3. For any hot part still exceeding `target_c`, ties thermal stitching vias directly to the hot
       part's pads (preferring ground/power/EP nets) and adds surrounding GND plane stitching vias,
       re-solving the 3-D thermal field to verify the achieved temperature reduction.
    """
    from .signoff import Board, solve_thermal

    ph = Physics(prob_d)
    D = ph.defaults
    parts = {r: p for r, p in ph.parts.items() if p.get('power_w')}
    if not parts:
        return dict(added=0, tracks_added=0, target_c=ph.board_temp_limit(),
                    t_before_c=None, t_after_c=None, isothermal_floor_c=None, met_target=True, parts_over=[])

    target_c = float(max_board_c) if max_board_c is not None else ph.board_temp_limit()
    res0 = solve_thermal(Board(prob_d, sol), h=th_pitch, backend=backend, log=lambda s: None)
    if res0 is None:
        return dict(added=0, tracks_added=0, target_c=target_c,
                    t_before_c=None, t_after_c=None, isothermal_floor_c=None, met_target=True, parts_over=[])

    t_before = res0['t_max']
    iso_floor = res0['isothermal_floor_c']
    LG = Legal(prob_d, sol)
    P = LG.P
    layers = P.layer_names
    plane_layers = {l['name'] for l in P.layers if l['type'] == 'plane'}
    plane_nets = sorted({z['net'] for z in prob_d['zones'] if z['net'] > 0 and set(z['layers']) & plane_layers})
    gnd_nets = [n for n in plane_nets if ph.kind(P.nets[n]['name']) == 'ground']
    gnd_net = gnd_nets[0] if gnd_nets else (plane_nets[0] if plane_nets else None)

    pads_by_ref = defaultdict(list)
    for p in prob_d['pads']:
        if p.get('ref'):
            pads_by_ref[p['ref']].append(p)

    def _via_size(nid):
        n = P.nets[nid]
        vd = float(n.get('via_diameter') or 0.6)
        vh = float(n.get('via_drill') or 0.3)
        return vd, vh

    def _existing_vias_in_pad(p_shape, pad_pos):
        pts = np.asarray(p_shape['pts'], float).reshape(-1, 2)
        rr = float(p_shape['r'])
        cnt = 0
        for v in prob_d['vias']:
            if float(geom.prim_dist(np.array(v['pos'][0]), np.array(v['pos'][1]), pts, rr)) <= 0:
                cnt += 1
        for v in sol['vias']:
            if float(geom.prim_dist(np.array(v['pos'][0]), np.array(v['pos'][1]), pts, rr)) <= 0:
                cnt += 1
        return cnt

    added = 0
    tracks_added = 0
    cur_res = res0
    pitch_nom = float(D.get('thermal_via_pitch', 0.95))

    for rnd in range(2):
        part_temps = cur_res['part_temps']
        round_added = 0

        # Order hottest parts first (deterministic tie-break by ref)
        ordered_refs = sorted(parts.keys(), key=lambda r: (-part_temps.get(r, 0.0), r))
        for ref in ordered_refs:
            pa = parts[ref]
            tp = part_temps.get(ref, 0.0)
            over = tp > target_c
            ps_all = pads_by_ref.get(ref, [])
            if not ps_all:
                continue

            # ---- Pass A: Type VII thermal via array inside declared exposed pad (`ep`)
            ep_num = pa.get('ep')
            if ep_num and (rnd == 0 or over):
                ep_pads = [p for p in ps_all if str(p['num']) == str(ep_num) and p['net'] > 0 and not p['hole']]
                for ep in ep_pads:
                    ep_net = ep['net']
                    ep_lay = ep['layers'][0] if ep['layers'] else layers[0]
                    sh = ep['shape'] or (ep['shapes'] or {}).get(ep_lay)
                    if not sh:
                        continue
                    vd, vh = _via_size(ep_net)
                    need = 9 if pa['power_w'] >= 1.0 else (4 if pa['power_w'] >= 0.5 else 1)
                    if over:
                        need = max(need, 9)
                    have = _existing_vias_in_pad(sh, ep['pos'])
                    if have >= need:
                        continue
                    pts = np.asarray(sh['pts'], float).reshape(-1, 2)
                    rr = float(sh['r'])
                    bb = geom.bbox(pts, rr)
                    cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
                    pitch = max(pitch_nom, vd + 0.15, vh + P.rules['hole_to_hole'] + 0.05)
                    # Build centred deterministic candidate grid inside the pad bbox
                    nx_g = max(1, int(math.floor((bb[2] - bb[0]) / pitch)) + 1)
                    ny_g = max(1, int(math.floor((bb[3] - bb[1]) / pitch)) + 1)
                    cands = []
                    for ix in range(-nx_g, nx_g + 1):
                        for iy in range(-ny_g, ny_g + 1):
                            x = round(cx + ix * pitch, 4)
                            y = round(cy + iy * pitch, 4)
                            # Keep entire via pad strictly inside exposed pad copper (zero M8 wicking violations)
                            if float(geom.prim_dist(np.array(x), np.array(y), pts, rr)) <= -vd * 0.5 - 0.02:
                                cands.append((math.hypot(x - cx, y - cy), x, y))
                    if float(geom.prim_dist(np.array(cx), np.array(cy), pts, rr)) <= -vd * 0.5 - 0.02:
                        cands.append((0.0, round(cx, 4), round(cy, 4)))
                    cands.sort(key=lambda c: (round(c[0], 4), c[1], c[2]))
                    seen_xy = set()
                    for _, x, y in cands:
                        if have >= need:
                            break
                        if (x, y) in seen_xy:
                            continue
                        seen_xy.add((x, y))
                        pos = (x, y)
                        if LG.via_ok(ep_net, pos, vd, vh, anchor=ep['pos'], allow_own_smd=True):
                            sol['vias'].append(dict(
                                net_name=P.nets[ep_net]['name'], pos=list(pos), diameter=vd, drill=vh,
                                span=[layers[0], layers[-1]], physics='thermal',
                            ))
                            LG.add_via(ep_net, pos, vd, vh)
                            have += 1
                            added += 1
                            round_added += 1

            # ---- Pass B: Hot part still above target -> pad-tied vias + surrounding GND stitching ring
            if not over:
                continue

            # B1: Tie thermal vias directly to the hot part's own pads (ground/power/EP nets first)
            def _pad_prio(p):
                if p['net'] <= 0:
                    return (9, p['num'])
                k = ph.kind(P.nets[p['net']]['name'])
                is_ep = 0 if (ep_num and str(p['num']) == str(ep_num)) else 1
                is_plane = 0 if p['net'] in plane_nets else 1
                k_rank = 0 if k == 'ground' else (1 if k == 'power' else 2)
                return (is_ep, is_plane, k_rank, str(p['num']))

            per_part_cap = 8 if rnd == 0 else 6
            part_got = 0
            for p in sorted(ps_all, key=_pad_prio):
                if part_got >= per_part_cap:
                    break
                pnet = p['net']
                if pnet <= 0 or not p['layers']:
                    continue
                play = p['layers'][0]
                if play not in layers:
                    continue
                sh = p['shape'] or (p['shapes'] or {}).get(play)
                if not sh:
                    continue
                vd, vh = _via_size(pnet)
                pts = np.asarray(sh['pts'], float).reshape(-1, 2)
                bb = geom.bbox(pts, float(sh['r']))
                pad_r = 0.5 * min(bb[2] - bb[0], bb[3] - bb[1])
                w_base = min(max(float(P.nets[pnet].get('track_width') or 0.25), vd * 0.75), 0.55)
                w_cands = sorted({round(w_base, 4), 0.25, max(0.15, float(P.rules['min_track_width']))}, reverse=True)
                pad_got = 0
                pad_lim = 4 if (pnet in plane_nets or (ep_num and str(p['num']) == str(ep_num))) else 2
                for dist_out in (0.35, 0.55, 0.85, 1.25, 1.75, 2.3):
                    if pad_got >= pad_lim or part_got >= per_part_cap:
                        break
                    rho = pad_r + vd * 0.5 + dist_out
                    for ang in range(0, 360, 15):
                        if pad_got >= pad_lim or part_got >= per_part_cap:
                            break
                        pos = (round(p['pos'][0] + rho * math.cos(math.radians(ang)), 4),
                               round(p['pos'][1] + rho * math.sin(math.radians(ang)), 4))
                        need_pn = pnet if pnet in plane_nets else None
                        if not LG.via_ok(pnet, pos, vd, vh, need_plane_net=need_pn, anchor=p['pos']):
                            continue
                        w_ok = next((wt for wt in w_cands if LG.track_ok(pnet, play, p['pos'], pos, wt)), None)
                        if w_ok is None:
                            continue
                        sol['vias'].append(dict(
                            net_name=P.nets[pnet]['name'], pos=list(pos), diameter=vd, drill=vh,
                            span=[layers[0], layers[-1]], physics='thermal',
                        ))
                        sol['tracks'].append(dict(
                            net_name=P.nets[pnet]['name'], layer=play, a=list(p['pos']), b=list(pos),
                            width=round(w_ok, 4), physics='thermal',
                        ))
                        LG.add_via(pnet, pos, vd, vh)
                        LG.add_track(pnet, play, p['pos'], pos, w_ok)
                        pad_got += 1
                        part_got += 1
                        added += 1
                        tracks_added += 1
                        round_added += 1

            # B2: Surrounding GND stitching vias around the hot part's footprint to pull heat through all layers
            if gnd_net is not None and part_got < per_part_cap:
                gd, gh = _via_size(gnd_net)
                xs = [p['pos'][0] for p in ps_all]
                ys = [p['pos'][1] for p in ps_all]
                cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
                base_r = max(0.8, 0.5 * math.hypot(max(xs) - min(xs), max(ys) - min(ys)))
                for dr in (0.6, 1.2, 1.9, 2.6, 3.3):
                    if part_got >= per_part_cap:
                        break
                    rho = base_r + dr
                    for ang in range(0, 360, 15):
                        if part_got >= per_part_cap:
                            break
                        pos = (round(cx + rho * math.cos(math.radians(ang)), 4),
                               round(cy + rho * math.sin(math.radians(ang)), 4))
                        if LG.via_ok(gnd_net, pos, gd, gh, need_plane_net=gnd_net, anchor=(cx, cy)):
                            sol['vias'].append(dict(
                                net_name=P.nets[gnd_net]['name'], pos=list(pos), diameter=gd, drill=gh,
                                span=[layers[0], layers[-1]], physics='thermal',
                            ))
                            LG.add_via(gnd_net, pos, gd, gh)
                            part_got += 1
                            added += 1
                            round_added += 1

        if round_added == 0:
            break
        cur_res = solve_thermal(Board(prob_d, sol), h=th_pitch, backend=backend, log=lambda s: None)
        if cur_res['t_max'] <= target_c:
            break

    t_after = cur_res['t_max']
    parts_over = sorted(r for r, t in cur_res['part_temps'].items() if t > target_c)
    met = t_after <= target_c
    iso_msg = (f' (still-air isothermal floor ~{iso_floor:.1f} C; airflow/heatsink needed for <= {target_c:.0f} C)'
               if (not met and target_c < iso_floor + 2.0) else '')
    log(f'physics: thermal vias: {added} vias (+{tracks_added} ties) added, '
        f'peak {t_before:.1f} -> {t_after:.1f} C (target <= {target_c:.0f} C){iso_msg}')
    return dict(added=added, tracks_added=tracks_added, target_c=round(target_c, 2),
                t_before_c=round(t_before, 2), t_after_c=round(t_after, 2),
                isothermal_floor_c=round(iso_floor, 2), met_target=met, parts_over=parts_over)


def synthesize_power_polygon(problem_d, solution_d, net_name, layer='F.Cu', current_a=15.0,
                             t_cu_mm=0.035, pad_margin_mm=0.45, clearance_mm=0.18,
                             target_plane=None, via_pitch_mm=1.0, via_d=0.40, via_drill=0.20,
                             max_ir_drop_mv=10.0, max_j_a_mm2=40.0, grid_mm=0.15, backend='numpy',
                             via_pad_gap=None):
    """Synthesize an IR-drop-verified copper pour polygon and stitched current via farm bridging
    all pads of high-current power net `net_name` on `layer`.

    Solves the 2-D copper sheet PDE (`gpuroute.sheet.solve`) across the synthesized pour polygon
    (from source pad(s) to sink pad(s)) to verify peak IR drop (mV) and current density (A/mm^2),
    enforces FO-CLR-2 non-VIPPO solder-mask dam clearance (`via_pad_gap`, default 0.25 mm from
    `viapad.gap_of`) against all SMD pads (own net included) on spanned layers, appends the pour
    into `solution_d['power_pours']` and stitched vias into `solution_d['vias']`, and returns a
    structured report dict.
    """
    from . import sheet as _sheet, viapad as _viapad

    id2nm = {n['id']: n['name'] for n in problem_d.get('nets', ())}
    pads = []
    for p in problem_d.get('pads', ()):
        if id2nm.get(p.get('net', 0), '') != net_name:
            continue
        if layer not in p.get('layers', ()):
            continue
        sh = p.get('shape') or {}
        px, py = float(p['pos'][0]), float(p['pos'][1])
        if isinstance(sh, dict) and 'pts' in sh and sh['pts']:
            r = float(sh.get('r', 0.0))
            xs = [float(q[0]) for q in sh['pts']]; ys = [float(q[1]) for q in sh['pts']]
            x0, y0, x1, y1 = min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r
        elif isinstance(sh, dict) and 'w' in sh:
            hw, hh = 0.5 * float(sh['w']), 0.5 * float(sh.get('h', sh['w']))
            x0, y0, x1, y1 = px - hw, py - hh, px + hw, py + hh
        else:
            x0, y0, x1, y1 = px - 0.3, py - 0.3, px + 0.3, py + 0.3
        pads.append(dict(ref=p.get('ref', ''), pos=(px, py), bbox=(x0, y0, x1, y1)))

    if len(pads) < 2:
        return dict(ok=False, net_name=net_name, reason='need >= 2 pads on layer')

    # Bounding polygon enclosing all net pads on `layer` with `pad_margin_mm`
    x0 = min(p['bbox'][0] for p in pads) - pad_margin_mm
    y0 = min(p['bbox'][1] for p in pads) - pad_margin_mm
    x1 = max(p['bbox'][2] for p in pads) + pad_margin_mm
    y1 = max(p['bbox'][3] for p in pads) + pad_margin_mm
    poly = [[round(x0, 4), round(y0, 4)], [round(x1, 4), round(y0, 4)],
            [round(x1, 4), round(y1, 4)], [round(x0, 4), round(y1, 4)]]

    # Evaluate exact 2-D sheet IR drop and peak current density on the pour via gpuroute.sheet!
    # Sheet conductance g_sq = sigma_cu * t_cu (S); rho_cu(65C) ~ 1.98e-8 ohm*m
    sigma_cu = 1.0 / 1.98e-8
    g_sq = sigma_cu * (t_cu_mm * 1e-3)
    nx = max(6, int(math.ceil((x1 - x0) / grid_mm)) + 1)
    ny = max(6, int(math.ceil((y1 - y0) / grid_mm)) + 1)
    net_g = _sheet.Network(1, ny, nx)
    net_g.active[0, :, :] = True
    net_g.gx[0, :, :-1] = g_sq
    net_g.gy[0, :-1, :] = g_sq

    # Pick farthest pair of pads as source (current injected) and sink (Dirichlet 0 V) for worst-case drop
    best_pair = (0, 1, -1.0)
    for i in range(len(pads)):
        for j in range(i + 1, len(pads)):
            d = math.hypot(pads[i]['pos'][0] - pads[j]['pos'][0], pads[i]['pos'][1] - pads[j]['pos'][1])
            if d > best_pair[2]:
                best_pair = (i, j, d)
    src_p, snk_p = pads[best_pair[0]], pads[best_pair[1]]

    def _pad_cells(pb):
        bx0, by0, bx1, by1 = pb['bbox']
        i0 = max(0, min(nx - 1, int(math.floor((bx0 - x0) / grid_mm))))
        i1 = max(i0, min(nx - 1, int(math.ceil((bx1 - x0) / grid_mm))))
        j0 = max(0, min(ny - 1, int(math.floor((by0 - y0) / grid_mm))))
        j1 = max(j0, min(ny - 1, int(math.ceil((by1 - y0) / grid_mm))))
        return [(j, i) for j in range(j0, j1 + 1) for i in range(i0, i1 + 1)]

    snk_cells = _pad_cells(snk_p)
    src_cells = [c for c in _pad_cells(src_p) if c not in set(snk_cells)] or _pad_cells(src_p)
    for (j, i) in snk_cells:
        net_g.active[0, j, i] = False  # Dirichlet V = 0 V reference
    i_per_cell = float(current_a) / max(1, len(src_cells))
    for (j, i) in src_cells:
        net_g.b[0, j, i] += i_per_cell

    V, _info = _sheet.solve(net_g, tol=1e-10, maxit=10000, backend=backend)
    ir_drop_mv = float(np.max(V)) * 1e3
    # Peak current density J = |I_edge| / (grid_mm * t_cu_mm) in A/mm^2
    jx = np.abs(V[0, :, 1:] - V[0, :, :-1]) * g_sq / (grid_mm * t_cu_mm)
    jy = np.abs(V[0, 1:, :] - V[0, :-1, :]) * g_sq / (grid_mm * t_cu_mm)
    peak_j = float(max(np.max(jx) if jx.size else 0.0, np.max(jy) if jy.size else 0.0))

    # Optional stitched via farm connecting pour to `target_plane`
    # Enforces FO-CLR-2 solder-mask dam (`via_pad_gap`) against ALL SMD pads (own net included)
    # on spanned layers so reflow solder paste never wicks down stitched vias.
    stitched_vias = []
    if target_plane is not None:
        vp_gap = _viapad.gap_of(problem_d) if via_pad_gap is None else float(via_pad_gap)
        lnames = [l['name'] for l in problem_d.get('layers', ())]
        if layer in lnames and target_plane in lnames:
            i0, i1 = lnames.index(layer), lnames.index(target_plane)
            via_lays = set(lnames[min(i0, i1):max(i0, i1) + 1])
        else:
            via_lays = {layer, target_plane}
        obs_pads = [p for p in problem_d.get('pads', ()) if id2nm.get(p.get('net', 0), '') != net_name]
        smd_obs = []
        for (_k, L, pts, r) in _viapad.smd_pads(problem_d):
            if L in via_lays:
                smd_obs.append((pts.tolist(), r, geom.bbox(pts, r)))
        existing_v = list(problem_d.get('vias', ())) + list(solution_d.get('vias', ()))
        r_v = 0.5 * via_d
        vx = x0 + 0.5 * via_pitch_mm
        while vx <= x1 - 0.5 * via_pitch_mm:
            vy = y0 + 0.5 * via_pitch_mm
            while vy <= y1 - 0.5 * via_pitch_mm:
                ok_v = True
                for op in obs_pads:
                    if math.hypot(vx - float(op['pos'][0]), vy - float(op['pos'][1])) < r_v + 0.55 + clearance_mm:
                        ok_v = False
                        break
                if ok_v and vp_gap > 0.0:
                    for pts, pr, bb in smd_obs:
                        if vx < bb[0] - r_v - vp_gap or vx > bb[2] + r_v + vp_gap or \
                           vy < bb[1] - r_v - vp_gap or vy > bb[3] + r_v + vp_gap:
                            continue
                        if _viapad._pt_prim_dist(vx, vy, pts, pr) - r_v < vp_gap - 1e-6:
                            ok_v = False
                            break
                if ok_v:
                    for ev in existing_v + stitched_vias:
                        if math.hypot(vx - float(ev['pos'][0]), vy - float(ev['pos'][1])) < via_d + clearance_mm:
                            ok_v = False
                            break
                if ok_v:
                    stitched_vias.append(dict(
                        net_name=net_name, pos=[round(vx, 4), round(vy, 4)],
                        diameter=via_d, drill=via_drill,
                        span=[layer, target_plane], via_type='blind', physics=True,
                    ))
                vy += via_pitch_mm
            vx += via_pitch_mm

    pour_entry = dict(
        net_name=net_name, layer=layer, polygon=poly,
        clearance=clearance_mm, priority=2,
        ir_drop_mv=round(ir_drop_mv, 3), peak_j_a_mm2=round(peak_j, 2),
    )
    solution_d.setdefault('power_pours', []).append(pour_entry)
    solution_d.setdefault('vias', []).extend(stitched_vias)
    return dict(
        ok=(ir_drop_mv <= max_ir_drop_mv and peak_j <= max_j_a_mm2),
        net_name=net_name, layer=layer, current_a=current_a,
        ir_drop_mv=round(ir_drop_mv, 3), max_ir_drop_mv=max_ir_drop_mv,
        peak_j_a_mm2=round(peak_j, 2), max_j_a_mm2=max_j_a_mm2,
        vias_added=len(stitched_vias), polygon=poly,
    )


def synthesize_star_ground_island(problem_d, solution_d, refs, net_name='GND', layer='F.Cu',
                                  target_plane='In1.Cu', pad_margin_mm=0.28, clearance_mm=0.20,
                                  via_pitch_mm=1.05, via_d=0.45, via_drill=0.20,
                                  pad_via_clearance_mm=None):
    """Synthesize a tight, pad-aligned top-layer star-ground copper island uniting the ground pads
    of a switching power stage's high-di/dt components (`refs`, e.g. IC + input/output bypass caps)
    together with a clustered stitching-via farm into `target_plane`.

    Keeps through-vias strictly clear of non-GND obstacles AND every SMD pad on both outer layers
    (`pad_via_clearance_mm`, defaulting to FO-CLR-2 = `viapad.gap_of(problem_d)`, 0.25 mm) to
    prevent solder wicking during reflow. Appends the star-GND pour into `solution_d['power_pours']`
    (with `solid_pads=True`) and vias into `solution_d['vias']`.
    """
    from . import viapad as _viapad
    vp_gap = _viapad.gap_of(problem_d) if pad_via_clearance_mm is None else float(pad_via_clearance_mm)
    ref_set = set(refs or ())
    id2nm = {n['id']: n['name'] for n in problem_d.get('nets', ())}

    def _pad_bbox(p):
        sh = p.get('shape') or {}
        px, py = float(p['pos'][0]), float(p['pos'][1])
        if isinstance(sh, dict) and 'pts' in sh and sh['pts']:
            r = float(sh.get('r', 0.0))
            xs = [float(q[0]) for q in sh['pts']]; ys = [float(q[1]) for q in sh['pts']]
            return (min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r)
        if isinstance(sh, dict) and 'w' in sh:
            hw, hh = 0.5 * float(sh['w']), 0.5 * float(sh.get('h', sh['w']))
            return (px - hw, py - hh, px + hw, py + hh)
        return (px - 0.3, py - 0.3, px + 0.3, py + 0.3)

    gnd_pads = []
    all_pads = []
    for p in problem_d.get('pads', ()):
        bb = _pad_bbox(p)
        nn = id2nm.get(p.get('net', 0), '')
        all_pads.append((nn, p.get('ref', ''), bb, p.get('pos')))
        if layer in p.get('layers', ()) and nn == net_name and (not ref_set or p.get('ref', '') in ref_set):
            gnd_pads.append(dict(ref=p.get('ref', ''), pos=(float(p['pos'][0]), float(p['pos'][1])), bbox=bb))

    if len(gnd_pads) < 2:
        return dict(ok=False, net_name=net_name, reason='need >= 2 matching GND pads on layer')

    x0 = min(p['bbox'][0] for p in gnd_pads) - pad_margin_mm
    y0 = min(p['bbox'][1] for p in gnd_pads) - pad_margin_mm
    x1 = max(p['bbox'][2] for p in gnd_pads) + pad_margin_mm
    y1 = max(p['bbox'][3] for p in gnd_pads) + pad_margin_mm
    poly = [[round(x0, 4), round(y0, 4)], [round(x1, 4), round(y0, 4)],
            [round(x1, 4), round(y1, 4)], [round(x0, 4), round(y1, 4)]]
    island_mm2 = (x1 - x0) * (y1 - y0)
    max_span = max(
        math.hypot(a['pos'][0] - b['pos'][0], a['pos'][1] - b['pos'][1])
        for i, a in enumerate(gnd_pads) for b in gnd_pads[i + 1:]
    )

    # Place clean aligned stitching-via cluster inside the star-GND island, avoiding all SMD pads
    # on BOTH outer layers (since via_type='through') and all non-GND copper obstacles.
    stitched_vias = []
    if target_plane is not None:
        existing_v = list(problem_d.get('vias', ())) + list(solution_d.get('vias', ()))
        smd_obs = [(pts.tolist(), pr, geom.bbox(pts, pr)) for (_k, _L, pts, pr) in _viapad.smd_pads(problem_d)]
        r_v = 0.5 * via_d
        vx = x0 + max(0.35, r_v + 0.12)
        while vx <= x1 - max(0.35, r_v + 0.12) + 1e-6:
            vy = y0 + max(0.35, r_v + 0.12)
            while vy <= y1 - max(0.35, r_v + 0.12) + 1e-6:
                ok_v = True
                for nn, _ref, (bx0, by0, bx1, by1), _pos in all_pads:
                    pad_clr = max(clearance_mm, vp_gap) if nn != net_name else vp_gap
                    if (bx0 - r_v - pad_clr) <= vx <= (bx1 + r_v + pad_clr) and \
                       (by0 - r_v - pad_clr) <= vy <= (by1 + r_v + pad_clr):
                        ok_v = False
                        break
                if ok_v and vp_gap > 0.0:
                    for pts, pr, bb in smd_obs:
                        if vx < bb[0] - r_v - vp_gap or vx > bb[2] + r_v + vp_gap or \
                           vy < bb[1] - r_v - vp_gap or vy > bb[3] + r_v + vp_gap:
                            continue
                        if _viapad._pt_prim_dist(vx, vy, pts, pr) - r_v < vp_gap - 1e-6:
                            ok_v = False
                            break
                if ok_v:
                    for ev in existing_v + stitched_vias:
                        ep = ev.get('pos', (0.0, 0.0))
                        ed = float(ev.get('diameter', via_d))
                        if math.hypot(vx - float(ep[0]), vy - float(ep[1])) < 0.5 * (via_d + ed) + clearance_mm:
                            ok_v = False
                            break
                if ok_v:
                    stitched_vias.append(dict(
                        net_name=net_name, pos=[round(vx, 4), round(vy, 4)],
                        diameter=via_d, drill=via_drill,
                        span=[layer, target_plane], via_type='through', physics=True,
                    ))
                vy += via_pitch_mm
            vx += via_pitch_mm

    pour_entry = dict(
        net_name=net_name, layer=layer, polygon=poly,
        clearance=clearance_mm, min_width=0.18, priority=2, solid_pads=True,
        kind='star_ground_island', refs=sorted({p['ref'] for p in gnd_pads}),
    )
    solution_d.setdefault('power_pours', []).append(pour_entry)
    solution_d.setdefault('vias', []).extend(stitched_vias)
    return dict(
        ok=True, net_name=net_name, layer=layer,
        refs=sorted({p['ref'] for p in gnd_pads}),
        island_mm2=round(island_mm2, 2),
        direct_return_span_mm=round(max_span, 2),
        vias_added=len(stitched_vias),
        polygon=poly,
    )


def _is_dc_power_rail(net_name):
    """Heuristic for low-impedance DC power rails (excluding high-dv/dt switch nodes)."""
    if not net_name:
        return False
    u = str(net_name).lstrip('/').upper()
    if re.search(r'(?:^|_)(?:SW|LX|VSW|BST|PHASE)\d*$', u):
        return False
    if u in ('GND', 'PGND', 'AGND', 'DGND', 'VSS', 'VIN', 'VOUT', 'VBUS', 'VCC', 'VDD', 'VBAT', 'VSTOR'):
        return True
    if u.startswith(('+', 'VIN', 'VOUT', 'VBUS', 'VCC', 'VDD', 'VBAT', 'VPOE', 'VSTOR', 'PWR_', 'POWER_')):
        return True
    if re.match(r'^\d+V\d*(?:_|$)', u):
        return True
    return False


def _zone_covers_box(z, box):
    """True if zone `z`'s outline bounding box spans `box = (x0, y0, x1, y1)`."""
    x0, y0, x1, y1 = box
    for reg in z.get('outline') or ():
        outer = reg.get('outer') or ()
        if len(outer) < 3:
            continue
        xs = [float(p[0]) for p in outer]
        ys = [float(p[1]) for p in outer]
        if min(xs) <= x0 + 0.05 and max(xs) >= x1 - 0.05 and min(ys) <= y0 + 0.05 and max(ys) >= y1 - 0.05:
            return True
    return False


def _keepout_overlaps_box(ko, box):
    if not ko.get('no_pour'):
        return False
    x0, y0, x1, y1 = box
    for reg in ko.get('outline') or ():
        outer = reg.get('outer') or ()
        if len(outer) < 3:
            continue
        xs = [float(p[0]) for p in outer]
        ys = [float(p[1]) for p in outer]
        if not (max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1):
            return True
    return False


def audit_inductor_keepout(problem_d, solution_d, inductor_prefixes=('L',), sensitive_nets=(),
                           layer_plane_shield=True, ignore_plane_shielded=False, downgrade_dc_power=True):
    """Audit routed tracks for sensitive/high-Z traces passing directly beneath power inductor
    bodies (`L*`), which couples switching magnetic flux (dPhi/dt) and stray capacitance.

    Inspects the actual intervening stackup layers between the inductor and trace for an unbroken
    reference plane (solid plane layer or copper pour covering the inductor core without a `no_pour`
    keepout):
      - Same-layer or unshielded crossings -> `'error'`
      - Crossings separated by an unbroken solid reference plane:
          * skipped if `ignore_plane_shielded=True`
          * `'info'` if `downgrade_dc_power=True` and the net is a low-Z DC power rail (e.g. `VPOE_RAW`, `+5V`)
          * `'warning'` for signal/sensitive nets (magnetic flux coupling still warrants review)
    """
    layer_objs = list(problem_d.get('layers', ()))
    layers = [L['name'] for L in layer_objs]
    layer_idx = {nm: i for i, nm in enumerate(layers)}
    plane_type_layers = {L['name'] for L in layer_objs if L.get('type') == 'plane' or not L.get('routable', True)}
    zones = list(problem_d.get('zones', ()))
    keepouts = list(problem_d.get('keepouts', ()))
    sens_set = set(sensitive_nets or ())

    def _find_shield_plane(ind_layer, t_layer, box):
        if not layer_plane_shield or ind_layer == t_layer:
            return None
        if ind_layer not in layer_idx or t_layer not in layer_idx:
            return 'inner' if len(layers) >= 4 else None
        i0, i1 = sorted((layer_idx[ind_layer], layer_idx[t_layer]))
        between = layers[i0 + 1:i1]
        if not between:
            return None
        for bl in between:
            has_ko = any(bl in (k.get('layers') or ()) and _keepout_overlaps_box(k, box) for k in keepouts)
            if has_ko:
                continue
            # Either explicitly marked plane layer (with no covering void) or has a copper zone spanning the core
            has_zone = any(
                bl in (z.get('layers') or ()) and not z.get('teardrop') and z.get('net', 0) > 0 and _zone_covers_box(z, box)
                for z in zones
            )
            if has_zone or (bl in plane_type_layers and not zones):
                return bl
            if bl in plane_type_layers:
                # Plane layer with zones elsewhere or synthetic problem without zone polygons
                any_z_on_bl = any(bl in (z.get('layers') or ()) for z in zones)
                if not any_z_on_bl:
                    return bl
            elif not zones and not plane_type_layers:
                # Minimal 4+ layer problem dict listing only layer names (no zone/type metadata)
                return bl
        return None

    # Build inductor footprint bounding boxes from their pads
    by_ref = {}
    for p in problem_d.get('pads', ()):
        ref = str(p.get('ref', ''))
        if any(ref.startswith(pref) for pref in inductor_prefixes):
            by_ref.setdefault(ref, []).append(p)

    inductors = []
    for ref, pads in by_ref.items():
        if len(pads) < 2:
            continue
        xs = [float(p['pos'][0]) for p in pads]
        ys = [float(p['pos'][1]) for p in pads]
        # Core region lies strictly between the two terminal pads
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        if (x1 - x0) >= (y1 - y0):
            # Horizontal inductor
            box = (x0 + 0.15, y0 - 0.55, x1 - 0.15, y1 + 0.55)
        else:
            # Vertical inductor
            box = (x0 - 0.55, y0 + 0.15, x1 + 0.55, y1 - 0.15)
        ind_layer = pads[0].get('layers', ['F.Cu'])[0]
        ind_nets = {p.get('net', 0) for p in pads}
        inductors.append((ref, ind_layer, ind_nets, box))

    id2nm = {n['id']: n['name'] for n in problem_d.get('nets', ())}
    findings = []
    for tr in solution_d.get('tracks', ()):
        nn = tr.get('net_name') or id2nm.get(tr.get('net', 0), '')
        if sens_set and nn not in sens_set:
            continue
        a = tr.get('a') or (tr.get('x1', 0.0), tr.get('y1', 0.0))
        b = tr.get('b') or (tr.get('x2', 0.0), tr.get('y2', 0.0))
        t_layer = tr.get('layer', 'F.Cu')
        ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
        seg_l = math.hypot(bx - ax, by - ay)
        if seg_l < 1e-6:
            continue
        dc_pwr = _is_dc_power_rail(nn)
        for ref, ind_layer, ind_nets, (x0, y0, x1, y1) in inductors:
            # Skip nets actually connected to this inductor's own pads
            ind_net_names = {id2nm.get(nid, '') for nid in ind_nets}
            if nn in ind_net_names or nn == 'GND':
                continue
            # Sample 21 points along the segment to measure exact overlap inside the inductor core box
            hits = 0
            for k in range(21):
                u = k / 20.0
                px = ax + u * (bx - ax)
                py = ay + u * (by - ay)
                if x0 <= px <= x1 and y0 <= py <= y1:
                    hits += 1
            if hits >= 2:
                overlap_mm = round(seg_l * (hits - 1) / 20.0, 2)
                shield_layer = _find_shield_plane(ind_layer, t_layer, (x0, y0, x1, y1))
                plane_shielded = shield_layer is not None
                if plane_shielded and ignore_plane_shielded:
                    continue
                if not plane_shielded:
                    sev = 'error'
                elif downgrade_dc_power and dc_pwr:
                    sev = 'info'
                else:
                    sev = 'warning'
                shield_note = (f" (shielded by unbroken plane {shield_layer})" if plane_shielded else "")
                findings.append(dict(
                    inductor=ref, net=nn, layer=t_layer, inductor_layer=ind_layer,
                    overlap_mm=overlap_mm,
                    plane_shielded=plane_shielded,
                    shield_layer=shield_layer,
                    is_dc_power=dc_pwr,
                    severity=sev,
                    message=(f"Net '{nn}' on {t_layer} runs {overlap_mm:.2f} mm beneath inductor {ref} "
                             f"({ind_layer}){shield_note}; keep high-Z/sensitive traces outside inductor core keepout."),
                ))
    return dict(
        ok=(not any(f['severity'] == 'error' for f in findings)),
        inductors_checked=len(inductors),
        errors=sum(1 for f in findings if f['severity'] == 'error'),
        warnings=sum(1 for f in findings if f['severity'] == 'warning'),
        infos=sum(1 for f in findings if f['severity'] == 'info'),
        findings=findings,
    )


def main():
    """python3 -m gpuroute.physroute problem.json solution.json out.json: (re)apply the post-route passes to a
    solution (earlier physics additions are dropped first)."""
    import argparse
    import json
    from .physics import prepare
    from .route import digest
    ap = argparse.ArgumentParser(
        description='Post-route physics passes: high-current via arrays, ground return vias, and thermal via stitching.')
    ap.add_argument('problem', help='input problem.json path (with physics metadata)')
    ap.add_argument('solution', help='input solution.json path')
    ap.add_argument('out', help='output solution.json path with physics vias added')
    ap.add_argument('--no-return', action='store_true', help='skip ground return-via insertion near signal vias')
    ap.add_argument('--no-current', action='store_true', help='skip high-current via-array expansion')
    ap.add_argument('--no-thermal', action='store_true', help='skip closed-loop thermal via stitching')
    ap.add_argument('--max-board-c', type=float, default=None,
                    help='target maximum board temperature in C for thermal via stitching')
    ap.add_argument('--backend', default='auto', choices=('auto', 'numpy', 'cpu', 'hip', 'cuda'),
                    help='PDE solver backend for thermal via stitching (default: auto)')
    a = ap.parse_args()
    with open(a.problem) as f:
        d = json.load(f)
    if a.max_board_c is not None:
        d.setdefault('physics', {}).setdefault('defaults', {})['max_board_c'] = a.max_board_c
    prepare(d, log=lambda s: None)
    with open(a.solution) as f:
        sol = json.load(f)
    sol['vias'] = [v for v in sol['vias'] if not v.get('physics')]
    sol['tracks'] = [t for t in sol['tracks'] if not t.get('physics')]
    if not a.no_current:
        expand_via_arrays(d, sol)
        c = add_current_vias(d, sol)
        for s in c['short']:
            print('  short:', s)
    if not a.no_return:
        add_return_vias(d, sol)
    if not a.no_thermal:
        tb = 'numpy' if a.backend == 'cpu' else a.backend
        add_thermal_vias(d, sol, max_board_c=a.max_board_c, backend=tb)
    sol['digest'] = digest(sol)
    with open(a.out, 'w') as f:
        json.dump(sol, f)


if __name__ == '__main__':
    main()
