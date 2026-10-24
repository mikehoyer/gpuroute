"""Routing model built from a Problem on a uniform grid (numpy only).

Static legality maps, per routing class rc (= distinct (clearance signature, track width, via size)):
  own_trk[rc][L]  int32 [ny, nx] for each routable layer L: -1 = free for everyone; n >= 0 = blocked for every net
                  except n (only net n's own copper is within reach); -2 = blocked for every net.
  own_via[rc]     int32 [ny, nx], same labels for a through via of class rc centred on the cell.
A track of net A and class rc may have its centreline on cell x of layer L iff own_trk[rc][L][x] in (-1, A); the
test is exact at grid points: dist(x, obstacle) >= w/2 + clearance + margin, with the clearance from the problem's
matrix (netclasses + custom rules; a separate matrix against pads) or the obstacle pad's local clearance, whichever
is larger.

Islands: connected components of each net's fixed copper (pads, tracks, vias) by geometric overlap on a shared layer
(any overlap connects, T-junctions included), plus plane nodes: a through item inside a zone of its net on a plane
layer joins that plane.
"""
import math
from collections import defaultdict

import numpy as np

from . import geom
from .grid import Grid

MARGIN = 0.01          # mm added to every clearance (covers grid-segment sagitta, see DESIGN.md)
EDGE_GRID = 0.03       # extra edge margin: the outline distance is sampled at cell centres (vias landed 0.015 short)
ATTACH_DEPTH = 0.01    # an attach cell lies at least this far inside its copper


class UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def merge_owner(m, blk, net):
    """m: owner map window; blk: bool window of cells blocked by copper of `net` (net < 0 -> blocks all)."""
    if net <= 0:
        m[blk] = -2
        return
    cur = m[blk]
    m[blk] = np.where(cur == -1, net, np.where(cur == net, net, -2))


def poly_poly_dist(pa, ra, pb, rb):
    """Distance between two (polygon ⊕ disk) primitives (convex or not; exact for segments/points/polygons)."""
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    best = np.inf

    def edges(p):
        n = len(p)
        if n == 1:
            return [(p[0], p[0])]
        if n == 2:
            return [(p[0], p[1])]
        return [(p[i], p[(i + 1) % n]) for i in range(n)]

    for a0, a1 in edges(pa):
        for b0, b1 in edges(pb):
            best = min(best, seg_seg(a0, a1, b0, b1))
    if len(pa) >= 3 and geom.inside_polygon(np.array(pb[0, 0]), np.array(pb[0, 1]), pa):
        best = 0.0
    if len(pb) >= 3 and geom.inside_polygon(np.array(pa[0, 0]), np.array(pa[0, 1]), pb):
        best = 0.0
    return best - ra - rb


def seg_seg(a0, a1, b0, b1):
    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    d1, d2 = cross(b0, b1, a0), cross(b0, b1, a1)
    d3, d4 = cross(a0, a1, b0), cross(a0, a1, b1)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and d1 != 0 and d2 != 0 and d3 != 0 and d4 != 0:
        return 0.0
    return min(float(geom.seg_dist(np.array(a0[0]), np.array(a0[1]), *b0, *b1)),
               float(geom.seg_dist(np.array(a1[0]), np.array(a1[1]), *b0, *b1)),
               float(geom.seg_dist(np.array(b0[0]), np.array(b0[1]), *a0, *a1)),
               float(geom.seg_dist(np.array(b1[0]), np.array(b1[1]), *a0, *a1)))


class Model:
    def __init__(self, prob, pitch=0.05, skip_nets=(), log=print, pour_nets=()):
        self.prob, self.g, self.log = prob, pitch, log
        self.pour_names = set(pour_nets)              # nets whose copper pours on routing layers count as planes
        x0, y0, x1, y1 = prob.outline_bbox()
        self.grid = Grid.around(x0, y0, x1, y1, pitch, pad=0.0)
        G = self.grid
        self.rl = prob.routable                       # routable layer names (state layers 0..nr-1)
        self.nr = len(self.rl)
        self.skip = set(skip_nets)
        self._islands()
        self._classes()
        self._static_maps()
        self._plane_sites()
        self._attach()
        log(f'model: grid {G.nx} x {G.ny} @ {pitch} mm, {self.nr} routable layers, {len(self.rcs)} routing classes, '
            f'{len(self.route_nets)} nets to route, {sum(len(self.net_islands[n]) for n in self.route_nets)} islands')

    # ------------------------------------------------------------------ islands
    def _items(self):
        """Every fixed copper item: (net, layers set, pts, r, kind, src, through)."""
        P = self.prob.d
        items = []
        for k, p in enumerate(P['pads']):
            if p['net'] <= 0 or not p['layers']:
                continue
            for L in p['layers']:
                s = p['shape'] or p['shapes'][L]
                items.append(dict(net=p['net'], layer=L, pts=s['pts'], r=s['r'], kind='pad', src=k,
                                  through=p['kind'] == 'pth', pos=p['pos'], ref=f"{p['ref']}.{p['num']}"))
        for k, t in enumerate(P['tracks']):
            if t['net'] > 0:
                items.append(dict(net=t['net'], layer=t['layer'], pts=[t['a'], t['b']], r=t['width'] / 2,
                                  kind='track', src=k, through=False, pos=t['a'], ref=f'track{k}'))
        for k, v in enumerate(P['vias']):
            if v['net'] > 0:
                for L in v['layers']:
                    items.append(dict(net=v['net'], layer=L, pts=[v['pos']], r=v['diameter'] / 2, kind='via',
                                      src=k, through=True, pos=v['pos'], ref=f'via{k}'))
        return items

    def _islands(self):
        P = self.prob
        items = self._items()
        self.items = items
        by_net = defaultdict(list)
        for i, it in enumerate(items):
            by_net[it['net']].append(i)
        plane_layers = {l['name'] for l in P.layers if l['type'] == 'plane'}
        self.planes = defaultdict(list)       # net -> [(layer, zone outline region)]
        self.pour_layers = defaultdict(set)    # net -> routing layers on which it has a pour treated as a plane
        for z in P.d['zones']:
            for L in z['layers']:
                pour = z['net'] > 0 and L in self.rl and P.nets[z['net']]['name'] in self.pour_names
                if (L in plane_layers or pour) and z['net'] > 0:
                    for reg in z['outline']:
                        self.planes[z['net']].append((L, reg))
                    if pour:
                        self.pour_layers[z['net']].add(L)
        uf = UF()
        for net, idx in by_net.items():
            # same physical item on several layers
            for i in idx:
                uf.find(i)
                it = items[i]
                uf.union(i, ('src', it['kind'], it['src']))
            # geometric overlap on a shared layer
            for a_ in range(len(idx)):
                ia = items[idx[a_]]
                ba = geom.bbox(ia['pts'], ia['r'])
                for b_ in range(a_ + 1, len(idx)):
                    ib = items[idx[b_]]
                    if ia['layer'] != ib['layer']:
                        continue
                    bb = geom.bbox(ib['pts'], ib['r'])
                    if ba[0] > bb[2] or bb[0] > ba[2] or ba[1] > bb[3] or bb[1] > ba[3]:
                        continue
                    if poly_poly_dist(ia['pts'], ia['r'], ib['pts'], ib['r']) <= 1e-6:
                        uf.union(idx[a_], idx[b_])
            # plane membership: an item on a plane layer inside that net's zone there
            for i in idx:
                it = items[i]
                if it['layer'] in plane_layers or it['layer'] in self.pour_layers.get(net, ()):
                    for (L, reg) in self.planes.get(net, []):
                        if L == it['layer']:
                            x, y = it['pos']
                            if geom.inside_polygon(np.array(x), np.array(y), reg['outer']) and \
                                    not any(geom.inside_polygon(np.array(x), np.array(y), h) for h in reg['holes']):
                                uf.union(i, ('plane', net))
        self.net_islands = {}                 # net -> list of islands; island = dict(items=[i..], plane=bool)
        for net, idx in by_net.items():
            comp = defaultdict(list)
            for i in idx:
                comp[uf.find(i)].append(i)
            plane_root = uf.find(('plane', net)) if ('plane', net) in uf.p else None
            isl = []
            for root, members in comp.items():
                isl.append(dict(items=members, plane=root == plane_root,
                                refs=sorted({items[i]['ref'] for i in members if items[i]['kind'] == 'pad'})))
            self.net_islands[net] = isl
        self.route_nets = []
        for net, isl in self.net_islands.items():
            name = P.nets[net]['name']
            if name in self.skip:
                continue
            has_plane = net in self.planes
            n_unconnected = sum(1 for s in isl if not s['plane']) if has_plane else len(isl) - 1
            if n_unconnected > 0:
                self.route_nets.append(net)
        self.route_nets.sort()

    # ------------------------------------------------------------------ classes
    NV = 2      # width variants per routing layer: 0 = netclass width, 1 = neck-down (board minimum track width)

    def _classes(self):
        P = self.prob
        self.rcs = []
        self.net_rcs = {}
        neck = max(P.rules.get('min_track_width', 0.0), 0.1)
        for net in self.route_nets:
            n = P.nets[net]
            lst = []
            for w in (n['track_width'], min(neck, n['track_width'])):
                key = (n['cclass'], w, n['via_diameter'], n['via_drill'])
                if key not in self.rcs:
                    self.rcs.append(key)
                lst.append(self.rcs.index(key))
            self.net_rcs[net] = lst
        self.rc_of = {net: r[0] for net, r in self.net_rcs.items()}
        self.ns = self.nr * self.NV + 1          # state layers: (layer, variant) ... + the virtual plane layer

    def state(self, li, v):
        return li * self.NV + v

    def state_rc(self, net, s):
        return self.net_rcs[net][s % self.NV]

    def rc_track_r(self, rc):
        return self.rcs[rc][1] / 2

    def rc_via_r(self, rc):
        return self.rcs[rc][2] / 2

    def rc_drill_r(self, rc):
        return self.rcs[rc][3] / 2

    # ------------------------------------------------------------------ static maps
    def _static_maps(self):
        P, G = self.prob, self.grid
        R = P.rules
        nrc = len(self.rcs)
        self.own_trk = np.full((nrc, self.nr, G.ny, G.nx), -1, dtype=np.int32)
        self.own_via = np.full((nrc, G.ny, G.nx), -1, dtype=np.int32)
        cm, cm_pad = P.cmat, P.cmat_pad
        sig = [k[0] for k in self.rcs]
        maxc = float(max(cm.max(), cm_pad.max()))
        lc_max = max([p['local_clearance'] for p in P.d['pads']] + [0.0])
        reach = max(max(self.rc_via_r(r), self.rc_track_r(r)) for r in range(nrc)) + max(maxc, lc_max,
                                                                                            R['hole_clearance'],
                                                                                            R['hole_to_hole']) + 0.1

        def window(pts, r):
            x0, y0, x1, y1 = geom.bbox(pts, r + reach)
            i0, j0, i1, j1 = G.window(x0, y0, x1, y1)
            X, Y = G.coords(i0, j0, i1, j1)
            return (slice(j0, j1), slice(i0, i1)), X, Y

        # copper on every layer (vias go through all of them; tracks only on routable ones)
        for L in P.layer_names:
            li = self.rl.index(L) if L in self.rl else None
            for c in P.copper(L):
                sl, X, Y = window(c['pts'], c['r'])
                d = geom.prim_dist(X, Y, c['pts'], c['r'])
                csig = P.nets[c['net']]['cclass'] if c['net'] in P.nets else 0
                cmx = cm_pad if c['kind'] in ('pad', 'graphic') else cm
                for rc in range(nrc):
                    cl = max(float(cmx[sig[rc], csig]), c['lc'])
                    if li is not None:
                        merge_owner(self.own_trk[rc, li][sl], d < self.rc_track_r(rc) + cl + MARGIN, c['net'])
                    rv = self.rc_via_r(rc)
                    blk = d < max(rv + cl, self.rc_drill_r(rc) + R['hole_clearance']) + MARGIN
                    merge_owner(self.own_via[rc][sl], blk, c['net'])
                    if c['kind'] == 'pad' and c.get('smd'):
                        merge_owner(self.own_via[rc][sl], d < rv + MARGIN, -1)     # no via in an SMD pad
        # holes: hole-to-hole for vias (any net), NPTH clearance for tracks and vias
        for h in P.holes():
            sl, X, Y = window(h['pts'], h['r'])
            d = geom.prim_dist(X, Y, h['pts'], h['r'])
            for rc in range(nrc):
                merge_owner(self.own_via[rc][sl], d < self.rc_drill_r(rc) + R['hole_to_hole'] + MARGIN, -1)
                if h['kind'] == 'npth':
                    cl = max(R['hole_clearance'], h['lc'])
                    for li in range(self.nr):
                        merge_owner(self.own_trk[rc, li][sl], d < self.rc_track_r(rc) + cl + MARGIN, -1)
                    merge_owner(self.own_via[rc][sl], d < self.rc_via_r(rc) + cl + MARGIN, -1)
        # rule areas
        for k in P.d['keepouts']:
            for reg in k['outline']:
                x0, y0, x1, y1 = geom.bbox(reg['outer'], reach)
                i0, j0, i1, j1 = G.window(x0, y0, x1, y1)
                X, Y = G.coords(i0, j0, i1, j1)
                d, _, _ = geom.poly_region_dist(X, Y, reg)
                sl = (slice(j0, j1), slice(i0, i1))
                for rc in range(nrc):
                    if k['no_tracks']:
                        for li, L in enumerate(self.rl):
                            if L in k['layers']:
                                merge_owner(self.own_trk[rc, li][sl], d < self.rc_track_r(rc) + MARGIN, -1)
                    if k['no_vias']:
                        merge_owner(self.own_via[rc][sl], d < self.rc_via_r(rc) + MARGIN, -1)
        # board outline: inside, and edge clearance from every outline/cutout edge
        X, Y = G.coords(0, 0, G.nx, G.ny)
        inside = np.zeros((G.ny, G.nx), bool)
        dedge = np.full((G.ny, G.nx), np.inf)
        for reg in P.d['outline']:
            _, ins, db = geom.poly_region_dist(X, Y, reg)
            inside |= ins
            dedge = np.minimum(dedge, db)
        ec = R['edge_clearance']
        for rc in range(nrc):
            for li in range(self.nr):
                merge_owner(self.own_trk[rc, li], ~inside | (dedge < self.rc_track_r(rc) + ec + MARGIN + EDGE_GRID), -1)
            merge_owner(self.own_via[rc], ~inside | (dedge < self.rc_via_r(rc) + ec + MARGIN + EDGE_GRID), -1)
        self.inside = inside

    # ------------------------------------------------------------------ planes
    def _plane_sites(self):
        """plane_site[net] uint8 [ny, nx] bit mask: bit 0 = a via of that net centred here lands well inside its plane
        zone (inner plane layers); bit 1 + li = a track of that net on routing layer li may end here, well inside its
        pour on that layer (a pour treated as a plane: no via)."""
        P, G = self.prob, self.grid
        self.plane_site = {}
        for net, regs in self.planes.items():
            if net not in self.route_nets:
                continue
            rv = self.rc_via_r(self.net_rcs[net][0])
            rt = max(self.rc_track_r(r) for r in self.net_rcs[net])
            m = np.zeros((G.ny, G.nx), np.uint8)
            for (L, reg) in regs:
                pour = L in self.pour_layers.get(net, ())
                bit = (2 << self.rl.index(L)) if pour else 1
                i0, j0, i1, j1 = G.window(*geom.bbox(reg['outer']))
                X, Y = G.coords(i0, j0, i1, j1)
                _, ins, db = geom.poly_region_dist(X, Y, reg)
                ok = ins & (db >= (rt + 0.4 if pour else rv + 0.25))
                m[j0:j1, i0:i1] |= np.where(ok, bit, 0).astype(np.uint8)
            # rule areas that forbid pour (on any layer: conservative)
            for k in P.d['keepouts']:
                if not k['no_pour']:
                    continue
                for reg in k['outline']:
                    i0, j0, i1, j1 = G.window(*geom.bbox(reg['outer'], rv + 0.3))
                    X, Y = G.coords(i0, j0, i1, j1)
                    d, _, _ = geom.poly_region_dist(X, Y, reg)
                    m[j0:j1, i0:i1] *= (d >= rv + 0.25)
            self.plane_site[net] = m

    # ------------------------------------------------------------------ attach cells
    def _attach(self):
        """attach[net][k] = int64 array of state indices (s*ny*nx + j*nx + i) inside island k's copper on a
        routable layer, legal for the state's track width."""
        G = self.grid
        N = G.nx * G.ny
        self.attach = {}
        self.cell_island = {}
        for net in self.route_nets:
            lst = []
            for k, isl in enumerate(self.net_islands[net]):
                cells = set()
                for i in isl['items']:
                    it = self.items[i]
                    if it['layer'] not in self.rl:
                        continue
                    li = self.rl.index(it['layer'])
                    x0, y0, x1, y1 = geom.bbox(it['pts'], it['r'])
                    i0, j0, i1, j1 = G.window(x0, y0, x1, y1)
                    X, Y = G.coords(i0, j0, i1, j1)
                    d = geom.prim_dist(X, Y, it['pts'], it['r'])
                    for v in range(self.NV):
                        own = self.own_trk[self.net_rcs[net][v], li, j0:j1, i0:i1]
                        ok = (d <= -ATTACH_DEPTH) & ((own == -1) | (own == net))
                        jj, ii = np.nonzero(ok)
                        cells.update((self.state(li, v) * N + (jj + j0) * G.nx + (ii + i0)).tolist())
                arr = np.array(sorted(cells), dtype=np.int64)
                lst.append(arr)
            self.attach[net] = lst
