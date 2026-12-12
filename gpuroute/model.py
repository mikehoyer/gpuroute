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


def _pt_seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 <= 0.0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / L2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def seg_seg(a0, a1, b0, b1):
    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    d1, d2 = cross(b0, b1, a0), cross(b0, b1, a1)
    d3, d4 = cross(a0, a1, b0), cross(a0, a1, b1)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and d1 != 0 and d2 != 0 and d3 != 0 and d4 != 0:
        return 0.0
    return min(_pt_seg_dist(a0[0], a0[1], b0[0], b0[1], b1[0], b1[1]),
               _pt_seg_dist(a1[0], a1[1], b0[0], b0[1], b1[0], b1[1]),
               _pt_seg_dist(b0[0], b0[1], a0[0], a0[1], a1[0], a1[1]),
               _pt_seg_dist(b1[0], b1[1], a0[0], a0[1], a1[0], a1[1]))


class Model:
    def __init__(self, prob, pitch=0.05, skip_nets=(), log=print, pour_nets=(), native=True, no_vias=False):
        self.prob, self.g, self.log = prob, pitch, log
        self.native = native                          # C++ static maps / region distances (False: numpy reference)
        self.pour_names = set(pour_nets)              # nets whose copper pours on routing layers count as planes
        if isinstance(no_vias, bool):
            self.no_vias_all = no_vias
            self.no_vias_classes = set()
        else:
            vals = set(no_vias or ())
            self.no_vias_all = '*' in vals
            self.no_vias_classes = vals - {'*'}
        x0, y0, x1, y1 = prob.outline_bbox()
        self.grid = Grid.around(x0, y0, x1, y1, pitch, pad=0.0)
        G = self.grid
        self.rl = prob.routable                       # routable layer names (state layers 0..nr-1)
        self.nr = len(self.rl)
        self.rl_phys = np.array(prob.rl_phys, dtype=np.int32)
        self.via_types = prob.via_types
        self.nvt = len(self.via_types)
        self.has_hdi = self.nvt > 1 or any(vt['kind'] != 'through' for vt in self.via_types)
        self.vt_phys_mask = np.array([vt['phys_mask'] for vt in self.via_types], dtype=np.uint32)
        self.vt_rl_mask = np.array([vt['rl_mask'] for vt in self.via_types], dtype=np.uint32)
        self.vt_plane_mask = np.array([vt['plane_mask'] for vt in self.via_types], dtype=np.uint32)
        self.skip = set(skip_nets)
        self._islands()
        self._classes()
        self._static_maps()
        self._plane_sites()
        self._attach()
        hdi_s = f', {self.nvt} via types' if self.nvt > 1 else ''
        log(f'model: grid {G.nx} x {G.ny} @ {pitch} mm, {self.nr} routable layers{hdi_s}, {len(self.rcs)} routing classes, '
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
                vlays = self.prob.via_layers(v)
                for L in vlays:
                    items.append(dict(net=v['net'], layer=L, pts=[v['pos']], r=v['diameter'] / 2, kind='via',
                                      src=k, through=len(vlays) == len(self.prob.layer_names), pos=v['pos'],
                                      ref=f'via{k}'))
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
        self.copper_comp = {}
        for net, idx in by_net.items():
            # same physical item on several layers
            for i in idx:
                uf.find(i)
                it = items[i]
                uf.union(i, ('src', it['kind'], it['src']))
            # geometric overlap on a shared layer
            bboxes = [geom.bbox(items[i]['pts'], items[i]['r']) for i in idx]
            for a_ in range(len(idx)):
                ia = items[idx[a_]]
                ba = bboxes[a_]
                for b_ in range(a_ + 1, len(idx)):
                    ib = items[idx[b_]]
                    if ia['layer'] != ib['layer']:
                        continue
                    bb = bboxes[b_]
                    if ba[0] > bb[2] or bb[0] > ba[2] or ba[1] > bb[3] or bb[1] > ba[3]:
                        continue
                    if poly_poly_dist(ia['pts'], ia['r'], ib['pts'], ib['r']) <= 1e-6:
                        uf.union(idx[a_], idx[b_])
            # physical copper components (overlap only, before any plane membership): pour connectivity checks
            comp = defaultdict(list)
            for i in idx:
                comp[uf.find(i)].append(i)
            self.copper_comp[net] = list(comp.values())
            # plane membership: an item on a plane layer inside that net's zone there
            for i in idx:
                it = items[i]
                if it['layer'] in plane_layers or it['layer'] in self.pour_layers.get(net, ()):
                    for (L, reg) in self.planes.get(net, []):
                        if L == it['layer']:
                            x, y = it['pos']
                            if geom.inside_polygon(np.array(x), np.array(y), reg['outer']) and \
                                    not any(geom.inside_polygon(np.array(x), np.array(y), h)
                                            for h in reg.get('holes', [])):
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
        self.rc_no_vias = []
        self.net_rcs = {}
        neck = max(P.rules.get('min_track_width', 0.0), 0.1)
        has_nv = self.no_vias_all or bool(self.no_vias_classes)
        rc_keys = []
        for net in self.route_nets:
            n = P.nets[net]
            nv = self.no_vias_all or (n.get('netclass', '') in self.no_vias_classes)
            lst = []
            for w in (n['track_width'], min(neck, n['track_width'])):
                key = (n['cclass'], w, n['via_diameter'], n['via_drill'])
                k2 = key + (nv,) if has_nv else key
                if k2 not in rc_keys:
                    rc_keys.append(k2)
                    self.rcs.append(key)
                    self.rc_no_vias.append(nv)
                lst.append(rc_keys.index(k2))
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

    def rc_vt_via_r(self, rc, vt):
        d = self.via_types[vt]['diameter']
        return d / 2 if d is not None else self.rcs[rc][2] / 2

    def rc_vt_drill_r(self, rc, vt):
        d = self.via_types[vt]['drill']
        return d / 2 if d is not None else self.rcs[rc][3] / 2

    # ------------------------------------------------------------------ static maps
    def _static_maps(self):
        P, G = self.prob, self.grid
        R = P.rules
        nrc, nvt = len(self.rcs), self.nvt
        self.own_trk = np.full((nrc, self.nr, G.ny, G.nx), -1, dtype=np.int32)
        self.own_via_vt = np.full((nrc, nvt, G.ny, G.nx), -1, dtype=np.int32)
        self.own_via = self.own_via_vt[:, 0] if nvt else np.full((nrc, G.ny, G.nx), -1, dtype=np.int32)
        if nrc == 0:
            inside = np.zeros((G.ny, G.nx), bool)
            for reg in P.d['outline']:
                _, ins, _ = self.region_dist((0, 0, G.nx, G.ny), reg)
                inside |= ins
            self.inside = inside
            from . import viapad
            self.via_pad_gap = viapad.gap_of(P.d)
            return
        cm, cm_pad = P.cmat, P.cmat_pad
        sig = [k[0] for k in self.rcs]
        maxc = float(max(cm.max(), cm_pad.max()))
        lc_max = max([p['local_clearance'] for p in P.d['pads']] + [0.0])
        max_r = max(max(self.rc_track_r(r) for r in range(nrc)),
                    max(self.rc_vt_via_r(r, vt) for r in range(nrc) for vt in range(nvt)))
        reach = max_r + max(maxc, lc_max, R['hole_clearance'], R['hole_to_hole']) + 0.1

        def window(pts, r):
            x0, y0, x1, y1 = geom.bbox(pts, r + reach)
            i0, j0, i1, j1 = G.window(x0, y0, x1, y1)
            X, Y = G.coords(i0, j0, i1, j1)
            return (slice(j0, j1), slice(i0, i1)), X, Y

        if self.native:
            self._static_native(reach)
        # copper on every layer (tracks on routable layers; each via type checked only on layers in its span)
        net_tie_graphics = []
        for ph, L in enumerate(P.layer_names):
            li = self.rl.index(L) if L in self.rl else None
            pbit = 1 << ph
            for c in P.copper(L):
                if c['kind'] == 'graphic' and c.get('allow_nets'):
                    net_tie_graphics.append((ph, L, li, pbit, c))
                    continue
                if self.native:
                    continue
                sl, X, Y = window(c['pts'], c['r'])
                d = geom.prim_dist(X, Y, c['pts'], c['r'])
                csig = P.nets[c['net']]['cclass'] if c['net'] in P.nets else 0
                cmx = cm_pad if c['kind'] in ('pad', 'graphic') else cm
                for rc in range(nrc):
                    cl = max(float(cmx[sig[rc], csig]), c['lc'])
                    if li is not None:
                        merge_owner(self.own_trk[rc, li][sl], d < self.rc_track_r(rc) + cl + MARGIN, c['net'])
                    for vt in range(nvt):
                        if not (self.via_types[vt]['phys_mask'] & pbit):
                            continue
                        rv = self.rc_vt_via_r(rc, vt)
                        dr = self.rc_vt_drill_r(rc, vt)
                        blk = d < max(rv + cl, dr + R['hole_clearance']) + MARGIN
                        merge_owner(self.own_via_vt[rc, vt][sl], blk, c['net'])
                        if c['kind'] == 'pad' and c.get('smd') and not self.via_types[vt]['allow_in_pad']:
                            merge_owner(self.own_via_vt[rc, vt][sl], d < rv + MARGIN, -1)
        # Net-tie footprint copper graphics (e.g. PCB antennas, solder jumpers): block all foreign nets with full
        # clearance, while allowing each tied pad's own net to attach cleanly inside its unique pad clearance halo.
        for ph, L, li, pbit, c in net_tie_graphics:
            sl, X, Y = window(c['pts'], c['r'])
            d = geom.prim_dist(X, Y, c['pts'], c['r'])
            allow_set = set(c['allow_nets'])
            ref = c.get('ref')
            # Distance from each cell in the window to each tied pad of this footprint on layer L
            pad_dists = []
            for p in P.d['pads']:
                if p['net'] in allow_set and L in p['layers'] and (ref is None or p['ref'] == ref):
                    sh = p['shape'] or p['shapes'][L]
                    pad_dists.append((p['net'], geom.prim_dist(X, Y, sh['pts'], sh['r'])))
            csig = P.nets[c['net']]['cclass'] if c['net'] in P.nets else 0
            for rc in range(nrc):
                cl = max(float(cm_pad[sig[rc], csig]), c['lc'])
                if li is not None:
                    rad_t = self.rc_track_r(rc) + cl + MARGIN
                    blk_t = d < rad_t
                    if blk_t.any():
                        owner_t = np.zeros(d.shape, np.int32)
                        for pn, dp in pad_dists:
                            near = blk_t & (dp < rad_t)
                            # Unique net -> pn; two different tied nets overlapping -> -1 (blocked for all)
                            owner_t = np.where(near & (owner_t == 0), pn,
                                               np.where(near & (owner_t != pn), -1, owner_t))
                        # Unassigned cells on the graphic body stay 0 (netless obstacle -> blocked for all nets)
                        for nid in sorted(allow_set):
                            m_n = blk_t & (owner_t == nid)
                            if m_n.any():
                                merge_owner(self.own_trk[rc, li][sl], m_n, nid)
                        m_blk = blk_t & (owner_t <= 0)
                        if m_blk.any():
                            merge_owner(self.own_trk[rc, li][sl], m_blk, -1)
                for vt in range(nvt):
                    if not (self.via_types[vt]['phys_mask'] & pbit):
                        continue
                    rv = self.rc_vt_via_r(rc, vt)
                    dr = self.rc_vt_drill_r(rc, vt)
                    rad_v = max(rv + cl, dr + R['hole_clearance']) + MARGIN
                    blk_v = d < rad_v
                    if blk_v.any():
                        owner_v = np.zeros(d.shape, np.int32)
                        for pn, dp in pad_dists:
                            near = blk_v & (dp < rad_v)
                            owner_v = np.where(near & (owner_v == 0), pn,
                                               np.where(near & (owner_v != pn), -1, owner_v))
                        for nid in sorted(allow_set):
                            m_n = blk_v & (owner_v == nid)
                            if m_n.any():
                                merge_owner(self.own_via_vt[rc, vt][sl], m_n, nid)
                        m_blk = blk_v & (owner_v <= 0)
                        if m_blk.any():
                            merge_owner(self.own_via_vt[rc, vt][sl], m_blk, -1)
        # holes: hole-to-hole for overlapping drill spans; NPTH clearance for all tracks and vias
        for h in ([] if self.native else P.holes()):
            sl, X, Y = window(h['pts'], h['r'])
            d = geom.prim_dist(X, Y, h['pts'], h['r'])
            hpm = h['phys_mask']
            for rc in range(nrc):
                if h['kind'] == 'npth':
                    cl = max(R['hole_clearance'], h['lc'])
                    for li in range(self.nr):
                        merge_owner(self.own_trk[rc, li][sl], d < self.rc_track_r(rc) + cl + MARGIN, -1)
                    for vt in range(nvt):
                        merge_owner(self.own_via_vt[rc, vt][sl], d < self.rc_vt_drill_r(rc, vt) + R['hole_to_hole'] + MARGIN, -1)
                        merge_owner(self.own_via_vt[rc, vt][sl], d < self.rc_vt_via_r(rc, vt) + cl + MARGIN, -1)
                else:
                    for vt in range(nvt):
                        vtd = self.via_types[vt]
                        if not (vtd['phys_mask'] & hpm):
                            continue
                        stacked_ok = (vtd['allow_stacked'] and vtd['kind'] == 'microvia' and h['is_microvia']
                                      and h['net'] > 0 and (h['l_hi'] == vtd['l_lo'] or vtd['l_hi'] == h['l_lo']))
                        merge_owner(self.own_via_vt[rc, vt][sl],
                                    d < self.rc_vt_drill_r(rc, vt) + R['hole_to_hole'] + MARGIN,
                                    h['net'] if stacked_ok else -1)
        # rule areas (each via type blocked only if its span touches a keepout layer)
        for k in P.d['keepouts']:
            klays = set(k['layers'])
            for reg in k['outline']:
                x0, y0, x1, y1 = geom.bbox(reg['outer'], reach)
                i0, j0, i1, j1 = G.window(x0, y0, x1, y1)
                d, _, _ = self.region_dist((i0, j0, i1, j1), reg)
                sl = (slice(j0, j1), slice(i0, i1))
                for rc in range(nrc):
                    if k['no_tracks']:
                        for li, L in enumerate(self.rl):
                            if L in klays:
                                merge_owner(self.own_trk[rc, li][sl], d < self.rc_track_r(rc) + MARGIN, -1)
                    if k['no_vias']:
                        for vt in range(nvt):
                            if any(L in klays for L in self.via_types[vt]['layers']):
                                merge_owner(self.own_via_vt[rc, vt][sl], d < self.rc_vt_via_r(rc, vt) + MARGIN, -1)
        # board outline: inside, and edge clearance from every outline/cutout edge
        inside = np.zeros((G.ny, G.nx), bool)
        dedge = np.full((G.ny, G.nx), np.inf)
        for reg in P.d['outline']:
            _, ins, db = self.region_dist((0, 0, G.nx, G.ny), reg)
            inside |= ins
            dedge = np.minimum(dedge, db)
        ec = R['edge_clearance']
        vec = R.get('via_edge_clearance', ec)
        for rc in range(nrc):
            for li in range(self.nr):
                merge_owner(self.own_trk[rc, li], ~inside | (dedge < self.rc_track_r(rc) + ec + MARGIN + EDGE_GRID), -1)
            for vt in range(nvt):
                merge_owner(self.own_via_vt[rc, vt],
                            ~inside | (dedge < self.rc_vt_via_r(rc, vt) + vec + MARGIN + EDGE_GRID), -1)
        self.inside = inside
        # Solder-wicking prevention: no non-VIP via copper within via_pad_gap of an SMD pad on a layer the via touches
        from . import viapad
        self.via_pad_gap = viapad.gap_of(P.d)
        if self.via_pad_gap > 0:
            cache = {}
            for vt in range(nvt):
                vtd = self.via_types[vt]
                if vtd['allow_in_pad']:
                    continue
                vlays = tuple(vtd['layers'])
                for rc in range(nrc):
                    rv = self.rc_vt_via_r(rc, vt)
                    key = (rv, vlays)
                    if key not in cache:
                        cache[key] = viapad.block_mask(G, P.d, rv + MARGIN, self.via_pad_gap, layers=vlays)
                    merge_owner(self.own_via_vt[rc, vt], cache[key], -1)
        for rc, nv_blk in enumerate(self.rc_no_vias):
            if nv_blk:
                self.own_via_vt[rc, :, :, :] = -2

    def region_dist(self, win, reg):
        if self.native:
            from .core import region_dist
            return region_dist(self.grid, win, reg)
        X, Y = self.grid.coords(*win)
        return geom.poly_region_dist(X, Y, reg)

    def _static_native(self, reach):
        """Copper and hole obstacles in C++ (gr_static_copper_hdi / gr_static_holes_hdi, bit-identical to numpy)."""
        from .core import cpu_lib, _ptr, i32p, f64p, u8p, u32p
        P, G, R = self.prob, self.grid, self.prob.rules
        nrc, nvt = len(self.rcs), self.nvt
        tr = np.array([self.rc_track_r(r) for r in range(nrc)], np.float64)
        vr_vt = np.array([[self.rc_vt_via_r(r, vt) for vt in range(nvt)] for r in range(nrc)], np.float64).reshape(-1)
        dr_vt = np.array([[self.rc_vt_drill_r(r, vt) for vt in range(nvt)] for r in range(nrc)], np.float64).reshape(-1)
        vt_pmask = np.ascontiguousarray(self.vt_phys_mask, np.uint32)
        vt_vip = np.array([1 if vt['allow_in_pad'] else 0 for vt in self.via_types], np.uint8)
        vt_lo = np.array([vt['l_lo'] for vt in self.via_types], np.int32)
        vt_hi = np.array([vt['l_hi'] for vt in self.via_types], np.int32)
        vt_micro = np.array([1 if vt['kind'] == 'microvia' else 0 for vt in self.via_types], np.uint8)
        vt_stacked = np.array([1 if vt['allow_stacked'] else 0 for vt in self.via_types], np.uint8)
        sig = np.array([k[0] for k in self.rcs], np.int32)
        cm = np.ascontiguousarray(P.cmat, np.float64)
        cmp_ = np.ascontiguousarray(P.cmat_pad, np.float64)
        li_, ph_, net_, cs_, fl_, lc_, r_, np_, pts = [], [], [], [], [], [], [], [], []
        for ph, L in enumerate(P.layer_names):
            li = self.rl.index(L) if L in self.rl else -1
            for c in P.copper(L):
                if c['kind'] == 'graphic' and c.get('allow_nets'):
                    continue
                q = np.asarray(c['pts'], np.float64).reshape(-1, 2)
                li_.append(li)
                ph_.append(ph)
                net_.append(c['net'])
                cs_.append(P.nets[c['net']]['cclass'] if c['net'] in P.nets else 0)
                fl_.append((1 if c['kind'] in ('pad', 'graphic') else 0) | (2 if (c['kind'] == 'pad' and c.get('smd')) else 0))
                lc_.append(c['lc'])
                r_.append(c['r'])
                np_.append(len(q))
                pts.append(q)
        L_ = cpu_lib()
        a = [np.ascontiguousarray(x, t) for x, t in (
            (li_, np.int32), (ph_, np.int32), (net_, np.int32), (cs_, np.int32),
            (fl_, np.uint8), (lc_, np.float64), (r_, np.float64), (np_, np.int32),
        )]
        pa = np.ascontiguousarray(np.concatenate(pts).reshape(-1) if pts else np.zeros(2))
        L_.gr_static_copper_hdi(
            G.nx, G.ny, G.x0, G.y0, G.g, nrc, self.nr, nvt,
            _ptr(tr, f64p), _ptr(vr_vt, f64p), _ptr(dr_vt, f64p), _ptr(vt_pmask, u32p), _ptr(vt_vip, u8p),
            _ptr(sig, i32p), cm.shape[0], _ptr(cm, f64p), _ptr(cmp_, f64p), reach, R['hole_clearance'], MARGIN,
            len(li_), _ptr(a[0], i32p), _ptr(a[1], i32p), _ptr(a[2], i32p), _ptr(a[3], i32p),
            _ptr(a[4], u8p), _ptr(a[5], f64p), _ptr(a[6], f64p), _ptr(a[7], i32p), _ptr(pa, f64p),
            _ptr(self.own_trk, i32p), _ptr(self.own_via_vt, i32p),
        )
        hs = P.holes()
        npth = np.array([h['kind'] == 'npth' for h in hs], np.uint8)
        hpm = np.array([h['phys_mask'] for h in hs], np.uint32)
        hlo = np.array([h['l_lo'] for h in hs], np.int32)
        hhi = np.array([h['l_hi'] for h in hs], np.int32)
        hmicro = np.array([1 if h['is_microvia'] else 0 for h in hs], np.uint8)
        hnet = np.array([h['net'] for h in hs], np.int32)
        hlc = np.array([h['lc'] for h in hs], np.float64)
        hr = np.array([h['r'] for h in hs], np.float64)
        hq = [np.asarray(h['pts'], np.float64).reshape(-1, 2) for h in hs]
        hn = np.array([len(q) for q in hq], np.int32)
        hp = np.ascontiguousarray(np.concatenate(hq).reshape(-1) if hq else np.zeros(2))
        L_.gr_static_holes_hdi(
            G.nx, G.ny, G.x0, G.y0, G.g, nrc, self.nr, nvt,
            _ptr(tr, f64p), _ptr(vr_vt, f64p), _ptr(dr_vt, f64p),
            _ptr(vt_pmask, u32p), _ptr(vt_lo, i32p), _ptr(vt_hi, i32p), _ptr(vt_micro, u8p), _ptr(vt_stacked, u8p),
            reach, R['hole_clearance'], R['hole_to_hole'], MARGIN, len(hs),
            _ptr(npth, u8p), _ptr(hpm, u32p), _ptr(hlo, i32p), _ptr(hhi, i32p), _ptr(hmicro, u8p), _ptr(hnet, i32p),
            _ptr(hlc, f64p), _ptr(hr, f64p), _ptr(hn, i32p), _ptr(hp, f64p),
            _ptr(self.own_trk, i32p), _ptr(self.own_via_vt, i32p),
        )

    # ------------------------------------------------------------------ planes
    def _plane_sites(self):
        """plane_site[net] uint32 [ny, nx] bit mask: bit p (physical copper layer index 0..23) = cell is inside
        this net's plane zone (plane layers) or routing-layer pour (--pour-net)."""
        P, G = self.prob, self.grid
        self.plane_site = {}
        for net, regs in self.planes.items():
            if net not in self.route_nets:
                continue
            rc0 = self.net_rcs[net][0]
            rv = min(self.rc_vt_via_r(rc0, vt) for vt in range(self.nvt))
            rt = max(self.rc_track_r(r) for r in self.net_rcs[net])
            m = np.zeros((G.ny, G.nx), np.uint32)
            for (L, reg) in regs:
                pour = L in self.pour_layers.get(net, ())
                bit = np.uint32(1 << P.layer_idx[L])
                i0, j0, i1, j1 = G.window(*geom.bbox(reg['outer']))
                _, ins, db = self.region_dist((i0, j0, i1, j1), reg)
                ok = ins & (db >= (rt + 0.4 if pour else rv + 0.25))
                m[j0:j1, i0:i1] |= np.where(ok, bit, np.uint32(0))
            # rule areas that forbid pour (per layer when specified)
            for k in P.d['keepouts']:
                if not k['no_pour']:
                    continue
                kmask = np.uint32(sum(1 << P.layer_idx[L] for L in k['layers'] if L in P.layer_idx))
                if not kmask:
                    kmask = np.uint32(0xFFFFFFFF)
                for reg in k['outline']:
                    i0, j0, i1, j1 = G.window(*geom.bbox(reg['outer'], rv + 0.3))
                    d, _, _ = self.region_dist((i0, j0, i1, j1), reg)
                    clear = d < rv + 0.25
                    m[j0:j1, i0:i1] &= np.where(clear, ~kmask, np.uint32(0xFFFFFFFF))
            self.plane_site[net] = m

    # ------------------------------------------------------------------ attach cells
    def _attach(self):
        """attach[net][k] = int64 array of state indices (s*ny*nx + j*nx + i) inside island k's copper on a
        routable layer, legal for the state's track width."""
        G = self.grid
        N = G.nx * G.ny
        self.attach = {}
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
