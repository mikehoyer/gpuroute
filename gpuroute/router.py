"""PathFinder negotiated-congestion router over the Model's grid.

Per net: rip up, connect its islands (tree growth for ordinary nets; independent fan-outs to the plane for plane
nets), stamp its copper into the dynamic count maps of every routing class. Count maps: cnt_trk[rc][L][x] = number of
routed nets whose copper is closer to x than (rc's half width + clearance), i.e. that a track of class rc centred at
x on layer L would violate; cnt_via[rc][x] likewise for a via. Stamps are unions per net, so a net's own route
contributes exactly 1 on its own cells and conflict(A at x) = cnt - 1.
"""
import time
from collections import defaultdict

import numpy as np

from .core import ptr_array, i32p, f32p
from .model import MARGIN


class Params:
    pres0 = 0.5          # present-congestion factor, first iteration
    pres_mult = 1.6
    hist_inc = 0.3       # history added per iteration to a cell in conflict
    via_cost = 1.5       # mm of track equivalent
    wchange = 0.05       # cost of a width change (neck-down) at a cell
    neck_factor = 1.5    # cost multiplier for neck-down cells
    max_iter = 40
    roi_margin = 2.0     # mm around the net's islands
    fan_margin = 1.5     # mm around a plane-net island for its fan-out
    order = 'small-first'

    def __init__(self, **kw):
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)


class Router:
    def __init__(self, model, core, params=None, log=print):
        self.m, self.core, self.p, self.log = model, core, params or Params(), log
        M, G = model, model.grid
        nrc = len(M.rcs)
        self.cnt_trk = np.zeros((nrc, M.nr, G.ny, G.nx), np.int32)
        self.cnt_via = np.zeros((nrc, G.ny, G.nx), np.int32)
        self.hist_trk = np.zeros((M.nr, G.ny, G.nx), np.float32)
        self.hist_via = np.zeros((G.ny, G.nx), np.float32)
        self.routes = defaultdict(list)       # net -> list of paths (int64 state indices)
        self.stamps = {}                      # net -> list of (array, flat idx)
        self.unrouted = {}                    # net -> list of island ids not connected
        self.N = G.nx * G.ny
        self.via_block = np.zeros((G.ny, G.nx), np.uint8)     # own vias of the net being routed (hole-to-hole)
        self._S = {}
        self.stats = defaultdict(float)
        # state-layer layout per net: s = li * NV + v; plane = nr * NV
        self.state_layer = np.array([s // M.NV for s in range(M.nr * M.NV)] + [-1], np.int32)
        self.cmat = M.prob.cmat
        self.cell_isl = {}
        for net in M.route_nets:
            d = {}
            for k, a in enumerate(M.attach[net]):
                for c in (a % (M.nr * M.NV * self.N)).tolist():
                    li = (c // self.N) // M.NV
                    d[li * self.N + c % self.N] = k
            self.cell_isl[net] = d
        self.net_bbox = {}
        for net in M.route_nets:
            cells = np.concatenate([a for a in M.attach[net] if len(a)] or [np.zeros(0, np.int64)]) % self.N
            if len(cells):
                jj, ii = cells // G.nx, cells % G.nx
                self.net_bbox[net] = (int(ii.min()), int(jj.min()), int(ii.max()), int(jj.max()))

    # ------------------------------------------------------------------ search state per net
    def S(self, net):
        if net in self._S:
            return self._S[net]
        M = self.m
        rcs = M.net_rcs[net]
        own, cnt, hist, keep = [], [], [], []
        for s in range(M.nr * M.NV):
            li, v = s // M.NV, s % M.NV
            own.append(M.own_trk[rcs[v], li])
            cnt.append(self.cnt_trk[rcs[v], li])
            hist.append(self.hist_trk[li])
        own.append(None)
        cnt.append(None)
        hist.append(None)
        factor = np.array([1.0 if s % M.NV == 0 else self.p.neck_factor for s in range(M.nr * M.NV)] + [1.0],
                          np.float32)
        S = dict(nx=M.grid.nx, ny=M.grid.ny, ns=M.ns, own_p=ptr_array(own, i32p), cnt_p=ptr_array(cnt, i32p),
                 hist_p=ptr_array(hist, f32p), state_layer=self.state_layer, factor=factor,
                 own_via=M.own_via[rcs[0]], cnt_via=self.cnt_via[rcs[0]], hist_via=self.hist_via,
                 keep=(own, cnt, hist))
        self._S[net] = S
        return S

    # ------------------------------------------------------------------ geometry
    def path_geometry(self, net, path):
        """-> segs [(li, x1, y1, x2, y2, width)], vias [(x, y)] (grid points, collinear runs merged)."""
        M, G = self.m, self.m.grid
        N = self.N
        widths = [M.rcs[r][1] for r in M.net_rcs[net]]
        segs, vias = [], []
        if len(path) < 2:
            return segs, vias
        s_arr, c_arr = path // N, path % N
        run = []
        run_s = None

        def flush():
            if run_s is not None and run_s < M.nr * M.NV and len(run) >= 2:
                li, v = run_s // M.NV, run_s % M.NV
                pts = [run[0]]
                for k in range(1, len(run) - 1):
                    (ax, ay), (bx, by), (cx, cy) = pts[-1], run[k], run[k + 1]
                    if (bx - ax) * (cy - by) - (by - ay) * (cx - bx) != 0:
                        pts.append(run[k])
                pts.append(run[-1])
                for a, b in zip(pts, pts[1:]):
                    segs.append((li, *G.xy(*a), *G.xy(*b), widths[v]))

        prev_s = None
        for s, c in zip(s_arr.tolist(), c_arr.tolist()):
            ij = (c % G.nx, c // G.nx)
            if prev_s is None:
                run, run_s = [ij], s
            elif s == prev_s:
                run.append(ij)
            else:
                flush()
                plane = M.nr * M.NV
                if s == plane or prev_s == plane or (s // M.NV) != (prev_s // M.NV):
                    vias.append(G.xy(*ij))
                run, run_s = [ij], s
            prev_s = s
        flush()
        return segs, vias

    def net_geometry(self, net):
        segs, vias = [], []
        for p in self.routes[net]:
            s, v = self.path_geometry(net, p)
            segs += s
            vias += v
        vias = sorted(set((round(x, 6), round(y, 6)) for x, y in vias))
        return segs, vias

    # ------------------------------------------------------------------ stamping
    def stamp(self, net, delta):
        M, P, G = self.m, self.m.prob, self.m.grid
        if delta < 0:
            for arr, idx in self.stamps.pop(net, []):
                arr.reshape(-1)[idx] -= 1
            return
        segs, vias = self.net_geometry(net)
        if not segs and not vias:
            self.stamps[net] = []
            return
        nB = P.nets[net]
        sigB, vrB, vdB = nB['cclass'], nB['via_diameter'] / 2, nB['via_drill'] / 2
        hc, h2h = P.rules['hole_clearance'], P.rules['hole_to_hole']
        out = []
        for rc, (sig, w, vd, vdr) in enumerate(M.rcs):
            c = float(self.cmat[sig, sigB])
            for li in range(M.nr):
                caps = [(x1, y1, x2, y2, w / 2 + c + sw / 2 + MARGIN) for (l, x1, y1, x2, y2, sw) in segs if l == li]
                caps += [(x, y, x, y, w / 2 + c + vrB + MARGIN) for (x, y) in vias]
                idx = self.core.capsule_cells(G, np.array(caps))
                if len(idx):
                    self.cnt_trk[rc, li].reshape(-1)[idx] += 1
                    out.append((self.cnt_trk[rc, li], idx))
            caps = [(x1, y1, x2, y2, max(vd / 2 + c, vdr / 2 + hc) + sw / 2 + MARGIN)
                    for (l, x1, y1, x2, y2, sw) in segs]
            caps += [(x, y, x, y, max(vd / 2 + c + vrB, vdr / 2 + vdB + h2h) + MARGIN) for (x, y) in vias]
            idx = self.core.capsule_cells(G, np.array(caps))
            if len(idx):
                self.cnt_via[rc].reshape(-1)[idx] += 1
                out.append((self.cnt_via[rc], idx))
        self.stamps[net] = out

    # ------------------------------------------------------------------ routing one net
    def roi(self, cells, margin):
        G = self.m.grid
        c = cells % self.N
        jj, ii = c // G.nx, c % G.nx
        m = int(np.ceil(margin / G.g))
        return (max(0, int(ii.min()) - m), max(0, int(jj.min()) - m),
                min(G.nx, int(ii.max()) + m + 1), min(G.ny, int(jj.max()) + m + 1))

    def full_roi(self):
        return (0, 0, self.m.grid.nx, self.m.grid.ny)

    def tree_cells(self, net, path):
        """Path cells on routing layers, expanded to every width variant that is legal there."""
        M = self.m
        out = []
        s_arr, c_arr = path // self.N, path % self.N
        for s, c in zip(s_arr.tolist(), c_arr.tolist()):
            if s >= M.nr * M.NV:
                continue
            li = s // M.NV
            for v in range(M.NV):
                o = M.own_trk[M.net_rcs[net][v], li].reshape(-1)[c]
                if o == -1 or o == net:
                    out.append((li * M.NV + v) * self.N + c)
        return out

    def search(self, net, roi, src, tgt, pres, plane):
        t0 = time.perf_counter()
        ps = self.m.plane_site.get(net) if plane else None
        path, cost, exp = self.core.search(self.S(net), net, roi, src, tgt, pres, self.p.via_cost, self.p.wchange,
                                           self.m.grid.g, ps, self.via_block)
        self.stats['search_s'] += time.perf_counter() - t0
        self.stats['searches'] += 1
        self.stats['expanded'] += exp
        return path

    def block_own_vias(self, net, path, blocked):
        """Forbid new vias of this net within hole-to-hole distance of the vias on `path` (cells kept in `blocked`)."""
        P, G = self.m.prob, self.m.grid
        _, vias = self.path_geometry(net, path)
        if not vias:
            return
        r = P.nets[net]['via_drill'] + P.rules['hole_to_hole'] + MARGIN
        idx = self.core.capsule_cells(G, np.array([(x, y, x, y, r) for x, y in vias]))
        # a via exactly on an existing one is not a new hole: leave the centre cells free so paths may reuse them
        centre = [G.ij(x, y) for x, y in vias]
        idx = idx[~np.isin(idx, [j * G.nx + i for i, j in centre])]
        self.via_block.reshape(-1)[idx] = 1
        blocked.append(idx)

    def route_net(self, net, pres):
        M = self.m
        self.stamp(net, -1)
        self.routes[net] = []
        blocked = []
        try:
            self._route_net(net, pres, blocked)
        finally:
            for idx in blocked:
                self.via_block.reshape(-1)[idx] = 0
        self.stamp(net, +1)

    def _route_net(self, net, pres, blocked):
        M = self.m
        isl = M.net_islands[net]
        att = M.attach[net]
        unrouted = []
        if net in M.plane_site:
            conn = [k for k, s in enumerate(isl) if s['plane']]
            tree = list(np.concatenate([att[k] for k in conn] + [np.zeros(0, np.int64)]).tolist())
            done = set(conn)
            ci = self.cell_isl[net]
            for k, s in enumerate(isl):
                if k in done:
                    continue
                if len(att[k]) == 0:
                    unrouted.append(k)
                    continue
                path = None
                tarr = np.array(tree, np.int64)
                for margin in (self.p.fan_margin, 5.0, None):
                    roi = self.roi(att[k], margin) if margin else self.full_roi()
                    path = self.search(net, roi, att[k], tarr, pres, True)
                    if len(path):
                        break
                if len(path) == 0:
                    unrouted.append(k)
                    continue
                self.routes[net].append(path)
                self.block_own_vias(net, path, blocked)
                done.add(k)
                for st in path.tolist():           # islands crossed on the way are connected too
                    s_, c = st // self.N, st % self.N
                    if s_ < M.nr * M.NV:
                        kk = ci.get((s_ // M.NV) * self.N + c)
                        if kk is not None and kk not in done:
                            done.add(kk)
                tree += self.tree_cells(net, path) + att[k].tolist()
        else:
            order = sorted(range(len(isl)), key=lambda k: -len(att[k]))
            start = order[0]
            connected = {start}
            tree = list(att[start].tolist())
            remaining = set(range(len(isl))) - connected
            bbox_roi = None
            while remaining:
                tg = [k for k in remaining if len(att[k])]
                if not tg or not tree:
                    unrouted += sorted(remaining)
                    break
                tgt = np.concatenate([att[k] for k in tg])
                if bbox_roi is None:
                    allc = np.concatenate([att[k] for k in range(len(isl)) if len(att[k])])
                    bbox_roi = self.roi(allc, self.p.roi_margin)
                path = self.search(net, bbox_roi, np.array(tree, np.int64), tgt, pres, False)
                if len(path) == 0:
                    path = self.search(net, self.full_roi(), np.array(tree, np.int64), tgt, pres, False)
                if len(path) == 0:
                    unrouted += sorted(remaining)
                    break
                self.routes[net].append(path)
                self.block_own_vias(net, path, blocked)
                # every island the path touches is now connected
                ci = self.cell_isl[net]
                hit = set()
                for st in path.tolist():
                    s, c = st // self.N, st % self.N
                    if s < M.nr * M.NV:
                        k = ci.get((s // M.NV) * self.N + c)
                        if k is not None and k in remaining:
                            hit.add(k)
                if not hit:          # should not happen: the target is an attach cell
                    raise RuntimeError(f'path for net {net} reached no island')
                for k in hit:
                    remaining.discard(k)
                    connected.add(k)
                    tree += att[k].tolist()
                tree += self.tree_cells(net, path)
        if unrouted:
            self.unrouted[net] = unrouted
        else:
            self.unrouted.pop(net, None)

    # ------------------------------------------------------------------ conflicts
    def conflicts(self, net):
        """List of conflicting cells of the net's route: ('t', li, cell) / ('v', cell)."""
        M = self.m
        rcs = M.net_rcs[net]
        out = []
        for path in self.routes[net]:
            s_arr, c_arr = path // self.N, path % self.N
            for k in range(len(path)):
                s, c = int(s_arr[k]), int(c_arr[k])
                if s < M.nr * M.NV:
                    li, v = s // M.NV, s % M.NV
                    if self.cnt_trk[rcs[v], li].reshape(-1)[c] > 1:
                        out.append(('t', li, c))
                if k > 0 and c == int(c_arr[k - 1]) and (s // M.NV) != (int(s_arr[k - 1]) // M.NV):
                    if self.cnt_via[rcs[0]].reshape(-1)[c] > 1:
                        out.append(('v', c))
        return out

    # ------------------------------------------------------------------ PathFinder
    def run(self):
        M, p = self.m, self.p
        nets = list(M.route_nets)
        if p.order == 'small-first':
            def area(n):
                b = self.net_bbox.get(n, (0, 0, 0, 0))
                return (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
            nets.sort(key=area)
        pres = p.pres0
        todo = nets
        t_start = time.perf_counter()
        self.history = []
        for it in range(p.max_iter):
            t0 = time.perf_counter()
            for net in todo:
                self.route_net(net, pres)
            bad = {}
            for net in nets:
                c = self.conflicts(net)
                if c:
                    bad[net] = c
            ncells = sum(len(c) for c in bad.values())
            dt = time.perf_counter() - t0
            self.history.append(dict(iter=it + 1, routed=len(todo), conflict_nets=len(bad), conflict_cells=ncells,
                                     unrouted_nets=len(self.unrouted), seconds=dt, pres=pres))
            self.log(f'iter {it + 1:2d}: rerouted {len(todo):3d} nets, {len(bad):3d} in conflict ({ncells} cells), '
                     f'{len(self.unrouted)} with unrouted islands, pres {pres:.2f}, {dt:.1f} s')
            if not bad:
                break
            for net, cells in bad.items():
                for c in cells:
                    if c[0] == 't':
                        self.hist_trk[c[1]].reshape(-1)[c[2]] += p.hist_inc
                    else:
                        self.hist_via.reshape(-1)[c[1]] += p.hist_inc
            pres *= p.pres_mult
            todo = [n for n in nets if n in bad]
        self.stats['total_s'] = time.perf_counter() - t_start
        self.final_conflicts = bad
        return not bad

    # ------------------------------------------------------------------ output
    def solution(self):
        M, P = self.m, self.m.prob
        tracks, vias = [], []
        for net in M.route_nets:
            segs, vs = self.net_geometry(net)
            segs = split_junctions(segs, vs)
            n = P.nets[net]
            for (li, x1, y1, x2, y2, w) in segs:
                tracks.append(dict(net_name=n['name'], layer=M.rl[li], a=[round(x1, 6), round(y1, 6)],
                                   b=[round(x2, 6), round(y2, 6)], width=w))
            for (x, y) in vs:
                vias.append(dict(net_name=n['name'], pos=[x, y], diameter=n['via_diameter'], drill=n['via_drill'],
                                 span=[P.layer_names[0], P.layer_names[-1]]))
        unrouted = []
        for net, ks in self.unrouted.items():
            for k in ks:
                unrouted.append(dict(net_name=P.nets[net]['name'], island_pads=M.net_islands[net][k]['refs']))
        return dict(format='gpuroute-solution', version=1, tracks=tracks, vias=vias, unrouted=unrouted,
                    conflicts={P.nets[n]['name']: len(c) for n, c in getattr(self, 'final_conflicts', {}).items()},
                    stats=dict(self.stats), history=getattr(self, 'history', []))


def split_junctions(segs, vias):
    """Split every segment at each same-layer segment end point or via that lies on its interior (grid-exact), so
    every connection is end-to-end (KiCad reports T-junction stubs as dangling)."""
    pts = defaultdict(set)
    for (li, x1, y1, x2, y2, w) in segs:
        pts[li].add((round(x1, 6), round(y1, 6)))
        pts[li].add((round(x2, 6), round(y2, 6)))
    for (x, y) in vias:
        for li in list(pts):
            pts[li].add((round(x, 6), round(y, 6)))
    out = []
    for (li, x1, y1, x2, y2, w) in segs:
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        cuts = []
        for (px, py) in pts[li]:
            if L2 == 0:
                break
            t = ((px - x1) * dx + (py - y1) * dy) / L2
            if 1e-9 < t < 1 - 1e-9 and abs((px - x1) * dy - (py - y1) * dx) / np.sqrt(L2) < 1e-6:
                cuts.append((t, px, py))
        cuts.sort()
        chain = [(x1, y1)] + [(px, py) for _, px, py in cuts] + [(x2, y2)]
        for a, b in zip(chain, chain[1:]):
            out.append((li, a[0], a[1], b[0], b[1], w))
    return out
