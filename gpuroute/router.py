"""PathFinder negotiated-congestion router over the Model's grid.

Per net a *program* (generator) yields lists of independent search jobs and receives their paths: tree growth for
ordinary nets (one job per step), fan-outs to the plane for plane nets (one job per island, islands with disjoint
fan-out regions in the same round). The scheduler runs a *batch* of nets together: all their pending jobs go to the
core in one call (GPU: one batched launch; CPU: a thread pool over the C++ Dijkstra), so nets in a batch see each
other only through the previous stamps (Jacobi), batches see each other's results (Gauss-Seidel).

Dynamic count maps: cnt_trk[rc][L][x] = number of routed nets whose copper is closer to x than (rc's half width +
clearance), i.e. that a track of class rc centred at x on layer L would violate; cnt_via[rc][x] likewise for a via.
Stamps are unions per net, so a net's own route contributes exactly 1 on its own cells and conflict = cnt - 1.
"""
import time
from collections import defaultdict

import numpy as np

from . import geom
from .core import ptr_array, i32p, f32p
from .model import MARGIN, ATTACH_DEPTH

# grid step directions k (di, dj) shared with the C++ cores; perpendicular-move masks per step axis
DI = (1, -1, 0, 0, 1, 1, -1, -1)
DJ = (0, 0, 1, -1, 1, -1, 1, -1)
ANG = (0, 4, 2, 6, 1, 7, 3, 5)                 # heading in units of 45 degrees
PERP = {0: 0b1100, 1: 0b1100, 2: 0b0011, 3: 0b0011, 4: 0b01100000, 7: 0b01100000, 5: 0b10010000, 6: 0b10010000}
STEP_K = {(DI[k], DJ[k]): k for k in range(8)}


class Params:
    pres0 = 2.0          # present-congestion factor, first iteration (sweep 23 Oct: fastest, same length)
    pres_mult = 2.5
    pres_max = 2000.0     # cap: beyond this the GPU's packed cost field overflows (grc_search_batch -1)
    hist_inc = 1.0       # history added per iteration to a cell in conflict
    via_cost = 1.5       # mm of track equivalent
    wchange = 0.05       # cost of a width change (neck-down) at a cell
    neck_factor = 1.5    # cost multiplier for neck-down cells
    max_iter = 80
    roi_margin = 2.0     # mm around the net's islands
    fan_margin = 1.5     # mm around a plane-net island for its fan-out
    batch = 'gs'         # gs: one net per batch; disjoint: nets with disjoint regions together; jacobi: all nets
    order = 'small-first'
    astar = 1            # A* bound (CPU: A* search; GPU: prune d + h >= best)
    cleanup = 1          # after convergence: reroute every net alone, history off, other nets as hard costs
    cleanup_pres = 1000.0
    smooth = 1           # octilinear smoothing of every same-layer run (fixed: path ends, cells in islands)
    delta = 4.0          # GPU delta-stepping bucket width (cost units = mm); large = plain Bellman-Ford sweeps
    # direction costs (negotiation and polish): per routable layer 'h' (along x), 'v' (along y) or '-' (none)
    pref = '-'
    wrong_way = 1.0      # step factor against a layer's preferred direction
    diag_cost = 1.0      # step factor for 45-degree steps (all layers)
    # polish: after smoothing, every net is re-routed alone (CPU, hard occupancy) with a direction-aware search:
    # bend costs, orthogonal pad / via exits, no acute turns, T-junctions only perpendicular off straight track runs
    polish = 0
    polish_passes = 2
    b45 = 0.5            # mm-equivalent cost of a 45-degree turn
    b90 = 1.5            # ... of a 90-degree turn (two 45s with a short diagonal are cheaper: chamfered corners)
    bexit = 0.5          # diagonal first step out of a pad / via, or diagonal entry into a target
    polish_margin = 3.0  # mm around the net's islands (no full-board fallback in the polish)
    polish_gpu = 1       # GPU backends: the polish's direction-aware search on the GPU (0 = CPU reference)
    pour_penalty = 0.0   # extra step cost factor for routing through a pour-net's pour on its layer (keeps it whole)

    def __init__(self, **kw):
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)


class Job:
    __slots__ = ('net', 'roi', 'src', 'tgt', 'plane', 'vblock', 'pres', 'path', 'cost', 'tag', 'osub', 'smask',
                 'tmask', 'tboxes')

    def __init__(self, net, roi, src, tgt, plane, vblock, pres, tag=None):
        self.net, self.roi, self.src, self.tgt, self.plane, self.vblock, self.pres = net, roi, src, tgt, plane, \
            vblock, pres
        self.path, self.cost, self.tag = None, None, tag
        self.osub = None          # [ns][h][w] uint8: own previous stamp still in the maps (Jacobi batches)
        self.smask = self.tmask = None   # polish: allowed first moves per source / arrival headings per target
        self.tboxes = None        # [n, 4] int32 target boxes (one per target island) for a tighter A* bound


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
        self.stamps = {}                      # net -> list of (array, kind, rc, li, flat idx)
        self.unrouted = {}                    # net -> list of island ids not connected
        self.N = G.nx * G.ny
        self._S = {}
        self.stats = defaultdict(float)
        self.state_layer = np.array([s // M.NV for s in range(M.nr * M.NV)] + [-1], np.int32)
        self.cmat = M.prob.cmat
        self.cell_isl = {}
        for net in M.route_nets:
            d = {}
            for k, a in enumerate(M.attach[net]):
                for c in a.tolist():
                    li = (c // self.N) // M.NV
                    d[li * self.N + c % self.N] = k
            self.cell_isl[net] = d
        self.net_bbox = {}
        for net in M.route_nets:
            cells = np.concatenate([a for a in M.attach[net] if len(a)] or [np.zeros(0, np.int64)]) % self.N
            if len(cells):
                jj, ii = cells // G.nx, cells % G.nx
                self.net_bbox[net] = (int(ii.min()), int(jj.min()), int(ii.max()), int(jj.max()))
        self.base_hist = self.pour_base()
        self.hist_trk[:] = self.base_hist
        self.polishing = False
        self._fmask = {}
        self._polish_old = {}
        if hasattr(core, 'attach'):
            core.attach(self)

    # ------------------------------------------------------------------ search state per net (CPU core)
    def S(self, net):
        if net in self._S:
            return self._S[net]
        M = self.m
        rcs = M.net_rcs[net]
        own, cnt, hist = [], [], []
        for s in range(M.nr * M.NV):
            li, v = s // M.NV, s % M.NV
            own.append(M.own_trk[rcs[v], li])
            cnt.append(self.cnt_trk[rcs[v], li])
            hist.append(self.hist_trk[li])
        own.append(None)
        cnt.append(None)
        hist.append(None)
        S = dict(nx=M.grid.nx, ny=M.grid.ny, ns=M.ns, own_p=ptr_array(own, i32p), cnt_p=ptr_array(cnt, i32p),
                 hist_p=ptr_array(hist, f32p), state_layer=self.state_layer, factor=self.factor(),
                 dirf=np.ascontiguousarray(self.dirf().reshape(-1)),
                 own_via=M.own_via[rcs[0]], cnt_via=self.cnt_via[rcs[0]], hist_via=self.hist_via,
                 keep=(own, cnt, hist))
        self._S[net] = S
        return S

    def factor(self):
        M = self.m
        return np.array([1.0 if s % M.NV == 0 else self.p.neck_factor for s in range(M.nr * M.NV)] + [1.0],
                        np.float32)

    def dirf(self):
        """[ns, 3] float32 step factors (along x, along y, diagonal) per state layer, all >= 1."""
        M, p = self.m, self.p
        prefs = [q.strip() for q in str(p.pref).split(',')] if p.pref else []
        out = np.ones((M.ns, 3), np.float32)
        for s_ in range(M.nr * M.NV):
            li = s_ // M.NV
            pr = prefs[li] if li < len(prefs) else '-'
            out[s_, 2] = p.diag_cost
            if pr == 'h':
                out[s_, 1] = p.wrong_way
            elif pr == 'v':
                out[s_, 0] = p.wrong_way
        assert (out >= 1.0).all(), 'direction factors must be >= 1 (A* bound)'
        return out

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
        plane = M.nr * M.NV
        run, run_s = [], None

        def flush():
            if run_s is not None and run_s < plane and len(run) >= 2:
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
                pour_in = False
                if s == plane and prev_s < plane and net in M.plane_site:   # ends in its pour on this layer: no via
                    pour_in = bool((int(M.plane_site[net].reshape(-1)[c]) >> (1 + prev_s // M.NV)) & 1)
                if not pour_in and (s == plane or prev_s == plane or (s // M.NV) != (prev_s // M.NV)):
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
        """Add (+1) or remove (-1) the net's copper in every routing class's count maps (row spans, gr_stamp).
        self.stamps[net] = int32 [n, 4] spans (map, j, i0, i1): map = rc * nr + li (track maps), nrc * nr + rc (via)."""
        M, P, G = self.m, self.m.prob, self.m.grid
        core = self.core
        nrc = len(M.rcs)
        if delta < 0:
            sp = self.stamps.pop(net, None)
            if sp is not None and len(sp):
                core.apply_spans(G, nrc, M.nr, self.cnt_trk, self.cnt_via, sp, -1)
                if hasattr(core, 'on_stamp4'):
                    core.on_stamp4(sp, -1)
            return
        t0 = time.perf_counter()
        segs, vias = self.net_geometry(net)
        if not segs and not vias:
            self.stamps[net] = np.zeros((0, 4), np.int32)
            return
        nB = P.nets[net]
        sigB = nB['cclass']
        if not hasattr(self, '_rcp_cache'):
            self._rcp_cache = {}
        rcp = self._rcp_cache.get(sigB)
        if rcp is None:
            rcp = np.array([(w, float(self.cmat[sig, sigB]), vd, vdr) for (sig, w, vd, vdr) in M.rcs], np.float64)
            self._rcp_cache[sigB] = rcp
        sp = core.stamp(G, np.array(segs, np.float64), np.array(vias, np.float64), rcp, M.nr,
                        nB['via_diameter'] / 2, nB['via_drill'] / 2, P.rules['hole_clearance'],
                        P.rules['hole_to_hole'], MARGIN, self.cnt_trk, self.cnt_via, +1)
        if hasattr(core, 'on_stamp4') and len(sp):
            core.on_stamp4(sp, +1)
        self.stamps[net] = sp
        self.stats['stamp_s'] += time.perf_counter() - t0

    # ------------------------------------------------------------------ helpers
    def roi(self, cells, margin):
        G = self.m.grid
        c = cells % self.N
        jj, ii = c // G.nx, c % G.nx
        m = int(np.ceil(margin / G.g))
        return (max(0, int(ii.min()) - m), max(0, int(jj.min()) - m),
                min(G.nx, int(ii.max()) + m + 1), min(G.ny, int(jj.max()) + m + 1))

    def cell_box(self, cells):
        c = np.asarray(cells, np.int64) % self.N
        nx = self.m.grid.nx
        jj, ii = c // nx, c % nx
        return (int(ii.min()), int(jj.min()), int(ii.max()), int(jj.max()))

    def full_roi(self):
        return (0, 0, self.m.grid.nx, self.m.grid.ny)

    def tree_cells(self, net, path):
        """Path cells on routing layers, expanded to every width variant that is legal there (cell-major order)."""
        M, N = self.m, self.N
        path = np.asarray(path, np.int64)
        s_arr, c_arr = path // N, path % N
        keep = s_arr < M.nr * M.NV
        li, c = s_arr[keep] // M.NV, c_arr[keep]
        rcs = M.net_rcs[net]
        cand = np.empty((len(c), M.NV), np.int64)
        ok = np.empty((len(c), M.NV), bool)
        own = M.own_trk.reshape(len(M.rcs), M.nr, -1)
        for v in range(M.NV):
            o = own[rcs[v], li, c]
            ok[:, v] = (o == -1) | (o == net)
            cand[:, v] = (li * M.NV + v) * N + c
        return cand[ok].tolist()

    def via_block_cells(self, net, vias):
        """Flat board cells where a new via of `net` would be too close (hole-to-hole) to one of `vias`; the via
        centres themselves stay free so a path may reuse an existing via."""
        P, G = self.m.prob, self.m.grid
        if not vias:
            return np.zeros(0, np.int64)
        r = P.nets[net]['via_drill'] + P.rules['hole_to_hole'] + MARGIN
        idx = self.core.capsule_cells(G, np.array([(x, y, x, y, r) for x, y in vias]))
        centre = [G.ij(x, y) for x, y in vias]
        return idx[~np.isin(idx, [j * G.nx + i for i, j in centre])]

    def vblock(self, roi, cells):
        if len(cells) == 0:
            return None
        G = self.m.grid
        i0, j0, i1, j1 = roi
        jj, ii = cells // G.nx, cells % G.nx
        ok = (ii >= i0) & (ii < i1) & (jj >= j0) & (jj < j1)
        if not ok.any():
            return None
        vb = np.zeros((j1 - j0, i1 - i0), np.uint8)
        vb[jj[ok] - j0, ii[ok] - i0] = 1
        return vb

    def touched_islands(self, net, path, among):
        M, ci = self.m, self.cell_isl[net]
        hit = set()
        for st in path.tolist():
            s, c = st // self.N, st % self.N
            if s < M.nr * M.NV:
                k = ci.get((s // M.NV) * self.N + c)
                if k is not None and k in among:
                    hit.add(k)
        return hit

    # ------------------------------------------------------------------ net programs
    def program(self, net, pres):
        if net in self.m.plane_site:
            return self.prog_plane(net, pres)
        return self.prog_tree(net, pres)

    def prog_tree(self, net, pres):
        M = self.m
        isl, att = M.net_islands[net], M.attach[net]
        unrouted = []
        order = sorted(range(len(isl)), key=lambda k: -len(att[k]))
        start = order[0]
        tree = list(att[start].tolist())
        remaining = set(range(len(isl))) - {start}
        vias = []
        allc = np.concatenate([att[k] for k in range(len(isl)) if len(att[k])] or [np.zeros(1, np.int64)])
        bbox_roi = self.roi(allc, self.p.roi_margin)
        pol = self.polishing
        if pol:
            pm = dict(self.fixed_masks(net))
            rois = (self.roi(np.concatenate([allc, self._polish_old.get(net, allc)]), self.p.polish_margin),)
        else:
            rois = (bbox_roi, self.full_roi())
        while remaining:
            tg = [k for k in remaining if len(att[k])]
            if not tg or not tree:
                unrouted += sorted(remaining)
                break
            tgt = np.concatenate([att[k] for k in tg])
            src = np.array(tree, np.int64)
            path = None
            tboxes = np.array([self.cell_box(att[k]) for k in tg], np.int32)
            for roi in rois:
                vb = self.vblock(roi, self.via_block_cells(net, vias))
                job = Job(net, roi, src, tgt, False, vb, pres)
                job.tboxes = tboxes
                if pol:
                    job.smask, job.tmask = self.lookup_masks(pm, src), self.lookup_masks(pm, tgt)
                jobs = yield [job]
                path = jobs[0].path
                if len(path):
                    break
            if len(path) == 0:
                unrouted += sorted(remaining)
                break
            self.routes[net].append(path)
            vias += self.path_geometry(net, path)[1]
            hit = self.touched_islands(net, path, remaining)
            if not hit:
                raise RuntimeError(f'path for net {net} reached no island')
            for k in hit:
                remaining.discard(k)
                tree += att[k].tolist()
            tree += self.tree_cells(net, path)
            if pol:
                pm.update(self.path_masks(path))
        self._set_unrouted(net, unrouted)

    def prog_plane(self, net, pres):
        M, G = self.m, self.m.grid
        isl, att = M.net_islands[net], M.attach[net]
        done = {k for k, s in enumerate(isl) if s['plane']}
        tree = list(np.concatenate([att[k] for k in done] + [np.zeros(0, np.int64)]).tolist())
        unrouted = [k for k in range(len(isl)) if k not in done and len(att[k]) == 0]
        todo = [k for k in range(len(isl)) if k not in done and len(att[k])]
        vias = []
        # rounds: islands whose fan-out regions (+ hole-to-hole reach) are disjoint go together
        pad = int(np.ceil(0.5 / G.g))
        rois = {k: self.roi(att[k], self.p.fan_margin) for k in todo}
        rounds = []
        for k in todo:
            a = rois[k]
            for rd in rounds:
                if all(a[0] - pad >= b[2] + pad or b[0] - pad >= a[2] + pad or a[1] - pad >= b[3] + pad or
                       b[1] - pad >= a[3] + pad for b in (rois[q] for q in rd)):
                    rd.append(k)
                    break
            else:
                rounds.append([k])
        retry = []
        pol = self.polishing
        pm = dict(self.fixed_masks(net)) if pol else None
        for rd in rounds:
            rd = [k for k in rd if k not in done]
            if not rd:
                continue
            tarr = np.array(tree, np.int64)
            vbc = self.via_block_cells(net, vias)
            js = [Job(net, rois[k], att[k], tarr, True, self.vblock(rois[k], vbc), pres, tag=k) for k in rd]
            if pol:
                tm = self.lookup_masks(pm, tarr)
                for j in js:
                    j.smask, j.tmask = self.lookup_masks(pm, j.src), tm
            jobs = yield js
            for j in jobs:
                k = j.tag
                if len(j.path) == 0:
                    retry.append(k)
                    continue
                self.routes[net].append(j.path)
                vias += self.path_geometry(net, j.path)[1]
                done.add(k)
                done |= self.touched_islands(net, j.path, set(todo))
                tree += self.tree_cells(net, j.path) + att[k].tolist()
                if pol:
                    pm.update(self.path_masks(j.path))
        for k in retry:
            if k in done:
                continue
            ok = False
            for margin in ((5.0,) if pol else (5.0, None)):
                roi = self.roi(att[k], margin) if margin else self.full_roi()
                vb = self.vblock(roi, self.via_block_cells(net, vias))
                tarr = np.array(tree, np.int64)
                job = Job(net, roi, att[k], tarr, True, vb, pres, tag=k)
                if pol:
                    job.smask, job.tmask = self.lookup_masks(pm, job.src), self.lookup_masks(pm, tarr)
                jobs = yield [job]
                if len(jobs[0].path):
                    path = jobs[0].path
                    self.routes[net].append(path)
                    vias += self.path_geometry(net, path)[1]
                    done.add(k)
                    done |= self.touched_islands(net, path, set(todo))
                    tree += self.tree_cells(net, path) + att[k].tolist()
                    if pol:
                        pm.update(self.path_masks(path))
                    ok = True
                    break
            if not ok:
                unrouted.append(k)
        self._set_unrouted(net, unrouted)

    def _set_unrouted(self, net, unrouted):
        if unrouted:
            self.unrouted[net] = unrouted
        else:
            self.unrouted.pop(net, None)

    # ------------------------------------------------------------------ scheduler
    def own_sub(self, net, roi):
        """ROI-local mask of the net's own stamp per state layer (+ via map in the last slot)."""
        M = self.m
        i0, j0, i1, j1 = roi
        out = np.zeros((M.ns, j1 - j0, i1 - i0), np.uint8)
        rcs = M.net_rcs[net]
        sp = self.stamps.get(net)
        if sp is None or not len(sp):
            return out
        ntrk = len(M.rcs) * M.nr
        for v in range(M.NV):
            for li in range(M.nr):
                sel = sp[sp[:, 0] == rcs[v] * M.nr + li][:, 1:]
                if len(sel):
                    self.core.spans_mask(np.ascontiguousarray(sel), roi, out[li * M.NV + v])
        sel = sp[sp[:, 0] == ntrk + rcs[0]][:, 1:]
        if len(sel):
            self.core.spans_mask(np.ascontiguousarray(sel), roi, out[M.ns - 1])
        return out

    def route_batch(self, nets, pres):
        """Gauss-Seidel batch (one net): rip up, route, stamp. Multi-net batch (Jacobi): every net routes against
        the maps as they were (other nets' previous routes included, its own previous stamp subtracted per job),
        then all old stamps are replaced by the new routes."""
        jacobi = len(nets) > 1
        for net in nets:
            if not jacobi:
                self.stamp(net, -1)
            self.routes[net] = []
        gens, pending = {}, {}
        for net in nets:
            g = self.program(net, pres)
            try:
                pending[net] = next(g)
                gens[net] = g
            except StopIteration:
                pass
        while pending:
            flat = [j for js in pending.values() for j in js]
            if jacobi:
                for j in flat:
                    if self.stamps.get(j.net) is not None and len(self.stamps[j.net]):
                        j.osub = self.own_sub(j.net, j.roi)
            t0 = time.perf_counter()
            self.core.run_jobs(self, flat)
            self.stats['search_s'] += time.perf_counter() - t0
            self.stats['searches'] += len(flat)
            self.stats['batches'] += 1
            nxt = {}
            for net, js in pending.items():
                try:
                    nxt[net] = gens[net].send(js)
                except StopIteration:
                    pass
            pending = nxt
        for net in nets:
            if jacobi:
                self.stamp(net, -1)
            self.stamp(net, +1)

    def make_batches(self, nets):
        mode = self.p.batch
        if mode == 'gs':
            return [[n] for n in nets]
        if mode == 'jacobi':
            return [list(nets)]
        reach = int(np.ceil((self.p.roi_margin + 3.0) / self.m.grid.g))
        batches, boxes = [], []
        for n in nets:
            b = self.net_bbox.get(n, (0, 0, 0, 0))
            b = (b[0] - reach, b[1] - reach, b[2] + reach, b[3] + reach)
            for bt, bx in zip(batches, boxes):
                if all(b[0] > c[2] or c[0] > b[2] or b[1] > c[3] or c[1] > b[3] for c in bx):
                    bt.append(n)
                    bx.append(b)
                    break
            else:
                batches.append([n])
                boxes.append([b])
        return batches

    # ------------------------------------------------------------------ conflicts
    def conflicts(self, net):
        """List of conflicting cells of the net's route: ('t', li, cell) / ('v', cell)."""
        M, N = self.m, self.N
        rcs = M.net_rcs[net]
        plane = M.nr * M.NV
        ct = self.cnt_trk.reshape(len(M.rcs), M.nr, -1)
        cv = self.cnt_via[rcs[0]].reshape(-1)
        ps = M.plane_site[net].reshape(-1) if net in M.plane_site else None
        out = []
        for path in self.routes[net]:
            path = np.asarray(path, np.int64)
            if not len(path):
                continue
            s_arr, c_arr = path // N, path % N
            tr = s_arr < plane
            li, v = s_arr // M.NV, s_arr % M.NV
            bad_t = np.zeros(len(path), bool)
            rcv = np.asarray(rcs)[np.where(tr, v, 0)]
            bad_t[tr] = ct[rcv[tr], li[tr], c_arr[tr]] > 1
            bad_v = np.zeros(len(path), bool)
            k = np.nonzero((c_arr[1:] == c_arr[:-1]) & (li[1:] != li[:-1]))[0] + 1
            if len(k):
                kk = k
                if ps is not None:
                    pour = (s_arr[kk] == plane) & (s_arr[kk - 1] < plane)
                    pour &= ((ps[c_arr[kk]].astype(np.int64) >> (1 + li[kk - 1])) & 1).astype(bool)
                    kk = kk[~pour]                            # ends in its pour on that layer: no via here
                bad_v[kk] = cv[c_arr[kk]] > 1
            for i in np.nonzero(bad_t | bad_v)[0].tolist():
                if bad_t[i]:
                    out.append(('t', int(li[i]), int(c_arr[i])))
                if bad_v[i]:
                    out.append(('v', int(c_arr[i])))
        return out

    # ------------------------------------------------------------------ PathFinder
    def save_routes(self, path):
        """Checkpoint: routes + unrouted islands (npz), to resume at the polish with load_routes."""
        d = {}
        for net, ps in self.routes.items():
            for k, a in enumerate(ps):
                d[f'r_{net}_{k}'] = np.asarray(a, np.int64)
        for net, ks in self.unrouted.items():
            d[f'u_{net}'] = np.asarray(ks, np.int64)
        np.savez_compressed(path, **d)

    def load_routes(self, path):
        z = np.load(path)
        rs = defaultdict(dict)
        for key in z.files:
            kind, net, *k = key.split('_')
            if kind == 'r':
                rs[int(net)][int(k[0])] = z[key]
            else:
                self.unrouted[int(net)] = z[key].tolist()
        for net, d in rs.items():
            self.routes[net] = [d[k] for k in sorted(d)]
            self.stamp(net, +1)
        self.hist_trk[:] = self.base_hist
        self.hist_via[:] = 0
        if hasattr(self.core, 'on_hist'):
            self.core.on_hist()

    def run(self, resume=None, save=None):
        """resume: checkpoint from save_routes (skips negotiation, clean-up and smoothing); save: write one after
        smoothing."""
        M, p = self.m, self.p
        nets = list(M.route_nets)
        if p.order == 'small-first':
            def area(n):
                b = self.net_bbox.get(n, (0, 0, 0, 0))
                return (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
            nets.sort(key=area)
        if resume:
            self.load_routes(resume)
            self.history = []
            t_start = time.perf_counter()
            bad = {n: c for n in nets for c in [self.conflicts(n)] if c}
            return self._post(nets, bad, t_start)
        pres = p.pres0
        todo = nets
        t_start = time.perf_counter()
        self.history = []
        bad = {}
        for it in range(p.max_iter):
            t0 = time.perf_counter()
            batches = self.make_batches(todo)
            for b in batches:
                self.route_batch(b, pres)
            bad = {}
            for net in nets:
                c = self.conflicts(net)
                if c:
                    bad[net] = c
            ncells = sum(len(c) for c in bad.values())
            dt = time.perf_counter() - t0
            self.history.append(dict(iter=it + 1, routed=len(todo), batches=len(batches), conflict_nets=len(bad),
                                     conflict_cells=ncells, unrouted_nets=len(self.unrouted), seconds=dt, pres=pres))
            self.log(f'iter {it + 1:2d}: rerouted {len(todo):3d} nets in {len(batches):3d} batches, {len(bad):3d} in '
                     f'conflict ({ncells} cells), {len(self.unrouted)} with unrouted islands, pres {pres:.2f}, '
                     f'{dt:.1f} s')
            if not bad:
                break
            for net, cells in bad.items():
                for c in cells:
                    if c[0] == 't':
                        self.hist_trk[c[1]].reshape(-1)[c[2]] += p.hist_inc
                    else:
                        self.hist_via.reshape(-1)[c[1]] += p.hist_inc
            if hasattr(self.core, 'on_hist'):
                self.core.on_hist()
            pres = min(pres * p.pres_mult, p.pres_max)
            todo = [n for n in nets if n in bad]
        if not bad and p.cleanup:
            t0 = time.perf_counter()
            n = self.cleanup(nets)
            self.stats['cleanup_s'] = time.perf_counter() - t0
            self.log(f'clean-up: {n} of {len(nets)} nets rerouted shorter, {self.stats["cleanup_s"]:.1f} s')
        if not bad and p.smooth:
            t0 = time.perf_counter()
            n0, n1 = self.smooth_all(nets)
            self.stats['smooth_s'] = time.perf_counter() - t0
            self.log(f'smoothing: {n0} -> {n1} track segments, {self.stats["smooth_s"]:.1f} s')
        if save:
            self.save_routes(save)
        return self._post(nets, bad, t_start)

    def _post(self, nets, bad, t_start):
        """Passes after negotiation, clean-up and smoothing: polish, then the post-route optimizer (optimize.py)."""
        p = self.p
        if not bad and p.polish:
            t0 = time.perf_counter()
            for ps_ in range(p.polish_passes):
                n0, n1, nb = self.polish(nets)
                self.log(f'polish pass {ps_ + 1}: {nb} of {len(nets)} nets re-routed cleaner, cost {n0:.0f} -> {n1:.0f}')
                if nb == 0:
                    break
            self.stats['polish_s'] = time.perf_counter() - t0
            self.log(f'polish: {self.stats["polish_s"]:.1f} s')
        bad = {n: c for n in nets for c in [self.conflicts(n)] if c}
        self.stats['total_s'] = time.perf_counter() - t_start
        self.final_conflicts = bad
        return not bad

    # ------------------------------------------------------------------ clean-up
    def route_cost(self, net):
        """Track length + vias * via_cost of the net's current routes (mm)."""
        segs, vias = self.net_geometry(net)
        return sum(np.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in segs) + len(vias) * self.p.via_cost

    def pour_base(self):
        """[nr, ny, nx] float32: pour_penalty inside the pours that count as planes (other nets' tracks there split
        the pour), 0 elsewhere. It is the floor of the history map (negotiation adds to it, clean-up resets to it)."""
        M, G, p = self.m, self.m.grid, self.p
        base = np.zeros((M.nr, G.ny, G.nx), np.float32)
        if p.pour_penalty <= 0:
            return base
        for net, layers in M.pour_layers.items():
            for (L, reg) in M.planes.get(net, []):
                if L not in layers:
                    continue
                li = M.rl.index(L)
                i0, j0, i1, j1 = G.window(*geom.bbox(reg['outer']))
                _, ins, _ = M.region_dist((i0, j0, i1, j1), reg)
                base[li, j0:j1, i0:i1] = np.maximum(base[li, j0:j1, i0:i1], ins * np.float32(p.pour_penalty))
        return base

    def cleanup(self, nets):
        self.hist_trk[:] = self.base_hist
        self.hist_via[:] = 0
        if hasattr(self.core, 'on_hist'):
            self.core.on_hist()
        better = 0
        for net in nets:
            old_routes, old_unr = list(self.routes[net]), self.unrouted.get(net)
            old_cost = self.route_cost(net)
            self.route_batch([net], self.p.cleanup_pres)
            if self.conflicts(net) or self.unrouted.get(net) != old_unr or self.route_cost(net) > old_cost + 1e-9:
                self.stamp(net, -1)
                self.routes[net] = old_routes
                self._set_unrouted(net, old_unr or [])
                self.stamp(net, +1)
            elif self.route_cost(net) < old_cost - 1e-9:
                better += 1
        return better

    # ------------------------------------------------------------------ polish
    def fixed_masks(self, net):
        """{(li, cell): mask} for attach cells on the net's locked straight track bodies: branch off / join them only
        perpendicularly (bit k = step k allowed). Pads, vias, off-grid-angle tracks and free track ends are absent
        (any direction)."""
        if net in self._fmask:
            return self._fmask[net]
        M, G = self.m, self.m.grid
        out, anyc = {}, set()
        for isl in M.net_islands[net]:
            items = [M.items[i] for i in isl['items']]
            for it in items:
                if it['layer'] not in M.rl:
                    continue
                li = M.rl.index(it['layer'])
                i0, j0, i1, j1 = G.window(*geom.bbox(it['pts'], it['r']))
                X, Y = G.coords(i0, j0, i1, j1)
                d = geom.prim_dist(X, Y, it['pts'], it['r'])
                jj, ii = np.nonzero(d <= -ATTACH_DEPTH)
                cells = ((jj + j0) * G.nx + (ii + i0)).tolist()
                k = axis_k(it) if it['kind'] == 'track' else None
                if k is None:
                    anyc.update((li, c) for c in cells)
                    continue
                ends = []
                for e in it['pts']:
                    ex, ey = np.array([e[0]]), np.array([e[1]])
                    if not any(o is not it and o['layer'] == it['layer'] and
                               geom.prim_dist(ex, ey, o['pts'], o['r'])[0] <= 1e-6 for o in items):
                        ends.append(e)
                xs, ys = X[jj, ii], Y[jj, ii]
                near = np.zeros(len(cells), bool)
                for (ex, ey) in ends:
                    near |= np.hypot(xs - ex, ys - ey) <= it['r'] + G.g
                for c, nr in zip(cells, near.tolist()):
                    if nr:
                        anyc.add((li, c))
                    else:
                        out[(li, c)] = out.get((li, c), 0xFF) & PERP[k]
        for key in anyc:
            out.pop(key, None)
        self._fmask[net] = out
        return out

    def path_masks(self, path):
        """{(li, cell): mask} for interior cells of a routed path's straight runs (perpendicular branching only;
        no branching at bends). Vias, width changes and the path's end cells are left open."""
        M, N, nx = self.m, self.N, self.m.grid.nx
        plane = M.nr * M.NV
        s_arr, c_arr = (path // N).tolist(), (path % N).tolist()
        n = len(path)
        out = {}
        for m in range(1, n - 1):
            s, c = s_arr[m], c_arr[m]
            if s >= plane:
                continue
            ks = []
            for a, b in ((m - 1, m), (m, m + 1)):
                if s_arr[a] != s_arr[b] or c_arr[a] == c_arr[b]:
                    ks = None
                    break
                ks.append(STEP_K[(c_arr[b] % nx - c_arr[a] % nx, c_arr[b] // nx - c_arr[a] // nx)])
            if ks is None:
                continue
            out[(s // M.NV, c)] = PERP[ks[0]] & PERP[ks[1]]
        return out

    def lookup_masks(self, pm, states):
        """Masks of states from {(li, cell): mask} (0xFF where absent), vectorised by a sorted key array."""
        if not pm:
            return None
        M, N = self.m, self.N
        st = np.asarray(states, np.int64)
        q = ((st // N) // M.NV) * N + st % N
        keys = np.fromiter((a * N + b for (a, b) in pm.keys()), np.int64, len(pm))
        vals = np.fromiter(pm.values(), np.uint8, len(pm))
        o = np.argsort(keys)
        keys, vals = keys[o], vals[o]
        pos = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
        return np.where(keys[pos] == q, vals[pos], 0xFF).astype(np.uint8)

    def polish_metric(self, net):
        """The polish search's cost of the net's current routes (length x factors + bends + exits + vias)."""
        M, p, G = self.m, self.p, self.m.grid
        N, nx, g = self.N, G.nx, G.g
        plane = M.nr * M.NV
        dirf, fac = self.dirf(), self.factor()
        bend = (0.0, p.b45, p.b90, 1e3, 1e3)
        tot = 0.0
        for path in self.routes[net]:
            s_arr, c_arr = (path // N).tolist(), (path % N).tolist()
            head = None
            for a in range(len(path) - 1):
                sa, sb, ca, cb = s_arr[a], s_arr[a + 1], c_arr[a], c_arr[a + 1]
                if sa == sb:
                    di_, dj_ = cb % nx - ca % nx, cb // nx - ca // nx
                    k = STEP_K[(di_, dj_)]
                    tot += g * (1.0 if k < 4 else 1.41421356) * dirf[sb, 0 if dj_ == 0 else (1 if di_ == 0 else 2)] * fac[sb] \
                        * (1.0 + float(self.hist_trk[sb // M.NV].reshape(-1)[cb]))
                    if head is None:
                        tot += p.bexit if k >= 4 else 0.0
                    else:
                        t = abs(ANG[head] - ANG[k])
                        tot += bend[min(t, 8 - t)]
                    head = k
                elif sa < plane and sb < plane and sa // M.NV == sb // M.NV:
                    tot += p.wchange
                else:
                    tot += p.via_cost
                    head = None
        return tot

    def polish(self, nets):
        """One Gauss-Seidel pass: every net alone with the direction-aware search against the others' copper (hard),
        kept when it is legal, complete and cheaper in the polish metric."""
        from .core import CpuCore
        if not hasattr(self, '_pcpu'):
            self._pcpu = CpuCore(1)
        base = self.core
        self.core = PolishCore(base, self._pcpu)
        self.polishing = True
        c0 = c1 = 0.0
        better = 0
        try:
            for net in nets:
                old_routes, old_unr = list(self.routes[net]), self.unrouted.get(net)
                old_cost = self.polish_metric(net)
                cells = [r % self.N for r in old_routes if len(r)]
                self._polish_old[net] = np.concatenate(cells) if cells else np.zeros(0, np.int64)
                self.route_batch([net], 0.0)
                new_cost = self.polish_metric(net)
                if self.conflicts(net) or self.unrouted.get(net) != old_unr or new_cost > old_cost + 1e-6:
                    self.stamp(net, -1)
                    self.routes[net] = old_routes
                    self._set_unrouted(net, old_unr or [])
                    self.stamp(net, +1)
                    new_cost = old_cost
                elif new_cost < old_cost - 1e-6:
                    better += 1
                c0 += old_cost
                c1 += new_cost
        finally:
            self.core = base
            self.polishing = False
        return c0, c1, better

    # ------------------------------------------------------------------ smoothing
    @staticmethod
    def octi_cells(a, b, variant):
        """Grid cells from a (exclusive) to b (inclusive) along an octilinear 2-segment path: variant 0 diagonal
        first, 1 straight first."""
        (i0, j0), (i1, j1) = a, b
        dx, dy = i1 - i0, j1 - j0
        sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
        nd = min(abs(dx), abs(dy))
        ns_ = max(abs(dx), abs(dy)) - nd
        st = (sx, 0) if abs(dx) > abs(dy) else (0, sy)
        steps = [(sx, sy)] * nd + [st] * ns_ if variant == 0 else [st] * ns_ + [(sx, sy)] * nd
        out, i, j = [], i0, j0
        for (u, v) in steps:
            i += u
            j += v
            out.append((i, j))
        return out

    def smooth_path(self, net, path, fixed):
        M, G, N = self.m, self.m.grid, self.N
        nx = G.nx
        plane = M.nr * M.NV
        s_arr, c_arr = (path // N).tolist(), (path % N).tolist()
        out = []
        k = 0
        n = len(path)
        while k < n:
            s = s_arr[k]
            e = k
            while e + 1 < n and s_arr[e + 1] == s:
                e += 1
            run = [(c % nx, c // nx) for c in c_arr[k:e + 1]]
            if s >= plane or len(run) < 3:
                out += [s * N + j * nx + i for (i, j) in run]
                k = e + 1
                continue
            li, v = s // M.NV, s % M.NV
            rc = M.net_rcs[net][v]
            fx = np.fromiter(((li, run[q][1] * nx + run[q][0]) in fixed for q in range(len(run))), np.uint8, len(run))
            cells = self.core.smooth_run(nx, M.own_trk[rc, li], self.cnt_trk[rc, li], net, np.array(run, np.int32),
                                         fx).tolist()
            out += [s * N + j * nx + i for (i, j) in cells]
            k = e + 1
        return np.array(out, np.int64)

    def smooth_all(self, nets):
        M = self.m
        n0 = n1 = 0
        for net in nets:
            if not self.routes[net]:
                continue
            fixed = set()
            for p in self.routes[net]:
                for c in (int(p[0]), int(p[-1])):
                    s = c // self.N
                    if s < M.nr * M.NV:
                        fixed.add((s // M.NV, c % self.N))
            for a in M.attach[net]:
                for c in a.tolist():
                    fixed.add(((c // self.N) // M.NV, c % self.N))
            old = list(self.routes[net])
            n0 += len(self.net_geometry(net)[0])
            self.stamp(net, -1)
            self.routes[net] = [self.smooth_path(net, p, fixed) for p in old]
            self.stamp(net, +1)
            if self.conflicts(net):
                self.stamp(net, -1)
                self.routes[net] = old
                self.stamp(net, +1)
            n1 += len(self.net_geometry(net)[0])
        return n0, n1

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


def axis_k(it):
    """Step direction k of a straight track item along a grid axis or diagonal (within 0.5 degrees), else None."""
    (ax, ay), (bx, by) = it['pts'][0], it['pts'][-1]
    dx, dy = bx - ax, by - ay
    L = np.hypot(dx, dy)
    if L < 1e-9:
        return None
    a = np.degrees(np.arctan2(dy, dx)) % 180.0
    for ang, k in ((0.0, 0), (180.0, 0), (90.0, 2), (45.0, 4), (135.0, 6)):
        if abs(a - ang) < 0.5:
            return k
    return None


import os as _os
_PLOG = open(_os.environ['GPUROUTE_POLISH_LOG'], 'w') if _os.environ.get('GPUROUTE_POLISH_LOG') else None


class PolishCore:
    """Search core for the polish pass: the CPU direction-aware search; stamping and everything else go to the
    negotiation core (so a CUDA core's device maps stay in sync)."""
    name = 'polish'

    def __init__(self, base, cpu):
        self.base, self.cpu = base, cpu

    def __getattr__(self, k):
        return getattr(self.base, k)

    def run_jobs(self, router, jobs):
        from .core import target_box
        p, g = router.p, router.m.grid.g
        if router.p.polish_gpu and hasattr(self.base, 'plane_idx') and router.m.ns <= 5:
            from .gpu import run_jobs_dir
            t0 = time.perf_counter()
            run_jobs_dir(self.base, router, jobs)
            if _PLOG:
                for j in jobs:
                    i0, j0, i1, j1 = j.roi
                    print(j.net, int(j.plane), (i1 - i0) * (j1 - j0), len(j.src), len(j.tgt), 0,
                          round((time.perf_counter() - t0) * 1e3 / len(jobs), 1), len(j.path), file=_PLOG, flush=True)
            return
        exp = 0
        for j in jobs:
            ps = router.m.plane_site.get(j.net) if j.plane else None
            vb = np.ascontiguousarray(j.vblock) if j.vblock is not None else None
            t0 = time.perf_counter()
            j.path, j.cost, e = self.cpu.search_dir(router.S(j.net), j.net, j.roi, j.src, j.tgt, p.via_cost, p.wchange,
                                                    g, p.b45, p.b90, p.bexit, ps, vb, target_box(router, j),
                                                    j.smask, j.tmask)
            exp += e
            if _PLOG:
                i0, j0, i1, j1 = j.roi
                print(j.net, int(j.plane), (i1 - i0) * (j1 - j0), len(j.src), len(j.tgt), e,
                      round((time.perf_counter() - t0) * 1e3, 1), len(j.path), file=_PLOG, flush=True)
        router.stats['expanded'] += exp
