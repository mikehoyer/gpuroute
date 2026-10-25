"""Re-path pass (25 Oct 2026, owner: "the router needs some work ... the weird staircase trace"): clean, minimal-bend
routes where the negotiation left staircases, wiggles and short layer hops.

Root cause (carrier, STATUS.md '25 Oct: repath'): the negotiation search has no bend cost, so between two cells every
monotone grid path of the same length costs the same and the one it returns is a tie-break; with diag_cost 1.6 >
sqrt 2 a diagonal bundle comes out as Manhattan staircases, and the smoothing turns them into diagonal / orthogonal
micro-stairs where a neighbour is in the way. The polish (direction-aware search, bend costs) re-routes ONE net at a
time against everyone else's copper as hard obstacles: inside a bundle every net is boxed in by its neighbours'
staircases, so none can straighten (on the 25 Oct carrier /USB_PWR_EN kept 129 bends = 238 mm-equivalent of bend
cost, more than its 46 mm length). Not the history (zero there) and not the physics fields.

Fix, per defect window (>= 3 consecutive segments shorter than short_mm with a turn-sense reversal = staircase or
jog; or a same-layer run between two layer changes shorter than hop_mm), windows merged into boxes: a negotiated
polish of the box. Every net with copper in the box has its pieces inside the box cut out (between cut points:
the box edge, pads, branch points; copper outside never moves) and re-routed point to point with the bend-cost
search, all of them together: PathFinder rounds with soft occupancy among the group (cost x (1 + pres * count)),
present cost growing per round, history on a disc round each shared cell; every other net is effectively hard
(its counts raised by 20). A net outside the group that a group net keeps cutting joins the group; a box that does
not converge is retried larger. Pour splits and starved thermal spokes get history and another round. The result is
kept when it is conflict-free, the guards hold and the group has fewer defect segments within a small polish-metric
slack (or the same and a lower metric); otherwise restored exactly. Deterministic: boxes, groups, orders and
searches follow the routes only.
"""
import math
import time
from collections import defaultdict

import numpy as np


def _turn(p, q, r):
    c = (q[0] - p[0]) * (r[1] - q[1]) - (q[1] - p[1]) * (r[0] - q[0])
    return 0 if abs(c) < 1e-12 else (1 if c > 0 else -1)


def defect_windows(R, net, short_mm, hop_mm):
    """[(x0, y0, x1, y1, nseg)] of the net's defects: windows of >= 3 consecutive same-layer segments, each shorter
    than short_mm, with >= 1 turn-sense reversal (staircase / jog), and short layer hops (a same-layer run between two
    layer changes shorter than hop_mm)."""
    out = []
    M = R.m
    N = R.N
    plane = M.nr * M.NV
    for path in R.routes[net]:
        segs, _ = R.path_geometry(net, path)
        # split into same-layer chains in path order
        chains, cur = [], []
        for s in segs:
            if cur and (s[0] != cur[-1][0] or (abs(s[1] - cur[-1][3]) > 1e-9 or abs(s[2] - cur[-1][4]) > 1e-9)):
                chains.append(cur)
                cur = []
            cur.append(s)
        if cur:
            chains.append(cur)
        for ch in chains:
            L = [math.hypot(s[3] - s[1], s[4] - s[2]) for s in ch]
            i = 0
            while i < len(ch):
                if L[i] >= short_mm:
                    i += 1
                    continue
                j = i
                while j + 1 < len(ch) and L[j + 1] < short_mm:
                    j += 1
                if j - i + 1 >= 3:
                    pts = [(ch[i][1], ch[i][2])] + [(s[3], s[4]) for s in ch[i:j + 1]]
                    ts = [t for t in (_turn(pts[m], pts[m + 1], pts[m + 2]) for m in range(len(pts) - 2)) if t]
                    if any(a != b for a, b in zip(ts, ts[1:])):
                        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                        out.append((min(xs), min(ys), max(xs), max(ys), j - i + 1))
                i = j + 1
        # short hops: a run on one layer between two layer changes
        if hop_mm > 0 and len(path) > 2:
            s_arr = (np.asarray(path) // N).tolist()
            c_arr = (np.asarray(path) % N).tolist()
            G = M.grid
            k = 0
            n = len(path)
            while k < n:
                e = k
                while e + 1 < n and s_arr[e + 1] == s_arr[k]:
                    e += 1
                if 0 < k and e < n - 1 and s_arr[k] < plane:
                    li = s_arr[k] // M.NV
                    if s_arr[k - 1] // M.NV != li and s_arr[e + 1] // M.NV != li:
                        xa, ya = G.xy(c_arr[k] % G.nx, c_arr[k] // G.nx)
                        xb, yb = G.xy(c_arr[e] % G.nx, c_arr[e] // G.nx)
                        ln = (e - k) * G.g
                        if ln < hop_mm:
                            out.append((min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb), 2))
                k = e + 1
    return out


def defect_count(R, net, short_mm, hop_mm):
    return sum(w[4] for w in defect_windows(R, net, short_mm, hop_mm))


def _net_boxes(R, net):
    out = []
    for path in R.routes[net]:
        segs, vias = R.path_geometry(net, path)
        for s in segs:
            out.append((min(s[1], s[3]) - s[5] / 2, min(s[2], s[4]) - s[5] / 2,
                        max(s[1], s[3]) + s[5] / 2, max(s[2], s[4]) + s[5] / 2))
        for (x, y) in vias:
            out.append((x - 0.3, y - 0.3, x + 0.3, y + 0.3))
    return out


def _hits(boxes, b):
    return any(not (q[2] < b[0] or q[0] > b[2] or q[3] < b[1] or q[1] > b[3]) for q in boxes)


class PolishCtx:
    """The polish pass's search context (PolishCore, polishing flag, spoke history) for ad-hoc re-routes."""

    def __init__(self, R):
        self.R = R

    def __enter__(self):
        from .core import CpuCore
        from .router import PolishCore
        R = self.R
        if not hasattr(R, '_pcpu'):
            R._pcpu = CpuCore(1)
        self.base = R.core
        R.core = PolishCore(self.base, R._pcpu)
        R.polishing = True
        self.hist_save = None
        if R.p.pour_guard and R.p.spoke_penalty > 0:
            self.hist_save = R.hist_trk.copy()
            R.spoke_history(R.p.spoke_penalty)
            R.hist_changed(self.base)
        return self

    def __exit__(self, *a):
        R = self.R
        R.core = self.base
        R.polishing = False
        if self.hist_save is not None:
            R.hist_trk[:] = self.hist_save
            R.hist_changed(self.base)
        return False

    def reroute(self, net, pres=0.0, roi_cells=None):
        """Re-route one net with the polish search (its old cells kept for the ROI); its current stamp is replaced.
        pres > 0: soft occupancy (other nets' copper costs x (1 + pres * count)). A route that the near-via pass
        cannot complete is retried without it."""
        R = self.R
        cells = [r % R.N for r in R.routes[net] if len(r)]
        if roi_cells is not None:
            cells.append(roi_cells)
        R._polish_old[net] = np.concatenate(cells) if cells else np.zeros(0, np.int64)
        old_unr = R.unrouted.get(net)
        near = R.p.via_near_mm > 0 and net not in R.m.plane_site
        R._near_pass = near
        try:
            R.route_batch([net], pres)
        finally:
            R._near_pass = False
        if near and R.unrouted.get(net) != old_unr and R.unrouted.get(net):
            R.route_batch([net], pres)


def repath(R, nets, short_mm=1.5, hop_mm=3.0, margin_mm=1.0, max_group=16, rounds=2):
    """Group re-route of the defect windows (module doc). Returns dict of counters."""
    t0 = time.perf_counter()
    M = R.m
    movable = [n for n in nets if not R.frozen(n) and n not in M.plane_site and R.routes[n]]
    mset = set(movable)
    st = defaultdict(int)
    done_keys = set()
    for rnd in range(rounds):
        # defect windows -> groups (merged when their boxes overlap)
        wins = []
        for n in movable:
            for w in defect_windows(R, n, short_mm, hop_mm):
                wins.append((w[0] - margin_mm, w[1] - margin_mm, w[2] + margin_mm, w[3] + margin_mm))
        if not wins:
            break
        boxes = []
        for w in sorted(wins):
            for k, b in enumerate(boxes):
                if not (w[2] < b[0] or w[0] > b[2] or w[3] < b[1] or w[1] > b[3]):
                    boxes[k] = (min(b[0], w[0]), min(b[1], w[1]), max(b[2], w[2]), max(b[3], w[3]))
                    break
            else:
                boxes.append(w)
        changed = True
        while changed:                                      # merging can make boxes overlap again
            changed = False
            for a in range(len(boxes)):
                for b in range(a + 1, len(boxes)):
                    p, q = boxes[a], boxes[b]
                    if not (p[2] < q[0] or p[0] > q[2] or p[3] < q[1] or p[1] > q[3]):
                        boxes[a] = (min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), max(p[3], q[3]))
                        del boxes[b]
                        changed = True
                        break
                if changed:
                    break
        nb = {n: _net_boxes(R, n) for n in movable}
        improved = 0
        only = R.p.__dict__.get('_repath_box')               # debug: only the boxes that meet this one
        for box in sorted(boxes):
            if only and (box[2] < only[0] or box[0] > only[2] or box[3] < only[1] or box[1] > only[3]):
                continue
            group = [n for n in movable if _hits(nb[n], box)]
            if not group:
                continue
            if len(group) > max_group:                      # keep the nets with defects first, then the nearest
                bad = [n for n in group if any(_hits([w[:4]], box) for w in defect_windows(R, n, short_mm, hop_mm))]
                rest = [n for n in group if n not in bad]
                group = (bad + rest)[:max_group]
            key = (tuple(group), tuple(round(v, 2) for v in box))
            if key in done_keys:
                continue
            done_keys.add(key)
            st['groups'] += 1
            if R.p.__dict__.get('_repath_log', True):
                R.log(f'repath group {len(group)} nets, box {box[2]-box[0]:.1f} x {box[3]-box[1]:.1f} mm at '
                      f'({box[0]:.1f}, {box[1]:.1f})')
            res = _try_group_neg_local(R, group, box, short_mm, hop_mm, st, movable)
            for grow_mm in (1.0, 2.5):
                if res or st.get('_last_why') != 'neg_no_converge':
                    break
                # stuck at the box edge (cut points too close to a neighbour's kept copper): a larger box
                bx = (box[0] - grow_mm, box[1] - grow_mm, box[2] + grow_mm, box[3] + grow_mm)
                g2 = [n for n in movable if _hits(nb[n], bx)][:max_group + 8]
                st['box_grown'] += 1
                res = _try_group_neg_local(R, g2, bx, short_mm, hop_mm, st, movable)
            if res:
                improved += 1
                nb = {n: _net_boxes(R, n) for n in movable}
        st['improved'] += improved
        if not improved:
            break
    st['time_s'] = round(time.perf_counter() - t0, 1)     # (*_s: run-dependent, route.py moves it to the timing sidecar)
    st.pop('_last_why', None)
    return dict(st)


def _slack(m0, d0, d1):
    """Polish-metric slack for an order that removes defects: removing a defect segment is worth a little length
    (a staircase replaced by a cleaner path around an obstacle), never more than 2 % of the group's cost."""
    return min(0.02 * m0, 0.5 * max(0, d0 - d1))


# ---------------------------------------------------------------------------------------------------------- local
def _cut_ranges(R, net, box_ij):
    """Per path of the net: [(a, b)] index ranges of the path inside the box whose interior may be replaced: the
    ends a, b stay (cut points, path ends, island cells, branch points, plane fan-outs), the cells strictly between
    them carry nothing else (no island cell, no branch of another path, no plane state)."""
    M, N = R.m, R.N
    nx = M.grid.nx
    plane = M.nr * M.NV
    i0, j0, i1, j1 = box_ij
    pin = set()
    for p in R.routes[net]:
        if len(p):
            for c in (int(p[0]), int(p[-1])):
                s = c // N
                if s < plane:
                    pin.add((s // M.NV, c % N))
    for a in M.attach[net]:
        for c in np.asarray(a).tolist():
            pin.add(((c // N) // M.NV, c % N))
    out = []
    for p in R.routes[net]:
        s_arr, c_arr = (np.asarray(p) // N).tolist(), (np.asarray(p) % N).tolist()
        n = len(s_arr)
        ins = [i0 <= c % nx < i1 and j0 <= c // nx < j1 for c in c_arr]
        rngs = []
        k = 0
        while k < n:
            if not ins[k] or s_arr[k] >= plane:
                k += 1
                continue
            a = k
            while k + 1 < n and ins[k + 1] and s_arr[k + 1] < plane:
                k += 1
                if (s_arr[k] // M.NV, c_arr[k]) in pin and k > a:
                    # a pinned cell ends this range and starts the next (unless it is a via's first state)
                    rngs.append((a, k))
                    a = k
            if k > a:
                rngs.append((a, k))
            k += 1
        out.append([(a, b) for (a, b) in rngs if b - a >= 3])
    return out


def _assemble(p, rngs, subs):
    """Path p with the interior of each range replaced by its sub-path (subs[i] runs from p[a] to p[b] inclusive)."""
    out, last = [], 0
    for (a, b), sp in zip(rngs, subs):
        out += list(p[last:a])
        sp = list(sp)
        if out and sp and int(out[-1]) == int(sp[0]):
            sp = sp[1:]                                     # adjacent ranges share their cut cell
        out += sp
        last = b + 1
    out += list(p[last:])
    return np.array(out, np.int64)


def _cont_mask(R, p, k, sense):
    """Heading mask at a cut point p[k] so the new piece continues the kept piece without an acute turn:
    sense +1 (source): allowed first steps (turn <= 90 degrees from the heading arriving at p[k] along p[k-1]);
    sense -1 (target): allowed arrival steps (turn <= 90 degrees into the heading leaving along p[k+1])."""
    from .router import STEP_K, ANG
    N, nx = R.N, R.m.grid.nx
    q = k - 1 if sense > 0 else k + 1
    if q < 0 or q >= len(p) or int(p[q]) // N != int(p[k]) // N:
        return 0xFF
    ca, cb = (int(p[q]) % N, int(p[k]) % N) if sense > 0 else (int(p[k]) % N, int(p[q]) % N)
    h = STEP_K.get((cb % nx - ca % nx, cb // nx - ca // nx))
    if h is None:
        return 0xFF
    m = 0
    for kk in range(8):
        t = abs(ANG[h] - ANG[kk])
        if min(t, 8 - t) <= 2:
            m |= 1 << kk
    return m


# ------------------------------------------------------------------------------- negotiated polish, box-local
def _try_group_neg_local(R, group, box, short_mm, hop_mm, st, movable, margin_mm=1.5, hard_w=20, max_grow=24):
    """Negotiated polish inside the group's box only: each group net's path pieces inside the box (between cut
    points, see _cut_ranges) are re-routed point to point with the direction-aware search, soft occupancy among the
    group, present cost growing and history on shared cells per round (PathFinder with bend costs); every other net
    is effectively hard (counts + hard_w). Copper outside the box never moves. Nets outside the group that a group
    piece keeps cutting through join it (if they have pieces in the box). Kept when it ends conflict-free, the pours
    and thermal spokes are as good as before and the group is better (defects / polish metric); else restored."""
    from .router import Job
    M, G, core = R.m, R.m.grid, R.core
    dbg = R.p.__dict__
    iters = int(dbg.get('_neg_iters', R.p.repath_iters))
    pres0 = float(dbg.get('_neg_pres0', R.p.repath_pres0))
    pres_mult = float(dbg.get('_neg_pres_mult', R.p.repath_pres_mult))
    hist_inc = float(dbg.get('_neg_hist', R.p.repath_hist_inc))
    i0, j0 = G.ij(box[0], box[1])
    i1, j1 = G.ij(box[2], box[3])
    box_ij = (max(0, i0), max(0, j0), min(G.nx, i1 + 1), min(G.ny, j1 + 1))
    mg = int(np.ceil(margin_mm / G.g))
    roi = (max(0, box_ij[0] - mg), max(0, box_ij[1] - mg), min(G.nx, box_ij[2] + mg), min(G.ny, box_ij[3] + mg))
    mset = set(movable)
    old, cuts, pm0, dd0 = {}, {}, {}, {}
    group_ = []
    for n in group:
        c = _cut_ranges(R, n, box_ij)
        if any(c):
            group_.append(n)
            cuts[n] = c
            old[n] = [np.array(p, np.int64) for p in R.routes[n]]
            pm0[n] = R.polish_metric(n)
            dd0[n] = defect_count(R, n, short_mm, hop_mm)
    group = group_
    if not group:
        return False
    gset = set(group)
    nrc = len(M.rcs)
    infl = {}
    subs = {n: {} for n in group}

    def _apply(sp, delta):
        core.apply_spans(G, nrc, M.nr, R.cnt_trk, R.cnt_via, sp, delta)
        if hasattr(core, 'on_stamp4'):
            core.on_stamp4(sp, delta)

    def weigh(delta):
        if delta > 0:
            for n, sp in R.stamps.items():
                if n not in gset and sp is not None and len(sp):
                    infl[n] = sp.copy()
                    _apply(infl[n], +hard_w)
        else:
            for n in list(infl):
                _apply(infl.pop(n), -hard_w)

    def set_routes(n):
        R.stamp(n, -1)
        ps = []
        for pi, p in enumerate(old[n]):
            last = 0
            for ri, (a, b) in enumerate(cuts[n][pi]):
                ps.append(p[last:a + 1])
                sp = subs[n].get((pi, ri))
                if sp is not None:
                    ps.append(sp)
                last = b
            ps.append(p[last:])
        R.routes[n] = [np.asarray(x, np.int64) for x in ps if len(x)]
        R.stamp(n, +1)

    def assemble(n):
        R.stamp(n, -1)
        R.routes[n] = [_assemble(p, cuts[n][pi], [subs[n][(pi, ri)] for ri in range(len(cuts[n][pi]))])
                       for pi, p in enumerate(old[n])]
        R.stamp(n, +1)

    def restore():
        for n in group:
            R.stamp(n, -1)
        for n in group:
            R.routes[n] = [np.array(p, np.int64) for p in old[n]]
            R.stamp(n, +1)

    def grow(n):
        c = _cut_ranges(R, n, box_ij)
        if not any(c):
            return False
        if n in infl:
            _apply(infl.pop(n), -hard_w)
        group.append(n)
        gset.add(n)
        cuts[n] = c
        old[n] = [np.array(p, np.int64) for p in R.routes[n]]
        pm0[n] = R.polish_metric(n)
        dd0[n] = defect_count(R, n, short_mm, hop_mm)
        subs[n] = {}
        return True

    def route_net(n, pres):
        vias = [v for p in R.routes[n] for v in R.path_geometry(n, p)[1]]
        for pi, rngs in enumerate(cuts[n]):
            p = old[n][pi]
            for ri, (a, b) in enumerate(rngs):
                vb = R.vblock(roi, R.via_block_cells(n, vias))
                if R.p.via_near_mm > 0:
                    vb = R.near_vblock(n, roi, vb)
                job = Job(n, roi, np.array([p[a]], np.int64), np.array([p[b]], np.int64), False, vb, pres)
                job.tboxes = np.array([R.cell_box([p[b]])], np.int32)
                if ri > 0 and rngs[ri - 1][1] == a and (pi, ri - 1) in subs[n]:
                    prev = subs[n][(pi, ri - 1)]
                    sm = _cont_mask(R, prev, len(prev) - 1, +1)
                else:
                    sm = _cont_mask(R, p, a, +1)
                nxt_shared = ri + 1 < len(rngs) and rngs[ri + 1][0] == b
                job.smask = np.array([sm], np.uint8)
                job.tmask = np.array([0xFF if nxt_shared else _cont_mask(R, p, b, -1)], np.uint8)
                subs[n].pop((pi, ri), None)
                set_routes(n)
                R.stamp(n, -1)
                R.core.run_jobs(R, [job])
                R.stamp(n, +1)
                path = job.path
                if path is None or not len(path) or int(path[0]) != int(p[a]) or int(path[-1]) != int(p[b]):
                    return False
                subs[n][(pi, ri)] = np.asarray(path, np.int64)
                set_routes(n)
        return True

    hist_t, hist_v = R.hist_trk.copy(), R.hist_via.copy()
    ok = False
    weigh(+hard_w)
    try:
        with PolishCtx(R) as ctx:
            pres, guard_rounds = pres0, 0
            for n in group:
                set_routes(n)                       # the box interiors ripped up
            for it in range(iters):
                routed = True
                for n in list(group):
                    if not route_net(n, pres):
                        routed = False
                        break
                st['neg_iters'] += 1
                if not routed:
                    st['neg_unroutable'] += 1
                    break
                bad = {n: R.conflicts(n) for n in group}
                bad = {n: c for n, c in bad.items() if c}
                if dbg.get('_repath_debug'):
                    R.log(f'    local neg iter {it + 1}: pres {pres:.2f}, {len(bad)} nets in conflict '
                          f'({sum(len(c) for c in bad.values())} cells), group {len(group)} '
                          f'{[(n, sorted(R.blockers(n, c)), [G.xy(x[-1] % G.nx, x[-1] // G.nx) for x in c[:2]]) for n, c in bad.items()] if len(bad) <= 1 else ""}')
                if not bad:
                    weigh(-hard_w)
                    try:
                        for n in group:
                            assemble(n)
                        if R.pour_ok():
                            ok = True
                            break
                        cutters = (R.pour_cutters() if M.pour_layers else set()) & gset
                        cur_sp = R.thermal_spokes()
                        pads = sorted(k for k, (a, b) in enumerate(zip(cur_sp, R._pour_base[1])) if a < min(2, b))
                    finally:
                        if not ok:
                            for n in group:
                                set_routes(n)
                            weigh(+hard_w)
                    guard_rounds += 1
                    for n in sorted(cutters):
                        R.pour_history(n)
                    R.spoke_history(R.p.pour_cut_hist * guard_rounds, pads=pads)
                    R.hist_changed(ctx.base)
                    st['neg_pour_rounds'] += 1
                    continue
                if it >= 2 and len(group) < max_grow:
                    out = set()
                    for n, cs in bad.items():
                        out |= R.blockers(n, cs) - gset
                    for b in sorted(x for x in out if x in mset):
                        if len(group) < max_grow and grow(b):
                            st['neg_grown'] += 1
                            set_routes(b)
                # history on a small disc round every conflict cell (the count maps are not symmetric: the net
                # that causes a conflict may see none on its own cells, so its centre line gets the cost here)
                from .optimize import pitch_of
                for n, cs in bad.items():
                    hr = int(np.ceil(max(R.p.repath_hist_halo, pitch_of(R, n)) / G.g))
                    for c in cs:
                        cell = c[-1]
                        cj, ci = cell // G.nx, cell % G.nx
                        sl = (slice(max(0, cj - hr), cj + hr + 1), slice(max(0, ci - hr), ci + hr + 1))
                        if c[0] == 't':
                            R.hist_trk[c[1]][sl] += np.float32(hist_inc)
                        else:
                            R.hist_via[sl] += np.float32(hist_inc)
                            R.hist_trk[:, sl[0], sl[1]] += np.float32(hist_inc)
                R.hist_changed(ctx.base)
                pres = min(pres * pres_mult, R.p.repath_pres_max)
    finally:
        if not ok:
            weigh(-hard_w)
        R.hist_trk[:], R.hist_via[:] = hist_t, hist_v
        R.hist_changed()
    if not ok and dbg.get('_repath_debug') and 'bad' in dir() and bad:
        for n, cs in bad.items():
            for c in cs[:3]:
                cell = c[-1]
                where = []
                for pi, p in enumerate(old[n]):
                    cc = (np.asarray(p) % R.N).tolist()
                    if cell in cc:
                        k = cc.index(cell)
                        inside = [(a, b) for (a, b) in cuts[n][pi] if a < k < b]
                        where.append((pi, k, len(cc), 'inside-old' if inside else 'kept', cuts[n][pi]))
                insub = [key for key, sp in subs[n].items() if cell in (np.asarray(sp) % R.N).tolist()]
                R.log(f'      conflict {c} of net {n} at {G.xy(cell % G.nx, cell // G.nx)}: old {where}, subs {insub}')
    m0, d0 = sum(pm0.values()), sum(dd0.values())
    why = None
    if not ok:
        why = 'neg_no_converge'
    elif any(R.conflicts_near(n) for n in group):
        why = 'why_conflict'
    else:
        m1 = sum(R.polish_metric(n) for n in group)
        d1 = sum(defect_count(R, n, short_mm, hop_mm) for n in group)
        if not ((d1 < d0 and m1 <= m0 + _slack(m0, d0, d1)) or (d1 <= d0 and m1 < m0 - 1e-6)):
            why = 'why_dearer'
            if dbg.get('_repath_debug'):
                R.log(f'  dearer: defects {d0} -> {d1}, metric {m0:.2f} -> {m1:.2f}')
    st['_last_why'] = why
    if why:
        st[why] += 1
        if dbg.get('_repath_debug') and why != 'why_dearer':
            R.log(f'  rejected: {why}')
        restore()
        st['group_kept_old'] += 1
        return False
    st['defects_removed'] += d0 - d1
    if dbg.get('_repath_debug'):
        R.log(f'  kept: defects {d0} -> {d1}, metric {m0:.2f} -> {m1:.2f}, group {len(group)}')
    return True
