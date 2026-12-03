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
                            out.append((min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb), HOP_W, 'hop'))
                k = e + 1
        # hairpins: arriving on one layer and leaving on the other back the way it came (turn >= 135 degrees)
        for (k, c) in _hairpins(R, path):
            x, y = M.grid.xy(c % M.grid.nx, c // M.grid.nx)
            out.append((x, y, x, y, HAIRPIN_W))
    return out


HOP_W, HAIRPIN_W = 4, 4          # defect units of a short layer hop / a via hairpin (a staircase segment is 1)


def _hairpins(R, path):
    """[(path index of the via's second state, cell)] of the path's hairpin vias."""
    from .router import STEP_K, ANG
    M, N, nx = R.m, R.N, R.m.grid.nx
    plane = M.nr * M.NV
    s_arr, c_arr = (np.asarray(path) // N).tolist(), (np.asarray(path) % N).tolist()
    out = []
    for k in range(2, len(path) - 1):
        a, b = s_arr[k - 1], s_arr[k]
        if a >= plane or b >= plane or a // M.NV == b // M.NV or c_arr[k] != c_arr[k - 1]:
            continue
        if s_arr[k - 2] != a or s_arr[k + 1] != b:
            continue
        p0, p1, q1 = c_arr[k - 2], c_arr[k - 1], c_arr[k + 1]
        hi = STEP_K.get((p1 % nx - p0 % nx, p1 // nx - p0 // nx))
        ho = STEP_K.get((q1 % nx - p1 % nx, q1 // nx - p1 // nx))
        if hi is None or ho is None:
            continue
        t = abs(ANG[hi] - ANG[ho])
        if min(t, 8 - t) >= 3:
            out.append((k, c_arr[k]))
    return out


def defect_vias(R, net, hop_mm):
    """Board cells of the net's hairpin vias and of the vias at both ends of its short hops."""
    M, N = R.m, R.N
    plane = M.nr * M.NV
    out = set()
    for path in R.routes[net]:
        out.update(c for _, c in _hairpins(R, path))
        s_arr, c_arr = (np.asarray(path) // N).tolist(), (np.asarray(path) % N).tolist()
        n, k = len(path), 0
        while k < n:
            e = k
            while e + 1 < n and s_arr[e + 1] == s_arr[k]:
                e += 1
            if 0 < k and e < n - 1 and s_arr[k] < plane:
                li = s_arr[k] // M.NV
                if s_arr[k - 1] // M.NV != li and s_arr[e + 1] // M.NV != li and (e - k) * M.grid.g < hop_mm:
                    out.update((c_arr[k], c_arr[e]))
            k = e + 1
    return out


def defect_count(R, net, short_mm, hop_mm):
    return sum(w[4] for w in defect_windows(R, net, short_mm, hop_mm))


def defect_kinds(R, net, short_mm, hop_mm):
    """(staircase / jog segments, short hops, hairpins) of the net."""
    st = hp = hr = 0
    for w in defect_windows(R, net, short_mm, hop_mm):
        if w[4] == HAIRPIN_W and w[0] == w[2] and w[1] == w[3]:
            hr += 1
        elif w[4] == HOP_W and len(w) > 5:
            hp += 1
        else:
            st += w[4]
    return st, hp, hr


def _net_boxes(R, net):
    out = []
    vr = R.m.rc_via_r(R.m.net_rcs[net][0])
    for path in R.routes[net]:
        segs, vias = R.path_geometry(net, path)
        for s in segs:
            out.append((min(s[1], s[3]) - s[5] / 2, min(s[2], s[4]) - s[5] / 2,
                        max(s[1], s[3]) + s[5] / 2, max(s[2], s[4]) + s[5] / 2))
        for (x, y) in vias:
            out.append((x - vr, y - vr, x + vr, y + vr))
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
            ban = set()
            if R.p.repath_ban:
                for n in group:
                    ban |= defect_vias(R, n, hop_mm)
            res = False
            if ban:
                res = _try_group_neg_local(R, group, box, short_mm, hop_mm, st, movable, ban=ban)
                st['ban_kept' if res else 'ban_rejected'] += 1
            if not res:
                res = _try_group_neg_local(R, group, box, short_mm, hop_mm, st, movable)
            for grow_mm in (1.0, 2.5):
                if res or st.get('_last_why') != 'neg_no_converge':
                    break
                # stuck at the box edge (cut points too close to a neighbour's kept copper): a larger box
                bx = (box[0] - grow_mm, box[1] - grow_mm, box[2] + grow_mm, box[3] + grow_mm)
                cand = [n for n in movable if _hits(nb[n], bx)]
                bad = [n for n in cand if n in group]
                rest = [n for n in cand if n not in group]
                g2 = (bad + rest)[:max_group + 8]
                st['box_grown'] += 1
                res = _try_group_neg_local(R, g2, bx, short_mm, hop_mm, st, movable)
            if res:
                improved += 1
                for n_ in movable:
                    if _hits(nb[n_], (box[0] - 3.0, box[1] - 3.0, box[2] + 3.0, box[3] + 3.0)):
                        nb[n_] = _net_boxes(R, n_)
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
def _try_group_neg_local(R, group, box, short_mm, hop_mm, st, movable, margin_mm=1.5, hard_w=20, max_grow=24,
                         ban=()):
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
    old, cuts, pm0, dd0, kk0 = {}, {}, {}, {}, {}
    group_ = []
    for n in group:
        c = _cut_ranges(R, n, box_ij)
        if any(c):
            group_.append(n)
            cuts[n] = c
            old[n] = [np.array(p, np.int64) for p in R.routes[n]]
            pm0[n] = R.polish_metric(n)
            dd0[n] = defect_count(R, n, short_mm, hop_mm)
            kk0[n] = defect_kinds(R, n, short_mm, hop_mm)
    group = group_
    if not group:
        return False
    gset = set(group)
    nrc = len(M.rcs)
    infl = {}
    subs = {n: {} for n in group}

    def _apply(sp, delta):
        core.apply_spans(G, nrc, M.nr, R.cnt_trk, R.cnt_via_vt, sp, delta, nvt=M.nvt)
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
        kk0[n] = defect_kinds(R, n, short_mm, hop_mm)
        subs[n] = {}
        return True

    def route_net(n, pres):
        for pi, rngs in enumerate(cuts[n]):
            p = old[n][pi]
            for ri, (a, b) in enumerate(rngs):
                subs[n].pop((pi, ri), None)
                set_routes(n)
                vias = [v for rp in R.routes[n] for v in R.path_geometry(n, rp)[1]]
                vb = R.vblock(roi, R.via_block_cells(n, vias))
                if R.p.via_near_mm > 0:
                    vb = R.near_vblock(n, roi, vb)
                if len(ban_cells):
                    if vb is None:
                        vb = np.zeros((roi[3] - roi[1], roi[2] - roi[0]), np.uint8)
                    vb[ban_cells[:, 0], ban_cells[:, 1]] = 1          # no via on a hairpin / hop via (and round it)
                vb = R.apply_pth_portals(n, roi, vb)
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
                R.stamp(n, -1)
                R.core.run_jobs(R, [job])
                R.stamp(n, +1)
                path = job.path
                if path is None or not len(path) or int(path[0]) != int(p[a]) or int(path[-1]) != int(p[b]):
                    return False
                subs[n][(pi, ri)] = np.asarray(path, np.int64)
                set_routes(n)
        return True

    # banned via sites (hairpin / hop vias of the group, a disc of 0.4 mm round each) as (row, col) in the ROI
    bc = []
    rr = int(np.ceil(0.4 / G.g))
    for c in sorted(ban):
        cj, ci = c // G.nx - roi[1], c % G.nx - roi[0]
        for dj in range(-rr, rr + 1):
            for di in range(-rr, rr + 1):
                if di * di + dj * dj <= rr * rr and 0 <= cj + dj < roi[3] - roi[1] and 0 <= ci + di < roi[2] - roi[0]:
                    bc.append((cj + dj, ci + di))
    ban_cells = np.array(bc, np.int64).reshape(-1, 2)
    hist_t, hist_v = R.hist_trk.copy(), R.hist_via_vt.copy()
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
                            vt = c[2] if len(c) > 2 else 0
                            R.hist_via_vt[vt][sl] += np.float32(hist_inc)
                            R.hist_trk[:, sl[0], sl[1]] += np.float32(hist_inc)
                R.hist_changed(ctx.base)
                pres = min(pres * pres_mult, R.p.repath_pres_max)
    finally:
        if not ok:
            weigh(-hard_w)
        R.hist_trk[:], R.hist_via_vt[:] = hist_t, hist_v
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
    k0 = [sum(x) for x in zip(*(kk0[n] for n in group))]
    why = None
    if not ok:
        why = 'neg_no_converge'
    elif any(R.conflicts_near(n) for n in group):
        why = 'why_conflict'
    else:
        m1 = sum(R.polish_metric(n) for n in group)
        d1 = sum(defect_count(R, n, short_mm, hop_mm) for n in group)
        k1 = [sum(x) for x in zip(*(defect_kinds(R, n, short_mm, hop_mm) for n in group))]
        # no kind of defect may grow (a hop is not traded for staircase segments); fewer defects may cost a little
        # length (repath_lambda mm per staircase segment, 4 x that per hop / hairpin), or the same defects less cost
        lam = R.p.repath_lambda
        gain = lam * ((k0[0] - k1[0]) + 4 * (k0[1] - k1[1]) + 4 * (k0[2] - k1[2]))
        if R.p.repath_accept == 'legacy':
            # the 25 Oct rule: fewer defect units within a 2 % / 0.5 mm-per-unit slack, or the same and cheaper
            bad_ = not ((d1 < d0 and m1 <= m0 + _slack(m0, d0, d1)) or (d1 <= d0 and m1 < m0 - 1e-6))
        else:
            bad_ = any(b > a for a, b in zip(k0, k1)) or not ((gain > 0 and m1 <= m0 + gain) or
                                                              (gain == 0 and m1 < m0 - 1e-6))
        if bad_:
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


# ------------------------------------------------------------------------------------- global negotiated polish
def negotiated_polish(R, nets, short_mm=1.5, hop_mm=3.0, iters=30):
    """PathFinder over the whole board with the direction-aware (bend-cost) search (25 Oct 2026, hand routing):
    every non-frozen net is re-routed in full each round with soft occupancy (other nets' copper x (1 + pres *
    count)), present cost growing per round, history on a disc of one pitch round each shared cell; pour splits /
    starved thermal spokes get history rounds as in the negotiation. The negotiation proper has no bend cost, so its
    topology is set by length alone and bundles come out as staircases the one-net-at-a-time polish cannot undo;
    here every net can push through its neighbours at a price and the neighbours move, so the whole layout settles
    on bend-aware paths. Kept when it converges (no conflicts, guards hold) and the board's polish cost + lambda x
    defects drops; otherwise every route is restored exactly. Returns a counters dict."""
    from .optimize import pitch_of
    t0 = time.perf_counter()
    M, G = R.m, R.m.grid
    st = defaultdict(int)
    # plane / pour nets (GND fan-outs, the +5V pour net) keep their routes: their fan-out searches are not tree
    # joins, and the polish rejects most of their re-routes anyway
    movable = [n for n in nets if not R.frozen(n) and R.routes[n] and n not in M.plane_site]
    old = {n: [np.array(p, np.int64) for p in R.routes[n]] for n in movable}
    old_unr = {n: R.unrouted.get(n) for n in movable}

    def objective():
        m = sum(R.polish_metric(n) for n in movable if n not in M.plane_site)
        k = [0, 0, 0]
        for n in movable:
            if n in M.plane_site:
                continue
            for i, x in enumerate(defect_kinds(R, n, short_mm, hop_mm)):
                k[i] += x
        return m, k
    m0, k0 = objective()
    hist_t, hist_v = R.hist_trk.copy(), R.hist_via_vt.copy()
    ok = False
    try:
        with PolishCtx(R) as ctx:
            pres, guard_rounds = R.p.repath_pres0, 0
            fixed, last_bad, same = set(), None, 0
            for it in range(iters):
                for n in movable:
                    if n not in fixed:
                        ctx.reroute(n, pres)
                st['iters'] += 1
                if any(R.unrouted.get(n) != old_unr[n] for n in movable):
                    st['unrouted'] += 1
                bad = {n: c for n in movable for c in [R.conflicts(n)] if c}
                unr = sorted(n for n in movable if R.unrouted.get(n) != old_unr[n])
                R.log(f'negotiated polish {it + 1}: pres {pres:.2f}, {len(bad)} nets in conflict '
                      f'({sum(len(c) for c in bad.values())} cells)'
                      + (f' {sorted(M.prob.nets[n]["name"] for n in bad)}' if len(bad) <= 4 else '')
                      + (f', unrouted changed: {[M.prob.nets[n]["name"] for n in unr]}' if unr else ''))
                if not bad:
                    if _guard_tht(R):
                        ok = True
                        break
                    cutters = _cutters_vs_base(R, movable) if M.pour_layers else set()
                    if not cutters and M.pour_layers and not all(
                            a <= b for a, b in zip(R.pour_islands(), R._pour_base[0])):
                        cutters = set(movable)              # split by several nets together: every net's cells in the
                        st['pour_all'] += 1                 # pours get the history (pour_history acts inside them only)
                    cur_sp = R.thermal_spokes()
                    pads = sorted(k for k, (a, b) in enumerate(zip(cur_sp, R._pour_base[1])) if a < min(2, b)
                                  and R._spoke_kind[k] == 'pth')
                    guard_rounds += 1
                    if guard_rounds <= 3 or guard_rounds % 5 == 0:
                        desc = []
                        for k in pads[:4]:
                            net_, li_, dirs_, _ = R._spokes[k]
                            c_ = next((d_ for d_ in dirs_ if len(d_)), None)
                            if c_ is not None:
                                x_, y_ = G.xy(int(c_[0]) % G.nx, int(c_[0]) // G.nx)
                                desc.append(f'{M.prob.nets[net_]["name"]}@({x_:.1f},{y_:.1f}) {cur_sp[k]}/{R._pour_base[1][k]}')
                        R.log(f'  guard round {guard_rounds}: pour cutters {[M.prob.nets[n]["name"] for n in sorted(cutters)]}, '
                              f'{len(pads)} starved pads {desc}')
                    for n in sorted(cutters):
                        R.pour_history(n)
                    R.spoke_history(R.p.pour_cut_hist * guard_rounds, pads=pads)
                    R.hist_changed(ctx.base)
                    st['guard_rounds'] += 1
                    continue
                # nets stuck in conflict with each other at full pressure: back to their old routes, held fixed
                key = tuple(sorted(bad))
                same = same + 1 if key == last_bad and pres >= R.p.repath_pres_max else 0
                last_bad = key
                if same >= 3:
                    for n in key:
                        R.stamp(n, -1)
                        R.routes[n] = [np.array(p_, np.int64) for p_ in old[n]]
                        R._set_unrouted(n, old_unr[n] or [])
                        R.stamp(n, +1)
                        fixed.add(n)
                    st['stuck_restored'] += len(key)
                    same = 0
                for n, cs in bad.items():
                    hr = int(np.ceil(max(R.p.repath_hist_halo, pitch_of(R, n)) / G.g))
                    for c in cs:
                        cell = c[-1]
                        cj, ci = cell // G.nx, cell % G.nx
                        sl = (slice(max(0, cj - hr), cj + hr + 1), slice(max(0, ci - hr), ci + hr + 1))
                        if c[0] == 't':
                            R.hist_trk[c[1]][sl] += np.float32(R.p.repath_hist_inc)
                        else:
                            vt = c[2] if len(c) > 2 else 0
                            R.hist_via_vt[vt][sl] += np.float32(R.p.repath_hist_inc)
                            R.hist_trk[:, sl[0], sl[1]] += np.float32(R.p.repath_hist_inc)
                R.hist_changed(ctx.base)
                pres = min(pres * R.p.repath_pres_mult, R.p.repath_pres_max)
    finally:
        R.hist_trk[:], R.hist_via_vt[:] = hist_t, hist_v
        R.hist_changed()
    keep = False
    if ok and not any(R.unrouted.get(n) != old_unr[n] for n in movable) \
            and not any(R.conflicts_near(n) for n in movable) and _guard_tht(R):
        m1, k1 = objective()
        lam = R.p.repath_lambda
        j0 = m0 + lam * (k0[0] + 4 * k0[1] + 4 * k0[2])
        j1 = m1 + lam * (k1[0] + 4 * k1[1] + 4 * k1[2])
        st['cost_before'], st['cost_after'] = round(j0, 1), round(j1, 1)
        st['defects_before'], st['defects_after'] = k0, k1
        keep = j1 < j0 - 1e-6
    if not keep:
        for n in movable:
            R.stamp(n, -1)
        for n in movable:
            R.routes[n] = [np.array(p, np.int64) for p in old[n]]
            R._set_unrouted(n, old_unr[n] or [])
            R.stamp(n, +1)
    st['kept'] = int(keep)
    st['converged'] = int(ok)
    st['time_s'] = round(time.perf_counter() - t0, 1)
    return dict(st)


def _guard_tht(R):
    """The post-route guards with the negotiation's thermal rule: no pour split further, and no through-hole pad on a
    zone left with fewer than min(2, before) free spokes (SMD pads left with one spoke are connected solid by the
    caller's DRC step, as after the negotiation)."""
    if not R.p.pour_guard:
        return True
    cur = (R.pour_islands() if R.m.pour_layers else (), R.thermal_spokes())
    ok_p = all(a <= b for a, b in zip(cur[0], R._pour_base[0]))
    ok_t = all(a >= min(2, b) for k, (a, b) in enumerate(zip(cur[1], R._pour_base[1])) if R._spoke_kind[k] == 'pth')
    return ok_p and ok_t


def _cutters_vs_base(R, nets):
    """Nets whose routes split a pour-net pour further than at the start of the post-route passes (R._pour_base),
    i.e. removing the net brings the piece count back down (pour_cutters compares with the unrouted board, which can
    have more pieces than the routed one: the pour net's own tracks join them)."""
    cur = R.pour_islands()
    if all(a <= b for a, b in zip(cur, R._pour_base[0])):
        return set()
    out = set()
    for net in nets:
        if not R.routes[net] or net in R.m.pour_layers:
            continue
        keep = R.routes[net]
        R.routes[net] = []
        R._ver[net] = R._ver.get(net, 0) + 1
        without = R.pour_islands()
        R.routes[net] = keep
        R._ver[net] += 1
        if any(a < b for a, b in zip(without, cur)):
            out.add(net)
    return out
