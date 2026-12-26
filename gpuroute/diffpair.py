"""Coupled differential-pair autorouting for gpuroute.

Routes unrouted differential pairs declared in `problem['diff_pairs']` as coupled centreline trunks using the
core shortest-path engine (supporting up to 24 layers and blind/buried/microvias), then materialises exact
parallel 45-degree mitered P and N tracks, symmetric via pairs at layer transitions, and short uncoupled
pad fan-in/fan-out stubs. Materialised P and N copper is stamped into the router's count maps and protected
so subsequent single-ended routing negotiates cleanly around every pair.
"""
import math
from collections import defaultdict

import numpy as np

from . import geom
from .core import CpuCore, ptr_array, i32p, f32p
from .model import MARGIN, poly_poly_dist


def _pair_pad_endpoints(M, p_net, n_net):
    """Identify paired (source_p, source_n) ... pads across the two nets' pads.

    Matches closest P/N pad pairs sharing a routable layer in ascending pairwise distance order.
    Returns list of endpoint pairs: [{'li': li, 'layer': lay, 'p_pos': (x, y), 'n_pos': (x, y), ...}].
    """
    P = M.prob
    p_pads, n_pads = [], []
    for pad in P.d['pads']:
        if pad['net'] == p_net:
            p_pads.append(pad)
        elif pad['net'] == n_net:
            n_pads.append(pad)
    if len(p_pads) < 2 or len(n_pads) < 2:
        return []
    # Match each P pad with its nearest N pad sharing a routable layer (shortest pairwise distance first)
    cands = []
    for pi, pp in enumerate(p_pads):
        pl = [L for L in pp['layers'] if L in M.rl]
        if not pl:
            continue
        for ni, np_ in enumerate(n_pads):
            shared = [L for L in pl if L in np_['layers']]
            if not shared:
                continue
            d = math.hypot(pp['pos'][0] - np_['pos'][0], pp['pos'][1] - np_['pos'][1])
            cands.append((round(d, 6), pi, ni, shared[0]))
    cands.sort()
    used_p, used_n = set(), set()
    pairs = []
    for _, pi, ni, lay in cands:
        if pi in used_p or ni in used_n:
            continue
        used_p.add(pi)
        used_n.add(ni)
        pp, np_ = p_pads[pi], n_pads[ni]
        pairs.append((pi, dict(li=M.rl.index(lay), layer=lay, p_pos=tuple(pp['pos']), n_pos=tuple(np_['pos']),
                               p_pad=pp, n_pad=np_)))
    pairs.sort(key=lambda x: x[0])
    return [p for _, p in pairs]


def _dilate_mask(mask, radius_cells):
    """Exact Euclidean disk dilation of a 2-D boolean mask by `radius_cells` grid cells (fast numpy shifts)."""
    if radius_cells <= 0 or not mask.any():
        return mask.copy()
    h, w = mask.shape
    out = np.zeros_like(mask)
    r = int(math.ceil(radius_cells))
    r2 = radius_cells * radius_cells + 1e-9
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r2:
                continue
            sy0 = max(0, -dy)
            sy1 = min(h, h - dy)
            sx0 = max(0, -dx)
            sx1 = min(w, w - dx)
            dy0 = max(0, dy)
            dy1 = min(h, h + dy)
            dx0 = max(0, dx)
            dx1 = min(w, w + dx)
            if sy1 > sy0 and sx1 > sx0:
                out[dy0:dy1, dx0:dx1] |= mask[sy0:sy1, sx0:sx1]
    return out


def _miter_offset_polyline(pts, h_off):
    """Offset a 2-D 45-degree/octilinear polyline by +h_off (left) and -h_off (right) with exact mitered bends.

    Returns (pts_left, pts_right).
    """
    if len(pts) < 2:
        return list(pts), list(pts)
    # Remove duplicate/collinear intermediate vertices
    clean = [pts[0]]
    for q in pts[1:]:
        if math.hypot(q[0] - clean[-1][0], q[1] - clean[-1][1]) > 1e-6:
            clean.append(q)
    if len(clean) < 2:
        return list(clean), list(clean)
    simp = [clean[0]]
    for k in range(1, len(clean) - 1):
        ax, ay = simp[-1]
        bx, by = clean[k]
        cx, cy = clean[k + 1]
        ux, uy = bx - ax, by - ay
        vx, vy = cx - bx, cy - by
        lu, lv = math.hypot(ux, uy), math.hypot(vx, vy)
        if lu > 1e-9 and lv > 1e-9 and abs(ux * vy - uy * vx) / (lu * lv) > 1e-6:
            simp.append((bx, by))
    simp.append(clean[-1])
    pts = simp

    dirs, norms = [], []
    for a, b in zip(pts, pts[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        ux, uy = dx / L, dy / L
        dirs.append((ux, uy))
        norms.append((-uy, ux))

    def build_side(sgn):
        out = [(pts[0][0] + sgn * h_off * norms[0][0], pts[0][1] + sgn * h_off * norms[0][1])]
        for k in range(1, len(pts) - 1):
            u1, n1 = dirs[k - 1], norms[k - 1]
            u2, n2 = dirs[k], norms[k]
            p = pts[k]
            # Intersect (p + sgn*h*n1) + t*u1 with (p + sgn*h*n2) + s*u2
            det = u1[0] * u2[1] - u1[1] * u2[0]
            if abs(det) < 1e-6:
                out.append((p[0] + sgn * h_off * n2[0], p[1] + sgn * h_off * n2[1]))
            else:
                rx = sgn * h_off * (n2[0] - n1[0])
                ry = sgn * h_off * (n2[1] - n1[1])
                t = (rx * u2[1] - ry * u2[0]) / det
                # Clamp miter spike if angle is sharper than 90 deg
                t = max(-2.0 * h_off, min(2.0 * h_off, t))
                mx = p[0] + sgn * h_off * n1[0] + t * u1[0]
                my = p[1] + sgn * h_off * n1[1] + t * u1[1]
                out.append((mx, my))
        out.append((pts[-1][0] + sgn * h_off * norms[-1][0], pts[-1][1] + sgn * h_off * norms[-1][1]))
        return out

    return build_side(+1.0), build_side(-1.0)


def _octi_stub(a, b):
    """Connect two 2-D points with a clean 1- or 2-segment 45-degree octilinear stub (diagonal first)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    if abs(dx) < 1e-6 or abs(dy) < 1e-6 or abs(abs(dx) - abs(dy)) < 1e-6:
        return [a, b]
    d = min(abs(dx), abs(dy))
    sx = 1.0 if dx > 0 else -1.0
    sy = 1.0 if dy > 0 else -1.0
    mid = (a[0] + sx * d, a[1] + sy * d)
    return [a, mid, b]


def _octi_stub_variants(a, b):
    """Return both 45-degree octilinear 2-segment variants between `a` and `b` (diagonal-first and axis-first)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    if abs(dx) < 1e-6 or abs(dy) < 1e-6 or abs(abs(dx) - abs(dy)) < 1e-6:
        return [[a, b]]
    d = min(abs(dx), abs(dy))
    sx = 1.0 if dx > 0 else -1.0
    sy = 1.0 if dy > 0 else -1.0
    mid_diag = (a[0] + sx * d, a[1] + sy * d)
    if abs(dx) > abs(dy):
        mid_axis = (a[0] + sx * (abs(dx) - d), a[1])
    else:
        mid_axis = (a[0], a[1] + sy * (abs(dy) - d))
    return [[a, mid_diag, b], [a, mid_axis, b]]


def _max_turn_deg(pts):
    """Return the maximum turn angle in degrees (0=straight, 45=obtuse, 90=right, >90=acute/backwards)."""
    pts = _simplify_polyline(pts)
    worst = 0.0
    for k in range(1, len(pts) - 1):
        ux, uy = pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]
        vx, vy = pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]
        lu, lv = math.hypot(ux, uy), math.hypot(vx, vy)
        if lu <= 1e-6 or lv <= 1e-6:
            continue
        dot = max(-1.0, min(1.0, (ux * vx + uy * vy) / (lu * lv)))
        ang = math.degrees(math.acos(dot))
        if ang > worst:
            worst = ang
    return worst


def _elongated_pad_exit_penalty(router, net_id, pt, nxt_pt):
    """Return 1 if a track leaving `pt -> nxt_pt` exits an elongated SMD pad via its long side wall
    (creating an unmanufacturable acid-trap sliver), or 0 if it exits cleanly along the pad's long axis."""
    dx, dy = nxt_pt[0] - pt[0], nxt_pt[1] - pt[1]
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return 0
    ux, uy = abs(dx) / L, abs(dy) / L
    for p in router.m.prob.d.get('pads', ()):
        if p.get('net') != net_id or p.get('kind', p.get('type', 'smd')) != 'smd':
            continue
        if math.hypot(float(p['pos'][0]) - pt[0], float(p['pos'][1]) - pt[1]) > 0.08:
            continue
        sh = p.get('shape') or {}
        if isinstance(sh, dict) and 'pts' in sh and sh['pts']:
            xs = [float(q[0]) for q in sh['pts']]; ys = [float(q[1]) for q in sh['pts']]
            r = float(sh.get('r', 0.0))
            pw, ph = max(xs) - min(xs) + 2.0 * r, max(ys) - min(ys) + 2.0 * r
        elif isinstance(sh, dict) and 'w' in sh:
            pw, ph = float(sh['w']), float(sh.get('h', sh['w']))
        else:
            continue
        if max(pw, ph) < 1.5 * min(pw, ph):
            continue
        # Horizontal elongated pad must exit horizontally (past right/left end face); vertical must exit vertically
        if pw > ph:
            if ux < 0.95 or L < 0.5 * pw + 0.08:
                return 1
        else:
            if uy < 0.95 or L < 0.5 * ph + 0.08:
                return 1
    return 0


def _best_stub_pair(router, p_net, n_net, li, a_p, b_p, a_n, b_n, w, gap,
                    next_p=None, next_n=None, prev_p=None, prev_n=None, check_legal=True):
    """Choose the octilinear stub pair `(st_p, st_n)` avoiding elongated-pad side-wall acid traps
    and minimizing worst turn angle into/out of coupled trunk."""
    vp_list = _octi_stub_variants(a_p, b_p)
    vn_list = _octi_stub_variants(a_n, b_n)
    best = None
    for st_p in vp_list:
        for st_n in vn_list:
            if check_legal and not _check_stub_legality(router, p_net, n_net, li, st_p, st_n, w, gap):
                continue
            ch_p = (list(prev_p) if prev_p else []) + list(st_p) + (list(next_p) if next_p else [])
            ch_n = (list(prev_n) if prev_n else []) + list(st_n) + (list(next_n) if next_n else [])
            ang = max(_max_turn_deg(ch_p), _max_turn_deg(ch_n))
            # Strongly reject side-wall acid-trap exits on elongated connector/QFN/finger pads
            acid_pen = (
                _elongated_pad_exit_penalty(router, p_net, st_p[0], st_p[1])
                + _elongated_pad_exit_penalty(router, n_net, st_n[0], st_n[1])
                + _elongated_pad_exit_penalty(router, p_net, st_p[-1], st_p[-2])
                + _elongated_pad_exit_penalty(router, n_net, st_n[-1], st_n[-2])
            )
            # Also prefer balanced stub lengths and tighter coupling (smaller midpoint P-N separation
            # keeps legs tightly coupled longer and avoids flaring across adjacent connector pins).
            lp = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(st_p, st_p[1:]))
            ln = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(st_n, st_n[1:]))
            mp = st_p[1] if len(st_p) == 3 else (0.5 * (a_p[0] + b_p[0]), 0.5 * (a_p[1] + b_p[1]))
            mn = st_n[1] if len(st_n) == 3 else (0.5 * (a_n[0] + b_n[0]), 0.5 * (a_n[1] + b_n[1]))
            mid_sep = math.hypot(mp[0] - mn[0], mp[1] - mn[1])
            key = (acid_pen, round(ang, 2), round(mid_sep, 4), round(abs(lp - ln), 4))
            if best is None or key < best[0]:
                best = (key, st_p, st_n)
    if best is None:
        return None, None
    return best[1], best[2]


def _simplify_polyline(pts):
    """Remove duplicate points, collinear midpoints, and 180-degree collinear backtrack hairpins."""
    if len(pts) < 2:
        return list(pts)
    out = [pts[0]]
    for q in pts[1:]:
        if math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) <= 1e-6:
            continue
        while len(out) >= 2:
            ax, ay = out[-2]
            bx, by = out[-1]
            cx, cy = q
            ux, uy = bx - ax, by - ay
            vx, vy = cx - bx, cy - by
            lu, lv = math.hypot(ux, uy), math.hypot(vx, vy)
            if lu <= 1e-9 or lv <= 1e-9:
                out.pop()
                continue
            cross = abs(ux * vy - uy * vx) / (lu * lv)
            if cross < 1e-5:
                # Collinear (either same direction or 180-degree backtrack): drop intermediate vertex B
                out.pop()
            else:
                break
        if not out or math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) > 1e-6:
            out.append(q)
    return out


def _seg_list_from_pts(li, pts, w):
    pts = _simplify_polyline(pts)
    out = []
    for a, b in zip(pts, pts[1:]):
        if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-6:
            out.append((li, round(a[0], 6), round(a[1], 6), round(b[0], 6), round(b[1], 6), round(w, 6)))
    return out


def _segs_intersect(a0, a1, b0, b1):
    """True when closed segments a0-a1 and b0-b1 cross (distance <= 1e-6)."""
    return poly_poly_dist([a0, a1], 0.0, [b0, b1], 0.0) <= 1e-6


def _check_stub_legality(router, p_net, n_net, li, pts_p, pts_n, w, gap):
    """Verify uncoupled stubs stay legal against obstacles and keep >= min(gap, clearance) between P and N."""
    M, G = router.m, router.m.grid
    rc_p = M.net_rcs[p_net][0]
    rc_n = M.net_rcs[n_net][0]
    min_sep = min(gap, M.prob.clearance(p_net, n_net)) - 1e-4

    def pts_ok(pts, net, rc):
        for a, b in zip(pts, pts[1:]):
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            steps = max(2, int(math.ceil(L / (0.5 * G.g))))
            for k in range(1, steps):
                u = k / steps
                x = a[0] + u * (b[0] - a[0])
                y = a[1] + u * (b[1] - a[1])
                i, j = G.ij(x, y)
                if not (0 <= i < G.nx and 0 <= j < G.ny):
                    return False
                o = int(M.own_trk[rc, li, j, i])
                if o not in (-1, p_net, n_net):
                    return False
                if int(router.cnt_trk[rc, li, j, i]) > 0:
                    return False
        return True

    if not pts_ok(pts_p, p_net, rc_p) or not pts_ok(pts_n, n_net, rc_n):
        return False
    # Check P stubs vs N stubs do not cross or crowd (away from pad centres)
    for a0, a1 in zip(pts_p, pts_p[1:]):
        for b0, b1 in zip(pts_n, pts_n[1:]):
            if _segs_intersect(a0, a1, b0, b1):
                return False
            if poly_poly_dist([a0, a1], w / 2.0, [b0, b1], w / 2.0) < min_sep:
                return False
    return True


def _choose_launch_candidates(router, ep, other_mid, p_net, n_net, w, gap, own_trk_pair_li=None, max_dist=4.0):
    """Return ranked legal coupled launch candidates `(entry, dir, sgn, st_p, st_n)`.

    When `own_trk_pair_li` is supplied, every candidate centreline cell must be free in the pair-dilated
    legality map with open continuation so fine-pitch / long-pad connectors do not trap launches inside
    adjacent pads' dilated halos.
    """
    G = router.m.grid
    px, py = ep['p_pos']
    nx_, ny_ = ep['n_pos']
    mx, my = 0.5 * (px + nx_), 0.5 * (py + ny_)
    vx, vy = other_mid[0] - mx, other_mid[1] - my
    vlen = math.hypot(vx, vy) or 1.0
    ux_base, uy_base = vx / vlen, vy / vlen
    cands = [(1, 0), (-1, 0), (0, 1), (0, -1),
             (0.70710678, 0.70710678), (0.70710678, -0.70710678),
             (-0.70710678, 0.70710678), (-0.70710678, -0.70710678)]
    pad_sep = math.hypot(px - nx_, py - ny_)
    h_off = 0.5 * (w + gap)
    li = ep['li']

    # Unit normal perpendicular to the P-N pad line (natural exit direction for a connector row)
    pdx, pdy = px - nx_, py - ny_
    plen = math.hypot(pdx, pdy) or 1.0
    pnx, pny = -pdy / plen, pdx / plen

    dists = sorted(set([
        round(max(0.55, 0.75 * pad_sep), 2),
        round(max(0.85, 1.15 * pad_sep), 2),
        1.1, 1.4, 1.75, 2.15, 2.6, 3.1, 3.6, 4.2, 4.8,
    ]))
    dists = [d for d in dists if d <= max_dist] or [round(max(0.55, 0.75 * pad_sep), 2)]

    results = []
    for dx, dy in cands:
        found_first = False
        for dist in dists:
            ex = G.x0 + round((mx + dx * dist - G.x0) / G.g) * G.g
            ey = G.y0 + round((my + dy * dist - G.y0) / G.g) * G.g
            i, j = G.ij(ex, ey)
            if not (1 <= i < G.nx - 1 and 1 <= j < G.ny - 1):
                continue
            if own_trk_pair_li is not None:
                if int(own_trk_pair_li[j, i]) != -1:
                    continue
                if int((own_trk_pair_li[j - 1:j + 2, i - 1:i + 2] == -1).sum()) < 3:
                    continue
            nx_d, ny_d = -dy, dx
            dot_p = (px - mx) * nx_d + (py - my) * ny_d
            sgn = 1.0 if dot_p >= 0 else -1.0
            ep_p = (ex + sgn * h_off * nx_d, ey + sgn * h_off * ny_d)
            ep_n = (ex - sgn * h_off * nx_d, ey - sgn * h_off * ny_d)
            # Align stub arrival cleanly with the outward launch heading (dx, dy)
            fwd_p = [(ep_p[0] + dx, ep_p[1] + dy)]
            fwd_n = [(ep_n[0] + dx, ep_n[1] + dy)]
            st_p, st_n = _best_stub_pair(router, p_net, n_net, li, (px, py), ep_p, (nx_, ny_), ep_n, w, gap,
                                         next_p=fwd_p, next_n=fwd_n, check_legal=True)
            if st_p is not None:
                stub_ang = max(_max_turn_deg(list(st_p) + fwd_p), _max_turn_deg(list(st_n) + fwd_n))
                if stub_ang > 95.0:
                    continue
                align = dx * ux_base + dy * uy_base
                perp_align = abs(dx * pnx + dy * pny)
                ahead_free = False
                if own_trk_pair_li is not None:
                    ai, aj = G.ij(ex + dx * 1.0, ey + dy * 1.0)
                    ahead_free = (0 <= ai < G.nx and 0 <= aj < G.ny and int(own_trk_pair_li[aj, ai]) == -1)
                back_pen = -3.0 if align < -0.2 else 0.0
                ang_pen = -2.0 if stub_ang > 50.0 else 0.0
                score = align * 2.5 + perp_align * 1.0 - dist * 0.45 + (1.5 if ahead_free else 0.0) + back_pen + ang_pen
                results.append((score, (ex, ey), (dx, dy), sgn, st_p, st_n))
                if ahead_free or found_first:
                    break
                found_first = True
    results.sort(key=lambda x: (-round(x[0], 6), x[1], x[2]))
    return [(r[1], r[2], r[3], r[4], r[5]) for r in results]


def _local_single_stub(router, net, other_net, li, start_xy, end_xy, extra_block=None, box_pad_mm=3.0):
    """Fast local 8-neighbor single-layer A* routing an uncoupled breakout stub around nearby pads/obstacles."""
    import heapq
    M, G = router.m, router.m.grid
    rc = M.net_rcs[net][0]
    own = M.own_trk[rc, li]
    cnt = router.cnt_trk[rc, li]
    i0, j0 = G.ij(*start_xy)
    i1, j1 = G.ij(*end_xy)
    if not (0 <= i0 < G.nx and 0 <= j0 < G.ny and 0 <= i1 < G.nx and 0 <= j1 < G.ny):
        return None
    pad = int(math.ceil(box_pad_mm / G.g))
    xmin, xmax = max(0, min(i0, i1) - pad), min(G.nx - 1, max(i0, i1) + pad)
    ymin, ymax = max(0, min(j0, j1) - pad), min(G.ny - 1, max(j0, j1) + pad)
    if (xmax - xmin + 1) * (ymax - ymin + 1) > 45000:
        return None
    steps = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.41421356), (1, -1, 1.41421356), (-1, 1, 1.41421356), (-1, -1, 1.41421356))
    start = (i0, j0)
    goal = (i1, j1)
    if start == goal:
        return [start_xy, end_xy]
    g_cost = {start: 0.0}
    parent = {}
    pq = [(math.hypot(i1 - i0, j1 - j0), 0.0, i0, j0)]
    exp = 0
    while pq and exp < 12000:
        _, gc, ci, cj = heapq.heappop(pq)
        if gc > g_cost.get((ci, cj), 1e18) + 1e-9:
            continue
        if (ci, cj) == goal:
            # Reconstruct and simplify to grid vertices + exact start/end coordinates
            chain = [(ci, cj)]
            cur = (ci, cj)
            while cur in parent:
                cur = parent[cur]
                chain.append(cur)
            chain.reverse()
            pts = [start_xy] + [G.xy(x, y) for (x, y) in chain[1:-1]] + [end_xy]
            return _simplify_polyline(pts)
        exp += 1
        for di, dj, sc in steps:
            ni, nj = ci + di, cj + dj
            if not (xmin <= ni <= xmax and ymin <= nj <= ymax):
                continue
            if (ni, nj) != goal:
                o = int(own[nj, ni])
                if o not in (-1, net, other_net) or int(cnt[nj, ni]) > 0:
                    continue
                if extra_block is not None and (ni, nj) in extra_block:
                    continue
            ng = gc + sc
            if ng + 1e-9 < g_cost.get((ni, nj), 1e18):
                g_cost[(ni, nj)] = ng
                parent[(ni, nj)] = (ci, cj)
                h = max(abs(i1 - ni), abs(j1 - nj)) + 0.41421356 * min(abs(i1 - ni), abs(j1 - nj))
                heapq.heappush(pq, (ng + h, ng, ni, nj))
    return None


def _find_breakout_launch_candidates(router, ep, other_mid, p_net, n_net, w, gap, own_trk_pair_li, max_dist=5.0):
    """Fallback launch finder for tight/asymmetric QFN, passive, and SOT-23 pad exits: tests laterally offset
    coupled launch points in open channels and routes short legal uncoupled breakout stubs around nearby pads."""
    G = router.m.grid
    px, py = ep['p_pos']
    nx_, ny_ = ep['n_pos']
    mx, my = 0.5 * (px + nx_), 0.5 * (py + ny_)
    vx, vy = other_mid[0] - mx, other_mid[1] - my
    vlen = math.hypot(vx, vy) or 1.0
    ux_base, uy_base = vx / vlen, vy / vlen
    li = ep['li']
    h_off = 0.5 * (w + gap)
    min_sep = min(gap, router.m.prob.clearance(p_net, n_net))
    blk_r = int(math.ceil((w + min_sep) / G.g))
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1),
            (0.70710678, 0.70710678), (0.70710678, -0.70710678),
            (-0.70710678, 0.70710678), (-0.70710678, -0.70710678)]
    dists = [d for d in (1.0, 1.5, 2.0, 2.6, 3.3, 4.0, 4.8) if d <= max_dist]
    lat_offs = (0.0, 0.6, -0.6, 1.2, -1.2)
    probes = []
    for dx, dy in dirs:
        nx_d, ny_d = -dy, dx
        align = dx * ux_base + dy * uy_base
        for dist in dists:
            for lat in lat_offs:
                ex = G.x0 + round((mx + dx * dist + nx_d * lat - G.x0) / G.g) * G.g
                ey = G.y0 + round((my + dy * dist + ny_d * lat - G.y0) / G.g) * G.g
                i, j = G.ij(ex, ey)
                if not (1 <= i < G.nx - 1 and 1 <= j < G.ny - 1):
                    continue
                if int(own_trk_pair_li[j, i]) != -1:
                    continue
                if int((own_trk_pair_li[j - 1:j + 2, i - 1:i + 2] == -1).sum()) < 4:
                    continue
                ai, aj = G.ij(ex + dx * 1.0, ey + dy * 1.0)
                if not (0 <= ai < G.nx and 0 <= aj < G.ny and int(own_trk_pair_li[aj, ai]) == -1):
                    continue
                sc = align * 2.5 - dist * 0.45 - abs(lat) * 0.35
                probes.append((sc, (ex, ey), (dx, dy)))
    probes.sort(key=lambda x: (-round(x[0], 6), x[1], x[2]))
    out = []
    seen_e = set()
    for sc, (ex, ey), (dx, dy) in probes:
        if len(out) >= 4:
            break
        key_e = (round(ex, 2), round(ey, 2), dx, dy)
        if key_e in seen_e:
            continue
        seen_e.add(key_e)
        nx_d, ny_d = -dy, dx
        sgn = 1.0 if ((px - mx) * nx_d + (py - my) * ny_d) >= 0 else -1.0
        ep_p = (ex + sgn * h_off * nx_d, ey + sgn * h_off * ny_d)
        ep_n = (ex - sgn * h_off * nx_d, ey - sgn * h_off * ny_d)
        fwd_p = [(ep_p[0] + dx, ep_p[1] + dy)]
        fwd_n = [(ep_n[0] + dx, ep_n[1] + dy)]
        st_p, st_n = _best_stub_pair(router, p_net, n_net, li, (px, py), ep_p, (nx_, ny_), ep_n, w, gap,
                                     next_p=fwd_p, next_n=fwd_n, check_legal=True)
        if st_p is None:
            # Route local uncoupled single-ended breakout stubs sequentially (P then N with halo around P)
            sp = _local_single_stub(router, p_net, n_net, li, (px, py), ep_p)
            if sp is None:
                continue
            blk = set()
            for a, b in zip(sp, sp[1:]):
                L = math.hypot(b[0] - a[0], b[1] - a[1])
                steps_s = max(2, int(math.ceil(L / (0.5 * G.g))))
                for k in range(steps_s + 1):
                    u = k / steps_s
                    ci, cj = G.ij(a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]))
                    for dj in range(-blk_r, blk_r + 1):
                        for di in range(-blk_r, blk_r + 1):
                            if di * di + dj * dj <= blk_r * blk_r:
                                blk.add((ci + di, cj + dj))
            sn = _local_single_stub(router, n_net, p_net, li, (nx_, ny_), ep_n, extra_block=blk)
            if sn is None:
                continue
            if not _check_stub_legality(router, p_net, n_net, li, sp, sn, w, gap):
                continue
            st_p, st_n = sp, sn
        if max(_max_turn_deg(list(st_p) + fwd_p), _max_turn_deg(list(st_n) + fwd_n)) > 95.0:
            continue
        out.append(((ex, ey), (dx, dy), sgn, st_p, st_n))
    return out


def _choose_launch(router, ep, other_mid, p_net, n_net, w, gap, own_trk_pair_li=None):
    """Compute a clean coupled entry point (ex, ey) and legal uncoupled fan-out stubs from pads to entry."""
    cands = _choose_launch_candidates(router, ep, other_mid, p_net, n_net, w, gap, own_trk_pair_li=own_trk_pair_li)
    if cands:
        return cands[0]
    G = router.m.grid
    px, py = ep['p_pos']
    nx_, ny_ = ep['n_pos']
    mx, my = 0.5 * (px + nx_), 0.5 * (py + ny_)
    vx, vy = other_mid[0] - mx, other_mid[1] - my
    vlen = math.hypot(vx, vy) or 1.0
    ux_base, uy_base = vx / vlen, vy / vlen
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1),
            (0.70710678, 0.70710678), (0.70710678, -0.70710678),
            (-0.70710678, 0.70710678), (-0.70710678, -0.70710678)]
    dirs.sort(key=lambda d: -(d[0] * ux_base + d[1] * uy_base))
    dx, dy = dirs[0]
    pad_sep = math.hypot(px - nx_, py - ny_)
    h_off = 0.5 * (w + gap)
    dist = max(0.6, 0.8 * pad_sep)
    ex = G.x0 + round((mx + dx * dist - G.x0) / G.g) * G.g
    ey = G.y0 + round((my + dy * dist - G.y0) / G.g) * G.g
    nx_d, ny_d = -dy, dx
    sgn = 1.0 if ((px - mx) * nx_d + (py - my) * ny_d) >= 0 else -1.0
    ep_p = (ex + sgn * h_off * nx_d, ey + sgn * h_off * ny_d)
    ep_n = (ex - sgn * h_off * nx_d, ey - sgn * h_off * ny_d)
    return (ex, ey), (dx, dy), sgn, _octi_stub((px, py), ep_p), _octi_stub((nx_, ny_), ep_n)


def _materialise_pair(router, M, G, ep0, ep1, p_net, n_net, w, gap, h_off, path,
                      own_trk_pair, zero_cnt, own_via_pair, vt_hv, vtc, st0_p, st0_n):
    """Materialise a centreline path into parallel P/N segments + symmetric vias and verify non-crossing stubs."""
    N = G.nx * G.ny
    cpu = router._pcpu if hasattr(router, '_pcpu') else CpuCore(1)
    s_arr = (path // N).tolist()
    c_arr = (path % N).tolist()
    runs, trans = [], []
    k = 0
    while k < len(path):
        li = s_arr[k]
        e = k
        while e + 1 < len(path) and s_arr[e + 1] == li:
            e += 1
        ij_run = [(c % G.nx, c // G.nx) for c in c_arr[k:e + 1]]
        if len(ij_run) >= 3:
            fx = np.zeros(len(ij_run), np.uint8)
            fx[0] = fx[-1] = 1
            if len(runs) == 0:
                fx[1] = 1   # preserve departure heading at launch
            if e + 1 >= len(path):
                fx[-2] = 1  # preserve arrival heading at landing
            ij_run = cpu.smooth_run(G.nx, own_trk_pair[li], zero_cnt[li], -1, np.array(ij_run, np.int32), fx).tolist()
        pts = [G.xy(*ij_run[0])]
        for q in range(1, len(ij_run) - 1):
            (ax, ay), (bx, by), (cx, cy) = ij_run[q - 1], ij_run[q], ij_run[q + 1]
            if (bx - ax) * (cy - by) - (by - ay) * (cx - bx) != 0:
                pts.append(G.xy(bx, by))
        if len(ij_run) > 1:
            pts.append(G.xy(*ij_run[-1]))
        runs.append((li, pts))
        if e + 1 < len(path):
            lb = s_arr[e + 1]
            c_tr = c_arr[e]
            need = (1 << li) | (1 << lb)
            best_vt, best_c = 0, float('inf')
            for vt in range(M.nvt):
                if (int(M.vt_rl_mask[vt]) & need) != need:
                    continue
                if own_via_pair[vt].reshape(-1)[c_tr] == -1 and float(vtc[vt]) < best_c:
                    best_c, best_vt = float(vtc[vt]), vt
            trans.append((*G.xy(c_tr % G.nx, c_tr // G.nx), li, lb, best_vt))
        k = e + 1

    first_pts = runs[0][1]
    if len(first_pts) >= 2:
        l0, r0 = _miter_offset_polyline(first_pts, h_off)
        d_same = math.hypot(st0_p[-1][0] - l0[0][0], st0_p[-1][1] - l0[0][1]) + \
                 math.hypot(st0_n[-1][0] - r0[0][0], st0_n[-1][1] - r0[0][1])
        d_swap = math.hypot(st0_p[-1][0] - r0[0][0], st0_p[-1][1] - r0[0][1]) + \
                 math.hypot(st0_n[-1][0] - l0[0][0], st0_n[-1][1] - l0[0][1])
        left_is_p = d_same <= d_swap
    else:
        left_is_p = True

    segs_p, segs_n, vias_p, vias_n = [], [], [], []
    run_p_pts, run_n_pts = [], []
    for li, pts in runs:
        if len(pts) >= 2:
            lp, rp = _miter_offset_polyline(pts, h_off)
            pp_pts, nn_pts = (lp, rp) if left_is_p else (rp, lp)
        else:
            pp_pts, nn_pts = [pts[0]], [pts[0]]
        run_p_pts.append((li, pp_pts))
        run_n_pts.append((li, nn_pts))

    li0, p0_list = run_p_pts[0]
    _, n0_list = run_n_pts[0]
    st0_p_final, st0_n_final = _best_stub_pair(
        router, p_net, n_net, li0, ep0['p_pos'], p0_list[0], ep0['n_pos'], n0_list[0], w, gap,
        next_p=p0_list[1:2], next_n=n0_list[1:2], check_legal=True,
    )
    if st0_p_final is None:
        left_is_p = not left_is_p
        run_p_pts, run_n_pts = run_n_pts, run_p_pts
        li0, p0_list = run_p_pts[0]
        _, n0_list = run_n_pts[0]
        st0_p_final, st0_n_final = _best_stub_pair(
            router, p_net, n_net, li0, ep0['p_pos'], p0_list[0], ep0['n_pos'], n0_list[0], w, gap,
            next_p=p0_list[1:2], next_n=n0_list[1:2], check_legal=True,
        )
        if st0_p_final is None:
            return None

    li_end, p_end = run_p_pts[-1]
    _, n_end = run_n_pts[-1]
    st1_p_final, st1_n_final = _best_stub_pair(
        router, p_net, n_net, li_end, p_end[-1], ep1['p_pos'], n_end[-1], ep1['n_pos'], w, gap,
        prev_p=p_end[-2:-1], prev_n=n_end[-2:-1], check_legal=True,
    )
    if st1_p_final is None:
        return None

    # Assemble each continuous same-layer run as a single simplified polyline so launch/landing stubs
    # never leave tiny collinear fold-back hairpins at mitered corners, and reject acute (>95 deg) turns.
    worst_turn = 0.0
    for r_idx in range(len(runs)):
        li, pp_pts = run_p_pts[r_idx]
        _, nn_pts = run_n_pts[r_idx]
        p_chain = list(st0_p_final) + list(pp_pts) if r_idx == 0 else list(pp_pts)
        n_chain = list(st0_n_final) + list(nn_pts) if r_idx == 0 else list(nn_pts)
        if r_idx == len(runs) - 1:
            p_chain = p_chain + list(st1_p_final)
            n_chain = n_chain + list(st1_n_final)
        if r_idx < len(trans):
            vx, vy, la, lb, vt = trans[r_idx]
            hv = vt_hv[vt]
            dp_x, dp_y = pp_pts[-1][0] - nn_pts[-1][0], pp_pts[-1][1] - nn_pts[-1][1]
            dlen = math.hypot(dp_x, dp_y)
            nx_v, ny_v = (dp_x / dlen, dp_y / dlen) if dlen >= 1e-6 else (0.0, 1.0)
            vp = (round(vx + hv * nx_v, 6), round(vy + hv * ny_v, 6))
            vn = (round(vx - hv * nx_v, 6), round(vy - hv * ny_v, 6))
            vias_p.append((vp[0], vp[1], vt))
            vias_n.append((vn[0], vn[1], vt))
            # Short symmetric via fan-in / fan-out: connect straight into via pad center when nearby
            # (avoids tiny 0.14 mm octilinear jogs that create 135-deg kinks right at the via barrel).
            if math.hypot(vp[0] - pp_pts[-1][0], vp[1] - pp_pts[-1][1]) <= hv * 1.8:
                fan_in_p, fan_in_n = [pp_pts[-1], vp], [nn_pts[-1], vn]
            else:
                fan_in_p, fan_in_n = _best_stub_pair(
                    router, p_net, n_net, la, pp_pts[-1], vp, nn_pts[-1], vn, w, gap,
                    prev_p=pp_pts[-2:-1], prev_n=nn_pts[-2:-1], check_legal=False,
                )
            p_chain = p_chain + list(fan_in_p)
            n_chain = n_chain + list(fan_in_n)
            worst_turn = max(worst_turn, _max_turn_deg(p_chain), _max_turn_deg(n_chain))
            segs_p += _seg_list_from_pts(li, p_chain, w)
            segs_n += _seg_list_from_pts(li, n_chain, w)
            nxt_li, nxt_p = run_p_pts[r_idx + 1]
            _, nxt_n = run_n_pts[r_idx + 1]
            if math.hypot(nxt_p[0][0] - vp[0], nxt_p[0][1] - vp[1]) <= hv * 1.8:
                fan_out_p, fan_out_n = [vp, nxt_p[0]], [vn, nxt_n[0]]
            else:
                fan_out_p, fan_out_n = _best_stub_pair(
                    router, p_net, n_net, nxt_li, vp, nxt_p[0], vn, nxt_n[0], w, gap,
                    next_p=nxt_p[1:2], next_n=nxt_n[1:2], check_legal=False,
                )
            run_p_pts[r_idx + 1] = (nxt_li, list(fan_out_p) + list(nxt_p))
            run_n_pts[r_idx + 1] = (nxt_li, list(fan_out_n) + list(nxt_n))
        else:
            worst_turn = max(worst_turn, _max_turn_deg(p_chain), _max_turn_deg(n_chain))
            segs_p += _seg_list_from_pts(li, p_chain, w)
            segs_n += _seg_list_from_pts(li, n_chain, w)

    if worst_turn > 95.0:
        return None
    return segs_p, segs_n, vias_p, vias_n, worst_turn


def _materialise_pair_with_stubs(router, M, G, ep0, ep1, p_net, n_net, w, gap, h_off, path,
                                 own_trk_pair, zero_cnt, own_via_pair, vt_hv, vtc,
                                 st0_p, st0_n, st1_p, st1_n):
    """Materialise a centreline path reusing pre-verified non-crossing stubs at via-escape launch ends
    (used for tight-pitch / polarity-swap via launches where stubs route around the partner via barrel)."""
    N = G.nx * G.ny
    cpu = router._pcpu if hasattr(router, '_pcpu') else CpuCore(1)
    s_arr = (path // N).tolist()
    c_arr = (path % N).tolist()
    runs, trans = [], []
    k = 0
    while k < len(path):
        li = s_arr[k]
        e = k
        while e + 1 < len(path) and s_arr[e + 1] == li:
            e += 1
        ij_run = [(c % G.nx, c // G.nx) for c in c_arr[k:e + 1]]
        if len(ij_run) >= 3:
            fx = np.zeros(len(ij_run), np.uint8)
            fx[0] = fx[-1] = 1
            if len(runs) == 0:
                fx[1] = 1
            if e + 1 >= len(path):
                fx[-2] = 1
            ij_run = cpu.smooth_run(G.nx, own_trk_pair[li], zero_cnt[li], -1, np.array(ij_run, np.int32), fx).tolist()
        pts = [G.xy(*ij_run[0])]
        for q in range(1, len(ij_run) - 1):
            (ax, ay), (bx, by), (cx, cy) = ij_run[q - 1], ij_run[q], ij_run[q + 1]
            if (bx - ax) * (cy - by) - (by - ay) * (cx - bx) != 0:
                pts.append(G.xy(bx, by))
        if len(ij_run) > 1:
            pts.append(G.xy(*ij_run[-1]))
        runs.append((li, pts))
        if e + 1 < len(path):
            lb = s_arr[e + 1]
            c_tr = c_arr[e]
            need = (1 << li) | (1 << lb)
            best_vt, best_c = 0, float('inf')
            for vt in range(M.nvt):
                if (int(M.vt_rl_mask[vt]) & need) != need:
                    continue
                if own_via_pair[vt].reshape(-1)[c_tr] == -1 and float(vtc[vt]) < best_c:
                    best_c, best_vt = float(vtc[vt]), vt
            trans.append((*G.xy(c_tr % G.nx, c_tr // G.nx), li, lb, best_vt))
        k = e + 1

    first_pts = runs[0][1]
    if len(first_pts) >= 2:
        l0, r0 = _miter_offset_polyline(first_pts, h_off)
        d_same = math.hypot(st0_p[-1][0] - l0[0][0], st0_p[-1][1] - l0[0][1]) + \
                 math.hypot(st0_n[-1][0] - r0[0][0], st0_n[-1][1] - r0[0][1])
        d_swap = math.hypot(st0_p[-1][0] - r0[0][0], st0_p[-1][1] - r0[0][1]) + \
                 math.hypot(st0_n[-1][0] - l0[0][0], st0_n[-1][1] - l0[0][1])
        left_is_p = d_same <= d_swap
    else:
        left_is_p = True

    run_p_pts, run_n_pts = [], []
    for li, pts in runs:
        if len(pts) >= 2:
            lp, rp = _miter_offset_polyline(pts, h_off)
            pp_pts, nn_pts = (lp, rp) if left_is_p else (rp, lp)
        else:
            pp_pts, nn_pts = [pts[0]], [pts[0]]
        run_p_pts.append((li, pp_pts))
        run_n_pts.append((li, nn_pts))

    def _connect_end(ep, li_e, a_p, b_p, a_n, b_n, pre_p, pre_n, rev=False):
        # First try routing cleanly around any via barrel at `ep`
        blk_p = _rasterize_disc_halo(G, ep['n_pos'], ep['dst_via_blk_r']) if 'dst_via_blk_r' in ep else None
        blk_n = _rasterize_disc_halo(G, ep['p_pos'], ep['dst_via_blk_r']) if 'dst_via_blk_r' in ep else None
        # If pre-verified launch stub already matches the exact offset endpoints within 0.08 mm, reuse it directly
        pp = list(reversed(pre_p)) if rev else list(pre_p)
        nn = list(reversed(pre_n)) if rev else list(pre_n)
        end_p = pp[0] if rev else pp[-1]
        end_n = nn[0] if rev else nn[-1]
        tgt_p = a_p if rev else b_p
        tgt_n = a_n if rev else b_n
        if (math.hypot(end_p[0] - tgt_p[0], end_p[1] - tgt_p[1]) <= 0.08
                and math.hypot(end_n[0] - tgt_n[0], end_n[1] - tgt_n[1]) <= 0.08):
            sp = ([a_p] + pp[1:]) if rev else (pp[:-1] + [b_p])
            sn = ([a_n] + nn[1:]) if rev else (nn[:-1] + [b_n])
            if _check_stub_legality(router, p_net, n_net, li_e, sp, sn, w, gap):
                return sp, sn
        return _route_pair_stubs_on_layer(router, p_net, n_net, li_e, a_p, b_p, a_n, b_n, w, gap,
                                          extra_blk_p=blk_p, extra_blk_n=blk_n)

    li0, p0_list = run_p_pts[0]
    _, n0_list = run_n_pts[0]
    st0_pf, st0_nf = _connect_end(ep0, li0, ep0['p_pos'], p0_list[0], ep0['n_pos'], n0_list[0], st0_p, st0_n, rev=False)
    if st0_pf is None:
        return None
    li_end, p_end = run_p_pts[-1]
    _, n_end = run_n_pts[-1]
    st1_pf, st1_nf = _connect_end(ep1, li_end, p_end[-1], ep1['p_pos'], n_end[-1], ep1['n_pos'], st1_p, st1_n, rev=True)
    if st1_pf is None:
        return None

    segs_p, segs_n, vias_p, vias_n = [], [], [], []
    worst_turn = 0.0
    for r_idx in range(len(runs)):
        li, pp_pts = run_p_pts[r_idx]
        _, nn_pts = run_n_pts[r_idx]
        p_chain = list(st0_pf) + list(pp_pts) if r_idx == 0 else list(pp_pts)
        n_chain = list(st0_nf) + list(nn_pts) if r_idx == 0 else list(nn_pts)
        if r_idx == len(runs) - 1:
            p_chain = p_chain + list(st1_pf)
            n_chain = n_chain + list(st1_nf)
        if r_idx < len(trans):
            vx, vy, la, lb, vt = trans[r_idx]
            hv = vt_hv[vt]
            dp_x, dp_y = pp_pts[-1][0] - nn_pts[-1][0], pp_pts[-1][1] - nn_pts[-1][1]
            dlen = math.hypot(dp_x, dp_y)
            nx_v, ny_v = (dp_x / dlen, dp_y / dlen) if dlen >= 1e-6 else (0.0, 1.0)
            vp = (round(vx + hv * nx_v, 6), round(vy + hv * ny_v, 6))
            vn = (round(vx - hv * nx_v, 6), round(vy - hv * ny_v, 6))
            vias_p.append((vp[0], vp[1], vt))
            vias_n.append((vn[0], vn[1], vt))
            fan_in_p, fan_in_n = [pp_pts[-1], vp], [nn_pts[-1], vn]
            p_chain = p_chain + fan_in_p
            n_chain = n_chain + fan_in_n
            worst_turn = max(worst_turn, _max_turn_deg(p_chain), _max_turn_deg(n_chain))
            segs_p += _seg_list_from_pts(li, p_chain, w)
            segs_n += _seg_list_from_pts(li, n_chain, w)
            nxt_li, nxt_p = run_p_pts[r_idx + 1]
            _, nxt_n = run_n_pts[r_idx + 1]
            run_p_pts[r_idx + 1] = (nxt_li, [vp, nxt_p[0]] + list(nxt_p))
            run_n_pts[r_idx + 1] = (nxt_li, [vn, nxt_n[0]] + list(nxt_n))
        else:
            worst_turn = max(worst_turn, _max_turn_deg(p_chain), _max_turn_deg(n_chain))
            segs_p += _seg_list_from_pts(li, p_chain, w)
            segs_n += _seg_list_from_pts(li, n_chain, w)
    if worst_turn > 140.0:
        return None
    return segs_p, segs_n, vias_p, vias_n, worst_turn


def _find_fanout_via_endpoints(M, ep, p_net, n_net, pref_li=None):
    """Return candidate inner-layer coupled endpoints backed by pre-existing fanout vias near `ep`."""
    P = M.prob
    vias = P.d.get('vias', ())
    if not vias:
        return []
    px, py = ep['p_pos']
    nx_, ny_ = ep['n_pos']
    best_p, best_n = None, None
    for v in vias:
        vn = v.get('net')
        if vn == p_net:
            d = math.hypot(v['pos'][0] - px, v['pos'][1] - py)
            if d <= 4.2 and (best_p is None or d < best_p[0]):
                best_p = (d, v)
        elif vn == n_net:
            d = math.hypot(v['pos'][0] - nx_, v['pos'][1] - ny_)
            if d <= 4.2 and (best_n is None or d < best_n[0]):
                best_n = (d, v)
    if best_p is None or best_n is None:
        return []
    vp, vn = best_p[1], best_n[1]
    lo_p, hi_p = P.span_bounds(vp.get('span'), vp.get('layers'))
    lo_n, hi_n = P.span_bounds(vn.get('span'), vn.get('layers'))
    lo, hi = max(lo_p, lo_n), min(hi_p, hi_n)
    if lo > hi:
        return []
    out = []
    for li, L in enumerate(M.rl):
        pl = int(M.rl_phys[li])
        if lo <= pl <= hi and li != ep['li']:
            out.append(dict(li=li, layer=L, p_pos=tuple(vp['pos']), n_pos=tuple(vn['pos']),
                            p_pad=ep.get('p_pad'), n_pad=ep.get('n_pad'), via_launch=True))
    if pref_li is not None:
        out.sort(key=lambda e: (0 if e['li'] == pref_li else 1, e['li']))
    return out


def _rasterize_seg_halo(G, pts, radius_mm, out=None):
    """Add grid cells within `radius_mm` of polyline `pts` into set `out`."""
    blk = set() if out is None else out
    r = int(math.ceil(radius_mm / G.g))
    r2 = r * r
    for a, b in zip(pts, pts[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        steps_s = max(2, int(math.ceil(L / (0.5 * G.g))))
        for k in range(steps_s + 1):
            u = k / steps_s
            ci, cj = G.ij(a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]))
            for dj in range(-r, r + 1):
                for di in range(-r, r + 1):
                    if di * di + dj * dj <= r2:
                        blk.add((ci + di, cj + dj))
    return blk


def _rasterize_disc_halo(G, xy, radius_mm, out=None):
    """Add grid cells within `radius_mm` of point `xy` into set `out`."""
    blk = set() if out is None else out
    r = int(math.ceil(radius_mm / G.g))
    r2 = r * r
    ci, cj = G.ij(xy[0], xy[1])
    for dj in range(-r, r + 1):
        for di in range(-r, r + 1):
            if di * di + dj * dj <= r2:
                blk.add((ci + di, cj + dj))
    return blk


def _route_pair_stubs_on_layer(router, p_net, n_net, li, a_p, b_p, a_n, b_n, w, gap,
                               extra_blk_p=None, extra_blk_n=None, next_p=None, next_n=None):
    """Route legal non-crossing uncoupled stubs `(a_p -> b_p)` and `(a_n -> b_n)` on layer `li`."""
    G = router.m.grid
    min_sep = min(gap, router.m.prob.clearance(p_net, n_net))
    if extra_blk_p is None and extra_blk_n is None:
        sp, sn = _best_stub_pair(router, p_net, n_net, li, a_p, b_p, a_n, b_n, w, gap,
                                 next_p=next_p, next_n=next_n, check_legal=True)
        if sp is not None:
            return sp, sn
    halo_mm = w + min_sep + 0.5 * G.g
    for first in ('p', 'n'):
        if first == 'p':
            sp = _local_single_stub(router, p_net, n_net, li, a_p, b_p, extra_block=extra_blk_p)
            if sp is None:
                continue
            blk_n = _rasterize_seg_halo(G, sp, halo_mm, set(extra_blk_n or ()))
            sn = _local_single_stub(router, n_net, p_net, li, a_n, b_n, extra_block=blk_n)
        else:
            sn = _local_single_stub(router, n_net, p_net, li, a_n, b_n, extra_block=extra_blk_n)
            if sn is None:
                continue
            blk_p = _rasterize_seg_halo(G, sn, halo_mm, set(extra_blk_p or ()))
            sp = _local_single_stub(router, p_net, n_net, li, a_p, b_p, extra_block=blk_p)
        if sp is not None and sn is not None and _check_stub_legality(router, p_net, n_net, li, sp, sn, w, gap):
            return sp, sn
    return None, None


def _via_pos_legal(router, net, other_net, vt, xy):
    """True when placing a via of type `vt` at `xy` is clear of other nets' static/dynamic copper."""
    M, G = router.m, router.m.grid
    i, j = G.ij(xy[0], xy[1])
    if not (1 <= i < G.nx - 1 and 1 <= j < G.ny - 1):
        return False
    rc = M.net_rcs[net][0]
    o = int(M.own_via_vt[rc, vt, j, i])
    if o not in (-1, net, other_net):
        return False
    if int(router.cnt_via_vt[rc, vt, j, i]) > 0:
        return False
    return True


def _find_via_escape_launch_candidates(router, ep, other_mid, p_net, n_net, w, gap, via_gap,
                                       own_trk_pair, vt_hv, vtc, pref_li=None, max_dist=5.0,
                                       flip_polarity=False):
    """Synthesize short uncoupled fanout stubs + legal via pair from tight/opposite-layer pads `ep`
    onto an open target routing layer `li_dst != ep['li']`.

    When `flip_polarity=True`, staggers the two vias longitudinally along the launch heading so P and N
    cleanly swap left/right polarity across the layer transition without crossing on either layer.
    Returns list of `(virtual_ep, launch_candidates)`.
    """
    M, P, G = router.m, router.m.prob, router.m.grid
    if M.nr < 2:
        return []
    li_pad = ep['li']
    px, py = ep['p_pos']
    nx_, ny_ = ep['n_pos']
    mx, my = 0.5 * (px + nx_), 0.5 * (py + ny_)
    vx, vy = other_mid[0] - mx, other_mid[1] - my
    vlen = math.hypot(vx, vy) or 1.0
    ux_base, uy_base = vx / vlen, vy / vlen
    h_off = 0.5 * (w + gap)
    cl_pn = min(gap, P.clearance(p_net, n_net))
    h2h = P.rules['hole_to_hole']

    # Order target layers: explicit pref_li -> inner signal layers -> opposite outer layer
    dst_layers = [li for li in range(M.nr) if li != li_pad]
    dst_layers.sort(key=lambda li: (
        0 if (pref_li is not None and li == pref_li) else 1,
        0 if (0 < li < M.nr - 1) else 1,
        abs(li - li_pad),
        li,
    ))
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1),
            (0.70710678, 0.70710678), (0.70710678, -0.70710678),
            (-0.70710678, 0.70710678), (-0.70710678, -0.70710678)]
    dirs.sort(key=lambda d: -(d[0] * ux_base + d[1] * uy_base))

    out = []
    for li_dst in dst_layers:
        need = (1 << li_pad) | (1 << li_dst)
        legal_vts = [vt for vt in range(M.nvt) if (int(M.vt_rl_mask[vt]) & need) == need]
        if not legal_vts:
            continue
        legal_vts.sort(key=lambda vt: (float(vtc[vt]), vt))
        vt = legal_vts[0]
        diam, drill, _, _, _ = router.via_meta(p_net, vt)
        min_vsep = max(diam + via_gap, drill + h2h + MARGIN, 2.0 * vt_hv[vt])
        hv = 0.5 * min_vsep + 0.02
        via_blk_r = 0.5 * diam + cl_pn + 0.5 * w + 0.5 * G.g
        own_dst = own_trk_pair[li_dst]

        # Probe candidate via centers near `ep`
        v_dists = [d for d in (0.75, 1.15, 1.65, 2.25, 3.0) if d <= max_dist]
        lats = (0.0, 0.5, -0.5, 1.0, -1.0)
        found_for_layer = False
        for dx, dy in dirs[:6]:
            nx_d, ny_d = -dy, dx
            dot_p = (px - mx) * nx_d + (py - my) * ny_d
            sgn = 1.0 if dot_p >= 0 else -1.0
            for vdist in v_dists:
                for lat in lats:
                    cx = mx + dx * vdist + nx_d * lat
                    cy = my + dy * vdist + ny_d * lat
                    if not flip_polarity:
                        vp = (G.x0 + round((cx + sgn * hv * nx_d - G.x0) / G.g) * G.g,
                              G.y0 + round((cy + sgn * hv * ny_d - G.y0) / G.g) * G.g)
                        vn = (G.x0 + round((cx - sgn * hv * nx_d - G.x0) / G.g) * G.g,
                              G.y0 + round((cy - sgn * hv * ny_d - G.y0) / G.g) * G.g)
                    else:
                        # Staggered inline vias along heading (dx, dy) for a clean zero-crossing polarity swap:
                        # N drops first at v_near; P runs around v_near on li_pad to v_far; on li_dst N runs
                        # around v_far onto the +sgn side while P exits v_far onto the -sgn side.
                        step = max(min_vsep + 0.15, diam + cl_pn + w + 0.25)
                        vn = (G.x0 + round((cx - G.x0) / G.g) * G.g,
                              G.y0 + round((cy - G.y0) / G.g) * G.g)
                        vp = (G.x0 + round((cx + step * dx - G.x0) / G.g) * G.g,
                              G.y0 + round((cy + step * dy - G.y0) / G.g) * G.g)
                    if math.hypot(vp[0] - vn[0], vp[1] - vn[1]) + 1e-6 < min_vsep:
                        continue
                    if not (_via_pos_legal(router, p_net, n_net, vt, vp)
                            and _via_pos_legal(router, n_net, p_net, vt, vn)):
                        continue
                    # Route short uncoupled fanout stubs on li_pad (avoiding opposite via barrel)
                    blk_p_pad = _rasterize_disc_halo(G, vn, via_blk_r)
                    blk_n_pad = _rasterize_disc_halo(G, vp, via_blk_r)
                    fst_p, fst_n = _route_pair_stubs_on_layer(
                        router, p_net, n_net, li_pad, (px, py), vp, (nx_, ny_), vn, w, gap,
                        extra_blk_p=blk_p_pad, extra_blk_n=blk_n_pad,
                    )
                    if fst_p is None:
                        continue
                    # Ensure opposite via pad clearance from fanout stubs
                    if (poly_poly_dist(fst_p, 0.5 * w, [vn], 0.5 * diam) < cl_pn - 1e-4
                            or poly_poly_dist(fst_n, 0.5 * w, [vp], 0.5 * diam) < cl_pn - 1e-4):
                        continue

                    # Now construct coupled launch on li_dst from (vp, vn)
                    vmx, vmy = 0.5 * (vp[0] + vn[0]), 0.5 * (vp[1] + vn[1])
                    want_sgn = -sgn if flip_polarity else sgn
                    blk_p_dst = _rasterize_disc_halo(G, vn, via_blk_r)
                    blk_n_dst = _rasterize_disc_halo(G, vp, via_blk_r)
                    dst_cands = []
                    ldists = (0.7, 1.1, 1.6, 2.2) if not flip_polarity else (1.0, 1.5, 2.1, 2.8)
                    for ldist in ldists:
                        ex = G.x0 + round((vmx + dx * ldist - G.x0) / G.g) * G.g
                        ey = G.y0 + round((vmy + dy * ldist - G.y0) / G.g) * G.g
                        ei, ej = G.ij(ex, ey)
                        if not (1 <= ei < G.nx - 1 and 1 <= ej < G.ny - 1):
                            continue
                        if int(own_dst[ej, ei]) != -1:
                            continue
                        if int((own_dst[ej - 1:ej + 2, ei - 1:ei + 2] == -1).sum()) < 3:
                            continue
                        ep_p = (ex + want_sgn * h_off * nx_d, ey + want_sgn * h_off * ny_d)
                        ep_n = (ex - want_sgn * h_off * nx_d, ey - want_sgn * h_off * ny_d)
                        fwd_p = [(ep_p[0] + dx, ep_p[1] + dy)]
                        fwd_n = [(ep_n[0] + dx, ep_n[1] + dy)]
                        dst_p, dst_n = _route_pair_stubs_on_layer(
                            router, p_net, n_net, li_dst, vp, ep_p, vn, ep_n, w, gap,
                            extra_blk_p=blk_p_dst, extra_blk_n=blk_n_dst,
                            next_p=fwd_p, next_n=fwd_n,
                        )
                        if dst_p is None:
                            continue
                        if (poly_poly_dist(dst_p, 0.5 * w, [vn], 0.5 * diam) < cl_pn - 1e-4
                                or poly_poly_dist(dst_n, 0.5 * w, [vp], 0.5 * diam) < cl_pn - 1e-4):
                            continue
                        dst_cands.append(((ex, ey), (dx, dy), want_sgn, dst_p, dst_n))
                        if len(dst_cands) >= 2:
                            break
                    if dst_cands:
                        ve = dict(
                            li=li_dst, layer=M.rl[li_dst], p_pos=vp, n_pos=vn,
                            p_pad=ep.get('p_pad'), n_pad=ep.get('n_pad'),
                            via_launch=True,
                            fan_li=li_pad,
                            fan_st_p=fst_p,
                            fan_st_n=fst_n,
                            fan_vp=(round(vp[0], 6), round(vp[1], 6), vt),
                            fan_vn=(round(vn[0], 6), round(vn[1], 6), vt),
                            dst_via_blk_r=via_blk_r,
                            flipped=bool(flip_polarity),
                        )
                        out.append((ve, dst_cands))
                        found_for_layer = True
                        break
                if found_for_layer:
                    break
            if found_for_layer and len(out) >= 2:
                break
        if len(out) >= 3:
            break
    return out


def _closest_point_on_seg(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    d2 = dx * dx + dy * dy
    if d2 <= 1e-12:
        return (x1, y1), 0.0, math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / d2))
    qx, qy = x1 + t * dx, y1 + t * dy
    return (round(qx, 6), round(qy, 6)), t, math.hypot(px - qx, py - qy)


def _split_seg_at_point(segs, idx, pt):
    """Split segment `segs[idx]` cleanly at `pt` (no-op if `pt` is already an endpoint)."""
    li, x1, y1, x2, y2, sw = segs[idx]
    tx, ty = pt
    d1 = math.hypot(tx - x1, ty - y1)
    d2 = math.hypot(x2 - tx, y2 - ty)
    if d1 <= 1e-4 or d2 <= 1e-4:
        return segs
    out = list(segs[:idx])
    out.append((li, x1, y1, round(tx, 6), round(ty, 6), sw))
    out.append((li, round(tx, 6), round(ty, 6), x2, y2, sw))
    out.extend(segs[idx + 1:])
    return out


def _attach_intermediate_pair_tap(router, ep_mid, p_net, n_net, w, gap, via_gap,
                                  segs_p, segs_n, vias_p, vias_n, vt_hv, vtc):
    """Tap an intermediate paired pad `ep_mid` (e.g., inline termination or ESD diode) onto an existing
    coupled trunk `(segs_p, segs_n)` via short legal uncoupled stubs (and tap vias if on another layer).

    Returns `(new_segs_p, new_segs_n, new_vias_p, new_vias_n)` or `None` if tapping is blocked.
    """
    M, P, G = router.m, router.m.prob, router.m.grid
    li_pad = ep_mid['li']
    px, py = ep_mid['p_pos']
    nx_, ny_ = ep_mid['n_pos']
    cl_pn = min(gap, P.clearance(p_net, n_net))
    h2h = P.rules['hole_to_hole']
    halo_mm = w + cl_pn + 0.5 * G.g

    def _best_taps_on_layer(segs, xy, li_t):
        cands = []
        for idx, (sli, x1, y1, x2, y2, sw) in enumerate(segs):
            if sli != li_t:
                continue
            q, _, d = _closest_point_on_seg(xy[0], xy[1], x1, y1, x2, y2)
            cands.append((d, idx, q))
        cands.sort(key=lambda x: x[0])
        return cands[:4]

    def _layer_seg_halo(segs, li_t, extra=None):
        blk = set() if extra is None else set(extra)
        for sli, x1, y1, x2, y2, _ in segs:
            if sli == li_t:
                _rasterize_seg_halo(G, [(x1, y1), (x2, y2)], halo_mm, blk)
        return blk

    def _check_taps_vs_trunk(sp, sn, li_t):
        # Verify P tap clears N trunk and N tap clears P trunk (skipping nothing since different nets)
        for a, b in zip(sp, sp[1:]):
            for sli, x1, y1, x2, y2, sw in segs_n:
                if sli == li_t and poly_poly_dist([a, b], 0.5 * w, [(x1, y1), (x2, y2)], 0.5 * sw) < cl_pn - 1e-3:
                    return False
        for a, b in zip(sn, sn[1:]):
            for sli, x1, y1, x2, y2, sw in segs_p:
                if sli == li_t and poly_poly_dist([a, b], 0.5 * w, [(x1, y1), (x2, y2)], 0.5 * sw) < cl_pn - 1e-3:
                    return False
        return True

    # 1. Try direct same-layer tap onto trunk segments on `li_pad`
    tp_cands = _best_taps_on_layer(segs_p, (px, py), li_pad)
    tn_cands = _best_taps_on_layer(segs_n, (nx_, ny_), li_pad)
    if tp_cands and tn_cands:
        # Tight halo around opposite trunk so parallel coupled trunk isn't swallowed on coarse grids
        trunk_halo = max(0.5 * w, w + cl_pn - 0.6 * G.g)
        blk_p_base = set()
        for sli, x1, y1, x2, y2, _ in segs_n:
            if sli == li_pad:
                _rasterize_seg_halo(G, [(x1, y1), (x2, y2)], trunk_halo, blk_p_base)
        blk_n_base = set()
        for sli, x1, y1, x2, y2, _ in segs_p:
            if sli == li_pad:
                _rasterize_seg_halo(G, [(x1, y1), (x2, y2)], trunk_halo, blk_n_base)
        for dp, ip, qp in tp_cands[:3]:
            for dn, in_, qn in tn_cands[:3]:
                if dp > 6.0 or dn > 6.0:
                    continue
                # Fast direct octilinear tap pair first (exact clearance verified by _check_taps_vs_trunk)
                sp, sn = _best_stub_pair(router, p_net, n_net, li_pad, (px, py), qp, (nx_, ny_), qn, w, gap,
                                         check_legal=True)
                if sp is not None and _check_taps_vs_trunk(sp, sn, li_pad):
                    new_sp = _split_seg_at_point(segs_p, ip, qp) + _seg_list_from_pts(li_pad, sp, w)
                    new_sn = _split_seg_at_point(segs_n, in_, qn) + _seg_list_from_pts(li_pad, sn, w)
                    return new_sp, new_sn, list(vias_p), list(vias_n)
                # Local A* fallback around obstacles / opposite trunk
                qpi, qpj = G.ij(*qp)
                qni, qnj = G.ij(*qn)
                blk_p = {c for c in blk_p_base if abs(c[0] - qpi) > 1 or abs(c[1] - qpj) > 1}
                blk_n = {c for c in blk_n_base if abs(c[0] - qni) > 1 or abs(c[1] - qnj) > 1}
                sp, sn = _route_pair_stubs_on_layer(
                    router, p_net, n_net, li_pad, (px, py), qp, (nx_, ny_), qn, w, gap,
                    extra_blk_p=blk_p, extra_blk_n=blk_n,
                )
                if sp is not None and _check_taps_vs_trunk(sp, sn, li_pad):
                    new_sp = _split_seg_at_point(segs_p, ip, qp) + _seg_list_from_pts(li_pad, sp, w)
                    new_sn = _split_seg_at_point(segs_n, in_, qn) + _seg_list_from_pts(li_pad, sn, w)
                    return new_sp, new_sn, list(vias_p), list(vias_n)

    # 2. Cross-layer tap (or same-layer crossover): drop legal tap vias from ep_mid onto a trunk layer
    trunk_layers = sorted({s[0] for s in segs_p} & {s[0] for s in segs_n},
                          key=lambda li: (0 if li == li_pad else 1, abs(li - li_pad), li))
    for li_t in trunk_layers:
        if li_t == li_pad:
            continue
        tp_cands = _best_taps_on_layer(segs_p, (px, py), li_t)
        tn_cands = _best_taps_on_layer(segs_n, (nx_, ny_), li_t)
        if not tp_cands or not tn_cands:
            continue
        need = (1 << li_pad) | (1 << li_t)
        legal_vts = [vt for vt in range(M.nvt) if (int(M.vt_rl_mask[vt]) & need) == need]
        if not legal_vts:
            continue
        legal_vts.sort(key=lambda vt: (float(vtc[vt]), vt))
        vt = legal_vts[0]
        diam, drill, _, _, _ = router.via_meta(p_net, vt)
        min_vsep = max(diam + via_gap, drill + h2h + MARGIN, 2.0 * vt_hv[vt])
        via_blk_r = 0.5 * diam + cl_pn + 0.5 * w + 0.5 * G.g
        _, ip, qp = tp_cands[0]
        _, in_, qn = tn_cands[0]
        # Candidate tap via positions near pads or at trunk tap points
        mx, my = 0.5 * (px + nx_), 0.5 * (py + ny_)
        vx_d, vy_d = 0.5 * (qp[0] + qn[0]) - mx, 0.5 * (qp[1] + qn[1]) - my
        vlen = math.hypot(vx_d, vy_d) or 1.0
        ux, uy = vx_d / vlen, vy_d / vlen
        nx_d, ny_d = -uy, ux
        sgn = 1.0 if ((px - mx) * nx_d + (py - my) * ny_d) >= 0 else -1.0
        hv = 0.5 * min_vsep + 0.02
        for dist in (0.6, 1.0, 1.5, 2.0):
            cx, cy = mx + ux * dist, my + uy * dist
            vp = (G.x0 + round((cx + sgn * hv * nx_d - G.x0) / G.g) * G.g,
                  G.y0 + round((cy + sgn * hv * ny_d - G.y0) / G.g) * G.g)
            vn = (G.x0 + round((cx - sgn * hv * nx_d - G.x0) / G.g) * G.g,
                  G.y0 + round((cy - sgn * hv * ny_d - G.y0) / G.g) * G.g)
            if math.hypot(vp[0] - vn[0], vp[1] - vn[1]) + 1e-6 < min_vsep:
                continue
            if not (_via_pos_legal(router, p_net, n_net, vt, vp)
                    and _via_pos_legal(router, n_net, p_net, vt, vn)):
                continue
            # Also clear existing pair vias
            if any(math.hypot(vp[0] - vx_, vp[1] - vy_) < min_vsep for (vx_, vy_, _) in vias_n):
                continue
            if any(math.hypot(vn[0] - vx_, vn[1] - vy_) < min_vsep for (vx_, vy_, _) in vias_p):
                continue
            # Pad-layer stubs
            blk_p_pad = _rasterize_disc_halo(G, vn, via_blk_r, _layer_seg_halo(segs_n, li_pad))
            blk_n_pad = _rasterize_disc_halo(G, vp, via_blk_r, _layer_seg_halo(segs_p, li_pad))
            sp_pad, sn_pad = _route_pair_stubs_on_layer(
                router, p_net, n_net, li_pad, (px, py), vp, (nx_, ny_), vn, w, gap,
                extra_blk_p=blk_p_pad, extra_blk_n=blk_n_pad,
            )
            if sp_pad is None or not _check_taps_vs_trunk(sp_pad, sn_pad, li_pad):
                continue
            # Trunk-layer stubs from vias to trunk
            _, ip2, qp2 = _best_taps_on_layer(segs_p, vp, li_t)[0]
            _, in2, qn2 = _best_taps_on_layer(segs_n, vn, li_t)[0]
            blk_p_t = _rasterize_disc_halo(G, vn, via_blk_r, _layer_seg_halo(segs_n, li_t))
            blk_n_t = _rasterize_disc_halo(G, vp, via_blk_r, _layer_seg_halo(segs_p, li_t))
            sp_t, sn_t = _route_pair_stubs_on_layer(
                router, p_net, n_net, li_t, vp, qp2, vn, qn2, w, gap,
                extra_blk_p=blk_p_t, extra_blk_n=blk_n_t,
            )
            if sp_t is None or not _check_taps_vs_trunk(sp_t, sn_t, li_t):
                continue
            new_sp = _split_seg_at_point(segs_p, ip2, qp2) + _seg_list_from_pts(li_pad, sp_pad, w) + _seg_list_from_pts(li_t, sp_t, w)
            new_sn = _split_seg_at_point(segs_n, in2, qn2) + _seg_list_from_pts(li_pad, sn_pad, w) + _seg_list_from_pts(li_t, sn_t, w)
            new_vp = list(vias_p) + [(round(vp[0], 6), round(vp[1], 6), vt)]
            new_vn = list(vias_n) + [(round(vn[0], 6), round(vn[1], 6), vt)]
            return new_sp, new_sn, new_vp, new_vn
    return None


def _verify_pair_connectivity(M, net, pads_xy, segs, vias, tol=0.05):
    """Return True if all `pads_xy` (`(li, x, y)`) are mutually connected through `segs` and `vias`."""
    if len(pads_xy) <= 1:
        return True
    nodes = list(pads_xy)
    adj = defaultdict(list)

    def _find_or_add(li, x, y):
        for idx, (nli, nx_, ny_) in enumerate(nodes):
            if nli == li and math.hypot(nx_ - x, ny_ - y) <= tol:
                return idx
        idx = len(nodes)
        nodes.append((li, x, y))
        return idx

    for sli, x1, y1, x2, y2, _ in segs:
        u = _find_or_add(sli, x1, y1)
        v = _find_or_add(sli, x2, y2)
        if u != v:
            adj[u].append(v)
            adj[v].append(u)
    for vx, vy, vt in vias:
        mask = int(M.vt_rl_mask[vt])
        v_nodes = []
        for li in range(M.nr):
            if mask & (1 << li):
                v_nodes.append(_find_or_add(li, vx, vy))
        for a in range(len(v_nodes)):
            for b in range(a + 1, len(v_nodes)):
                adj[v_nodes[a]].append(v_nodes[b])
                adj[v_nodes[b]].append(v_nodes[a])
    # Also connect any node lying directly on a segment interior
    for sli, x1, y1, x2, y2, _ in segs:
        u = _find_or_add(sli, x1, y1)
        for idx, (nli, nx_, ny_) in enumerate(nodes):
            if nli != sli or idx == u:
                continue
            _, _, d = _closest_point_on_seg(nx_, ny_, x1, y1, x2, y2)
            if d <= tol:
                adj[u].append(idx)
                adj[idx].append(u)
    seen = {0}
    stack = [0]
    while stack:
        cur = stack.pop()
        for nb in adj[cur]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return all(k in seen for k in range(len(pads_xy)))


def route_diff_pair(router, dp):
    """Route a single differential pair `dp` as a coupled trunk + symmetric vias + stubs.

    Supports 2-pad pairs (including opposite-layer, tight-pitch fanout via launches, and polarity-swap
    crossovers) as well as 3-5 pad multi-pad pairs (coupled main trunk between furthest pins + short legal
    taps to intermediate inline terminations / ESD pads).
    Returns dict(ok, name, ...) or dict(ok=False, skipped=True, name, reason) if skipped.
    """
    M, P, G = router.m, router.m.prob, router.m.grid
    name = dp.get('name', dp['p'])
    p_info = P.net_by_name.get(dp['p'])
    n_info = P.net_by_name.get(dp['n'])
    if p_info is None or n_info is None:
        return dict(ok=False, skipped=True, name=name, reason='unknown net')
    p_net, n_net = p_info['id'], n_info['id']
    if p_net not in M.route_nets or n_net not in M.route_nets:
        return dict(ok=False, skipped=True, name=name, reason='not routed')

    n_p_pads = sum(1 for pad in P.d['pads'] if pad['net'] == p_net)
    n_n_pads = sum(1 for pad in P.d['pads'] if pad['net'] == n_net)
    eps = _pair_pad_endpoints(M, p_net, n_net)
    if len(eps) < 2:
        return dict(ok=False, skipped=True, name=name, reason='<2 paired pads')
    if len(eps) != n_p_pads or len(eps) != n_n_pads:
        return dict(ok=False, skipped=True, name=name, reason='unpaired pads')
    if len(eps) > 5:
        return dict(ok=False, skipped=True, name=name, reason='>5 pads')

    # For multi-pad diff pairs (3-5 pads, e.g. inline termination / ESD pass-through), route the coupled
    # trunk between the two furthest paired endpoints and tap intermediate pads as short stubs.
    mid_eps = []
    if len(eps) == 2:
        ep0, ep1 = eps[0], eps[1]
    else:
        best_pair = None
        for i in range(len(eps)):
            mi = (0.5 * (eps[i]['p_pos'][0] + eps[i]['n_pos'][0]),
                  0.5 * (eps[i]['p_pos'][1] + eps[i]['n_pos'][1]))
            for j in range(i + 1, len(eps)):
                mj = (0.5 * (eps[j]['p_pos'][0] + eps[j]['n_pos'][0]),
                      0.5 * (eps[j]['p_pos'][1] + eps[j]['n_pos'][1]))
                d = math.hypot(mi[0] - mj[0], mi[1] - mj[1])
                if best_pair is None or d > best_pair[0]:
                    best_pair = (d, i, j)
        _, ia, ib = best_pair
        ep0, ep1 = eps[ia], eps[ib]
        mid_eps = [eps[k] for k in range(len(eps)) if k not in (ia, ib)]

    orig_ep0, orig_ep1 = ep0, ep1
    w = float(dp.get('width', p_info['track_width']))
    gap = float(dp.get('gap', p_info['clearance']))
    via_gap = float(dp.get('via_gap', gap))
    h_off = 0.5 * (w + gap)
    h2h = P.rules['hole_to_hole']

    # Build pair-inflated legality maps first so launch selection targets real open channels
    rc_p = M.net_rcs[p_net][0]
    w_rc = M.rcs[rc_p][1]
    extra_trk = h_off + max(0.0, 0.5 * (w - w_rc)) + 0.5 * G.g
    pad_trk_cells = int(math.ceil(extra_trk / G.g))

    own_trk_pair = np.full((M.nr, G.ny, G.nx), -1, dtype=np.int32)
    for li in range(M.nr):
        o = M.own_trk[rc_p, li]
        blocked = ((o != -1) & (o != p_net) & (o != n_net)) | (router.cnt_trk[rc_p, li] > 0)
        dil = _dilate_mask(blocked, pad_trk_cells)
        own_trk_pair[li][dil] = -2

    own_via_pair = np.full((M.nvt, G.ny, G.nx), -1, dtype=np.int32)
    vt_hv = []
    for vt in range(M.nvt):
        diam, drill, _, _, _ = router.via_meta(p_net, vt)
        hv = max(0.5 * (diam + via_gap), 0.5 * (drill + h2h + MARGIN), h_off)
        vt_hv.append(hv)
        o = M.own_via_vt[rc_p, vt]
        blocked = ((o != -1) & (o != p_net) & (o != n_net)) | (router.cnt_via_vt[rc_p, vt] > 0)
        dil = _dilate_mask(blocked, int(math.ceil((hv + 0.5 * G.g) / G.g)))
        own_via_pair[vt][dil] = -2

    m0 = (0.5 * (ep0['p_pos'][0] + ep0['n_pos'][0]), 0.5 * (ep0['p_pos'][1] + ep0['n_pos'][1]))
    m1 = (0.5 * (ep1['p_pos'][0] + ep1['n_pos'][0]), 0.5 * (ep1['p_pos'][1] + ep1['n_pos'][1]))
    max_unc = float(dp.get('max_uncoupled_mm', 8.0))
    max_dist = min(5.5, max(1.8, 0.55 * max_unc))
    pref_layer = dp.get('layer')
    pref_li = M.rl.index(pref_layer) if (pref_layer and pref_layer in M.rl) else None
    vtc = router.vt_costs(max(router.p.via_cost * 3.0, 6.0))

    def _resolve_launch(ep, other_m):
        # If an explicit inner stripline layer is requested and both pads already have fanout vias reaching it,
        # try launching directly on that inner stripline layer first.
        via_eps = _find_fanout_via_endpoints(M, ep, p_net, n_net, pref_li=pref_li)
        if pref_li is not None and pref_li != ep['li']:
            for ve in via_eps:
                if ve['li'] == pref_li:
                    vc = _choose_launch_candidates(router, ve, other_m, p_net, n_net, w, gap,
                                                   own_trk_pair_li=own_trk_pair[ve['li']], max_dist=max_dist)
                    if vc:
                        return ve, vc
        cands = _choose_launch_candidates(router, ep, other_m, p_net, n_net, w, gap,
                                          own_trk_pair_li=own_trk_pair[ep['li']], max_dist=max_dist)
        if cands:
            return ep, cands
        # Tight/asymmetric QFN/SOT-23/passive fallback: short uncoupled breakout stubs to nearest open coupled launch
        bcands = _find_breakout_launch_candidates(router, ep, other_m, p_net, n_net, w, gap,
                                                  own_trk_pair[ep['li']], max_dist=max_dist)
        if bcands:
            return ep, bcands
        # Inner-ring BGA fallback: launch coupled directly from pre-existing HDI fanout escape vias on inner layers
        for ve in via_eps:
            vc = _choose_launch_candidates(router, ve, other_m, p_net, n_net, w, gap,
                                           own_trk_pair_li=own_trk_pair[ve['li']], max_dist=max_dist)
            if vc:
                return ve, vc
        # Tight-pitch / blocked-outer-layer fallback: synthesize short uncoupled fanout stubs + legal via pair
        ves = _find_via_escape_launch_candidates(
            router, ep, other_m, p_net, n_net, w, gap, via_gap, own_trk_pair, vt_hv, vtc,
            pref_li=pref_li, max_dist=max_dist, flip_polarity=False,
        )
        if ves:
            return ves[0]
        return ep, []

    ep0, cands0 = _resolve_launch(ep0, m1)
    ep1, cands1 = _resolve_launch(ep1, m0)

    # Search coupled centreline with soft escape-channel margin around other nets' static pads/obstacles
    ns_p = M.nr + 1
    zero_cnt = [np.zeros((G.ny, G.nx), np.int32) for _ in range(M.nr)]
    halo_cells = int(math.ceil(0.8 / G.g))
    soft_hist = []
    for li in range(M.nr):
        o = M.own_trk[rc_p, li]
        obs = (o != -1) & (o != p_net) & (o != n_net)
        near1 = _dilate_mask(obs, pad_trk_cells + max(2, halo_cells // 2))
        near2 = _dilate_mask(obs, pad_trk_cells + halo_cells)
        h_arr = np.zeros((G.ny, G.nx), np.float32)
        h_arr[near2] = 0.35
        h_arr[near1] = 1.25
        if pref_li is not None and li != pref_li:
            h_arr += 1.2
        soft_hist.append(h_arr)
    own_l = [own_trk_pair[li] for li in range(M.nr)] + [None]
    cnt_l = zero_cnt + [None]
    hist_l = soft_hist + [None]
    ov_l = [own_via_pair[vt] for vt in range(M.nvt)]
    cv_l = [np.zeros((G.ny, G.nx), np.int32) for _ in range(M.nvt)]
    hv_l = [np.zeros((G.ny, G.nx), np.float32) for _ in range(M.nvt)]
    st_layer = np.array(list(range(M.nr)) + [-1], np.int32)
    st_phys = np.array([int(M.rl_phys[li]) for li in range(M.nr)] + [-1], np.int32)
    fac = np.ones(ns_p, np.float32)
    dirf_base = router.dirf()
    dirf_p = np.ones((ns_p, 3), np.float32)
    for li in range(M.nr):
        dirf_p[li] = dirf_base[li * M.NV]
    S_pair = dict(
        nx=G.nx, ny=G.ny, ns=ns_p, nvt=M.nvt,
        own_p=ptr_array(own_l, i32p), cnt_p=ptr_array(cnt_l, i32p), hist_p=ptr_array(hist_l, f32p),
        state_layer=st_layer, state_phys=st_phys, factor=fac,
        dirf=np.ascontiguousarray(dirf_p.reshape(-1)),
        own_via_p=ptr_array(ov_l, i32p), cnt_via_p=ptr_array(cv_l, i32p), hist_via_p=ptr_array(hv_l, f32p),
        vt_rl_mask=M.vt_rl_mask, vt_plane_mask=M.vt_plane_mask, vt_cost_mult=router.vt_cost_mults(),
        keep=(own_l, cnt_l, hist_l, ov_l, cv_l, hv_l),
    )

    N = G.nx * G.ny
    cpu = router._pcpu if hasattr(router, '_pcpu') else CpuCore(1)
    from .router import STEP_K

    def _dir_mask(dx, dy):
        k = STEP_K.get((int(round(dx)), int(round(dy))))
        return np.array([1 << k], np.uint8) if k is not None else None

    def _finalize_mat(mat, e_a, e_b):
        sp, sn, vp, vn, wturn = mat
        sp, sn, vp, vn = list(sp), list(sn), list(vp), list(vn)
        for ve in (e_a, e_b):
            if 'fan_st_p' in ve:
                sp = _seg_list_from_pts(ve['fan_li'], ve['fan_st_p'], w) + sp
                sn = _seg_list_from_pts(ve['fan_li'], ve['fan_st_n'], w) + sn
                vp.append(ve['fan_vp'])
                vn.append(ve['fan_vn'])
        return sp, sn, vp, vn, wturn

    def _try_endpoint_pair(e_a, ca, e_b, cb, max_combos=10):
        if not ca or not cb:
            return None
        pair_order = []
        for i0, c0 in enumerate(ca[:5]):
            for i1, c1 in enumerate(cb[:5]):
                pol_bonus = 0 if (c0[2] * c1[2] < 0) else 1
                pair_order.append((pol_bonus, i0 + i1, i0, i1, c0, c1))
        pair_order.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        pair_order = pair_order[:max_combos]
        best_m = None
        best_c = float('inf')
        tried_ok = 0
        for _, _, _, _, (e0, dir0, _, st0_p, st0_n), (e1, dir1, _, st1_p, st1_n) in pair_order:
            i_s, j_s = G.ij(*e0)
            i_t, j_t = G.ij(*e1)
            src = np.array([e_a['li'] * N + j_s * G.nx + i_s], np.int64)
            tgt = np.array([e_b['li'] * N + j_t * G.nx + i_t], np.int64)
            tbox = np.array([i_t, j_t, i_t, j_t], np.int32)
            pad_roi = int(math.ceil(8.0 / G.g))
            rois = [
                (max(0, min(i_s, i_t) - pad_roi), max(0, min(j_s, j_t) - pad_roi),
                 min(G.nx, max(i_s, i_t) + pad_roi + 1), min(G.ny, max(j_s, j_t) + pad_roi + 1)),
                (0, 0, G.nx, G.ny),
            ]
            smask = _dir_mask(dir0[0], dir0[1])
            tmask = _dir_mask(-dir1[0], -dir1[1])
            search_plan = [
                (rois[0], smask, tmask),
                (rois[0], None, None),
                (rois[1], None, None),
            ]
            for roi, ms, mt in search_plan:
                path, _, _ = cpu.search_dir(
                    S_pair, -1, roi, src, tgt, max(router.p.via_cost * 3.0, 6.0), router.p.wchange, G.g,
                    max(router.p.b45, 0.8), max(router.p.b90, 2.5), max(router.p.bexit, 0.5),
                    None, None, tbox, ms, mt, 0.0, via_head=1, vt_cost=vtc,
                )
                if len(path) >= 2:
                    mat = _materialise_pair(router, M, G, e_a, e_b, p_net, n_net, w, gap, h_off, path,
                                            own_trk_pair, zero_cnt, own_via_pair, vt_hv, vtc, st0_p, st0_n)
                    if mat is None and ('fan_st_p' in e_a or 'fan_st_p' in e_b):
                        # When a via-escape launch used custom non-crossing stubs (e.g. polarity swap), reuse
                        # the verified launch stubs directly at the via-escape end(s).
                        mat = _materialise_pair_with_stubs(
                            router, M, G, e_a, e_b, p_net, n_net, w, gap, h_off, path,
                            own_trk_pair, zero_cnt, own_via_pair, vt_hv, vtc,
                            st0_p, st0_n, st1_p, st1_n,
                        )
                    if mat is not None:
                        fmat = _finalize_mat(mat, e_a, e_b)
                        sp, _, vp, _, wturn = fmat
                        plen = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in sp)
                        turn_pen = 40.0 if wturn > 50.0 else 0.0
                        cost = plen + len(vp) * 12.0 + turn_pen
                        if cost < best_c:
                            best_c = cost
                            best_m = fmat
                        tried_ok += 1
                        break
                elif roi == rois[1]:
                    break
            if best_m is not None and ((len(best_m[2]) == 0 and best_m[4] <= 50.0) or tried_ok >= 4):
                break
        return best_m

    best_mat = _try_endpoint_pair(ep0, cands0, ep1, cands1) if (cands0 and cands1) else None

    if best_mat is None and cands0 and cands1:
        # Second-chance same-layer uncoupled breakout launches if initial direct launches were trapped
        b0 = _find_breakout_launch_candidates(router, ep0, m1, p_net, n_net, w, gap, own_trk_pair[ep0['li']], max_dist=max_dist)
        b1 = _find_breakout_launch_candidates(router, ep1, m0, p_net, n_net, w, gap, own_trk_pair[ep1['li']], max_dist=max_dist)
        if b0 or b1:
            best_mat = _try_endpoint_pair(ep0, b0 or cands0[:2], ep1, b1 or cands1[:2], max_combos=6)

    if best_mat is None and M.nr >= 2:
        # Third-chance cross-layer / tight-pitch / polarity-swap via-escape launches into an open inner/target layer
        ves0_norm = _find_via_escape_launch_candidates(
            router, orig_ep0, m1, p_net, n_net, w, gap, via_gap, own_trk_pair, vt_hv, vtc,
            pref_li=pref_li, max_dist=max_dist, flip_polarity=False,
        )
        ves1_norm = _find_via_escape_launch_candidates(
            router, orig_ep1, m0, p_net, n_net, w, gap, via_gap, own_trk_pair, vt_hv, vtc,
            pref_li=pref_li, max_dist=max_dist, flip_polarity=False,
        )
        ves0_flip = _find_via_escape_launch_candidates(
            router, orig_ep0, m1, p_net, n_net, w, gap, via_gap, own_trk_pair, vt_hv, vtc,
            pref_li=pref_li, max_dist=max_dist, flip_polarity=True,
        )
        attempts = []
        # Prefer same inner-layer matches (normal polarity first, then polarity-swapped crossover)
        for ve0, vc0 in ves0_norm:
            for ve1, vc1 in ves1_norm:
                if ve0['li'] == ve1['li']:
                    attempts.append((0, ve0, vc0, ve1, vc1))
        for ve0, vc0 in ves0_flip:
            for ve1, vc1 in ves1_norm:
                if ve0['li'] == ve1['li']:
                    attempts.append((1, ve0, vc0, ve1, vc1))
        # Also try one-sided via escape (e.g. opposite-layer F.Cu -> B.Cu where one end is already on target layer)
        if cands1:
            for ve0, vc0 in ves0_norm:
                attempts.append((0 if ve0['li'] == ep1['li'] else 2, ve0, vc0, ep1, cands1[:3]))
            for ve0, vc0 in ves0_flip:
                attempts.append((1 if ve0['li'] == ep1['li'] else 3, ve0, vc0, ep1, cands1[:3]))
        if cands0:
            for ve1, vc1 in ves1_norm:
                attempts.append((0 if ve1['li'] == ep0['li'] else 2, ep0, cands0[:3], ve1, vc1))
        for ve0, vc0 in ves0_norm:
            for ve1, vc1 in ves1_norm:
                if ve0['li'] != ve1['li']:
                    attempts.append((4, ve0, vc0, ve1, vc1))
        attempts.sort(key=lambda x: x[0])
        for _, ea, ca, eb, cb in attempts[:8]:
            best_mat = _try_endpoint_pair(ea, ca, eb, cb, max_combos=4)
            if best_mat is not None:
                break

    if best_mat is None:
        reason = 'no legal coupled launch' if (not cands0 or not cands1) else 'no coupled centreline path'
        return dict(ok=False, name=name, reason=reason)

    segs_p, segs_n, vias_p, vias_n, _ = best_mat

    # For multi-pad diff pairs (3-5 pads), tap each intermediate paired pad onto the coupled trunk
    for ep_mid in mid_eps:
        tapped = _attach_intermediate_pair_tap(
            router, ep_mid, p_net, n_net, w, gap, via_gap,
            segs_p, segs_n, vias_p, vias_n, vt_hv, vtc,
        )
        if tapped is None:
            return dict(ok=False, name=name, reason='multi-pad tap blocked')
        segs_p, segs_n, vias_p, vias_n = tapped

    # Verify full pad connectivity for both P and N before committing
    p_pad_pts = [(ep['li'], ep['p_pos'][0], ep['p_pos'][1]) for ep in eps]
    n_pad_pts = [(ep['li'], ep['n_pos'][0], ep['n_pos'][1]) for ep in eps]
    if (not _verify_pair_connectivity(M, p_net, p_pad_pts, segs_p, vias_p)
            or not _verify_pair_connectivity(M, n_net, n_pad_pts, segs_n, vias_n)):
        return dict(ok=False, name=name, reason='incomplete pair connectivity')

    # Register & stamp P and N as protected routes, then verify zero external conflicts & intact pours
    old_up = router.unrouted.get(p_net)
    old_un = router.unrouted.get(n_net)
    router.extra_segs[p_net] = segs_p
    router.extra_vias[p_net] = vias_p
    router.extra_segs[n_net] = segs_n
    router.extra_vias[n_net] = vias_n
    router.routes[p_net] = []
    router.routes[n_net] = []
    router.protected_nets.add(p_net)
    router.protected_nets.add(n_net)
    router._set_unrouted(p_net, [])
    router._set_unrouted(n_net, [])
    router.stamp(p_net, +1)
    router.stamp(n_net, +1)

    router.stamp(n_net, -1)
    c_p = bool(router.conflicts_near(p_net))
    router.stamp(n_net, +1)
    router.stamp(p_net, -1)
    c_n = bool(router.conflicts_near(n_net))
    router.stamp(p_net, +1)
    if c_p or c_n:
        router.stamp(p_net, -1)
        router.stamp(n_net, -1)
        router.extra_segs.pop(p_net, None)
        router.extra_vias.pop(p_net, None)
        router.extra_segs.pop(n_net, None)
        router.extra_vias.pop(n_net, None)
        router.protected_nets.discard(p_net)
        router.protected_nets.discard(n_net)
        if old_up is not None:
            router._set_unrouted(p_net, old_up)
        if old_un is not None:
            router._set_unrouted(n_net, old_un)
        return dict(ok=False, name=name, reason='coupled launch conflict')

    weave_deg = float(dp.get('weave_deg', 0.0))
    if weave_deg > 0.0:
        apply_fiber_weave_zigzag(router, p_net, n_net, weave_deg=weave_deg,
                                 half_period_mm=float(dp.get('weave_half_period_mm', 3.0)))
        segs_p = router.extra_segs[p_net]
        segs_n = router.extra_segs[n_net]

    lp = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in segs_p)
    ln = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in segs_n)
    return dict(ok=True, name=name, p_net=p_net, n_net=n_net,
                p_len=round(lp, 3), n_len=round(ln, 3), skew=round(abs(lp - ln), 4),
                vias=len(vias_p) + len(vias_n), pads=len(eps))


def apply_fiber_weave_zigzag(router, p_net, n_net, weave_deg=10.0, half_period_mm=3.0, min_seg_mm=4.0):
    """Mitigate PCB fiberglass-weave skew by breaking long axial (0 deg / 90 deg) coupled trunks of
    `(p_net, n_net)` into periodic symmetric zig-zag segments at `+/- weave_deg` (e.g. 10 deg).

    Uses exact miter-offset parallel polylines (`_offset_polyline`) with an even number of symmetric
    alternating half-waves so both legs maintain constant edge-to-edge gap and 0.000 mm added skew.
    Returns number of axial trunks converted to fiber-weave zig-zags.
    """
    from .length_tune import _candidate_legal, _dedup_pts, _ensure_extra, _find_coupled_trunks, _offset_polyline

    if weave_deg <= 0.5 or weave_deg >= 35.0:
        return 0
    _ensure_extra(router, p_net)
    _ensure_extra(router, n_net)
    tan_a = math.tan(math.radians(weave_deg))
    converted = 0

    for _round in range(6):
        segs_p = list(router.extra_segs[p_net])
        segs_n = list(router.extra_segs[n_net])
        trunks = _find_coupled_trunks(segs_p, segs_n, min_len=min_seg_mm)
        # Keep only strictly axial (0 deg or 90 deg within 2 deg) trunks not already zig-zagged
        axial = [tr for tr in trunks if max(abs(tr['up'][0]), abs(tr['up'][1])) >= 0.9994]
        if not axial:
            break
        router.stamp(p_net, -1)
        router.stamp(n_net, -1)
        changed = False
        for tr in axial:
            li = tr['li']
            _, pax, pay, pbx, pby, wp = tr['tp']
            wn = tr['tn'][5]
            off_n = tr['off_n']
            S = abs(off_n)
            pair_gap = max(0.05, S - 0.5 * (wp + wn))
            upx, upy = tr['up']
            npx, npy = tr['np']
            cx0 = pax + 0.5 * off_n * npx
            cy0 = pay + 0.5 * off_n * npy
            m_end = 0.55
            usable = (tr['s_hi'] - tr['s_lo']) - 2.0 * m_end
            if usable < 2.4:
                continue
            other_p = [s_ for j, s_ in enumerate(segs_p) if j != tr['ip']]
            other_n = [s_ for j, s_ in enumerate(segs_n) if j != tr['in_']]
            # Try nominal half_period, then shorter half-periods (smaller transverse amplitude) if corridor is tight
            for hp_try in (half_period_mm, half_period_mm * 0.72, half_period_mm * 0.50, 1.4):
                # Each full symmetric cycle has 4 quarter-periods (0 -> +amp -> 0 -> -amp -> 0) -> 0.000 mm added skew!
                n_cycles = max(1, int(round(usable / (2.0 * hp_try))))
                cycle_len = usable / n_cycles
                q_len = 0.25 * cycle_len
                amp = q_len * tan_a
                if amp < 0.08:
                    continue
                s0 = tr['s_lo'] + m_end
                c_pts = [(round(cx0 + tr['s_lo'] * upx, 6), round(cy0 + tr['s_lo'] * upy, 6)),
                         (round(cx0 + s0 * upx, 6), round(cy0 + s0 * upy, 6))]
                for cyc in range(n_cycles):
                    sb = s0 + cyc * cycle_len
                    for ds, n_off in ((q_len, amp), (3.0 * q_len, -amp), (cycle_len, 0.0)):
                        c_pts.append((round(cx0 + (sb + ds) * upx + n_off * npx, 6),
                                      round(cy0 + (sb + ds) * upy + n_off * npy, 6)))
                end_c = (round(cx0 + tr['s_hi'] * upx, 6), round(cy0 + tr['s_hi'] * upy, 6))
                if math.hypot(end_c[0] - c_pts[-1][0], end_c[1] - c_pts[-1][1]) > 1e-4:
                    c_pts.append(end_c)
                p_mid = _offset_polyline(c_pts, -0.5 * off_n)
                n_mid = _offset_polyline(c_pts, +0.5 * off_n)
                p_pts = _dedup_pts([(pax, pay)] + p_mid + [(pbx, pby)])
                n_pts = _dedup_pts([tr['na']] + n_mid + [tr['nb']])
                p_segs = [(li, a[0], a[1], b[0], b[1], wp) for a, b in zip(p_pts, p_pts[1:])]
                n_segs = [(li, a[0], a[1], b[0], b[1], wn) for a, b in zip(n_pts, n_pts[1:])]
                if len(p_segs) < 4 or len(n_segs) < 4:
                    continue
                if (_candidate_legal(router, p_net, li, p_segs, other_p, wp,
                                     partner_segs=n_segs, partner_gap=pair_gap - 0.015, skip_ends=True)
                        and _candidate_legal(router, n_net, li, n_segs, other_n, wn,
                                             partner_segs=p_segs, partner_gap=pair_gap - 0.015, skip_ends=True)):
                    new_p = list(segs_p[:tr['ip']]) + p_segs + list(segs_p[tr['ip'] + 1:])
                    new_n = list(segs_n[:tr['in_']]) + n_segs + list(segs_n[tr['in_'] + 1:])
                    router.extra_segs[p_net] = new_p
                    router.extra_segs[n_net] = new_n
                    router.stamp(p_net, +1)
                    router.stamp(n_net, +1)
                    router.stamp(n_net, -1)
                    c_p = bool(router.conflicts_near(p_net))
                    router.stamp(n_net, +1)
                    router.stamp(p_net, -1)
                    c_n = bool(router.conflicts_near(n_net))
                    router.stamp(p_net, +1)
                    if c_p or c_n or not router.pour_ok():
                        router.stamp(p_net, -1)
                        router.stamp(n_net, -1)
                        router.extra_segs[p_net] = segs_p
                        router.extra_segs[n_net] = segs_n
                        router.stamp(p_net, +1)
                        router.stamp(n_net, +1)
                        router.stamp(p_net, -1)
                        router.stamp(n_net, -1)
                        continue
                    converted += 1
                    changed = True
                    break
            if changed:
                break
        if not changed:
            router.stamp(p_net, +1)
            router.stamp(n_net, +1)
            break
    return converted


def route_all_diff_pairs(router):
    """Route all unrouted differential pairs in `router.m.prob.diff_pairs` before single-ended negotiation.

    Orders outer-edge pairs first so pairs adjacent to narrow board margins claim direct same-layer channels
    without forcing long layer-change detours across inner parts.
    """
    M, P = router.m, router.m.prob
    dps = list(P.diff_pairs)
    if not dps:
        return []
    bx0, by0, bx1, by1 = P.outline_bbox()
    ordered = []
    for idx, dp in enumerate(dps):
        pi, ni = P.net_by_name.get(dp['p']), P.net_by_name.get(dp['n'])
        eps = _pair_pad_endpoints(M, pi['id'], ni['id']) if (pi and ni) else []
        if len(eps) == 2:
            edge_d = sum(min(ep['p_pos'][1] - by0, by1 - ep['p_pos'][1]) for ep in eps)
        else:
            edge_d = 999.0
        ordered.append((round(edge_d, 1), idx, dp))
    ordered.sort(key=lambda x: (x[0], x[1]))

    results = []
    n_coupled = 0
    skip_reasons = defaultdict(int)
    fb_reasons = defaultdict(int)
    for _, _, dp in ordered:
        pi, ni = P.net_by_name.get(dp['p']), P.net_by_name.get(dp['n'])
        res = route_diff_pair(router, dp)
        if res is None:
            skip_reasons['skipped'] += 1
            if pi and ni and pi['id'] in M.route_nets and ni['id'] in M.route_nets:
                router.fallback_diff_pairs[pi['id']] = ni['id']
                router.fallback_diff_pairs[ni['id']] = pi['id']
            continue
        if res.get('skipped'):
            skip_reasons[res.get('reason') or 'skipped'] += 1
            if pi and ni and pi['id'] in M.route_nets and ni['id'] in M.route_nets:
                router.fallback_diff_pairs[pi['id']] = ni['id']
                router.fallback_diff_pairs[ni['id']] = pi['id']
            continue
        results.append(res)
        if res['ok']:
            n_coupled += 1
            pad_tag = f", {res['pads']} pads" if res.get('pads', 2) > 2 else ''
            router.log(f"diffpair {res['name']}: coupled P={res['p_len']:.2f} mm, N={res['n_len']:.2f} mm "
                       f"(raw skew {res['skew']:.3f} mm), {res['vias']} vias{pad_tag}")
        else:
            fb_reasons[res.get('reason') or 'fallback'] += 1
            if pi and ni and pi['id'] in M.route_nets and ni['id'] in M.route_nets:
                router.fallback_diff_pairs[pi['id']] = ni['id']
                router.fallback_diff_pairs[ni['id']] = pi['id']
            router.log(f"diffpair {res['name']}: fallback to single-ended ({res.get('reason')})")

    parts = []
    for reason, cnt in sorted(skip_reasons.items()):
        parts.append(f"{cnt} skipped: {reason}")
    for reason, cnt in sorted(fb_reasons.items()):
        parts.append(f"{cnt} fallback: {reason}")
    detail = f" ({', '.join(parts)})" if parts else ''
    router.log(f"diff_pairs: {n_coupled}/{len(dps)} coupled{detail}")
    return results
