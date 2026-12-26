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
    """Identify paired (source_p, source_n) and (target_p, target_n) pads across the two nets' islands.

    Returns list of endpoint pairs: [{'li': li, 'p_pos': (x, y), 'n_pos': (x, y)}], or [] if not a 2-endpoint pair.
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
    # Match each P pad with its nearest N pad that shares a routable layer
    used_n = set()
    pairs = []
    for pp in p_pads:
        pl = [L for L in pp['layers'] if L in M.rl]
        if not pl:
            continue
        best = None
        for ni, np_ in enumerate(n_pads):
            if ni in used_n:
                continue
            shared = [L for L in pl if L in np_['layers']]
            if not shared:
                continue
            d = math.hypot(pp['pos'][0] - np_['pos'][0], pp['pos'][1] - np_['pos'][1])
            if best is None or d < best[0]:
                best = (d, ni, shared[0], np_)
        if best is not None:
            _, ni, lay, np_ = best
            used_n.add(ni)
            pairs.append(dict(li=M.rl.index(lay), layer=lay, p_pos=tuple(pp['pos']), n_pos=tuple(np_['pos']),
                              p_pad=pp, n_pad=np_))
    return pairs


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


def route_diff_pair(router, dp):
    """Route a single differential pair `dp` as a coupled trunk + symmetric vias + stubs.

    Returns dict(ok, name, p_len, n_len, skew, vias, uncoupled) or None if skipped.
    """
    M, P, G = router.m, router.m.prob, router.m.grid
    p_info = P.net_by_name.get(dp['p'])
    n_info = P.net_by_name.get(dp['n'])
    if p_info is None or n_info is None:
        return None
    p_net, n_net = p_info['id'], n_info['id']
    if p_net not in M.route_nets or n_net not in M.route_nets:
        return None

    eps = _pair_pad_endpoints(M, p_net, n_net)
    if len(eps) != 2:
        return None
    ep0, ep1 = eps[0], eps[1]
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

    def _resolve_launch(ep, other_m):
        cands = []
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
        # Inner-ring BGA fallback: launch coupled directly from the pair's HDI fanout escape vias on inner layers!
        for ve in via_eps:
            vc = _choose_launch_candidates(router, ve, other_m, p_net, n_net, w, gap,
                                           own_trk_pair_li=own_trk_pair[ve['li']], max_dist=max_dist)
            if vc:
                return ve, vc
        return ep, []

    ep0, cands0 = _resolve_launch(ep0, m1)
    ep1, cands1 = _resolve_launch(ep1, m0)
    if not cands0 or not cands1:
        return dict(ok=False, name=dp.get('name', dp['p']), reason='no legal coupled launch')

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
    vtc = router.vt_costs(max(router.p.via_cost * 3.0, 6.0))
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

    # Prefer planar polarity-consistent launch pairs (sgn0 * sgn1 < 0) first to avoid stub crossings
    pair_order = []
    for i0, c0 in enumerate(cands0[:5]):
        for i1, c1 in enumerate(cands1[:5]):
            pol_bonus = 0 if (c0[2] * c1[2] < 0) else 1
            pair_order.append((pol_bonus, i0 + i1, i0, i1, c0, c1))
    pair_order.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    pair_order = pair_order[:10]

    best_mat = None
    best_cost = float('inf')
    tried_valid = 0
    for _, _, _, _, (e0, dir0, _, st0_p, st0_n), (e1, dir1, _, st1_p, st1_n) in pair_order:
        i_s, j_s = G.ij(*e0)
        i_t, j_t = G.ij(*e1)
        src = np.array([ep0['li'] * N + j_s * G.nx + i_s], np.int64)
        tgt = np.array([ep1['li'] * N + j_t * G.nx + i_t], np.int64)
        tbox = np.array([i_t, j_t, i_t, j_t], np.int32)
        pad_roi = int(math.ceil(8.0 / G.g))
        rois = [
            (max(0, min(i_s, i_t) - pad_roi), max(0, min(j_s, j_t) - pad_roi),
             min(G.nx, max(i_s, i_t) + pad_roi + 1), min(G.ny, max(j_s, j_t) + pad_roi + 1)),
            (0, 0, G.nx, G.ny),
        ]
        smask = _dir_mask(dir0[0], dir0[1])
        tmask = _dir_mask(-dir1[0], -dir1[1])
        found_this = False
        # Always try fast local-ROI searches (masked then unmasked) before ever falling back to a full-board search.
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
                mat = _materialise_pair(router, M, G, ep0, ep1, p_net, n_net, w, gap, h_off, path,
                                        own_trk_pair, zero_cnt, own_via_pair, vt_hv, vtc, st0_p, st0_n)
                if mat is not None:
                    sp, _, vp, _, wturn = mat
                    plen = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in sp)
                    turn_pen = 40.0 if wturn > 50.0 else 0.0
                    cost = plen + len(vp) * 12.0 + turn_pen
                    if cost < best_cost:
                        best_cost = cost
                        best_mat = mat
                    found_this = True
                    tried_valid += 1
                    break
            elif roi == rois[1]:
                # Unmasked full-board search proved these endpoints are disconnected; don't repeat full-board scans.
                break
        if best_mat is not None and ((len(best_mat[2]) == 0 and best_mat[4] <= 50.0) or tried_valid >= 4):
            break

    if best_mat is None:
        # Second-chance uncoupled breakout launches if initial direct launches were trapped in a tight pocket
        b0 = _find_breakout_launch_candidates(router, ep0, m1, p_net, n_net, w, gap, own_trk_pair[ep0['li']], max_dist=max_dist)
        b1 = _find_breakout_launch_candidates(router, ep1, m0, p_net, n_net, w, gap, own_trk_pair[ep1['li']], max_dist=max_dist)
        extra0 = b0 or cands0[:2]
        extra1 = b1 or cands1[:2]
        if b0 or b1:
            for (e0, dir0, _, st0_p, st0_n) in extra0[:3]:
                for (e1, dir1, _, st1_p, st1_n) in extra1[:3]:
                    i_s, j_s = G.ij(*e0)
                    i_t, j_t = G.ij(*e1)
                    src = np.array([ep0['li'] * N + j_s * G.nx + i_s], np.int64)
                    tgt = np.array([ep1['li'] * N + j_t * G.nx + i_t], np.int64)
                    tbox = np.array([i_t, j_t, i_t, j_t], np.int32)
                    path, _, _ = cpu.search_dir(
                        S_pair, -1, (0, 0, G.nx, G.ny), src, tgt, max(router.p.via_cost * 3.0, 6.0), router.p.wchange, G.g,
                        max(router.p.b45, 0.8), max(router.p.b90, 2.5), max(router.p.bexit, 0.5),
                        None, None, tbox, None, None, 0.0, via_head=1, vt_cost=vtc,
                    )
                    if len(path) >= 2:
                        mat = _materialise_pair(router, M, G, ep0, ep1, p_net, n_net, w, gap, h_off, path,
                                                own_trk_pair, zero_cnt, own_via_pair, vt_hv, vtc, st0_p, st0_n)
                        if mat is not None:
                            best_mat = mat
                            break
                if best_mat is not None:
                    break
    if best_mat is None:
        return dict(ok=False, name=dp.get('name', dp['p']), reason='no coupled centreline path')

    segs_p, segs_n, vias_p, vias_n, _ = best_mat
    # Register & stamp P and N as protected routes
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

    weave_deg = float(dp.get('weave_deg', 0.0))
    if weave_deg > 0.0:
        apply_fiber_weave_zigzag(router, p_net, n_net, weave_deg=weave_deg,
                                 half_period_mm=float(dp.get('weave_half_period_mm', 3.0)))
        segs_p = router.extra_segs[p_net]
        segs_n = router.extra_segs[n_net]

    lp = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in segs_p)
    ln = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in segs_n)
    return dict(ok=True, name=dp.get('name', dp['p']), p_net=p_net, n_net=n_net,
                p_len=round(lp, 3), n_len=round(ln, 3), skew=round(abs(lp - ln), 4),
                vias=len(vias_p) + len(vias_n))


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
    for _, _, dp in ordered:
        pi, ni = P.net_by_name.get(dp['p']), P.net_by_name.get(dp['n'])
        res = route_diff_pair(router, dp)
        if res is not None:
            results.append(res)
            if res['ok']:
                router.log(f"diffpair {res['name']}: coupled P={res['p_len']:.2f} mm, N={res['n_len']:.2f} mm "
                           f"(raw skew {res['skew']:.3f} mm), {res['vias']} vias")
            else:
                if pi and ni and pi['id'] in M.route_nets and ni['id'] in M.route_nets:
                    router.fallback_diff_pairs[pi['id']] = ni['id']
                    router.fallback_diff_pairs[ni['id']] = pi['id']
                router.log(f"diffpair {res['name']}: fallback to single-ended ({res.get('reason')})")
        elif pi and ni and pi['id'] in M.route_nets and ni['id'] in M.route_nets:
            # Multi-pad pair (e.g. with ESD diode): enforce layer & via symmetry during single-ended routing
            router.fallback_diff_pairs[pi['id']] = ni['id']
            router.fallback_diff_pairs[ni['id']] = pi['id']
    return results
