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


def _seg_list_from_pts(li, pts, w):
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


def _choose_launch(router, ep, other_mid, p_net, n_net, w, gap):
    """Compute a clean coupled entry point (ex, ey) and legal uncoupled fan-out stubs from pads to entry."""
    G = router.m.grid
    px, py = ep['p_pos']
    nx_, ny_ = ep['n_pos']
    mx, my = 0.5 * (px + nx_), 0.5 * (py + ny_)
    vx, vy = other_mid[0] - mx, other_mid[1] - my
    vlen = math.hypot(vx, vy) or 1.0
    # Candidate outward directions snapped to cardinal / 45-deg axes, sorted by alignment toward destination
    ux_base, uy_base = vx / vlen, vy / vlen
    cands = [(1, 0), (-1, 0), (0, 1), (0, -1),
             (0.70710678, 0.70710678), (0.70710678, -0.70710678),
             (-0.70710678, 0.70710678), (-0.70710678, -0.70710678)]
    cands.sort(key=lambda d: -(d[0] * ux_base + d[1] * uy_base))
    pad_sep = math.hypot(px - nx_, py - ny_)
    h_off = 0.5 * (w + gap)
    li = ep['li']
    for dist in (max(0.5, 0.75 * pad_sep), max(0.8, 1.15 * pad_sep), max(1.2, 1.6 * pad_sep)):
        for dx, dy in cands:
            ex = G.x0 + round((mx + dx * dist - G.x0) / G.g) * G.g
            ey = G.y0 + round((my + dy * dist - G.y0) / G.g) * G.g
            # Normal perpendicular to launch direction
            nx_d, ny_d = -dy, dx
            # Choose sign so P stays on its natural side (zero crossing)
            dot_p = (px - mx) * nx_d + (py - my) * ny_d
            sgn = 1.0 if dot_p >= 0 else -1.0
            ep_p = (ex + sgn * h_off * nx_d, ey + sgn * h_off * ny_d)
            ep_n = (ex - sgn * h_off * nx_d, ey - sgn * h_off * ny_d)
            st_p = _octi_stub((px, py), ep_p)
            st_n = _octi_stub((nx_, ny_), ep_n)
            if _check_stub_legality(router, p_net, n_net, li, st_p, st_n, w, gap):
                return (ex, ey), (dx, dy), sgn, st_p, st_n
    # Fallback: pick closest unobstructed launch even without strict stub check
    dx, dy = cands[0]
    dist = max(0.6, 0.8 * pad_sep)
    ex = G.x0 + round((mx + dx * dist - G.x0) / G.g) * G.g
    ey = G.y0 + round((my + dy * dist - G.y0) / G.g) * G.g
    nx_d, ny_d = -dy, dx
    sgn = 1.0 if ((px - mx) * nx_d + (py - my) * ny_d) >= 0 else -1.0
    ep_p = (ex + sgn * h_off * nx_d, ey + sgn * h_off * ny_d)
    ep_n = (ex - sgn * h_off * nx_d, ey - sgn * h_off * ny_d)
    return (ex, ey), (dx, dy), sgn, _octi_stub((px, py), ep_p), _octi_stub((nx_, ny_), ep_n)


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

    m0 = (0.5 * (ep0['p_pos'][0] + ep0['n_pos'][0]), 0.5 * (ep0['p_pos'][1] + ep0['n_pos'][1]))
    m1 = (0.5 * (ep1['p_pos'][0] + ep1['n_pos'][0]), 0.5 * (ep1['p_pos'][1] + ep1['n_pos'][1]))
    e0, dir0, _, st0_p, st0_n = _choose_launch(router, ep0, m1, p_net, n_net, w, gap)
    e1, dir1, _, st1_p, st1_n = _choose_launch(router, ep1, m0, p_net, n_net, w, gap)

    # Build pair-inflated legality maps on the full board (or generous ROI) excluding p_net & n_net
    rc_p = M.net_rcs[p_net][0]
    w_rc = M.rcs[rc_p][1]
    extra_trk = h_off + max(0.0, 0.5 * (w - w_rc)) + 0.5 * G.g
    pad_trk_cells = int(math.ceil(extra_trk / G.g))

    # Inflated track owner map [nr, ny, nx]: -1 free, -2 blocked
    own_trk_pair = np.full((M.nr, G.ny, G.nx), -1, dtype=np.int32)
    for li in range(M.nr):
        o = M.own_trk[rc_p, li]
        blocked = ((o != -1) & (o != p_net) & (o != n_net)) | (router.cnt_trk[rc_p, li] > 0)
        dil = _dilate_mask(blocked, pad_trk_cells)
        own_trk_pair[li][dil] = -2

    # Inflated per-via-type owner map [nvt, ny, nx] (accounts for symmetric pair via spacing hv)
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

    # Ensure launch/landing cells themselves are legal on their starting/ending layers
    i_s, j_s = G.ij(*e0)
    i_t, j_t = G.ij(*e1)
    if not (0 <= i_s < G.nx and 0 <= j_s < G.ny and 0 <= i_t < G.nx and 0 <= j_t < G.ny):
        return None
    own_trk_pair[ep0['li'], j_s, i_s] = -1
    own_trk_pair[ep1['li'], j_t, i_t] = -1

    # Search coupled centreline with direction-aware 45-degree bend costs (1 width variant per layer)
    ns_p = M.nr + 1
    zero_cnt = [np.zeros((G.ny, G.nx), np.int32) for _ in range(M.nr)]
    zero_hist = [np.zeros((G.ny, G.nx), np.float32) for _ in range(M.nr)]
    own_l = [own_trk_pair[li] for li in range(M.nr)] + [None]
    cnt_l = zero_cnt + [None]
    hist_l = zero_hist + [None]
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
    vtc = router.vt_costs(max(router.p.via_cost * 2.0, 3.0))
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
    src = np.array([ep0['li'] * N + j_s * G.nx + i_s], np.int64)
    tgt = np.array([ep1['li'] * N + j_t * G.nx + i_t], np.int64)
    tbox = np.array([i_t, j_t, i_t, j_t], np.int32)
    cpu = router._pcpu if hasattr(router, '_pcpu') else CpuCore(1)
    # Try tight ROI first, then full board
    pad_roi = int(math.ceil(4.0 / G.g))
    rois = [
        (max(0, min(i_s, i_t) - pad_roi), max(0, min(j_s, j_t) - pad_roi),
         min(G.nx, max(i_s, i_t) + pad_roi + 1), min(G.ny, max(j_s, j_t) + pad_roi + 1)),
        (0, 0, G.nx, G.ny),
    ]
    # Enforce clean axis-aligned departure/arrival headings at e0 and e1 so coupled legs stay at full w+gap spacing
    from .router import STEP_K
    def _dir_mask(dx, dy):
        k = STEP_K.get((int(round(dx)), int(round(dy))))
        return np.array([1 << k], np.uint8) if k is not None else None
    smask = _dir_mask(dir0[0], dir0[1])
    tmask = _dir_mask(-dir1[0], -dir1[1])
    path = np.zeros(0, np.int64)
    for roi in rois:
        path, _, _ = cpu.search_dir(
            S_pair, -1, roi, src, tgt, max(router.p.via_cost * 2.0, 3.0), router.p.wchange, G.g,
            max(router.p.b45, 0.8), max(router.p.b90, 2.5), max(router.p.bexit, 0.5),
            None, None, tbox, smask, tmask, 0.0, via_head=1, vt_cost=vtc,
        )
        if len(path) >= 2:
            break
    if len(path) < 2:
        for roi in rois:
            path, _, _ = cpu.search_dir(
                S_pair, -1, roi, src, tgt, max(router.p.via_cost * 2.0, 3.0), router.p.wchange, G.g,
                max(router.p.b45, 0.8), max(router.p.b90, 2.5), max(router.p.bexit, 0.5),
                None, None, tbox, None, None, 0.0, via_head=1, vt_cost=vtc,
            )
            if len(path) >= 2:
                break
    if len(path) < 2:
        return dict(ok=False, name=dp.get('name', dp['p']), reason='no coupled centreline path')

    # Split centreline into same-layer smoothed runs and layer transitions
    s_arr = (path // N).tolist()
    c_arr = (path % N).tolist()
    runs = []       # list of (li, [(x, y), ...])
    trans = []      # list of (x, y, li_a, li_b, vt_idx)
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
            if len(runs) == 0 and len(ij_run) >= 3:
                fx[1] = 1   # preserve departure heading at launch
            if e + 1 >= len(path) and len(ij_run) >= 3:
                fx[-2] = 1  # preserve arrival heading at landing
            ij_run = cpu.smooth_run(G.nx, own_trk_pair[li], zero_cnt[li], -1, np.array(ij_run, np.int32), fx).tolist()
        # Collinear merge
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
            # Pick lowest-cost legal via type on own_via_pair
            need = (1 << li) | (1 << lb)
            best_vt, best_c = 0, float('inf')
            for vt in range(M.nvt):
                if (int(M.vt_rl_mask[vt]) & need) != need:
                    continue
                if own_via_pair[vt].reshape(-1)[c_tr] == -1 and float(vtc[vt]) < best_c:
                    best_c, best_vt = float(vtc[vt]), vt
            trans.append((*G.xy(c_tr % G.nx, c_tr // G.nx), li, lb, best_vt))
        k = e + 1

    # Choose global orientation sign (+1 = left is P, -1 = right is P) so launch connects without crossing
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

    # Materialise exact parallel P and N segments + symmetric vias across all runs
    segs_p, segs_n = [], []
    vias_p, vias_n = [], []

    run_p_pts, run_n_pts = [], []
    for li, pts in runs:
        if len(pts) >= 2:
            lp, rp = _miter_offset_polyline(pts, h_off)
            pp_pts, nn_pts = (lp, rp) if left_is_p else (rp, lp)
        else:
            # Single-point run (via right at endpoint)
            pp_pts = [pts[0]]
            nn_pts = [pts[0]]
        run_p_pts.append((li, pp_pts))
        run_n_pts.append((li, nn_pts))

    # Connect source pads -> first coupled run start
    li0, p0_list = run_p_pts[0]
    _, n0_list = run_n_pts[0]
    st0_p_final = _octi_stub(ep0['p_pos'], p0_list[0])
    st0_n_final = _octi_stub(ep0['n_pos'], n0_list[0])
    if _segs_intersect(st0_p_final[0], st0_p_final[-1], st0_n_final[0], st0_n_final[-1]):
        # Flip polarity cleanly if needed
        left_is_p = not left_is_p
        run_p_pts, run_n_pts = run_n_pts, run_p_pts
        li0, p0_list = run_p_pts[0]
        _, n0_list = run_n_pts[0]
        st0_p_final = _octi_stub(ep0['p_pos'], p0_list[0])
        st0_n_final = _octi_stub(ep0['n_pos'], n0_list[0])

    segs_p += _seg_list_from_pts(li0, st0_p_final, w)
    segs_n += _seg_list_from_pts(li0, st0_n_final, w)

    # Emit each run + symmetric via pair transitions between runs
    for r_idx in range(len(runs)):
        li, pp_pts = run_p_pts[r_idx]
        _, nn_pts = run_n_pts[r_idx]
        segs_p += _seg_list_from_pts(li, pp_pts, w)
        segs_n += _seg_list_from_pts(li, nn_pts, w)
        if r_idx < len(trans):
            vx, vy, la, lb, vt = trans[r_idx]
            hv = vt_hv[vt]
            # Direction across transition (perpendicular to P-N separation vector)
            dp_x = pp_pts[-1][0] - nn_pts[-1][0]
            dp_y = pp_pts[-1][1] - nn_pts[-1][1]
            dlen = math.hypot(dp_x, dp_y)
            if dlen < 1e-6:
                nx_v, ny_v = 0.0, 1.0
            else:
                nx_v, ny_v = dp_x / dlen, dp_y / dlen
            vp = (round(vx + hv * nx_v, 6), round(vy + hv * ny_v, 6))
            vn = (round(vx - hv * nx_v, 6), round(vy - hv * ny_v, 6))
            vias_p.append((vp[0], vp[1], vt))
            vias_n.append((vn[0], vn[1], vt))
            # Fan out from run end on la -> symmetric vias -> next run start on lb
            segs_p += _seg_list_from_pts(la, _octi_stub(pp_pts[-1], vp), w)
            segs_n += _seg_list_from_pts(la, _octi_stub(nn_pts[-1], vn), w)
            nxt_li, nxt_p = run_p_pts[r_idx + 1]
            _, nxt_n = run_n_pts[r_idx + 1]
            segs_p += _seg_list_from_pts(nxt_li, _octi_stub(vp, nxt_p[0]), w)
            segs_n += _seg_list_from_pts(nxt_li, _octi_stub(vn, nxt_n[0]), w)

    # Connect last coupled run end -> target pads (straight-first from coupled end, diagonal out to wide pads)
    li_end, p_end = run_p_pts[-1]
    _, n_end = run_n_pts[-1]
    st1_p_final = _octi_stub(ep1['p_pos'], p_end[-1])[::-1]
    st1_n_final = _octi_stub(ep1['n_pos'], n_end[-1])[::-1]
    segs_p += _seg_list_from_pts(li_end, st1_p_final, w)
    segs_n += _seg_list_from_pts(li_end, st1_n_final, w)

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

    lp = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in segs_p)
    ln = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in segs_n)
    return dict(ok=True, name=dp.get('name', dp['p']), p_net=p_net, n_net=n_net,
                p_len=round(lp, 3), n_len=round(ln, 3), skew=round(abs(lp - ln), 4),
                vias=len(vias_p) + len(vias_n))


def route_all_diff_pairs(router):
    """Route all unrouted differential pairs in `router.m.prob.diff_pairs` before single-ended negotiation."""
    dps = router.m.prob.diff_pairs
    if not dps:
        return []
    results = []
    for dp in dps:
        res = route_diff_pair(router, dp)
        if res is not None:
            results.append(res)
            if res['ok']:
                router.log(f"diffpair {res['name']}: coupled P={res['p_len']:.2f} mm, N={res['n_len']:.2f} mm "
                           f"(raw skew {res['skew']:.3f} mm), {res['vias']} vias")
            else:
                router.log(f"diffpair {res['name']}: fallback to single-ended ({res.get('reason')})")
    return results
