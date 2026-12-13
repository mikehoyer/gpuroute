"""Serpentine length tuning and intra-pair differential skew / phase matching for gpuroute.

Provides:
  1. Intra-pair phase / skew matching on routed differential pairs (`problem['diff_pairs']`):
     adds 45-degree chamfered outward phase-matching bumps on the shorter leg so |L_P - L_N| <= max_skew_mm
     without encroaching on the partner leg's edge-to-edge gap.
  2. Inter-net bus / group serpentine length tuning (`problem['length_groups']`):
     adds 45-degree chamfered serpentine trombone meanders (with >= 3W self-spacing and exact-geometry
     clearance checks against all obstacles, other nets, and board edges) so every net in the group
     matches the target length within max_skew_mm.
"""
import math

import numpy as np

from .model import MARGIN, poly_poly_dist

_SQRT2 = math.sqrt(2.0)
_K_DIAG = 8.0 - 4.0 * _SQRT2          # 2.3431457505...
_K_TRAP = 2.0 * _SQRT2 - 2.0          # 0.8284271247...


def _board_thickness(prob):
    ph = prob.d.get('physics') or {}
    st = ph.get('stackup') or {}
    return float(st.get('board_t', 1.6))


def net_total_length(router, net):
    """Total geometric + via-barrel length (mm) of `net` (fixed + routed copper)."""
    M, P = router.m, router.m.prob
    segs, vias = router.net_geometry_hdi(net)
    # Also include fixed pre-routed tracks & vias belonging to this net
    tlen = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in segs)
    for t in P.d.get('tracks', ()):
        if t['net'] == net:
            tlen += math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1])
    bt = _board_thickness(P)
    nl_tot = max(2, len(P.layer_names))
    vlen = 0.0
    for (_, _, vt) in vias:
        vtd = M.via_types[vt]
        span_n = max(1, vtd['l_hi'] - vtd['l_lo'])
        vlen += bt * span_n / (nl_tot - 1)
    for v in P.d.get('vias', ()):
        if v['net'] == net:
            lo, hi = P.span_bounds(v.get('span'), v.get('layers'))
            vlen += bt * max(1, hi - lo) / (nl_tot - 1)
    return tlen + vlen


def _ensure_extra(router, net):
    """Materialise `net` into router.extra_segs / router.extra_vias so arbitrary 45-degree meanders can be edited."""
    if net not in router.extra_segs and net not in router.extra_vias:
        segs, vias = router.net_geometry_hdi(net)
        router.extra_segs[net] = list(segs)
        router.extra_vias[net] = list(vias)
        router.routes[net] = []


def _make_bump_pts(ax, ay, ux, uy, nx_, ny_, s0, w_bump, amp, c_max, side):
    """Build one 45-degree chamfered trombone bump along segment starting at s0, width w_bump, amplitude amp.

    Returns (points, exact_added_length). All turns are strictly 45 degrees (135 deg interior, zero acid traps).
    """
    c = min(c_max, 0.5 * amp)
    flat = w_bump - 4.0 * c
    if flat < 0.0:
        c = 0.25 * w_bump
        flat = 0.0
    if amp < 2.0 * c:
        c = 0.5 * amp
        flat = w_bump - 4.0 * c

    def pt(s, n_off):
        return (round(ax + s * ux + side * n_off * nx_, 6), round(ay + s * uy + side * n_off * ny_, 6))

    raw = [
        pt(s0, 0.0),
        pt(s0 + c, c),
        pt(s0 + c, amp - c),
        pt(s0 + 2.0 * c, amp),
        pt(s0 + w_bump - 2.0 * c, amp),
        pt(s0 + w_bump - c, amp - c),
        pt(s0 + w_bump - c, c),
        pt(s0 + w_bump, 0.0),
    ]
    pts = [raw[0]]
    for q in raw[1:]:
        if math.hypot(q[0] - pts[-1][0], q[1] - pts[-1][1]) > 1e-6:
            pts.append(q)
    added = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])) - w_bump
    return pts, added


def _amp_for_delta(delta_per_bump, c_max, w_bump):
    """Solve exact bump amplitude `amp` needed to add `delta_per_bump` mm on one 45-degree trombone bump."""
    if delta_per_bump <= 1e-6:
        return 0.0
    # Regime 1: pure flat-top trapezoid (amp <= 2 * c_max -> c = amp/2, delta = (2*sqrt(2)-2) * amp)
    c_lim = min(c_max, 0.25 * w_bump)
    max_trap = _K_TRAP * (2.0 * c_lim)
    if delta_per_bump <= max_trap:
        return delta_per_bump / _K_TRAP
    # Regime 2: vertical risers present (c = c_lim, delta = 2*amp - (8 - 4*sqrt(2))*c_lim)
    return 0.5 * (delta_per_bump + _K_DIAG * c_lim)


def _candidate_legal(router, net, li, new_segs, other_own_segs, w, partner_segs=None, partner_gap=0.0,
                     skip_ends=False):
    """Exact-geometry check of candidate meander segments for an unstamped `net`.

    When `skip_ends=True`, `new_segs[0]` and `new_segs[-1]` are assumed to be collinear sub-segments
    of the already-legal original segment, so endpoint checks against pre-existing adjacent corners
    and neck transitions are skipped (full-net conflict checking still runs on commit).
    """
    M, G, P = router.m, router.m.grid, router.m.prob
    # Choose routing class matching w (nominal if w >= rc0 width else neck)
    rcs = M.net_rcs[net]
    rc = rcs[0] if w >= M.rcs[rcs[0]][1] - 1e-6 else rcs[-1]
    own_m = M.own_trk[rc, li]
    cnt_m = router.cnt_trk[rc, li]
    extra_r = max(0.0, 0.5 * (w - M.rcs[rc][1]))
    cl_self = max(P.clearance(net, net), M.prob.rules.get('min_clearance', 0.15))

    n_new = len(new_segs)
    if skip_ends and n_new >= 3:
        check_idxs = range(1, n_new - 1)
    else:
        check_idxs = range(n_new)

    # 1. Sample every newly deviated candidate segment against board outline, static obstacles, and other-net stamps
    step_mm = max(0.02, 0.5 * G.g)
    pad_check = int(math.ceil(extra_r / G.g))
    for idx_s in check_idxs:
        (_, x1, y1, x2, y2, sw) = new_segs[idx_s]
        L = math.hypot(x2 - x1, y2 - y1)
        nstep = max(2, int(math.ceil(L / step_mm)))
        for k in range(nstep + 1):
            u = k / nstep
            x = x1 + u * (x2 - x1)
            y = y1 + u * (y2 - y1)
            i, j = G.ij(x, y)
            if not (0 <= i < G.nx and 0 <= j < G.ny):
                return False
            if pad_check == 0:
                o = int(own_m[j, i])
                if o != -1 and o != net:
                    return False
                if int(cnt_m[j, i]) > 0:
                    return False
            else:
                for dj in range(-pad_check, pad_check + 1):
                    for di in range(-pad_check, pad_check + 1):
                        if di * di + dj * dj > pad_check * pad_check:
                            continue
                        ii, jj = i + di, j + dj
                        if not (0 <= ii < G.nx and 0 <= jj < G.ny):
                            return False
                        o = int(own_m[jj, ii])
                        if o != -1 and o != net:
                            return False
                        if int(cnt_m[jj, ii]) > 0:
                            return False

    # 2. Check self-clearance between segments separated along the trace (skip adjacent corners & 45-deg chamfers)
    def _touches(sa, sb):
        ea = ((sa[1], sa[2]), (sa[3], sa[4]))
        eb = ((sb[1], sb[2]), (sb[3], sb[4]))
        return any(math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-4 for p in ea for q in eb)

    # Cumulative arc length along new_segs so we only test non-local pairs (arc distance > 2.5 * w + cl_self)
    arc = [0.0]
    for sa in new_segs:
        arc.append(arc[-1] + math.hypot(sa[3] - sa[1], sa[4] - sa[2]))
    min_arc_sep = max(2.5 * w + cl_self, 0.5)

    check_set = set(check_idxs)
    for idx_a, sa in enumerate(new_segs):
        pa = [(sa[1], sa[2]), (sa[3], sa[4])]
        ra = sa[5] / 2.0
        for idx_b in range(idx_a + 2, n_new):
            if arc[idx_b] - arc[idx_a + 1] < min_arc_sep:
                continue
            sb = new_segs[idx_b]
            if _touches(sa, sb):
                continue
            d = poly_poly_dist(pa, ra, [(sb[1], sb[2]), (sb[3], sb[4])], sb[5] / 2.0)
            if d < cl_self - 1e-4:
                return False
        if idx_a not in check_set:
            continue
        for sb in other_own_segs:
            if sb[0] != li or _touches(sa, sb):
                continue
            d = poly_poly_dist(pa, ra, [(sb[1], sb[2]), (sb[3], sb[4])], sb[5] / 2.0)
            if d < cl_self - 1e-4:
                return False
        if partner_segs:
            for sb in partner_segs:
                if sb[0] != li:
                    continue
                d = poly_poly_dist(pa, ra, [(sb[1], sb[2]), (sb[3], sb[4])], sb[5] / 2.0)
                if d < partner_gap - 1e-4:
                    return False
    return True


def _amp_ladder(amp_cap, min_amp):
    """Return a deduplicated descending amplitude ladder from `amp_cap` down to `min_amp`."""
    amps = [amp_cap]
    if amp_cap > min_amp * 1.15:
        for f in (0.80, 0.64, 0.50, 0.38, 0.28, 0.20, 0.14):
            a = max(min_amp, amp_cap * f)
            if amps[-1] - a > 0.02:
                amps.append(a)
        if amps[-1] - min_amp > 0.02:
            amps.append(min_amp)
    return amps


def _build_cand_segs(li, x1, y1, x2, y2, w, ux, uy, nx_, ny_, bumps, w_bump, c_max):
    """Build cleaned segment tuple list + exact added length from a sorted list of `(s0, amp, side)` bumps."""
    pts = [(x1, y1)]
    tot_add = 0.0
    for (sb, amp, side) in bumps:
        bpts, badd = _make_bump_pts(x1, y1, ux, uy, nx_, ny_, sb, w_bump, amp, c_max, side)
        pts.extend(bpts)
        tot_add += badd
    pts.append((x2, y2))
    clean_pts = [pts[0]]
    for q in pts[1:]:
        if math.hypot(q[0] - clean_pts[-1][0], q[1] - clean_pts[-1][1]) > 1e-6:
            clean_pts.append(q)
    cand_segs = [(li, a[0], a[1], b[0], b[1], w) for a, b in zip(clean_pts, clean_pts[1:])]
    return cand_segs, tot_add


def _greedy_pack_segment(router, net, li, x1, y1, x2, y2, w, L_seg, m_end, ux, uy, nx_, ny_,
                         rem, w_bump, gap_b, c_max, max_amp, min_amp, other_own,
                         partner_segs=None, partner_gap=0.0):
    """Pack individual legal bumps into every unobstructed sub-window along a segment."""
    placed = []
    tot_add = 0.0
    s = m_end
    s_lim = L_seg - m_end - w_bump
    step_skip = max(0.25, 0.5 * w_bump)
    sides = (1.0, -1.0)
    while s <= s_lim + 1e-9 and (rem - tot_add) > 0.02:
        rem_loc = rem - tot_add
        amp_cap = min(max_amp, max(min_amp, _amp_for_delta(rem_loc, c_max, w_bump)))
        amps = _amp_ladder(amp_cap, min_amp)
        best_step = None  # (abs_err, badd, amp, side)
        for side in sides:
            for amp in amps:
                if amp < min_amp - 1e-6:
                    continue
                trial = placed + [(s, amp, side)]
                c_segs, c_add = _build_cand_segs(li, x1, y1, x2, y2, w, ux, uy, nx_, ny_, trial, w_bump, c_max)
                if _candidate_legal(router, net, li, c_segs, other_own, w,
                                    partner_segs=partner_segs, partner_gap=partner_gap, skip_ends=True):
                    badd = c_add - tot_add
                    err = abs(rem - c_add)
                    if badd > 1e-3 and c_add <= rem + 0.06:
                        if best_step is None or err < best_step[0]:
                            best_step = (err, badd, amp, side)
                    break  # largest legal amp on this side found
        if best_step is not None:
            _, badd, amp, side = best_step
            placed.append((s, amp, side))
            tot_add += badd
            s += w_bump + gap_b
        else:
            s += step_skip
    if not placed:
        return None
    c_segs, c_add = _build_cand_segs(li, x1, y1, x2, y2, w, ux, uy, nx_, ny_, placed, w_bump, c_max)
    return (abs(rem - c_add), c_add, c_segs)


def _tune_single_net(router, net, delta_needed, meander_gap_mult=3.0, max_amp=3.0,
                     partner_segs=None, partner_gap=0.0, prefer_ends=False, partner_net=None):
    """Add up to `delta_needed` mm to `net` using 45-degree serpentine meanders. Returns actual mm added."""
    if delta_needed <= 1e-3:
        return 0.0
    M, P = router.m, router.m.prob
    _ensure_extra(router, net)
    segs = list(router.extra_segs[net])
    if not segs:
        return 0.0

    # Temporarily unstamp net (and diff-pair partner, which is checked with exact geometry via partner_segs)
    # so coarse grid-inflated partner stamps never falsely block outward phase-matching bumps.
    router.stamp(net, -1)
    if partner_net is not None:
        router.stamp(partner_net, -1)
    added_total = 0.0
    cl = max(P.clearance(net, net), P.rules.get('min_clearance', 0.15))

    # Sort candidate segments: longest straight trunks first (or near ends when phase-matching local skew)
    order = sorted(range(len(segs)),
                   key=lambda k: -math.hypot(segs[k][3] - segs[k][1], segs[k][4] - segs[k][2]))
    if prefer_ends and len(segs) >= 3:
        # Still prefer segments long enough to fit a clean bump, slightly favouring outer/end segments
        order = sorted(range(len(segs)),
                       key=lambda k: -(math.hypot(segs[k][3] - segs[k][1], segs[k][4] - segs[k][2])
                                       + (0.5 if k in (0, 1, len(segs) - 2, len(segs) - 1) else 0.0)))

    # Work on a mutable copy of segment list (replace segment indices cleanly by tracking replacements)
    replacements = {}
    for idx in order:
        rem = delta_needed - added_total
        if rem <= 0.01:
            break
        li, x1, y1, x2, y2, w = segs[idx]
        L_seg = math.hypot(x2 - x1, y2 - y1)
        m_end = max(0.25, w + cl)
        usable = L_seg - 2.0 * m_end
        min_cc = max(w * (meander_gap_mult + 1.0), w + cl + 0.04)
        c_max = min(0.35 * min_cc, max(0.12, w))
        w_bump = max(min_cc + 2.0 * c_max, 4.0 * c_max + 0.04)
        gap_b = max(0.04, min_cc - 2.0 * c_max)
        if usable < w_bump + 0.02:
            continue
        ux, uy = (x2 - x1) / L_seg, (y2 - y1) / L_seg
        nx_, ny_ = -uy, ux

        # Build current list of all OTHER segments of this net for self-clearance checks
        other_own = []
        for j, s_ in enumerate(segs):
            if j == idx:
                continue
            if j in replacements:
                other_own.extend(replacements[j])
            else:
                other_own.append(s_)

        max_bumps = max(1, int(math.floor((usable + gap_b) / (w_bump + gap_b))))
        if partner_segs is not None:
            max_bumps = min(6, max_bumps)
        min_amp = max(0.20, 1.1 * w) if rem > 0.22 else 0.14
        best_cand = None  # (abs_err, added, cand_segs)

        # Differential-pair phase bumps stay strictly single-sided outward ('+', '-') so they never weave
        # toward the partner leg; single-ended bus meanders prefer single-sided trombones before alternating.
        patterns = ('+', '-') if partner_segs is not None else ('+', '-', 'alt+', 'alt-')
        # Try centered anchor first; only slide along the segment if centered placement cannot meet rem.
        anchor_fracs = (0.5, 0.15, 0.85, 0.32, 0.68, 0.0, 1.0)
        any_legal_for_seg = False
        for nb in range(1, max_bumps + 1):
            span_used = nb * w_bump + (nb - 1) * gap_b
            if span_used > usable + 1e-9:
                break
            slack = max(0.0, usable - span_used)
            fracs = (0.5,) if slack < 0.25 else anchor_fracs
            amp_exact = _amp_for_delta(rem / nb, c_max, w_bump)
            amp_cap = min(max_amp, max(min_amp, amp_exact))
            amps_to_try = _amp_ladder(amp_cap, min_amp)
            found_for_nb = False
            any_legal_nb = False
            for frac in fracs:
                s_start = m_end + frac * slack
                for pat in patterns:
                    for amp in amps_to_try:
                        if amp < min_amp - 1e-6:
                            continue
                        bumps = []
                        for b in range(nb):
                            sb = s_start + b * (w_bump + gap_b)
                            if pat == '+':
                                side = 1.0
                            elif pat == '-':
                                side = -1.0
                            elif pat == 'alt+':
                                side = 1.0 if (b % 2 == 0) else -1.0
                            else:
                                side = -1.0 if (b % 2 == 0) else 1.0
                            bumps.append((sb, amp, side))
                        cand_segs, tot_add = _build_cand_segs(li, x1, y1, x2, y2, w, ux, uy, nx_, ny_,
                                                              bumps, w_bump, c_max)
                        if _candidate_legal(router, net, li, cand_segs, other_own, w,
                                            partner_segs=partner_segs, partner_gap=partner_gap, skip_ends=True):
                            any_legal_nb = True
                            any_legal_for_seg = True
                            err = abs(rem - tot_add)
                            if best_cand is None or (tot_add <= rem + 0.05 and err < best_cand[0]):
                                best_cand = (err, tot_add, cand_segs)
                            if err <= 0.02:
                                found_for_nb = True
                                break
                            break  # largest legal amp for this (nb, frac, pat) found
                    if found_for_nb:
                        break
                if found_for_nb:
                    break
            if best_cand is not None and best_cand[0] <= 0.02:
                break
            # If even `nb` bumps could not fit legally at any anchor/pattern/amplitude, larger `nb` won't either.
            if not any_legal_nb:
                break

        # Multi-zone greedy packer when uniform block placement is split by mid-segment obstacles
        if (partner_segs is None and (best_cand is None or best_cand[0] > 0.15)
                and usable >= 2.0 * w_bump and (any_legal_for_seg or L_seg >= 6.0)):
            gp = _greedy_pack_segment(router, net, li, x1, y1, x2, y2, w, L_seg, m_end, ux, uy, nx_, ny_,
                                      rem, w_bump, gap_b, c_max, max_amp, min_amp, other_own,
                                      partner_segs=partner_segs, partner_gap=partner_gap)
            if gp is not None and (best_cand is None or (gp[1] <= rem + 0.06 and gp[0] < best_cand[0] - 0.02)):
                best_cand = gp

        if best_cand is not None and best_cand[1] > 1e-3:
            replacements[idx] = best_cand[2]
            added_total += best_cand[1]

    if replacements:
        new_all = []
        for idx, s_ in enumerate(segs):
            if idx in replacements:
                new_all.extend(replacements[idx])
            else:
                new_all.append(s_)
        old_segs = router.extra_segs[net]
        router.extra_segs[net] = new_all
        router.stamp(net, +1)
        # Check conflicts against all non-partner nets (partner clearance is verified exactly via partner_segs)
        has_conflict = bool(router.conflicts_near(net))
        if partner_net is not None:
            router.stamp(partner_net, +1)
        if has_conflict or not router.pour_ok():
            router.stamp(net, -1)
            router.extra_segs[net] = old_segs
            router.stamp(net, +1)
            return 0.0
        router.protected_nets.add(net)
        return added_total

    router.stamp(net, +1)
    if partner_net is not None:
        router.stamp(partner_net, +1)
    return 0.0


def tune_diff_pair_skew(router, dp):
    """Phase-match intra-pair skew on a differential pair `dp` by adding outward bumps on the shorter leg."""
    P = router.m.prob
    p_info = P.net_by_name.get(dp['p'])
    n_info = P.net_by_name.get(dp['n'])
    if p_info is None or n_info is None:
        return None
    p_net, n_net = p_info['id'], n_info['id']
    if p_net not in router.m.route_nets or n_net not in router.m.route_nets:
        return None
    max_skew = float(dp.get('max_skew_mm', 0.10))
    gap = float(dp.get('gap', p_info['clearance']))
    lp = net_total_length(router, p_net)
    ln = net_total_length(router, n_net)
    skew0 = abs(lp - ln)
    if skew0 <= max_skew:
        return dict(name=dp.get('name', dp['p']), skew_before=round(skew0, 4),
                    skew_after=round(skew0, 4), added=0.0, ok=True)
    short_net, long_net = (p_net, n_net) if lp < ln else (n_net, p_net)
    partner_segs, _ = router.net_geometry_hdi(long_net)
    added = _tune_single_net(
        router, short_net, skew0, meander_gap_mult=2.5, max_amp=1.5,
        partner_segs=partner_segs, partner_gap=gap, prefer_ends=True, partner_net=long_net,
    )
    lp1, ln1 = net_total_length(router, p_net), net_total_length(router, n_net)
    skew1 = abs(lp1 - ln1)
    return dict(name=dp.get('name', dp['p']), skew_before=round(skew0, 4),
                skew_after=round(skew1, 4), added=round(added, 4), ok=(skew1 <= max_skew + 0.01))


def _tune_with_fallbacks(router, net, target, max_skew, gap_mult, max_amp=5.5,
                         partner_segs=None, partner_gap=0.0, partner_net=None):
    """Tune `net` toward `target`, falling back to tighter legal meander pitch when tight lanes need it."""
    tot = 0.0
    mults = [gap_mult]
    for gm in (2.0, 1.5):
        if gm < gap_mult - 1e-6:
            mults.append(gm)
    for gm in mults:
        need = target - net_total_length(router, net)
        if need <= max_skew * 0.4:
            break
        added = _tune_single_net(router, net, need, meander_gap_mult=gm, max_amp=max_amp,
                                 partner_segs=partner_segs, partner_gap=partner_gap, partner_net=partner_net)
        tot += added
        if target - net_total_length(router, net) <= max_skew * 0.6:
            break
    return tot


def _escape_boxed_net(router, net, target, max_skew, gap_mult):
    """Relocate a completely boxed-in single-ended length-group net onto an open layer/corridor, then tune it.

    Temporarily adds a history repulsion halo along the net's cramped segments so `route_batch` moves the
    net into open copper (0 conflicts), cleans it, and tunes its length. Reverts completely unless error to
    `target` strictly decreases with 0 conflicts and intact pours.
    """
    M, G = router.m, router.m.grid
    old_len = net_total_length(router, net)
    old_err = abs(target - old_len)
    if old_len >= target - max_skew:
        return 0.0
    cur_segs, _ = router.net_geometry_hdi(net)
    long_segs = [s for s in cur_segs if math.hypot(s[3] - s[1], s[4] - s[2]) >= 1.5]
    if not long_segs:
        return 0.0

    # Snapshot full router state for `net` so rollback is exact
    old_routes = [p.copy() for p in router.routes.get(net, [])]
    had_es = net in router.extra_segs
    had_ev = net in router.extra_vias
    old_es = list(router.extra_segs[net]) if had_es else None
    old_ev = list(router.extra_vias[net]) if had_ev else None
    had_unr = net in router.unrouted
    old_unr = list(router.unrouted[net]) if had_unr else None
    was_prot = net in router.protected_nets
    hist_bak = router.hist_trk.copy()

    def _restore():
        router.stamp(net, -1)
        router.routes[net] = old_routes
        if had_es:
            router.extra_segs[net] = old_es
        else:
            router.extra_segs.pop(net, None)
        if had_ev:
            router.extra_vias[net] = old_ev
        else:
            router.extra_vias.pop(net, None)
        if had_unr:
            router.unrouted[net] = old_unr
        else:
            router.unrouted.pop(net, None)
        if was_prot:
            router.protected_nets.add(net)
        else:
            router.protected_nets.discard(net)
        router.stamp(net, +1)

    # Stamp a temporary corridor-repulsion halo along cramped segments on their current layer(s)
    rad_cells = max(2, int(round(0.9 / G.g)))
    step_mm = max(0.1, G.g)
    for (li, x1, y1, x2, y2, _) in long_segs:
        L = math.hypot(x2 - x1, y2 - y1)
        nstep = max(2, int(math.ceil(L / step_mm)))
        for k in range(nstep + 1):
            u = k / nstep
            ci, cj = G.ij(x1 + u * (x2 - x1), y1 + u * (y2 - y1))
            j0, j1 = max(0, cj - rad_cells), min(G.ny, cj + rad_cells + 1)
            i0, i1 = max(0, ci - rad_cells), min(G.nx, ci + rad_cells + 1)
            if j0 < j1 and i0 < i1:
                router.hist_trk[li, j0:j1, i0:i1] += 12.0
    router.hist_changed()

    try:
        # Remove materialized extra_segs and protection so route_batch & conflicts() inspect the new route honestly
        router.stamp(net, -1)
        router.protected_nets.discard(net)
        router.extra_segs.pop(net, None)
        router.extra_vias.pop(net, None)
        router.routes[net] = []
        router.route_batch([net], pres=500.0)
    finally:
        router.hist_trk[:] = hist_bak
        router.hist_changed()

    if router.unrouted.get(net) or router.conflicts(net) or router.conflicts_near(net) or not router.pour_ok():
        _restore()
        return 0.0

    # Straighten/chamfer the liberated route before meandering
    if router.p.clean:
        from .optimize import clean
        clean(router, [net], router.p.jog_mm, router.p.chamfer_mm, router.p.stair_mm)

    new_len0 = net_total_length(router, net)
    if (new_len0 > target + max(0.30, max_skew * 0.85)
            or router.conflicts(net) or router.conflicts_near(net) or not router.pour_ok()):
        _restore()
        return 0.0

    _tune_with_fallbacks(router, net, target, max_skew, gap_mult, max_amp=5.5)
    final_len = net_total_length(router, net)
    new_err = abs(target - final_len)
    if (router.conflicts_near(net) or not router.pour_ok()
            or final_len > target + max(0.30, max_skew * 0.85)
            or new_err >= old_err - 0.10):
        _restore()
        return 0.0
    router.protected_nets.add(net)
    return max(0.0, final_len - old_len)


def tune_length_group(router, lg):
    """Tune all nets in a `length_group` to match the group target length within `max_skew_mm`."""
    P = router.m.prob
    net_ids = []
    for nm in lg.get('nets', []):
        info = P.net_by_name.get(nm)
        if info is not None and info['id'] in router.m.route_nets:
            net_ids.append(info['id'])
    if not net_ids:
        return None
    # Build partner lookup so nets that belong to a diff pair keep partner clearance during group tuning
    dp_partner = {}
    for dp in P.diff_pairs:
        pi, ni = P.net_by_name.get(dp['p']), P.net_by_name.get(dp['n'])
        if pi and ni:
            g = float(dp.get('gap', pi['clearance']))
            dp_partner[pi['id']] = (ni['id'], g)
            dp_partner[ni['id']] = (pi['id'], g)

    lens0 = {n: net_total_length(router, n) for n in net_ids}
    skew0 = max(lens0.values()) - min(lens0.values())
    target = lg.get('target_mm')
    if target is None:
        target = max(lens0.values())
        if lg.get('min_mm') is not None:
            target = max(target, float(lg['min_mm']))
    else:
        target = float(target)
    if lg.get('max_mm') is not None:
        target = min(target, float(lg['max_mm']))
    max_skew = float(lg.get('max_skew_mm', 0.10))
    gap_mult = float(lg.get('meander_gap_mult', 3.0))

    tuned_set = set()
    # Pass 1: same-layer meanders (centered -> sliding -> multi-zone greedy -> tighter legal pitch fallback)
    for n in sorted(net_ids, key=lambda x: lens0[x]):
        need = target - net_total_length(router, n)
        if need <= max_skew * 0.4:
            continue
        p_segs, p_gap, p_id = None, 0.0, None
        if n in dp_partner:
            p_id, p_gap = dp_partner[n]
            p_segs, _ = router.net_geometry_hdi(p_id)
        added = _tune_with_fallbacks(router, n, target, max_skew, gap_mult, max_amp=5.5,
                                     partner_segs=p_segs, partner_gap=p_gap, partner_net=p_id)
        if added > 1e-3:
            tuned_set.add(n)

    # Pass 2: corridor escape for completely boxed-in single-ended nets, followed by a polish pass
    escaped = False
    for n in sorted(net_ids, key=lambda x: net_total_length(router, x)):
        if n in dp_partner:
            continue
        if target - net_total_length(router, n) > max_skew:
            if _escape_boxed_net(router, n, target, max_skew, gap_mult) > 1e-3:
                tuned_set.add(n)
                escaped = True
    if escaped:
        # Moving a boxed-in net can open lateral room for its former neighbors; re-try any still-short nets
        for n in sorted(net_ids, key=lambda x: net_total_length(router, x)):
            need = target - net_total_length(router, n)
            if need <= max_skew * 0.6:
                continue
            p_segs, p_gap, p_id = None, 0.0, None
            if n in dp_partner:
                p_id, p_gap = dp_partner[n]
                p_segs, _ = router.net_geometry_hdi(p_id)
            if _tune_with_fallbacks(router, n, target, max_skew, gap_mult, max_amp=5.5,
                                    partner_segs=p_segs, partner_gap=p_gap, partner_net=p_id) > 1e-3:
                tuned_set.add(n)

    lens1 = {n: net_total_length(router, n) for n in net_ids}
    skew1 = max(lens1.values()) - min(lens1.values())
    return dict(name=lg.get('name', 'group'), nets=len(net_ids), tuned=len(tuned_set),
                target=round(target, 3), skew_before=round(skew0, 4), skew_after=round(skew1, 4),
                ok=(skew1 <= max_skew + 0.02))


def tune_all(router):
    """Run intra-pair skew matching on all diff pairs and serpentine length tuning on all length groups."""
    P = router.m.prob
    out = dict(pairs=[], groups=[])
    for dp in P.diff_pairs:
        res = tune_diff_pair_skew(router, dp)
        if res is not None:
            out['pairs'].append(res)
            router.log(f"length tune pair {res['name']}: skew {res['skew_before']:.3f} -> {res['skew_after']:.3f} mm "
                       f"(+{res['added']:.3f} mm)")
    for lg in P.length_groups:
        res = tune_length_group(router, lg)
        if res is not None:
            out['groups'].append(res)
            router.log(f"length tune group {res['name']} ({res['nets']} nets, target {res['target']:.2f} mm): "
                       f"skew {res['skew_before']:.3f} -> {res['skew_after']:.3f} mm ({res['tuned']} tuned)")
    # Final intra-pair skew polish if a diff pair was part of a length group
    if P.diff_pairs and P.length_groups:
        for dp in P.diff_pairs:
            tune_diff_pair_skew(router, dp)
    return out
