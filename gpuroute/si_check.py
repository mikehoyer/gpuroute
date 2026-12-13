"""Post-route Signal Integrity (SI) audit for gpuroute problem + solution JSON pairs.

Audits routed PCBs against physical high-speed SI criteria using gpuroute's 2-D finite-volume
field solver (`gpuroute.fieldsolve`) and exact trace/via geometry:
  1. Characteristic impedance (microstrip and asymmetric/symmetric stripline, single-ended and diff).
  2. Intra-pair differential skew (mm and 3-D electrical flight time in ps).
  3. Inter-net length-group skew (mm and 3-D electrical flight time in ps, including fixed fanout copper).
  4. Via stub length and quarter-wave resonance frequency (`c / (4 * L_stub * sqrt(er))`).
  5. Crosstalk spacing (`3H` edge-to-edge gap between non-partner parallel high-speed segments).
  6. Return GND via proximity beside high-speed layer transitions.
  7. Nyquist insertion loss estimate (copper skin-effect + surface roughness + dielectric loss tangent).
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from . import fieldsolve as fs

_C0 = fs.C0


def _pt_seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _orient(ax, ay, bx, by, cx, cy):
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _seg_seg_dist(ax, ay, bx, by, cx, cy, dx, dy):
    o1, o2 = _orient(ax, ay, bx, by, cx, cy), _orient(ax, ay, bx, by, dx, dy)
    o3, o4 = _orient(cx, cy, dx, dy, ax, ay), _orient(cx, cy, dx, dy, bx, by)
    if (o1 * o2 < 0.0) and (o3 * o4 < 0.0):
        return 0.0
    return min(
        _pt_seg_dist(ax, ay, cx, cy, dx, dy),
        _pt_seg_dist(bx, by, cx, cy, dx, dy),
        _pt_seg_dist(cx, cy, ax, ay, bx, by),
        _pt_seg_dist(dx, dy, ax, ay, bx, by),
    )


def _arc_length_mm(a, mid, b):
    """Exact circular arc length (mm) from start `a`, midpoint `mid`, and end `b`."""
    ax, ay = float(a[0]), float(a[1])
    mx, my = float(mid[0]), float(mid[1])
    bx, by = float(b[0]), float(b[1])
    d = 2.0 * (ax * (my - by) + mx * (by - ay) + bx * (ay - my))
    if abs(d) < 1e-9:
        return math.hypot(mx - ax, my - ay) + math.hypot(bx - mx, by - my)
    a2, m2, b2 = ax * ax + ay * ay, mx * mx + my * my, bx * bx + by * by
    cx = (a2 * (my - by) + m2 * (by - ay) + b2 * (ay - my)) / d
    cy = (a2 * (bx - mx) + m2 * (ax - bx) + b2 * (mx - ax)) / d
    r = math.hypot(ax - cx, ay - cy)
    a1 = math.atan2(ay - cy, ax - cx)
    am = math.atan2(my - cy, mx - cx)
    a2_ = math.atan2(by - cy, bx - cx)
    sw = (a2_ - a1) % (2.0 * math.pi)
    if not (((am - a1) % (2.0 * math.pi)) < sw):
        sw = 2.0 * math.pi - sw
    return r * sw


def estimate_insertion_loss_db(length_mm, f_ghz, z0_ohm, width_mm, er=3.4, tan_d=0.002, k_rough=1.30):
    """Estimate total transmission-line insertion loss (dB) at `f_ghz` (conductor + dielectric)."""
    if length_mm <= 0.0 or f_ghz <= 0.0 or z0_ohm <= 0.0 or width_mm <= 0.0:
        return 0.0
    lam0 = _C0 / (f_ghz * 1e9)
    alpha_d = 27.3 * math.sqrt(er) * tan_d / lam0
    rho_cu = 1.72e-8
    mu0 = 4.0e-7 * math.pi
    rs = math.sqrt(math.pi * (f_ghz * 1e9) * mu0 * rho_cu)
    alpha_c = 8.686 * (rs * k_rough) / (z0_ohm * (width_mm * 1e-3))
    return (alpha_d + alpha_c) * (length_mm * 1e-3)


def _extract_stackup(problem_d, stackup=None):
    st = dict(problem_d.get('stackup') or ((problem_d.get('physics') or {}).get('stackup') or {}))
    if stackup:
        st.update(stackup)
    er = float(st.get('er', st.get('epsilon_r', 3.6)))
    tan_d = float(st.get('tan_d', st.get('loss_tangent', 0.015)))
    board_t = float(st.get('board_t', 1.6))
    h_outer = float(st.get('h_outer', st.get('h_mm', 0.10)))
    h_inner1 = float(st.get('h_inner1', st.get('h_inner', 0.10)))
    h_inner2 = float(st.get('h_inner2', h_inner1))
    t_outer = float(st.get('t_outer', 0.035))
    t_inner = float(st.get('t_inner', 0.018))
    tm = float(st.get('tm', 0.015))
    er_m = float(st.get('er_m', 3.5))
    return dict(
        er=er, tan_d=tan_d, board_t=board_t,
        h_outer=h_outer, h_inner1=h_inner1, h_inner2=h_inner2,
        t_outer=t_outer, t_inner=t_inner, tm=tm, er_m=er_m,
    )


def _layer_names(problem_d):
    ls = problem_d.get('layers') or []
    out = []
    for item in ls:
        out.append(item['name'] if isinstance(item, dict) else str(item))
    return out or ['F.Cu', 'B.Cu']


def audit_solution(problem_d, solution_d, stackup=None, f_nyquist_ghz=8.0,
                   max_return_via_mm=1.5, loss_budget_db=9.5, z_tol_pct=10.0,
                   max_next_db=-24.0, rise_time_ps=None):
    """Run a comprehensive quantitative Signal Integrity audit on `(problem_d, solution_d)`.

    Returns a JSON-serializable report dict with `ok` (bool), `failures` (list of human-readable
    strings), and per-category metrics (`impedance`, `diff_pairs`, `length_groups`, `via_stubs`,
    `crosstalk`, `tdr_profiles`, `return_vias`, `insertion_loss`).
    """
    st = _extract_stackup(problem_d, stackup)
    if rise_time_ps is None:
        # 20-80% rise time ~ 0.35 / (2 * f_nyquist) -> e.g. ~15-22 ps for 16 GHz PCIe Gen5
        rise_time_ps = max(12.0, min(80.0, 350.0 / max(2.0 * f_nyquist_ghz, 1.0)))
    lnames = _layer_names(problem_d)
    outer_layers = {lnames[0], lnames[-1]}
    l_idx = {nm: i for i, nm in enumerate(lnames)}
    nl_tot = max(2, len(lnames))

    id2nm = {n['id']: n['name'] for n in problem_d.get('nets', ())}
    tracks_by_net = defaultdict(list)
    tracks_by_layer = defaultdict(list)
    vias_by_net = defaultdict(list)
    gnd_vias = []

    def _add_track(nm, layer, a, b, width, arc=False, mid=None):
        L = _arc_length_mm(a, mid, b) if (arc and mid is not None) else math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))
        seg = (float(a[0]), float(a[1]), float(b[0]), float(b[1]), float(width), layer, nm, L)
        tracks_by_net[nm].append(seg)
        tracks_by_layer[layer].append(seg)

    for t in problem_d.get('tracks', ()):
        nm = t.get('net_name') or id2nm.get(t.get('net'), '')
        _add_track(nm, t['layer'], t['a'], t['b'], t['width'], arc=bool(t.get('arc')), mid=t.get('mid'))
    for t in solution_d.get('tracks', ()):
        nm = t.get('net_name') or id2nm.get(t.get('net'), '')
        _add_track(nm, t['layer'], t['a'], t['b'], t['width'], arc=bool(t.get('arc')), mid=t.get('mid'))

    def _span_of(v):
        sp = v.get('span') or v.get('layers')
        if isinstance(sp, (list, tuple)) and len(sp) >= 2 and sp[0] in l_idx and sp[-1] in l_idx:
            return (sp[0], sp[-1])
        return (lnames[0], lnames[-1])

    def _is_gnd(nm):
        u = nm.upper()
        return u in ('GND', 'DGND', 'AGND', 'PGND', 'VSS') or u.startswith('GND_')

    for src in (problem_d.get('vias', ()), solution_d.get('vias', ())):
        for v in src:
            nm = v.get('net_name') or id2nm.get(v.get('net'), '')
            pos = v['pos']
            tl, bl = _span_of(v)
            rec = (float(pos[0]), float(pos[1]), tl, bl, nm)
            if _is_gnd(nm):
                gnd_vias.append(rec)
            else:
                vias_by_net[nm].append(rec)

    diff_pairs = list(problem_d.get('diff_pairs', ()))
    length_groups = list(problem_d.get('length_groups', ()))
    diff_net_set = set()
    partner_of = {}
    for dp in diff_pairs:
        diff_net_set.add(dp['p'])
        diff_net_set.add(dp['n'])
        partner_of[dp['p']] = dp['n']
        partner_of[dp['n']] = dp['p']

    hs_nets = set(diff_net_set)
    for lg in length_groups:
        hs_nets.update(lg.get('nets', ()))

    # Propagation velocities from 2-D field solve on nominal trace widths
    ms_nom = fs.impedance(st['h_outer'], st['t_outer'], 0.10, st['er'], tm=st['tm'], er_m=st['er_m'])
    ms_dp_nom = fs.impedance(st['h_outer'], st['t_outer'], 0.10, st['er'], tm=st['tm'], er_m=st['er_m'], s=0.10)
    t_ms_se = fs.prop_delay_ps_per_mm(ms_nom['eps_eff'])
    t_ms_dp = fs.prop_delay_ps_per_mm(ms_dp_nom['eps_eff_odd'])
    t_sl = fs.prop_delay_ps_per_mm(st['er'])

    def _net_len_mm(nm):
        return sum(s[7] for s in tracks_by_net[nm])

    def _net_delay_ps(nm):
        tot = 0.0
        for s in tracks_by_net[nm]:
            L, ln = s[7], s[5]
            if ln in outer_layers:
                tot += L * (t_ms_dp if nm in diff_net_set else t_ms_se)
            else:
                tot += L * t_sl
        for (_, _, tl, bl, _) in vias_by_net[nm]:
            dz = st['board_t'] * abs(l_idx[bl] - l_idx[tl]) / (nl_tot - 1)
            tot += dz * t_sl
        return tot

    failures = []

    # 1. 2-D EM field-solved impedance checks
    imp_checks = []
    for dp in diff_pairs:
        z_tgt = dp.get('target_zdiff_ohm')
        if z_tgt is None:
            continue
        z_tgt = float(z_tgt)
        p_segs = tracks_by_net[dp['p']]
        if not p_segs:
            continue
        dom = max(p_segs, key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]))
        w_act = dom[4]
        ln = dom[5]
        s_act = float(dp.get('gap', max(0.08, 0.20 - w_act)))
        if ln in outer_layers:
            z_sol = fs.impedance(st['h_outer'], st['t_outer'], w_act, st['er'],
                                 tm=st['tm'], er_m=st['er_m'], s=s_act)['zdiff']
        else:
            z_sol = fs.stripline_impedance(st['h_inner1'], st['h_inner2'], st['t_inner'],
                                           w_act, st['er'], s=s_act)['zdiff']
        err_pct = 100.0 * (z_sol - z_tgt) / z_tgt
        ok = abs(err_pct) <= z_tol_pct
        imp_checks.append(dict(
            name=dp.get('name', dp['p']), kind='diff', layer=ln,
            width_mm=round(w_act, 4), gap_mm=round(s_act, 4),
            z_ohm=round(z_sol, 2), target_ohm=round(z_tgt, 2),
            err_pct=round(err_pct, 2), ok=ok,
        ))
        if not ok:
            failures.append(f"Impedance {dp.get('name', dp['p'])} ({ln}): {z_sol:.1f} ohm vs {z_tgt:.1f} ohm ({err_pct:+.1f}%)")

    for lg in length_groups:
        z_tgt = lg.get('target_z0_ohm')
        if z_tgt is None:
            continue
        z_tgt = float(z_tgt)
        se_nets = [nm for nm in lg.get('nets', ()) if nm not in diff_net_set and tracks_by_net[nm]]
        if not se_nets:
            continue
        dom = max(tracks_by_net[se_nets[0]], key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]))
        w_act, ln = dom[4], dom[5]
        if ln in outer_layers:
            z_sol = fs.impedance(st['h_outer'], st['t_outer'], w_act, st['er'],
                                 tm=st['tm'], er_m=st['er_m'])['z0']
        else:
            z_sol = fs.stripline_impedance(st['h_inner1'], st['h_inner2'], st['t_inner'],
                                           w_act, st['er'])['z0']
        err_pct = 100.0 * (z_sol - z_tgt) / z_tgt
        ok = abs(err_pct) <= z_tol_pct
        imp_checks.append(dict(
            name=lg.get('name', 'group'), kind='single', layer=ln,
            width_mm=round(w_act, 4), z_ohm=round(z_sol, 2),
            target_ohm=round(z_tgt, 2), err_pct=round(err_pct, 2), ok=ok,
        ))
        if not ok:
            failures.append(f"Impedance {lg.get('name', 'group')} ({ln}): {z_sol:.1f} ohm vs {z_tgt:.1f} ohm ({err_pct:+.1f}%)")

    # 2. Differential pair intra-pair skew (mm & ps)
    dp_checks = []
    for dp in diff_pairs:
        p, n = dp['p'], dp['n']
        if not tracks_by_net[p] or not tracks_by_net[n]:
            continue
        sk_mm = abs(_net_len_mm(p) - _net_len_mm(n))
        sk_ps = abs(_net_delay_ps(p) - _net_delay_ps(n))
        lim_mm = float(dp.get('max_skew_mm', 0.127))
        lim_ps = dp.get('max_skew_ps')
        ok = (sk_mm <= lim_mm + 1e-4) and (lim_ps is None or sk_ps <= float(lim_ps) + 1e-3)
        dp_checks.append(dict(
            name=dp.get('name', p), skew_mm=round(sk_mm, 4), skew_ps=round(sk_ps, 3),
            max_skew_mm=lim_mm, ok=ok,
        ))
        if not ok:
            failures.append(f"Intra-pair skew {dp.get('name', p)}: {sk_mm:.3f} mm ({sk_ps:.2f} ps) > {lim_mm:.3f} mm")

    # 3. Length-group skew (mm & ps)
    lg_checks = []
    for lg in length_groups:
        ns = [nm for nm in lg.get('nets', ()) if tracks_by_net[nm]]
        if len(ns) < 2:
            continue
        mms = [_net_len_mm(nm) for nm in ns]
        pss = [_net_delay_ps(nm) for nm in ns]
        sk_mm = max(mms) - min(mms)
        sk_ps = max(pss) - min(pss)
        delay_mode = (lg.get('mode') == 'delay_ps' or lg.get('max_skew_ps') is not None)
        if delay_mode:
            lim_ps = float(lg.get('max_skew_ps', 5.0))
            ok = sk_ps <= lim_ps + 1e-3
            if not ok:
                failures.append(f"Group flight-time skew {lg.get('name', 'group')}: {sk_ps:.2f} ps > {lim_ps:.2f} ps")
        else:
            lim_mm = float(lg.get('max_skew_mm', 0.25))
            ok = sk_mm <= lim_mm + 1e-4
            if not ok:
                failures.append(f"Group length skew {lg.get('name', 'group')}: {sk_mm:.3f} mm > {lim_mm:.3f} mm")
        lg_checks.append(dict(
            name=lg.get('name', 'group'), nets=len(ns),
            skew_mm=round(sk_mm, 4), skew_ps=round(sk_ps, 3),
            min_ps=round(min(pss), 2), max_ps=round(max(pss), 2), ok=ok,
        ))

    # 4. Via stub resonance & return GND via proximity
    stub_vias = []
    ret_dists = []
    for nm in sorted(hs_nets):
        for (vx, vy, tl, bl, _) in vias_by_net[nm]:
            conn = {s[5] for s in tracks_by_net[nm]
                    if _pt_seg_dist(vx, vy, s[0], s[1], s[2], s[3]) < 0.05}
            if tl == lnames[0]:
                conn.add(lnames[0])
            if bl == lnames[-1]:
                conn.add(lnames[-1])
            it, ib = sorted((l_idx[tl], l_idx[bl]))
            zt = st['board_t'] * it / (nl_tot - 1)
            zb = st['board_t'] * ib / (nl_tot - 1)
            zs = [st['board_t'] * l_idx[L] / (nl_tot - 1) for L in conn if L in l_idx]
            stub = max(max(0.0, min(zs) - zt), max(0.0, zb - max(zs))) if zs else 0.0
            if stub > 0.05:
                f_res = (_C0 / (4.0 * (stub * 1e-3) * math.sqrt(st['er']))) / 1e9
                ok_s = f_res >= 2.0 * f_nyquist_ghz
                stub_vias.append(dict(net=nm, span=[tl, bl], stub_mm=round(stub, 3),
                                      f_res_ghz=round(f_res, 2), ok=ok_s))
                if not ok_s:
                    failures.append(f"Via stub {nm} ({tl}-{bl}): {stub:.3f} mm -> f_res={f_res:.1f} GHz < {2.0*f_nyquist_ghz:.1f} GHz")
            if gnd_vias:
                dmin = min(math.hypot(vx - gx, vy - gy) for (gx, gy, *_) in gnd_vias)
                ret_dists.append(dmin)

    ret_summary = dict(count=len(ret_dists), ok=True)
    if ret_dists:
        ds = sorted(ret_dists)
        within = sum(d <= max_return_via_mm for d in ds)
        ret_summary = dict(
            count=len(ds),
            median_mm=round(ds[len(ds) // 2], 3),
            p90_mm=round(ds[int(0.9 * (len(ds) - 1))], 3),
            max_mm=round(ds[-1], 3),
            within_limit=within,
            limit_mm=max_return_via_mm,
            ok=(ds[len(ds) // 2] <= max_return_via_mm),
        )
        if not ret_summary['ok']:
            failures.append(f"Return GND via median distance {ret_summary['median_mm']:.2f} mm > {max_return_via_mm:.2f} mm")

    # 5. 2-D EM Multi-Conductor Crosstalk (NEXT/FEXT dB) & 3H spacing per layer
    xtalk = {}
    for ln in lnames:
        segs = [s for s in tracks_by_layer[ln]
                if s[6] in hs_nets and s[7] >= 1.0]
        if len(segs) < 2:
            continue
        is_ms = ln in outer_layers
        h_ref = st['h_outer'] if is_ms else max(st['h_inner1'], st['h_inner2'])
        h3 = 3.0 * h_ref
        min_gap = float('inf')
        worst_pair = None
        lt_3h = 0
        for i, a in enumerate(segs):
            for b in segs[i + 1:]:
                if a[6] == b[6] or partner_of.get(a[6]) == b[6]:
                    continue
                if max(a[0], a[2]) + h3 + 0.5 < min(b[0], b[2]) or max(b[0], b[2]) + h3 + 0.5 < min(a[0], a[2]):
                    continue
                if max(a[1], a[3]) + h3 + 0.5 < min(b[1], b[3]) or max(b[1], b[3]) + h3 + 0.5 < min(a[1], a[3]):
                    continue
                d = _seg_seg_dist(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]) - 0.5 * (a[4] + b[4])
                if d < min_gap:
                    min_gap = d
                    worst_pair = (a, b)
                if d < h3:
                    lt_3h += 1
        if min_gap < float('inf') and worst_pair is not None:
            wa, wb = worst_pair[0][4], worst_pair[1][4]
            c_len = min(worst_pair[0][7], worst_pair[1][7])
            mc = fs.multiconductor_matrix(
                st['h_outer'] if is_ms else st['h_inner1'],
                st['h_inner2'],
                st['t_outer'] if is_ms else st['t_inner'],
                (wa, wb), (max(0.02, min_gap),), st['er'],
                microstrip=is_ms, tm=st['tm'], er_m=st['er_m'],
                coupled_len_mm=c_len, rise_time_ps=rise_time_ps,
            )
            ok_x = mc['next_db'] <= max_next_db
            xtalk[ln] = dict(
                min_gap_mm=round(min_gap, 4), rule_3h_mm=round(h3, 4),
                pairs_below_3h=lt_3h,
                aggressor=worst_pair[0][6], victim=worst_pair[1][6],
                next_db=mc['next_db'], fext_db=mc['fext_db'],
                max_next_db=max_next_db, ok=ok_x,
            )
            if not ok_x:
                failures.append(
                    f"Crosstalk NEXT on {ln} ({worst_pair[0][6]} vs {worst_pair[1][6]}, gap={min_gap:.3f} mm): "
                    f"{mc['next_db']:.1f} dB > {max_next_db:.1f} dB"
                )

    # 5b. Segment-by-segment TDR impedance profile for declared diff pairs (including pad antipad compensation)
    antipads = list(solution_d.get('antipads', ())) + list(problem_d.get('antipads', ()))
    ap_by_net = defaultdict(list)
    for ap_item in antipads:
        if ap_item.get('net_name'):
            ap_by_net[ap_item['net_name']].append(ap_item)
    h_deep = st['h_outer'] + st['t_inner'] + st['h_inner1'] + st['t_inner'] + st['h_inner2']
    pads_by_net = defaultdict(list)
    for p in problem_d.get('pads', ()):
        nm = id2nm.get(p.get('net', 0), '')
        if nm:
            pads_by_net[nm].append(p)

    tdr_profiles = []
    for dp in diff_pairs:
        p_nm = dp['p']
        segs = tracks_by_net[p_nm]
        if not segs:
            continue
        s_act = float(dp.get('gap', max(0.08, 0.20 - segs[0][4])))
        sections = []
        # Pad impedance check (single-ended equivalent * 2 -> diff pad impedance)
        for pad in pads_by_net.get(p_nm, ()):
            if pad.get('kind', pad.get('type', 'smd')) != 'smd':
                continue
            sh = pad.get('shape') or {}
            if isinstance(sh, dict) and 'pts' in sh and sh['pts']:
                xs_p = [q[0] for q in sh['pts']]; ys_p = [q[1] for q in sh['pts']]
                pw = min(max(xs_p) - min(xs_p), max(ys_p) - min(ys_p)) + 2.0 * float(sh.get('r', 0.0))
            elif isinstance(sh, dict) and 'w' in sh:
                pw = min(float(sh['w']), float(sh.get('h', sh['w'])))
            else:
                pw = 0.35
            has_ap = any(ap.get('ref') == pad.get('ref') for ap in ap_by_net.get(p_nm, ()))
            h_pad = h_deep if has_ap else st['h_outer']
            z_pad_diff = 2.0 * fs.impedance(h_pad, st['t_outer'], max(0.05, pw), st['er'],
                                            tm=st['tm'], er_m=st['er_m'])['z0']
            sections.append(dict(kind='pad', ref=pad.get('ref', ''), antipad=has_ap, z_ohm=round(z_pad_diff, 1)))
        # Trace layer sections
        by_layer_w = {}
        for s in segs:
            key = (s[5], round(s[4], 4))
            by_layer_w[key] = by_layer_w.get(key, 0.0) + s[7]
        for (ln, w_s), tot_l in sorted(by_layer_w.items()):
            if ln in outer_layers:
                z_s = fs.impedance(st['h_outer'], st['t_outer'], w_s, st['er'],
                                   tm=st['tm'], er_m=st['er_m'], s=s_act)['zdiff']
            else:
                z_s = fs.stripline_impedance(st['h_inner1'], st['h_inner2'], st['t_inner'],
                                             w_s, st['er'], s=s_act)['zdiff']
            sections.append(dict(kind='trace', layer=ln, length_mm=round(tot_l, 2), z_ohm=round(z_s, 1)))
        zs_all = [sec['z_ohm'] for sec in sections]
        tdr_profiles.append(dict(
            name=dp.get('name', p_nm),
            min_z_ohm=min(zs_all), max_z_ohm=max(zs_all),
            sections=sections,
        ))

    # 6. Insertion loss at Nyquist across worst-case high-speed nets (respecting per-net f_nyquist_ghz if declared)
    loss_checks = []
    phys_nets = (problem_d.get('physics') or {}).get('nets') or {}
    if hs_nets:
        def _net_f_nyq(nm):
            pn = phys_nets.get(nm) or {}
            return float(pn.get('f_nyquist_ghz', f_nyquist_ghz))

        def _net_loss_entry(nm):
            L_mm = _net_len_mm(nm)
            if L_mm <= 0.0 or not tracks_by_net[nm]:
                return None
            dom = max(tracks_by_net[nm], key=lambda s: s[7])
            z_nom = 42.5 if nm in diff_net_set else 50.0
            fn = _net_f_nyq(nm)
            ldb = estimate_insertion_loss_db(L_mm, fn, z_nom, dom[4], er=st['er'], tan_d=st['tan_d'])
            return dict(
                net=nm, length_mm=round(L_mm, 2), width_mm=round(dom[4], 4),
                f_nyquist_ghz=round(fn, 2), loss_db=round(ldb, 2),
                budget_db=loss_budget_db, ok=(ldb <= loss_budget_db),
            )

        entries = [e for e in (_net_loss_entry(nm) for nm in sorted(hs_nets)) if e is not None]
        if entries:
            worst = max(entries, key=lambda e: e['loss_db'])
            loss_checks.append(worst)
            if not worst['ok']:
                failures.append(
                    f"Insertion loss {worst['net']} ({worst['length_mm']:.1f} mm @ {worst['f_nyquist_ghz']} GHz): "
                    f"{worst['loss_db']:.2f} dB > {loss_budget_db:.2f} dB"
                )

    return dict(
        ok=(len(failures) == 0),
        failures=failures,
        stackup=st,
        impedance=imp_checks,
        diff_pairs=dp_checks,
        length_groups=lg_checks,
        via_stubs=stub_vias,
        return_vias=ret_summary,
        crosstalk=xtalk,
        tdr_profiles=tdr_profiles,
        insertion_loss=loss_checks,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description='Post-route Signal Integrity audit for gpuroute.')
    ap.add_argument('problem', help='Path to problem.json')
    ap.add_argument('solution', help='Path to solution.json')
    ap.add_argument('--f-nyquist', type=float, default=8.0, help='Nyquist frequency in GHz (default: 8.0)')
    ap.add_argument('--loss-budget', type=float, default=9.5, help='Channel loss budget in dB (default: 9.5)')
    ap.add_argument('--z-tol', type=float, default=10.0, help='Impedance tolerance percent (default: 10.0)')
    ap.add_argument('--json', dest='json_out', help='Write full JSON audit report to path')
    ap.add_argument('--strict', action='store_true', help='Exit non-zero if any SI check fails')
    args = ap.parse_args(argv)

    prob_d = json.loads(Path(args.problem).read_text())
    sol_d = json.loads(Path(args.solution).read_text())
    rep = audit_solution(prob_d, sol_d, f_nyquist_ghz=args.f_nyquist,
                         loss_budget_db=args.loss_budget, z_tol_pct=args.z_tol)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, indent=2))
    status = 'PASS' if rep['ok'] else f"FAIL ({len(rep['failures'])} issues)"
    print(f"SI Audit: {status}")
    print(f"  Impedance checks: {sum(c['ok'] for c in rep['impedance'])}/{len(rep['impedance'])} PASS")
    print(f"  Diff pairs      : {sum(c['ok'] for c in rep['diff_pairs'])}/{len(rep['diff_pairs'])} PASS")
    print(f"  Length groups   : {sum(c['ok'] for c in rep['length_groups'])}/{len(rep['length_groups'])} PASS")
    print(f"  Via stubs       : {sum(not s['ok'] for s in rep['via_stubs'])} resonant / {len(rep['via_stubs'])} >0.05mm")
    for f in rep['failures']:
        print(f"  FAIL: {f}")
    if args.strict and not rep['ok']:
        sys.exit(1)


if __name__ == '__main__':
    main()
