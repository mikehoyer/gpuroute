#!/usr/bin/env python3
"""Tests for 2-D stripline field solver, fanout-via coupled diff-pair launch,
coupled differential trombones, 3-D flight-time (ps) delay matching, and post-route SI audit.
"""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gpuroute.core as _core
from gpuroute import diffpair, fieldsolve as fs, length_tune, si_check
from gpuroute.model import Model
from gpuroute.problem import Problem
from gpuroute.router import Params, Router


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _pad(ref, num, nid, x, y, pw, ph, layer='F.Cu'):
    return dict(
        ref=ref, num=str(num), net=nid, pos=[round(x, 6), round(y, 6)], layers=[layer],
        shape=dict(pts=_rect(round(x - pw / 2, 6), round(y - ph / 2, 6),
                             round(x + pw / 2, 6), round(y + ph / 2, 6)), r=0.0),
        shapes=None, hole=None, plated=False, zone_conn=-1, spoke_angle=0.0,
        kind='smd', local_clearance=0.0, mask_margin=0.04, fp_value='',
    )


def _make_4l_problem(net_specs, pads, diff_pairs=(), length_groups=(), tracks=(), vias=()):
    w, h = 32.0, 20.0
    nets = [dict(id=0, name='', netclass='Default', cclass=0, track_width=0.10,
                 via_diameter=0.30, via_drill=0.12, clearance=0.10, matched=False)]
    for nid, nm, tw in net_specs:
        nets.append(dict(id=nid, name=nm, netclass='Default', cclass=0, track_width=tw,
                         via_diameter=0.30, via_drill=0.12, clearance=0.10, matched=False))
    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='In1.Cu', id=1, type='plane', routable=False),
        dict(name='In2.Cu', id=2, type='signal', routable=True),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    return dict(
        format='gpuroute-problem', version=1, source='test_si_and_stripline', units='mm',
        layers=layers, outline=[dict(outer=_rect(0, 0, w, h), holes=[])],
        rules=dict(
            min_track_width=0.05, edge_clearance=0.3, hole_clearance=0.18,
            hole_to_hole=0.18, min_clearance=0.10, max_error=0.005, dru=None,
            via_types=[
                dict(name='through', span=['F.Cu', 'B.Cu'], diameter=0.35, drill=0.15),
                dict(name='blind_in2', span=['F.Cu', 'In2.Cu'], diameter=0.25, drill=0.10),
            ],
        ),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.10]], matrix_pad=[[0.10]], note='test'),
        netclasses=dict(
            Default=dict(name='Default', clearance=0.10, track_width=0.10, via_diameter=0.30, via_drill=0.12),
        ),
        stackup=dict(
            board_t=1.66, er=3.25, er_outer=2.48, tan_d=0.002,
            h_outer=0.060, h_inner1=0.065, h_inner2=0.065,
            t_outer=0.035, t_inner=0.018, tm=0.015, er_m=3.4,
        ),
        diff_pairs=list(diff_pairs),
        length_groups=list(length_groups),
        nets=nets,
        pads=list(pads),
        tracks=list(tracks),
        vias=list(vias),
        zones=[], keepouts=[], graphics=[],
    )


def test_stripline_fieldsolve():
    """Verify symmetric/asymmetric 2-D stripline impedance, locked-pitch bisection, and delay helper."""
    z_se = fs.stripline_impedance(0.065, 0.065, 0.018, 0.075, 3.25)
    assert 41.0 <= z_se['z0'] <= 47.0, f'expected ~44 ohm SE stripline, got {z_se}'
    assert abs(z_se['eps_eff'] - 3.25) < 0.05, f'homogeneous stripline eps_eff should be ~er, got {z_se}'

    z_dp_85 = fs.stripline_impedance(0.065, 0.065, 0.018, 0.075, 3.25, s=0.125)
    assert 82.0 <= z_dp_85['zdiff'] <= 89.0, f'expected ~85.4 ohm diff stripline, got {z_dp_85}'
    assert z_dp_85['zcommon'] > 0.0

    z_dp_100 = fs.stripline_impedance(0.065, 0.065, 0.018, 0.055, 3.25, s=0.145)
    assert 96.0 <= z_dp_100['zdiff'] <= 103.0, f'expected ~99.1 ohm diff stripline, got {z_dp_100}'

    # Wider trace -> lower impedance
    z_wide = fs.stripline_impedance(0.065, 0.065, 0.018, 0.120, 3.25)
    assert z_wide['z0'] < z_se['z0']

    # Asymmetric stripline closer to one plane -> lower impedance
    z_asym = fs.stripline_impedance(0.045, 0.085, 0.018, 0.075, 3.25)
    assert z_asym['z0'] < z_se['z0']

    # Locked-pitch bisection for 85 ohm stripline & 100 ohm microstrip
    w_85 = fs.stripline_width_for(85.0, 0.065, 0.065, 0.018, 3.25, diff=True, pitch=0.200)
    z_check = fs.stripline_impedance(0.065, 0.065, 0.018, w_85, 3.25, s=0.200 - w_85)['zdiff']
    assert abs(z_check - 85.0) <= 1.2, f'stripline_width_for(85) gave w={w_85} -> {z_check:.2f} ohm'

    w_100_ms = fs.width_for(100.0, 0.060, 0.035, 3.25, tm=0.015, er_m=3.4, diff=True, pitch=0.200)
    z_ms_chk = fs.impedance(0.060, 0.035, w_100_ms, 3.25, tm=0.015, er_m=3.4, s=0.200 - w_100_ms)['zdiff']
    assert abs(z_ms_chk - 100.0) <= 1.2, f'width_for(100, pitch=0.2) gave w={w_100_ms} -> {z_ms_chk:.2f} ohm'

    t_sl = fs.prop_delay_ps_per_mm(3.25)
    t_ms = fs.prop_delay_ps_per_mm(2.48)
    assert 5.9 < t_sl < 6.15 and 5.15 < t_ms < 5.35 and t_sl > t_ms
    print('  PASS test_stripline_fieldsolve')


def test_fanout_via_coupled_launch():
    """Verify inner-ring BGA diff pairs launch 100% coupled directly from fanout escape vias on dp['layer']."""
    pads = [
        _pad('U1', 1, 1, 5.0, 9.0, 0.35, 0.35, 'F.Cu'),
        _pad('U1', 2, 2, 5.0, 9.8, 0.35, 0.35, 'F.Cu'),
        _pad('J1', 1, 1, 25.0, 9.0, 0.35, 0.35, 'F.Cu'),
        _pad('J1', 2, 2, 25.0, 9.8, 0.35, 0.35, 'F.Cu'),
    ]
    # Surround U1's F.Cu pads with GND pads so F.Cu launch is blocked, forcing inner In2.Cu launch from fanout vias
    pid = 10
    for ox in (4.2, 5.8):
        for oy in (8.2, 9.0, 9.8, 10.6):
            pads.append(_pad('U1', pid, 3, ox, oy, 0.45, 0.45, 'F.Cu'))
            pid += 1
    vias = [
        dict(net=1, pos=[5.4, 9.0], diameter=0.25, drill=0.10, span=['F.Cu', 'In2.Cu']),
        dict(net=2, pos=[5.4, 9.8], diameter=0.25, drill=0.10, span=['F.Cu', 'In2.Cu']),
        dict(net=1, pos=[24.6, 9.0], diameter=0.25, drill=0.10, span=['F.Cu', 'In2.Cu']),
        dict(net=2, pos=[24.6, 9.8], diameter=0.25, drill=0.10, span=['F.Cu', 'In2.Cu']),
    ]
    dp = dict(name='DP0', p='DP_P', n='DP_N', width=0.10, gap=0.10, layer='In2.Cu', max_skew_mm=0.10)
    prob = Problem(_make_4l_problem([(1, 'DP_P', 0.10), (2, 'DP_N', 0.10), (3, 'GND', 0.15)],
                                    pads, diff_pairs=[dp], vias=vias))
    M = Model(prob, pitch=0.10, log=lambda s: None)
    R = Router(M, _core.CpuCore(), Params(max_iter=1, polish=0, clean=0, length_tune=0), log=lambda s: None)
    res = diffpair.route_diff_pair(R, dp)
    assert res['ok'], f'expected coupled launch via fanout vias on In2.Cu, got {res}'
    segs_p, _ = R.net_geometry_hdi(1)
    segs_n, _ = R.net_geometry_hdi(2)
    in2_li = M.rl.index('In2.Cu')
    assert any(s[0] == in2_li for s in segs_p), 'DP_P should route on preferred In2.Cu layer'
    assert any(s[0] == in2_li for s in segs_n), 'DP_N should route on preferred In2.Cu layer'
    print('  PASS test_fanout_via_coupled_launch')


def test_coupled_trombone_and_delay_ps_matching():
    """Verify lockstep coupled trombones + mixed microstrip/stripline 3-D flight-time (ps) delay matching."""
    pads = [
        _pad('U1', 1, 1, 4.0, 5.0, 0.35, 0.35, 'In2.Cu'),
        _pad('J1', 1, 1, 24.0, 5.0, 0.35, 0.35, 'In2.Cu'),
        _pad('U1', 2, 2, 4.0, 12.0, 0.35, 0.35, 'F.Cu'),
        _pad('J1', 2, 2, 24.0, 12.0, 0.35, 0.35, 'F.Cu'),
        _pad('U1', 3, 3, 4.0, 12.2, 0.35, 0.35, 'F.Cu'),
        _pad('J1', 3, 3, 24.0, 12.2, 0.35, 0.35, 'F.Cu'),
    ]
    dp = dict(name='DQS', p='DQS_P', n='DQS_N', width=0.10, gap=0.10, max_skew_mm=0.05)
    lg = dict(name='DDR_BYTE0', nets=['DQ0', 'DQS_P', 'DQS_N'], mode='delay_ps', max_skew_ps=2.0, max_amp_mm=1.6)
    prob = Problem(_make_4l_problem([(1, 'DQ0', 0.075), (2, 'DQS_P', 0.10), (3, 'DQS_N', 0.10)],
                                    pads, diff_pairs=[dp], length_groups=[lg]))
    M = Model(prob, pitch=0.10, log=lambda s: None)
    R = Router(M, _core.CpuCore(), Params(max_iter=1, polish=0, clean=0, length_tune=0), log=lambda s: None)
    f_li, in2_li = M.rl.index('F.Cu'), M.rl.index('In2.Cu')
    R.extra_segs[1] = [(in2_li, 4.0, 5.0, 24.0, 5.0, 0.075)]
    R.extra_segs[2] = [(f_li, 4.0, 12.0, 24.0, 12.0, 0.10)]
    R.extra_segs[3] = [(f_li, 4.0, 12.2, 24.0, 12.2, 0.10)]
    for n in (1, 2, 3):
        R.stamp(n, +1)

    ps_dq0 = length_tune.net_delay_ps(R, 1)
    ps_dqs0 = length_tune.net_delay_ps(R, 2)
    assert ps_dq0 - ps_dqs0 > 12.0, f'expected >12 ps velocity mismatch, got {ps_dq0:.2f} vs {ps_dqs0:.2f}'

    res = length_tune.tune_length_group(R, lg)
    assert res is not None and res['mode'] == 'delay_ps'
    assert res['skew_ps_after'] <= 2.0, f'expected <= 2.0 ps delay skew, got {res}'
    len_dq = length_tune.net_total_length(R, 1)
    len_p = length_tune.net_total_length(R, 2)
    len_n = length_tune.net_total_length(R, 3)
    assert len_p > len_dq + 2.0, f'F.Cu DQS should grow longer than In2 DQ: {len_p:.2f} vs {len_dq:.2f}'
    assert abs(len_p - len_n) <= 0.08, f'coupled trombone must keep P/N matched: {len_p:.3f} vs {len_n:.3f}'
    print(f"  PASS test_coupled_trombone_and_delay_ps_matching ({res['skew_ps_before']:.1f} -> {res['skew_ps_after']:.2f} ps)")


def test_si_check_pass_and_fail_detection():
    """Verify si_check.audit_solution passes on compliant Megtron-6 routes and flags real SI failures."""
    pads = [
        _pad('U1', 1, 1, 4.0, 8.0, 0.35, 0.35, 'F.Cu'),
        _pad('U1', 2, 2, 4.0, 8.2, 0.35, 0.35, 'F.Cu'),
        _pad('J1', 1, 1, 24.0, 8.0, 0.35, 0.35, 'F.Cu'),
        _pad('J1', 2, 2, 24.0, 8.2, 0.35, 0.35, 'F.Cu'),
    ]
    prob_d = _make_4l_problem(
        [(1, 'DP_P', 0.075), (2, 'DP_N', 0.075), (3, 'GND', 0.15)], pads,
        diff_pairs=[dict(name='PCIE0', p='DP_P', n='DP_N', width=0.075, gap=0.125,
                         target_zdiff_ohm=85.0, max_skew_mm=0.127)],
        length_groups=[dict(name='GRP0', nets=['DP_P', 'DP_N'], mode='delay_ps', max_skew_ps=2.0)],
        vias=[dict(net=3, pos=[4.8, 8.1], diameter=0.35, drill=0.15, span=['F.Cu', 'B.Cu'])],
    )
    sol_good = dict(
        tracks=[
            dict(net_name='DP_P', layer='In2.Cu', a=[4.0, 8.0], b=[24.0, 8.0], width=0.075),
            dict(net_name='DP_N', layer='In2.Cu', a=[4.0, 8.2], b=[24.0, 8.2], width=0.075),
        ],
        vias=[
            dict(net_name='DP_P', pos=[4.0, 8.0], diameter=0.25, drill=0.10, span=['F.Cu', 'In2.Cu']),
            dict(net_name='DP_N', pos=[4.0, 8.2], diameter=0.25, drill=0.10, span=['F.Cu', 'In2.Cu']),
        ],
    )
    rep_ok = si_check.audit_solution(prob_d, sol_good, f_nyquist_ghz=16.0)
    assert rep_ok['ok'], f'expected PASS on compliant board, got failures: {rep_ok["failures"]}'
    assert rep_ok['impedance'][0]['ok'] and 83.0 <= rep_ok['impedance'][0]['z_ohm'] <= 88.0

    sol_bad = dict(
        tracks=[
            dict(net_name='DP_P', layer='In2.Cu', a=[4.0, 8.0], b=[24.5, 8.0], width=0.140),
            dict(net_name='DP_N', layer='In2.Cu', a=[4.0, 8.2], b=[24.0, 8.2], width=0.140),
        ],
        vias=[],
    )
    rep_bad = si_check.audit_solution(prob_d, sol_bad, f_nyquist_ghz=16.0)
    assert not rep_bad['ok'], 'expected FAIL on low-impedance + skewed board'
    assert any('Impedance' in f for f in rep_bad['failures'])
    assert any('Intra-pair skew' in f for f in rep_bad['failures'])

    with tempfile.TemporaryDirectory() as td:
        pp, sg, sb = Path(td) / 'p.json', Path(td) / 'sg.json', Path(td) / 'sb.json'
        pp.write_text(json.dumps(prob_d))
        sg.write_text(json.dumps(sol_good))
        sb.write_text(json.dumps(sol_bad))
        r_ok = subprocess.run([sys.executable, '-m', 'gpuroute.si_check', str(pp), str(sg), '--f-nyquist', '16', '--strict'],
                              capture_output=True, text=True)
        assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr
        r_bad = subprocess.run([sys.executable, '-m', 'gpuroute.si_check', str(pp), str(sb), '--f-nyquist', '16', '--strict'],
                               capture_output=True, text=True)
        assert r_bad.returncode != 0
    print('  PASS test_si_check_pass_and_fail_detection')


def test_multiconductor_next_fext_and_tdr():
    """Verify exact 2-D multi-conductor C/L matrices, stripline FEXT=0 vs microstrip FEXT!=0,
    monotonic NEXT decay with spacing, and si_check crosstalk/TDR reporting."""
    import numpy as np
    # 1. Homogeneous stripline: C and L symmetric, FEXT ~ 0 (kc == kl!), NEXT decays monotonically with gap
    mc_sl_tight = fs.multiconductor_matrix(0.065, 0.065, 0.018, (0.075, 0.075), (0.080,), 3.25, microstrip=False)
    mc_sl_wide = fs.multiconductor_matrix(0.065, 0.065, 0.018, (0.075, 0.075), (0.200,), 3.25, microstrip=False)
    C = np.array(mc_sl_tight['C'])
    L = np.array(mc_sl_tight['L'])
    assert np.allclose(C, C.T, rtol=1e-9) and np.allclose(L, L.T, rtol=1e-9), 'C and L must be symmetric'
    assert C[0, 1] < 0.0 and L[0, 1] > 0.0, 'Maxwell mutual C < 0 and mutual L > 0'
    assert abs(mc_sl_tight['kc'] - mc_sl_tight['kl']) < 1e-4, f'homogeneous stripline must have kc==kl: {mc_sl_tight}'
    assert mc_sl_tight['fext_db'] < -80.0, f'homogeneous stripline FEXT should be ~0 (-inf dB), got {mc_sl_tight["fext_db"]}'
    assert mc_sl_wide['next_db'] < mc_sl_tight['next_db'] - 8.0, (
        f'wider spacing must significantly reduce NEXT: {mc_sl_wide["next_db"]} vs {mc_sl_tight["next_db"]}'
    )

    # 2. Inhomogeneous microstrip: kc != kl -> non-zero FEXT!
    mc_ms = fs.multiconductor_matrix(0.060, 0.060, 0.035, (0.100, 0.100), (0.100,), 3.25,
                                     microstrip=True, tm=0.015, er_m=3.4, coupled_len_mm=25.0, rise_time_ps=20.0)
    assert abs(mc_ms['kc'] - mc_ms['kl']) > 0.01, f'microstrip must have kc != kl: {mc_ms}'
    assert mc_ms['fext_db'] > -60.0, f'inhomogeneous microstrip should have measurable FEXT: {mc_ms["fext_db"]}'

    # 3. 3-conductor stripline matrix check
    mc3 = fs.multiconductor_matrix(0.065, 0.065, 0.018, (0.075, 0.075, 0.075), (0.150, 0.150), 3.25)
    C3 = np.array(mc3['C'])
    assert C3.shape == (3, 3) and abs(C3[0, 1]) > abs(C3[0, 2]), 'nearest-neighbor coupling > next-nearest'

    # 4. si_check flags tight NEXT failure and reports TDR pad uplift with antipads!
    pads = [
        _pad('C101', 1, 1, 4.0, 8.0, 0.55, 0.55, 'F.Cu'),
        _pad('C102', 1, 2, 4.0, 8.8, 0.55, 0.55, 'F.Cu'),
        _pad('U1', 1, 1, 24.0, 8.0, 0.30, 0.30, 'F.Cu'),
        _pad('U1', 2, 2, 24.0, 8.8, 0.30, 0.30, 'F.Cu'),
    ]
    prob_d = _make_4l_problem(
        [(1, 'A_P', 0.075), (2, 'A_N', 0.075), (3, 'B_P', 0.075), (4, 'B_N', 0.075)], pads,
        diff_pairs=[
            dict(name='A', p='A_P', n='A_N', width=0.075, gap=0.125, target_zdiff_ohm=85.0),
            dict(name='B', p='B_P', n='B_N', width=0.075, gap=0.125, target_zdiff_ohm=85.0),
        ],
    )
    # Place pair B extremely close to pair A (0.04 mm edge gap -> high NEXT > -24 dB -> FAIL!)
    sol_xtalk_bad = dict(
        tracks=[
            dict(net_name='A_P', layer='In2.Cu', a=[4.0, 8.0], b=[24.0, 8.0], width=0.075),
            dict(net_name='A_N', layer='In2.Cu', a=[4.0, 8.2], b=[24.0, 8.2], width=0.075),
            dict(net_name='B_P', layer='In2.Cu', a=[4.0, 8.315], b=[24.0, 8.315], width=0.075),
            dict(net_name='B_N', layer='In2.Cu', a=[4.0, 8.515], b=[24.0, 8.515], width=0.075),
        ],
        vias=[],
    )
    rep_x = si_check.audit_solution(prob_d, sol_xtalk_bad, f_nyquist_ghz=16.0, max_next_db=-24.0)
    assert not rep_x['ok'] and any('Crosstalk NEXT' in f for f in rep_x['failures']), rep_x['failures']
    assert rep_x['tdr_profiles'], 'expected TDR impedance profiles in si_check output'
    z_pad_no_ap = [s['z_ohm'] for s in rep_x['tdr_profiles'][0]['sections'] if s['kind'] == 'pad' and s['ref'] == 'C101'][0]
    sol_xtalk_bad['antipads'] = [dict(name='ap_c101', layer='In1.Cu', ref='C101', net_name='A_P', polygon=[[3, 7], [5, 7], [5, 9], [3, 9]])]
    rep_ap = si_check.audit_solution(prob_d, sol_xtalk_bad, f_nyquist_ghz=16.0)
    z_pad_with_ap = [s['z_ohm'] for s in rep_ap['tdr_profiles'][0]['sections'] if s['kind'] == 'pad' and s['ref'] == 'C101'][0]
    assert z_pad_with_ap > z_pad_no_ap + 20.0, f'expected antipad TDR uplift: {z_pad_no_ap} -> {z_pad_with_ap}'
    print(f'  PASS test_multiconductor_next_fext_and_tdr (SL NEXT={mc_sl_wide["next_db"]} dB, FEXT={mc_sl_tight["fext_db"]} dB, MS FEXT={mc_ms["fext_db"]} dB, pad TDR {z_pad_no_ap}->{z_pad_with_ap} ohm)')


def main():
    test_stripline_fieldsolve()
    test_fanout_via_coupled_launch()
    test_coupled_trombone_and_delay_ps_matching()
    test_si_check_pass_and_fail_detection()
    test_multiconductor_next_fext_and_tdr()
    print('ALL SI & STRIPLINE TESTS PASSED')


if __name__ == '__main__':
    main()
