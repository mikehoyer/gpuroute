#!/usr/bin/env python3
"""Tests for zero-sidecar net inference, ordered/fly-by pin-chain routing (Connector -> ESD -> IC and explicit
chains), crystal quiet-zone cost profiles, and high-voltage IPC-2221B clearance enforcement & sign-off.

    python3 tests/test_topology_and_hv.py
"""
import copy
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuroute import ipc, physics, physroute, signoff  # noqa: E402
from gpuroute.core import CpuCore  # noqa: E402
from gpuroute.model import Model  # noqa: E402
from gpuroute.problem import Problem  # noqa: E402
from gpuroute.router import Params, Router  # noqa: E402

FAILS = []


def ok(cond, msg):
    print(('OK   ' if cond else 'FAIL ') + msg)
    if not cond:
        FAILS.append(msg)


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def make_pad(ref, num, net, x, y, w=0.8, h=0.8, layer='F.Cu', fp_value=''):
    return dict(ref=ref, num=num, net=net, pos=[x, y], layers=[layer],
                shape=dict(pts=rect(x - w / 2, y - h / 2, x + w / 2, y + h / 2), r=0.0), shapes=None, hole=None,
                plated=False, zone_conn=-1, spoke_angle=0.0, kind='smd', local_clearance=0.0, mask_margin=0.05,
                fp_value=fp_value)


def base_board(w=30.0, h=20.0, nets=None, pads=None, two_layer=True):
    if two_layer:
        layers = [dict(name='F.Cu', id=0, type='signal', routable=True),
                  dict(name='B.Cu', id=31, type='signal', routable=True)]
    else:
        layers = [dict(name='F.Cu', id=0, type='signal', routable=True),
                  dict(name='In1.Cu', id=1, type='plane', routable=False),
                  dict(name='In2.Cu', id=2, type='plane', routable=False),
                  dict(name='B.Cu', id=31, type='signal', routable=True)]
    nets = nets or [dict(id=0, name='', netclass='Default')]
    for n in nets:
        n.setdefault('cclass', 0)
        n.setdefault('track_width', 0.2)
        n.setdefault('via_diameter', 0.6)
        n.setdefault('via_drill', 0.3)
        n.setdefault('clearance', 0.15)
        n.setdefault('matched', False)
    return dict(
        format='gpuroute-problem', version=1, source='synthetic', units='mm', layers=layers,
        outline=[dict(outer=rect(0, 0, w, h), holes=[])],
        rules=dict(min_track_width=0.127, edge_clearance=0.3, hole_clearance=0.25, hole_to_hole=0.25,
                   min_clearance=0.15, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.15]], matrix_pad=[[0.15]]),
        netclasses={}, nets=nets, pads=pads or [], tracks=[], vias=[], zones=[], keepouts=[], graphics=[],
    )


def rows(R, check, scope=None):
    return [r for r in R.rows if check in r['check'] and (scope is None or r['scope'] == scope)]


def test_inference():
    nets = [
        dict(id=0, name='', netclass='Default'),
        dict(id=1, name='/GND', netclass='Default'),
        dict(id=2, name='/USB_DP', netclass='Default'),
        dict(id=3, name='/USB_DM', netclass='Default'),
        dict(id=4, name='/ETH0_P', netclass='Default'),
        dict(id=5, name='/ETH0_N', netclass='Default'),
        dict(id=6, name='/CAN_H', netclass='Default'),
        dict(id=7, name='/CAN_L', netclass='Default'),
        dict(id=8, name='/SW', netclass='Default'),
        dict(id=9, name='/VFB', netclass='Default'),
        dict(id=10, name='/XTAL_IN', netclass='Default'),
        dict(id=11, name='/SIG_Y1', netclass='Default'),
        dict(id=12, name='unconnected-(J1-D+-Pad2)', netclass='Default'),
        dict(id=13, name='/+120V', netclass='Default'),
        dict(id=14, name='/BST', netclass='Default'),
    ]
    pads = [make_pad('Y1', '1', 11, 5.0, 5.0)]
    d = base_board(nets=nets, pads=pads)
    inf = physics.infer(d)
    ok(inf['/USB_DP']['kind'] == 'diff' and inf['/USB_DP']['zdiff'] == 90.0 and inf['/USB_DP']['pair'] == '/USB_DM',
       f"USB_DP/DM inferred as 90 ohm diff pair: {inf['/USB_DP']}")
    ok(inf['/ETH0_P']['kind'] == 'diff' and inf['/ETH0_P']['zdiff'] == 100.0 and inf['/ETH0_P']['pair'] == '/ETH0_N',
       f"ETH0_P/N inferred as 100 ohm diff pair: {inf['/ETH0_P']}")
    ok(inf['/CAN_H']['kind'] == 'diff' and inf['/CAN_H']['zdiff'] == 120.0 and inf['/CAN_H']['pair'] == '/CAN_L',
       f"CAN_H/L inferred as 120 ohm diff pair: {inf['/CAN_H']}")
    ok(inf['/SW']['kind'] == 'switch', f"SW inferred as switch: {inf['/SW']}")
    ok(inf['/BST']['kind'] == 'switch', f"BST inferred as switch: {inf['/BST']}")
    ok(inf['/VFB']['role'] == 'feedback', f"VFB inferred with role=feedback: {inf['/VFB']}")
    ok(inf['/XTAL_IN']['role'] == 'crystal', f"XTAL_IN inferred with role=crystal: {inf['/XTAL_IN']}")
    ok(inf['/SIG_Y1']['role'] == 'crystal', f"Y1-connected net inferred with role=crystal: {inf['/SIG_Y1']}")
    ok(inf['unconnected-(J1-D+-Pad2)']['kind'] == 'signal' and 'role' not in inf['unconnected-(J1-D+-Pad2)'],
       f"unconnected net stays plain signal: {inf['unconnected-(J1-D+-Pad2)']}")
    ok(inf['/+120V']['kind'] == 'power' and inf['/+120V']['voltage_v'] == 120.0,
       f"+120V inferred with voltage_v=120: {inf['/+120V']}")


def test_flyby_esd_and_explicit_order():
    # J1 sits between D1 (west/north, 5 mm away) and U1 (east, 8 mm away):
    # Without flyby_esd: shortest Steiner tree forks at J1 (J1->D1 stub + J1->U1 direct bypass!).
    # With flyby_esd=1: J1 routes to D1 first and J1 is excluded, forcing U1 to connect through D1 (J1 -> D1 -> U1).
    nets = [
        dict(id=0, name='', netclass='Default'),
        dict(id=1, name='/GND', netclass='Default'),
        dict(id=2, name='/SIG_IO', netclass='Default'),
    ]
    pads = [
        make_pad('J1', '1', 2, 8.0, 10.0),
        make_pad('D1', '1', 2, 4.0, 13.0),
        make_pad('D1', '2', 1, 4.0, 15.0),
        make_pad('U1', '1', 2, 18.0, 10.0),
    ]
    d = base_board(w=26.0, h=18.0, nets=nets, pads=pads)
    d['physics'] = physics.merge(d, dict(nets={'/SIG_IO': dict(order=['J1', 'D1', 'U1'])}))

    # 1) Auto ESD fly-by (clear explicit order to test pure auto-detection!)
    d_auto = copy.deepcopy(d)
    d_auto['physics']['nets']['/SIG_IO'].pop('order', None)

    def run_route(prob_d, flyby=1, flyby_esd=0):
        P = Problem(copy.deepcopy(prob_d))
        M = Model(P, pitch=0.1, log=lambda s: None)
        p = Params()
        p.polish = 1
        p.clean = 1
        p.max_iter = 20
        p.flyby = flyby
        p.flyby_esd = flyby_esd
        R = Router(M, CpuCore(2), p, log=lambda s: None)
        R.run()
        return R.solution()

    sol_off = run_route(d_auto, flyby=0, flyby_esd=0)
    sol_auto = run_route(d_auto, flyby=0, flyby_esd=1)
    sol_exp = run_route(d, flyby=1, flyby_esd=0)

    B_off, R_off, _ = signoff.run(copy.deepcopy(d), sol_off, groups=('si',), log=lambda s: None)
    B_auto, R_auto, _ = signoff.run(copy.deepcopy(d), sol_auto, groups=('si',), log=lambda s: None)
    B_exp, R_exp, _ = signoff.run(copy.deepcopy(d), sol_exp, groups=('si',), log=lambda s: None)

    r_off = rows(R_off, 'fly-by pin order', '/SIG_IO')
    r_auto = rows(R_auto, 'fly-by pin order', '/SIG_IO')
    r_exp = rows(R_exp, 'fly-by pin order', '/SIG_IO')
    ok(r_off and r_off[0]['status'] == 'WARN', f"without flyby, direct J1->U1 bypass is flagged: {r_off}")
    ok(r_auto and r_auto[0]['status'] == 'PASS', f"flyby_esd=1 enforces J1 -> D1 -> U1: {r_auto}")
    ok(r_exp and r_exp[0]['status'] == 'PASS', f"explicit order=['J1','D1','U1'] enforces fly-by: {r_exp}")

    # 2) 4-hop explicit chain: J1 -> F1 -> D1 -> U1 (out of geometric X order!)
    pads4 = [
        make_pad('J1', '1', 2, 4.0, 10.0),
        make_pad('F1', '1', 2, 9.0, 14.0),
        make_pad('D1', '1', 2, 14.0, 6.0),
        make_pad('D1', '2', 1, 14.0, 4.0),
        make_pad('U1', '1', 2, 22.0, 10.0),
    ]
    d4 = base_board(w=26.0, h=18.0, nets=nets, pads=pads4)
    d4['physics'] = physics.merge(d4, dict(nets={'/SIG_IO': dict(order=['J1', 'F1', 'D1', 'U1'])}))
    sol4 = run_route(d4, flyby=1, flyby_esd=0)
    _, R4, _ = signoff.run(copy.deepcopy(d4), sol4, groups=('si',), log=lambda s: None)
    r4 = rows(R4, 'fly-by pin order', '/SIG_IO')
    ok(r4 and r4[0]['status'] == 'PASS', f"4-node explicit chain J1 -> F1 -> D1 -> U1 passes: {r4}")


def test_crystal_quiet_zone_and_feedback():
    # Y1 crystal sits at (15, 10) right between U1 (5, 10) and U2 (25, 10) of fast net /CLK_FAST.
    nets = [
        dict(id=0, name='', netclass='Default'),
        dict(id=1, name='/XTAL_IN', netclass='Default'),
        dict(id=2, name='/CLK_FAST', netclass='Default'),
        dict(id=3, name='/VFB', netclass='Default'),
    ]
    pads = [
        make_pad('Y1', '1', 1, 15.0, 10.0, 0.8, 0.8),
        make_pad('U3', '1', 1, 15.0, 12.5, 0.8, 0.8),
        make_pad('U1', '1', 2, 5.0, 10.0, 0.8, 0.8),
        make_pad('U2', '1', 2, 25.0, 10.0, 0.8, 0.8),
        make_pad('R1', '1', 3, 5.0, 4.0, 0.8, 0.8),
        make_pad('U4', '1', 3, 25.0, 4.0, 0.8, 0.8),
    ]
    d = base_board(w=30.0, h=20.0, nets=nets, pads=pads, two_layer=True)
    d['physics'] = physics.merge(d, dict(
        nets={'/CLK_FAST': dict(kind='fast')},
        defaults=dict(xtal_keep_mm=1.5, xtal_cost=20.0, xtal_max_mm=10.0, fb_max_mm=15.0),
    ))
    physics.prepare(d, log=lambda s: None)
    P = Problem(copy.deepcopy(d))
    M = Model(P, pitch=0.1, log=lambda s: None)
    p = Params()
    p.polish = 1
    p.clean = 1
    p.max_iter = 20
    R = Router(M, CpuCore(2), p, log=lambda s: None)
    prof = physroute.build_profiles(R, log=lambda s: None)
    ok(prof is not None and 2 in prof['net_prof'] and 1 not in prof['net_prof'],
       f"xtal quiet-zone profile applied to /CLK_FAST only (not /XTAL_IN): {prof['net_prof'] if prof else None}")
    R.run()
    sol = R.solution()
    _, Rep, _ = signoff.run(copy.deepcopy(d), sol, groups=('si',), log=lambda s: None)
    rq = rows(Rep, 'crystal quiet zone')
    rl = rows(Rep, 'crystal net trace length', '/XTAL_IN')
    rfb = rows(Rep, 'feedback net trace length', '/VFB')
    ok(rq and rq[0]['status'] == 'PASS', f"fast net detours around crystal quiet zone: {rq}")
    ok(rl and rl[0]['status'] == 'PASS', f"short crystal trace passes length check: {rl}")
    ok(rfb and rfb[0]['status'] == 'WARN', f"long 20 mm feedback net flagged WARN (> 15 mm): {rfb}")

    # Inject a deliberate fast-net intrusion right over the crystal pad: sign-off must flag WARN.
    bad_sol = copy.deepcopy(sol)
    bad_sol['tracks'].append(dict(net_name='/CLK_FAST', layer='F.Cu', a=[13.0, 10.0], b=[17.0, 10.0], width=0.2))
    _, Rep_bad, _ = signoff.run(copy.deepcopy(d), bad_sol, groups=('si',), log=lambda s: None)
    rq_bad = rows(Rep_bad, 'crystal quiet zone')
    ok(rq_bad and rq_bad[0]['status'] == 'WARN', f"deliberate crystal intrusion flagged WARN: {rq_bad}")


def test_hv_clearance():
    # +120V (IPC-2221B B4 -> 0.40 mm), +115V_GATE (dv=5V < 60V -> normal 0.15 mm to +120V), +3V3 & GND (0V).
    nets = [
        dict(id=0, name='', netclass='Default'),
        dict(id=1, name='/GND', netclass='Default'),
        dict(id=2, name='/+120V', netclass='Power'),
        dict(id=3, name='/+115V_GATE', netclass='Power'),
        dict(id=4, name='/+3V3', netclass='Power'),
    ]
    pads = [
        make_pad('J1', '1', 2, 5.0, 10.0),
        make_pad('Q1', '1', 2, 25.0, 10.0),
        make_pad('J2', '1', 3, 5.0, 14.0),
        make_pad('Q1', '2', 3, 25.0, 14.0),
        make_pad('U1', '1', 4, 15.0, 10.0),  # +3V3 pad sits right in the middle of +120V's straight line!
        make_pad('U2', '1', 4, 15.0, 5.0),
    ]
    d = base_board(w=30.0, h=20.0, nets=nets, pads=pads)
    d['physics'] = physics.merge(d, dict(nets={'/+115V_GATE': dict(voltage_v=115.0)}))
    rep = physics.prepare(d, log=lambda s: None)
    c_120 = next(n['cclass'] for n in d['nets'] if n['name'] == '/+120V')
    c_115 = next(n['cclass'] for n in d['nets'] if n['name'] == '/+115V_GATE')
    c_3v3 = next(n['cclass'] for n in d['nets'] if n['name'] == '/+3V3')
    mat = d['clearance']['matrix']
    matp = d['clearance']['matrix_pad']
    exp_gap = ipc.ipc2221b_spacing(120.0, 'B4')  # 0.40 mm
    ok(abs(mat[c_120][c_3v3] - exp_gap) < 1e-6 and abs(matp[c_120][c_3v3] - exp_gap) < 1e-6,
       f"+120V to +3V3 clearance raised to {exp_gap:.2f} mm (got mat={mat[c_120][c_3v3]}, pad={matp[c_120][c_3v3]})")
    ok(abs(mat[c_120][c_115] - 0.15) < 1e-6,
       f"+120V to +115V_GATE (same HV domain, dV=5V) kept at 0.15 mm (got {mat[c_120][c_115]})")

    # Route the board: +120V must detour >= 0.40 mm around U1 (+3V3) pad and pass HV sign-off!
    P = Problem(copy.deepcopy(d))
    M = Model(P, pitch=0.1, log=lambda s: None)
    p = Params()
    p.polish = 1
    p.clean = 1
    p.max_iter = 20
    R = Router(M, CpuCore(2), p, log=lambda s: None)
    R.run()
    sol = R.solution()
    _, Rep, _ = signoff.run(copy.deepcopy(d), sol, groups=('dfm',), log=lambda s: None)
    rhv = rows(Rep, 'high-voltage clearance')
    ok(rhv and rhv[0]['status'] == 'PASS', f"routed HV board passes IPC-2221B HV clearance sign-off: {rhv}")

    # Inject a deliberate 0.20 mm clearance violation between +120V track and +3V3 pad (edge at y=10.4):
    # track center at y=10.7 with width 0.2 -> edge at 10.6 -> gap 0.20 mm < 0.40 mm -> FAIL!
    bad_sol = copy.deepcopy(sol)
    bad_sol['tracks'].append(dict(net_name='/+120V', layer='F.Cu', a=[13.0, 10.7], b=[17.0, 10.7], width=0.2))
    _, Rep_bad, _ = signoff.run(copy.deepcopy(d), bad_sol, groups=('dfm',), log=lambda s: None)
    rhv_bad = rows(Rep_bad, 'high-voltage clearance')
    ok(rhv_bad and rhv_bad[0]['status'] == 'FAIL', f"deliberate 0.20 mm HV violation flagged FAIL: {rhv_bad}")


def test_bga_dogbone_flyby_signoff():
    """Verify BGA dogbone/VIP fly-by passes sign-off while a genuine inner-layer T-stub bypass still warns."""
    nets = [dict(id=0, name='', netclass='Default'), dict(id=1, name='/A0', netclass='Default')]
    pads = [
        make_pad('U1', 'A1', 1, 6.0, 10.0, 0.4, 0.4),
        make_pad('U2', 'B1', 1, 20.0, 10.0, 0.4, 0.4),
        make_pad('U3', 'C1', 1, 34.0, 10.0, 0.4, 0.4),
    ]
    d = base_board(40.0, 20.0, nets=nets, pads=pads, two_layer=False)
    d['physics'] = dict(nets={'/A0': dict(kind='signal', order=['U1', 'U2', 'U3'])})
    # Case 1: True BGA dogbone fly-by on B.Cu: U1 -> U2 dogbone via (19.6, 10.4) -> U3
    sol_ok = dict(
        format='gpuroute-solution', version=1,
        tracks=[
            dict(net_name='/A0', layer='F.Cu', a=[6.0, 10.0], b=[6.4, 10.4], width=0.12),
            dict(net_name='/A0', layer='F.Cu', a=[20.0, 10.0], b=[19.6, 10.4], width=0.12),
            dict(net_name='/A0', layer='F.Cu', a=[34.0, 10.0], b=[33.6, 10.4], width=0.12),
            dict(net_name='/A0', layer='B.Cu', a=[6.4, 10.4], b=[19.6, 10.4], width=0.12),
            dict(net_name='/A0', layer='B.Cu', a=[19.6, 10.4], b=[33.6, 10.4], width=0.12),
        ],
        vias=[
            dict(net_name='/A0', pos=[6.4, 10.4], diameter=0.45, drill=0.20, span=['F.Cu', 'B.Cu']),
            dict(net_name='/A0', pos=[19.6, 10.4], diameter=0.45, drill=0.20, span=['F.Cu', 'B.Cu']),
            dict(net_name='/A0', pos=[33.6, 10.4], diameter=0.45, drill=0.20, span=['F.Cu', 'B.Cu']),
        ],
        unrouted=[], conflicts={}, stats={},
    )
    _, Rep_ok, _ = signoff.run(copy.deepcopy(d), sol_ok, groups=('si',), log=lambda s: None)
    r_ok = rows(Rep_ok, 'fly-by pin order')
    ok(r_ok and r_ok[0]['status'] == 'PASS', f"BGA dogbone inner-layer fly-by passes sign-off: {r_ok}")

    # Case 2: True inner-layer T-stub bypass: B.Cu trunk runs straight at y=13.0 with 2.6 mm T-stub up to U2 via
    sol_bad = copy.deepcopy(sol_ok)
    sol_bad['tracks'] = [
        dict(net_name='/A0', layer='F.Cu', a=[6.0, 10.0], b=[6.4, 10.4], width=0.12),
        dict(net_name='/A0', layer='F.Cu', a=[20.0, 10.0], b=[19.6, 10.4], width=0.12),
        dict(net_name='/A0', layer='F.Cu', a=[34.0, 10.0], b=[33.6, 10.4], width=0.12),
        dict(net_name='/A0', layer='B.Cu', a=[6.4, 10.4], b=[6.4, 13.0], width=0.12),
        dict(net_name='/A0', layer='B.Cu', a=[6.4, 13.0], b=[33.6, 13.0], width=0.12),
        dict(net_name='/A0', layer='B.Cu', a=[33.6, 13.0], b=[33.6, 10.4], width=0.12),
        dict(net_name='/A0', layer='B.Cu', a=[19.6, 13.0], b=[19.6, 10.4], width=0.12),
    ]
    _, Rep_bad, _ = signoff.run(copy.deepcopy(d), sol_bad, groups=('si',), log=lambda s: None)
    r_bad = rows(Rep_bad, 'fly-by pin order')
    ok(r_bad and r_bad[0]['status'] == 'WARN', f"BGA inner-layer T-stub bypass still flagged WARN: {r_bad}")


def main():
    test_inference()
    test_flyby_esd_and_explicit_order()
    test_bga_dogbone_flyby_signoff()
    test_crystal_quiet_zone_and_feedback()
    test_hv_clearance()
    print(f'\n{len(FAILS)} failed')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
