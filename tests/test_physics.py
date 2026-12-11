#!/usr/bin/env python3
"""Physics layer on SYNTHETIC boards (hand-built problem dicts, not a real design): constraint preparation, the
sign-off checks (each one made to fire, and to pass after the fix), the IR-drop solve against the analytic
resistance of a straight trace, thermal energy balance, the post-route return-via pass, and the router's cost
profiles (fields where they should be, none without a physics section).

    python3 tests/test_physics.py [--backend numpy|hip|cuda]
"""
import argparse
import copy
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuroute import ipc, physics, physroute, signoff  # noqa: E402

FAILS = []


def ok(cond, msg):
    print(('OK   ' if cond else 'FAIL ') + msg)
    if not cond:
        FAILS.append(msg)


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def board():
    """30 x 16 mm, 4 layers SIG / GND / GND / SIG (JLC04161H-7628). GND planes on In1 and In2 with a 1.2 mm slot in
    In1 under x 14.4..15.6; a 2 A net PWR (pads P1 -> P2, 20 mm apart), a fast net CLK crossing the slot and changing
    layer through a via, a slow signal SIG with an acute joint. Synthetic."""
    layers = [dict(name='F.Cu', id=0, type='signal', routable=True), dict(name='In1.Cu', id=1, type='plane', routable=False),
              dict(name='In2.Cu', id=2, type='plane', routable=False), dict(name='B.Cu', id=31, type='signal', routable=True)]
    nets = [dict(id=0, name='', netclass='Default'), dict(id=1, name='/GND', netclass='Default'),
            dict(id=2, name='/PWR', netclass='Power'), dict(id=3, name='/CLK', netclass='Default'),
            dict(id=4, name='/SIG', netclass='Default')]
    for n in nets:
        n.update(cclass=0, track_width=0.2 if n['id'] != 2 else 0.4, via_diameter=0.6, via_drill=0.3, clearance=0.15,
                 matched=False)

    def pad(ref, num, net, x, y, w=1.5, h=1.5, layer='F.Cu'):
        return dict(ref=ref, num=num, net=net, pos=[x, y], layers=[layer],
                    shape=dict(pts=rect(x - w / 2, y - h / 2, x + w / 2, y + h / 2), r=0.0), shapes=None, hole=None,
                    plated=False, zone_conn=-1, spoke_angle=0.0, kind='smd', local_clearance=0.0, mask_margin=0.05,
                    fp_value='')
    pads = [pad('P1', '1', 2, 5.0, 4.0), pad('P2', '1', 2, 25.0, 4.0),
            pad('U1', '1', 3, 5.0, 10.0, 0.6, 0.6), pad('U2', '1', 3, 25.0, 10.0, 0.6, 0.6, 'B.Cu'),
            pad('U3', '1', 4, 5.0, 13.5, 0.6, 0.6), pad('U4', '1', 4, 12.0, 13.5, 0.6, 0.6)]
    plane_all = [dict(outer=rect(0.5, 0.5, 29.5, 15.5), holes=[])]
    slot = [dict(outer=rect(0.5, 0.5, 14.4, 15.5), holes=[]), dict(outer=rect(15.6, 0.5, 29.5, 15.5), holes=[])]
    zones = [dict(net=1, layers=['In1.Cu'], priority=0, clearance=0.2, min_width=0.2, thermal_gap=0.3,
                  spoke_width=0.3, thermal=True, outline=slot, fill={'In1.Cu': slot}),
             dict(net=1, layers=['In2.Cu'], priority=0, clearance=0.2, min_width=0.2, thermal_gap=0.3,
                  spoke_width=0.3, thermal=True, outline=plane_all, fill={'In2.Cu': plane_all})]

    def tr(net, layer, a, b, w):
        return dict(net=net, layer=layer, a=a, b=b, width=w, locked=False)
    tracks = [tr(2, 'F.Cu', [5.0, 4.0], [25.0, 4.0], 0.4),
              tr(3, 'F.Cu', [5.0, 10.0], [20.0, 10.0], 0.2), tr(3, 'B.Cu', [20.0, 10.0], [25.0, 10.0], 0.2),
              tr(4, 'F.Cu', [5.0, 13.5], [9.0, 13.5], 0.2), tr(4, 'F.Cu', [9.0, 13.5], [7.0, 12.0], 0.2),
              tr(4, 'F.Cu', [7.0, 12.0], [12.0, 13.5], 0.2)]
    vias = [dict(net=3, pos=[20.0, 10.0], diameter=0.6, drill=0.3, layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
                 span=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'], locked=False)]
    d = dict(format='gpuroute-problem', version=1, source='synthetic', units='mm', layers=layers,
             outline=[dict(outer=rect(0, 0, 30, 16), holes=[])],
             rules=dict(min_track_width=0.127, edge_clearance=0.3, hole_clearance=0.25, hole_to_hole=0.25,
                        min_clearance=0.15, max_error=0.005, dru=None),
             clearance=dict(signatures=[['Default', '']], matrix=[[0.15]], matrix_pad=[[0.15]]),
             netclasses={}, nets=nets, pads=pads, tracks=tracks, vias=vias, zones=zones, keepouts=[], graphics=[])
    side = dict(nets={'/PWR': dict(kind='power', current_a=2.0, voltage_v=5.0,
                                   ir=dict(source=['P1'], sinks={'P2': 2.0})),
                      '/CLK': dict(kind='fast', rise_ns=1.0)},
                parts={'P2': dict(power_w=0.5)}, defaults=dict(ambient_c=25.0, current_derate=1.0, xtalk_edge_w=2.0))
    d['physics'] = physics.merge(d, side)
    return d


def rows(R, check, scope=None):
    return [r for r in R.rows if check in r['check'] and (scope is None or r['scope'] == scope)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', default='numpy')
    a = ap.parse_args()

    # ---------------------------------------------------------------- prepare
    d = board()
    plain = copy.deepcopy(d)
    del plain['physics']
    p0 = copy.deepcopy(plain)
    ok(physics.prepare(p0) == [] and p0 == plain, 'prepare without a physics section changes nothing')
    p1 = copy.deepcopy(d)
    rep = physics.prepare(p1, log=lambda s: None)
    w_req = ipc.width_for_current(2.0, 10, 0.035)
    w = next(n for n in p1['nets'] if n['id'] == 2)['track_width']
    ok(abs(w - math.ceil(w_req * 200 - 1e-6) / 200) < 1e-9, f'PWR width raised to the IPC width ({w} mm for 2 A, dT 10)')
    clk = next(n for n in p1['nets'] if n['id'] == 3)
    ok(clk['cclass'] == 1 and abs(p1['clearance']['matrix'][1][0] - 0.4) < 1e-9 and p1['clearance']['matrix_pad'][1][0] == 0.15,
       f'fast net gets its own signature: 2W = 0.4 mm to other tracks, pads unchanged ({rep[-1]})')

    # ---------------------------------------------------------------- sign-off fires
    B, R, _ = signoff.run(copy.deepcopy(d), backend=a.backend, log=lambda s: None)
    r = rows(R, 'trace width vs current', '/PWR')
    ok(r and r[0]['status'] == 'FAIL', f"0.4 mm at 2 A flagged: {r[0]['value'] if r else None}")
    r = rows(R, 'reference plane under the trace', '/CLK')
    ok(r and r[0]['status'] == 'FAIL' and 1.1 <= float(r[0]['value'].split()[0]) <= 1.4, f"slot crossing found: {r[0]['value'] if r else None}")
    r = rows(R, 'GND return via', 'fast nets')
    ok(r and r[0]['status'] == 'FAIL', f"missing return via flagged: {r[0]['value'] if r else None}")
    r = rows(R, 'acid traps')
    ok(r and r[0]['status'] == 'WARN' and r[0]['value'] == 2, f"acute joints found: {r[0]['value'] if r else None}")
    # IR drop vs analytic: 20 mm x 0.4 mm x 35 um trace between the pad edges (pads 1.5 mm, held / fed uniformly)
    res = B.ir['/PWR']
    L = 20.0 - 1.5
    r_an = ipc.RHO_CU * L * 1e-3 / (0.4e-3 * 35e-6)
    ok(abs(res['drop'] / 2.0 - r_an) / r_an < 0.08, f"IR drop {res['drop'] * 1e3:.2f} mV vs analytic {2 * r_an * 1e3:.2f} mV "
       f"(trace between pad edges; < 8 %)")
    th = B.thermal
    net, x = th['net'], th['x']
    loss = float((net.gd * x)[net.active].sum())
    ok(abs(loss - 0.5) < 0.005, f'thermal energy balance: convected + radiated {loss:.4f} W of 0.5 W')
    ok(th['T'].max() > 25.0 and np.unravel_index(np.argmax(th['T']), th['T'].shape)[0] == 0,
       f"hot spot on the source's layer, {th['T'].max():.1f} C")

    # ---------------------------------------------------------------- fixes clear the findings
    d2 = board()
    d2['tracks'][0]['width'] = 1.0
    d2['physics']['nets']['/CLK'].update(kind='fast')
    sol = dict(tracks=[], vias=[])
    st = physroute.add_return_vias(d2, sol, log=lambda s: None)
    ok(st['added'] == 1 and sol['vias'][0]['net_name'] == '/GND', f'return via pass adds one GND via: {sol["vias"]}')
    v = sol['vias'][0]
    gap = math.dist(v['pos'], (20.0, 10.0)) - 0.6
    ok(0.15 - 1e-6 <= gap <= 0.5 + 1e-6, f'return via pad edge {gap:.3f} mm from the signal via (0.15 clearance .. 0.5)')
    B2, R2, _ = signoff.run(d2, sol, groups=('current', 'si'), backend=a.backend, log=lambda s: None)
    r = rows(R2, 'GND return via', 'fast nets')
    ok(r and r[0]['status'] == 'PASS', f"return via check passes after the pass: {r[0]['value'] if r else None}")
    r = rows(R2, 'trace width vs current', '/PWR')
    ok(r and r[0]['status'] == 'PASS', f"1.0 mm at 2 A passes: {r[0]['value'] if r else None}")
    # a ring of fixed copper closes 0.15 .. 0.5 mm (pad edge) around the via: the return via goes further out
    d3 = board()
    for k in range(24):
        ang = math.radians(15 * k)
        d3['pads'].append(dict(ref='X', num=str(k), net=4, pos=[20 + 0.85 * math.cos(ang), 10 + 0.85 * math.sin(ang)],
                               layers=['F.Cu'], shape=dict(pts=[[20 + 0.85 * math.cos(ang), 10 + 0.85 * math.sin(ang)]],
                                                          r=0.15), shapes=None, hole=None, plated=False, zone_conn=-1,
                               spoke_angle=0, kind='smd', local_clearance=0.0, mask_margin=0.05, fp_value=''))
    sol3 = dict(tracks=[], vias=[])
    st3 = physroute.add_return_vias(d3, sol3, log=lambda s: None)
    g3 = math.dist(sol3['vias'][0]['pos'], (20.0, 10.0)) - 0.6 if sol3['vias'] else None
    ok(st3['added'] == 1 and st3['failed'] == 0 and st3['far'] == 1 and 0.5 < g3 <= 1.0 + 1e-6,
       f'no room within 0.5 mm: one return via out to return_via_max instead of none ({g3})')
    for k in range(24):      # a second ring closes the 0.5 .. 1.0 band too
        ang = math.radians(15 * k)
        d3['pads'].append(dict(d3['pads'][-1], num=str(100 + k), pos=[20 + 1.45 * math.cos(ang), 10 + 1.45 * math.sin(ang)],
                               shape=dict(pts=[[20 + 1.45 * math.cos(ang), 10 + 1.45 * math.sin(ang)]], r=0.15)))
    sol3 = dict(tracks=[], vias=[])
    st3 = physroute.add_return_vias(d3, sol3, log=lambda s: None)
    ok(st3['added'] == 0 and st3['failed'] == 1, f'blocked return via reported, not forced ({st3["fails"]})')

    # ---------------------------------------------------------------- router cost profiles
    from gpuroute.core import CpuCore
    from gpuroute.model import Model
    from gpuroute.problem import Problem
    from gpuroute.router import Params, Router
    d4 = board()
    d4['tracks'] = [t for t in d4['tracks'] if t['net'] != 3]
    d4['vias'] = []
    physics.prepare(d4, log=lambda s: None)
    M = Model(Problem(d4), 0.05, log=lambda s: None)
    Rt = Router(M, CpuCore(), Params(), log=lambda s: None)
    ok(Rt.phys is not None and 3 in Rt.net_prof and 4 not in Rt.net_prof,
       f'profiles: CLK has one (reference + hot part), SIG (routed already) none ({Rt.phys["names"] if Rt.phys else None})')
    ih, jh = M.grid.ij(25.0, 6.0)
    ia, ja = M.grid.ij(12.0, 6.0)
    hs = Rt.hist_layer(3, 0)
    ok(abs(hs[jh, ih] - 3.0) < 1e-6 and hs[ja, ia] == 0.0, f'hot-part copper field: {hs[jh, ih]} within 3 mm of P2 '
       f'(0.5 W), {hs[ja, ia]} away from it')
    G = M.grid
    i_slot, j = G.ij(15.0, 10.0)
    i_ok, _ = G.ij(8.0, 10.0)
    hl = Rt.hist_layer(3, 0)
    ok(hl[j, i_slot] >= 29.9 and hl[j, i_ok] == 0.0, f'reference field: {hl[j, i_slot]} over the slot, '
       f'{hl[j, i_ok]} over solid plane')
    hb = Rt.hist_layer(3, M.state(1, 0))
    ok(hb[j, i_slot] == 0.0, 'B.Cu references In2 (solid): no cost over the In1 slot')
    plain4 = copy.deepcopy(d4)
    del plain4['physics']
    Mp = Model(Problem(plain4), 0.05, log=lambda s: None)
    Rp = Router(Mp, CpuCore(), Params(), log=lambda s: None)
    ok(Rp.phys is None and Rp._hist_buf.shape[0] == 1, 'no physics section: one history profile (old behaviour)')
    Rt.run()
    segs, vias = Rt.net_geometry(3)
    ys = [y for (_, x1, y1, x2, y2, w) in segs for y in (y1, y2)]
    xs_cross = [(x1, x2) for (li, x1, y1, x2, y2, w) in segs if li == 0 and min(x1, x2) < 15 < max(x1, x2)]
    ok(not xs_cross and len(vias) >= 1, f'CLK does not cross the In1 slot on F.Cu ({len(segs)} segments, {len(vias)} vias)')

    # ---------------------------------------------------------------- max_board_c + closed-loop thermal via stitching
    d5 = board()
    d5['pads'].append(dict(
        ref='U_HOT', num='9', net=1, pos=[22.2, 13.2], layers=['F.Cu'],
        shape=dict(pts=[[20.0, 11.2], [24.4, 11.2], [24.4, 15.2], [20.0, 15.2]], r=0.0),
        shapes=None, hole=None, plated=False, zone_conn=-1, spoke_angle=0, kind='smd',
        local_clearance=0.0, mask_margin=0.05, fp_value='',
    ))
    d5['physics']['defaults']['ambient_c'] = 25.0
    d5['physics']['defaults']['max_board_c'] = 70.0
    d5['physics']['parts'] = {'U_HOT': dict(power_w=1.5, ep='9', tj_max_c=125.0)}
    ph5 = physics.Physics(d5)
    ok(abs(ph5.board_temp_limit() - 70.0) < 1e-6, f'max_board_c caps board_temp_limit(): {ph5.board_temp_limit()}')
    sol5_a = dict(tracks=[], vias=[])
    sol5_b = dict(tracks=[], vias=[])
    tb_backend = 'numpy' if a.backend == 'cpu' else a.backend
    st5a = physroute.add_thermal_vias(d5, sol5_a, max_board_c=70.0, backend=tb_backend, th_pitch=0.5, log=lambda s: None)
    st5b = physroute.add_thermal_vias(d5, sol5_b, max_board_c=70.0, backend=tb_backend, th_pitch=0.5, log=lambda s: None)
    ok(st5a['added'] >= 4 and st5a['t_after_c'] < st5a['t_before_c'] - 5.0,
       f'thermal via stitching lowers hot-part peak: {st5a["t_before_c"]} -> {st5a["t_after_c"]} C ({st5a["added"]} vias)')
    ok(sol5_a == sol5_b, 'thermal via stitching is deterministic')
    B5, R5, _ = signoff.run(d5, sol5_a, groups=('thermal', 'dfm'), backend=a.backend, th_pitch=0.5, log=lambda s: None)
    t2_rows = rows(R5, 'thermal vias in the exposed pad', 'U_HOT')
    ok(t2_rows and t2_rows[0]['status'] == 'PASS', f'T2 exposed-pad thermal vias pass: {t2_rows}')
    # Tightening max_board_c below solved temperature flags FAIL in signoff
    d5_strict = copy.deepcopy(d5)
    d5_strict['physics']['defaults']['max_board_c'] = 40.0
    _, R5s, _ = signoff.run(d5_strict, sol5_a, groups=('thermal',), backend=a.backend, th_pitch=0.5, log=lambda s: None)
    hot_rows = rows(R5s, 'board hot spot')
    ok(hot_rows and hot_rows[0]['status'] == 'FAIL', f'max_board_c=40 C fails signoff hot spot: {hot_rows}')

    print('PASS' if not FAILS else f'FAIL ({len(FAILS)})')
    return 1 if FAILS else 0


if __name__ == '__main__':
    raise SystemExit(main())
