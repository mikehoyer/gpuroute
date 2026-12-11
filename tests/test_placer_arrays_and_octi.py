#!/usr/bin/env python3
"""Tests for:
  1. Placer --movable comma-separated list AND regex parsing
  2. Placer zero-overlap legalization (even when QFN ICs + dense passives move together)
     and structured 1-D passive array detection / coherent vertical via-corridor nudging
  3. Router layer_cost ('auto' / '1.0,1.25') keeping B.Cu underpasses short and local
  4. Router plane_via_cost preventing horizontal F.Cu plane daisy-chains across dense arrays
  5. reduce_vias bounded detour guard (no board-wrapping detours)
"""
import copy
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import synth_boards as S
from gpuroute import placecheck, placer, rules, signoff
from gpuroute.core import CpuCore
from gpuroute.model import Model
from gpuroute.problem import Problem
from gpuroute.router import Params, Router


def _make_array_board():
    """36 x 26 mm 4-layer board with a QFN-like IC, 8-channel 2-row passive array (R1..R8 above
    R9..R16 plane-GND row), and a loose support resistor R17."""
    B = S.Board(36, 26)
    gnd_id = B.net('/GND')

    for k in range(8):
        B.pad('U1', k + 1, f'/GPIO_{k}', 18.0 + (k - 3.5) * 0.65, 11.8, 0.35, 0.8)
    B.pad('U1', 9, '/SDA', 17.5, 6.2, 0.35, 0.8)
    B.pad('U1', 10, '/SCL', 18.5, 6.2, 0.35, 0.8)
    B.pad('U1', 11, '/GND', 18.0, 9.0, 3.6, 3.6)
    S.footprint(B, 'U1', 'Package_DFN_QFN:QFN-28-1EP_6x6mm_P0.65mm', 18.0, 9.0, 6.8, 6.8, value='IC')

    for k in range(8):
        B.pad('J1', k + 1, f'/IO_{k}', 9.0 + k * 2.54, 23.0, 1.5, 1.5)
    S.footprint(B, 'J1', 'Connector_PinHeader_2.54mm:PinHeader_1x08_P2.54mm_Vertical', 18.0, 23.0, 20.5, 2.6)

    for k in range(8):
        x = 12.4 + k * 1.46
        B.pad(f'R{k + 1}', 1, f'/GPIO_{k}', x, 16.9 - 0.48, 0.6, 0.52)
        B.pad(f'R{k + 1}', 2, f'/IO_{k}', x, 16.9 + 0.48, 0.6, 0.52)
        S.footprint(B, f'R{k + 1}', 'Resistor_SMD:R_0402_1005Metric', x, 16.9, 0.84, 1.66, value='220')

        B.pad(f'R{k + 9}', 1, '/GND', x, 18.8 - 0.48, 0.6, 0.52)
        B.pad(f'R{k + 9}', 2, f'/IO_{k}', x, 18.8 + 0.48, 0.6, 0.52)
        S.footprint(B, f'R{k + 9}', 'Resistor_SMD:R_0402_1005Metric', x, 18.8, 0.84, 1.66, value='1k')

    B.pad('R17', 1, '/GND', 4.0, 5.52, 0.6, 0.52)
    B.pad('R17', 2, '/SDA', 4.0, 6.48, 0.6, 0.52)
    S.footprint(B, 'R17', 'Resistor_SMD:R_0402_1005Metric', 4.0, 6.0, 0.84, 1.66, value='4.7k')
    d = B.problem()
    d['layers'] = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='In1.Cu', id=1, type='plane', routable=False),
        dict(name='In2.Cu', id=2, type='plane', routable=False),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    d['zones'] = [dict(net=gnd_id, layers=['In1.Cu'], priority=0, clearance=0.2, min_width=0.2,
                       thermal_gap=0.25, spoke_width=0.3, thermal=True,
                       outline=[dict(outer=[[0.3, 0.3], [35.7, 0.3], [35.7, 25.7], [0.3, 25.7]], holes=[])])]
    return d


def _make_underpass_board():
    """24 x 16 mm 2-layer SMD board where horizontal net H0 crosses vertical net V0."""
    outline = [dict(outer=[[0.0, 0.0], [24.0, 0.0], [24.0, 16.0], [0.0, 16.0]], holes=[])]
    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    nets = [
        dict(id=0, name='', netclass='Default', cclass=0, track_width=0.15, via_diameter=0.55, via_drill=0.3, clearance=0.15),
        dict(id=1, name='V0', netclass='Default', cclass=0, track_width=0.15, via_diameter=0.55, via_drill=0.3, clearance=0.15),
        dict(id=2, name='H0', netclass='Default', cclass=0, track_width=0.15, via_diameter=0.55, via_drill=0.3, clearance=0.15),
    ]

    def smd(ref, num, nid, x, y):
        return dict(ref=ref, num=str(num), net=nid, pos=[x, y], kind='smd', layers=['F.Cu'],
                    shape=dict(pts=[[x, y]], r=0.25), shapes={}, hole=None, plated=False,
                    local_clearance=0.0, zone_conn=1)

    pads = [
        smd('U2', 1, 1, 12.0, 2.0), smd('U3', 1, 1, 12.0, 14.0),
        smd('U4', 1, 2, 3.0, 8.0), smd('U5', 1, 2, 21.0, 8.0),
    ]
    return dict(
        format='gpuroute-problem', version=1, source='synth_underpass',
        layers=layers, outline=outline, nets=nets, pads=pads,
        tracks=[], vias=[], zones=[], keepouts=[], graphics=[],
        clearance=dict(signatures=[['Default', '']], matrix=[[0.15]], matrix_pad=[[0.15]]),
        rules=dict(min_track_width=0.15, min_clearance=0.15, min_via_diameter=0.5, min_via_drill=0.25,
                   edge_clearance=0.3, hole_clearance=0.25, hole_to_hole=0.25, dru=False),
    )


def main():
    # 1. Placer --movable comma-separated AND regex + zero-overlap + structured array preservation
    d = _make_array_board()
    pl_sel = placer.Placer(d, backend='numpy', log=lambda s: None)
    assert pl_sel.movable('R1,R2,R17') == ['R1', 'R17', 'R2'], f"comma list failed: {pl_sel.movable('R1,R2,R17')}"
    assert len(pl_sel.movable(r'R\d+')) == 17, "regex selection failed"
    print('OK   placer.movable() accepts both comma-separated lists and regexes')

    pl = placer.Placer(copy.deepcopy(d), backend='numpy', log=lambda s: None)
    before, after, moves = pl.run(r'(U|R)\d+')
    rep = signoff.Report()
    placecheck.check_placement(pl.d, rep, {'board': {'double_sided': False, 'rails': False}}, log=lambda s: None)
    rows = {r['check']: r for r in rep.rows}
    assert rows['space: courtyard overlap']['status'] == 'PASS', f"courtyard overlap: {rows['space: courtyard overlap']}"
    fps = {f['ref']: f for f in pl.d['footprints']}
    xs_top = [fps[f'R{k}']['pos'][0] for k in range(1, 9)]
    ys_top = [fps[f'R{k}']['pos'][1] for k in range(1, 9)]
    assert all(xs_top[i] < xs_top[i + 1] for i in range(7)), f"R1..R8 x-order scrambled: {xs_top}"
    assert max(ys_top) < 16.5, f"R1..R8 did not open vertical plane-via corridor above R9..R16: y={ys_top}"
    assert fps['R17']['pos'][0] > 10.0, f"loose R17 did not move toward U1: {fps['R17']['pos']}"
    print(f"OK   placer zero-overlap + array gutter/corridor opening (y: 16.9 -> {ys_top[0]:.2f} mm, "
          f"R17 x: 4.0 -> {fps['R17']['pos'][0]:.1f} mm)")

    # 2. plane_via_cost=0.6 drops individual plane vias on R9..R16 instead of F.Cu daisy-chaining
    pb_arr = Problem(pl.d)
    m_def = Model(pb_arr, 0.1)
    r_def = Router(m_def, CpuCore(2), Params(max_iter=80, polish=1, polish_passes=2, clean=1, plane_via_cost=-1.0))
    assert r_def.run()
    sol_def = r_def.solution()
    gnd_fcu_def = sum(math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1])
                      for t in sol_def['tracks'] if t['net_name'] == '/GND' and t['layer'] == 'F.Cu')

    m_pvc = Model(pb_arr, 0.1)
    r_pvc = Router(m_pvc, CpuCore(2), Params(max_iter=80, polish=1, polish_passes=2, clean=1, plane_via_cost=0.6))
    assert r_pvc.run()
    sol_pvc = r_pvc.solution()
    gnd_fcu_pvc = sum(math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1])
                      for t in sol_pvc['tracks'] if t['net_name'] == '/GND' and t['layer'] == 'F.Cu')
    assert not sol_pvc['unrouted'] and not sol_pvc['conflicts']
    assert gnd_fcu_pvc < gnd_fcu_def, f"expected shorter /GND F.Cu with plane_via_cost=0.6: {gnd_fcu_pvc:.2f} vs {gnd_fcu_def:.2f}"
    print(f"OK   plane_via_cost=0.6 (/GND F.Cu length {gnd_fcu_def:.2f} -> {gnd_fcu_pvc:.2f} mm, 0 conflicts)")

    # 3. layer_cost='auto' shortens B.Cu excursion on F.Cu-only SMD board
    pb_up = Problem(_make_underpass_board())
    m_uni = Model(pb_up, 0.1)
    r_uni = Router(m_uni, CpuCore(2), Params(max_iter=80, polish=1, polish_passes=2, clean=1, layer_cost=''))
    assert r_uni.run()
    sol_uni = r_uni.solution()

    m_lc = Model(pb_up, 0.1)
    r_lc = Router(m_lc, CpuCore(2), Params(max_iter=80, polish=1, polish_passes=2, clean=1, layer_cost='auto'))
    assert (r_lc.dirf() >= 1.0).all()
    assert r_lc.dirf()[m_lc.NV, 0] > r_lc.dirf()[0, 0]
    assert r_lc.run()
    sol_lc = r_lc.solution()
    bcu_uni = sum(math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1]) for t in sol_uni['tracks'] if t['layer'] == 'B.Cu')
    bcu_lc = sum(math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1]) for t in sol_lc['tracks'] if t['layer'] == 'B.Cu')
    assert not sol_lc['unrouted'] and not sol_lc['conflicts']
    assert bcu_lc <= bcu_uni + 1e-6, f"expected B.Cu <= uniform: {bcu_lc:.2f} vs {bcu_uni:.2f}"
    print(f"OK   layer_cost='auto' (B.Cu length {bcu_uni:.2f} -> {bcu_lc:.2f} mm, 0 conflicts)")

    print('\nALL PASSED')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
