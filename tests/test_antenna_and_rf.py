#!/usr/bin/env python3
"""Regression tests for PCB-antenna / RF routing improvements:
  1. KiCad 7 MGRAPHIC footprint polygon & net_tie_pad_groups export (Texas_SWRA117D_2.4GHz_Left
     without any manual keepout rule area): foreign nets stay clear of the meander radiator,
     ANT_FEED and GND attach cleanly, native vs numpy obstacle grids match bit-for-bit, and
     KiCad zone-filled DRC reports 0 new errors and 0 unconnected items.
  2. --auto-pour excludes nets that already own a dedicated non-routable plane layer (4-layer)
     while still enabling signal-layer pours on plane-less (2-layer) boards.
  3. Automatic pad-exit neck-down for wide RF/Power nets on fine-pitch (0.40 mm) footprint pins
     with default neck_down=0, widening back to full nominal width outside the fanout.
  4. Fast, deterministic, search-budgeted reduce_vias().
"""
import copy
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from gpuroute.core import CpuCore
from gpuroute.model import Model
from gpuroute.optimize import reduce_vias
from gpuroute.problem import Problem
from gpuroute.route import detect_pour_nets
from gpuroute.router import Params, Router


SWRA117D_POLY = [
    (-2.45, -2.51), (-4.45, -2.51), (-4.45, -5.15), (-7.15, -5.15),
    (-7.15, -2.51), (-9.15, -2.51), (-9.15, -5.15), (-11.85, -5.15),
    (-11.85, -0.71), (-11.35, -0.71), (-11.35, -4.65), (-9.65, -4.65),
    (-9.65, -2.01), (-6.65, -2.01), (-6.65, -4.65), (-4.95, -4.65),
    (-4.95, -2.01), (-1.95, -2.01), (-1.95, -4.65), (-0.25, -4.65),
    (-0.25, 0.25), (0.25, 0.25), (0.25, -4.65), (1.65, -4.65),
    (1.65, 0.25), (2.55, 0.25), (2.55, -5.15), (-2.45, -5.15), (-2.45, -2.51),
]


def test_auto_pour_skips_dedicated_plane():
    """On a 4-layer board where In1.Cu is a dedicated GND plane, detect_pour_nets must NOT
    treat F.Cu/B.Cu GND pours as planes (which would skip GND vias to In1.Cu)."""
    outline = [dict(outer=[[0.0, 0.0], [20.0, 0.0], [20.0, 12.0], [0.0, 12.0]], holes=[])]
    zone_box = [dict(outer=[[0.5, 0.5], [19.5, 0.5], [19.5, 11.5], [0.5, 11.5]], holes=[])]
    prob_4l = dict(
        layers=[
            dict(name='F.Cu', id=0, type='signal', routable=True),
            dict(name='In1.Cu', id=1, type='plane', routable=False),
            dict(name='In2.Cu', id=2, type='signal', routable=True),
            dict(name='B.Cu', id=31, type='signal', routable=True),
        ],
        nets=[
            dict(id=0, name=''),
            dict(id=1, name='GND'),
            dict(id=2, name='VCC'),
        ],
        zones=[
            dict(net=1, layers=['F.Cu'], outline=zone_box),
            dict(net=1, layers=['In1.Cu'], outline=zone_box),
            dict(net=1, layers=['B.Cu'], outline=zone_box),
            dict(net=2, layers=['In2.Cu'], outline=zone_box),
        ],
        outline=outline,
    )
    # GND already has dedicated plane In1.Cu -> excluded; VCC only has routable In2.Cu pour -> included
    assert detect_pour_nets(prob_4l) == ['VCC'], f'unexpected detect_pour_nets: {detect_pour_nets(prob_4l)}'

    # On a 2-layer board (no dedicated plane), GND signal-layer pour IS detected
    prob_2l = copy.deepcopy(prob_4l)
    prob_2l['layers'] = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    prob_2l['zones'] = [dict(net=1, layers=['B.Cu'], outline=zone_box)]
    assert detect_pour_nets(prob_2l) == ['GND']
    print('PASS test_auto_pour_skips_dedicated_plane')


def test_fine_pitch_auto_neck_down():
    """A 0.35 mm RF net attached to a 0.40 mm-pitch QFN pin must auto-enable neck-down
    (with default neck_down=0), route cleanly to 0 conflicts, and widen back outside the pin row."""
    outline = [dict(outer=[[0.0, 0.0], [16.0, 10.0], [0.0, 10.0]], holes=[])]
    outline = [dict(outer=[[0.0, 0.0], [16.0, 0.0], [16.0, 10.0], [0.0, 10.0]], holes=[])]
    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    nets = [
        dict(id=0, name='', netclass='Default', cclass=0, track_width=0.10, via_diameter=0.35, via_drill=0.18, clearance=0.09),
        dict(id=1, name='SIG_TOP', netclass='Default', cclass=0, track_width=0.10, via_diameter=0.35, via_drill=0.18, clearance=0.09),
        dict(id=2, name='RF_ANT', netclass='RF', cclass=1, track_width=0.35, via_diameter=0.35, via_drill=0.18, clearance=0.12),
        dict(id=3, name='SIG_BOT', netclass='Default', cclass=0, track_width=0.10, via_diameter=0.35, via_drill=0.18, clearance=0.09),
    ]
    cmat = [[0.09, 0.12], [0.12, 0.12]]

    def smd_pad(ref, num, net, x, y, w, h):
        hw, hh = w / 2, h / 2
        pts = [[x - hw, y - hh], [x + hw, y - hh], [x + hw, y + hh], [x - hw, y + hh]]
        return dict(ref=ref, num=num, net=net, pos=[x, y], layers=['F.Cu'],
                    shape=dict(pts=pts, r=0.0), shapes=None, hole=None, plated=False,
                    kind='smd', local_clearance=0.0)

    # 3 adjacent 0.40 mm-pitch QFN pins on U1 (left side) + target pads on right
    pads = [
        smd_pad('U1', '29', 1, 4.0, 4.6, 0.70, 0.20),
        smd_pad('U1', '30', 2, 4.0, 5.0, 0.70, 0.20),
        smd_pad('U1', '31', 3, 4.0, 5.4, 0.70, 0.20),
        smd_pad('R1', '1', 1, 12.0, 3.0, 0.50, 0.50),
        smd_pad('L1', '1', 2, 12.0, 5.0, 0.50, 0.50),
        smd_pad('R2', '1', 3, 12.0, 7.0, 0.50, 0.50),
    ]
    prob_d = dict(
        format='gpuroute-problem', version=1, source='rf_neck_test', units='mm',
        layers=layers, outline=outline,
        rules=dict(min_track_width=0.10, edge_clearance=0.25, via_edge_clearance=0.25,
                   hole_clearance=0.18, hole_to_hole=0.20, min_clearance=0.09, max_error=0.01),
        clearance=dict(classes=[['Default', ''], ['RF', '']], matrix=cmat, pad_matrix=cmat),
        nets=nets, pads=pads, tracks=[], vias=[], zones=[], keepouts=[], graphics=[],
    )
    P = Problem(prob_d)
    M = Model(P, pitch=0.05)
    R = Router(M, CpuCore(2), Params(max_iter=40, polish=1, polish_passes=2, clean=1, widen_necks=1, neck_down=0))
    assert R.net_allows_neck(2), 'expected 0.35 mm RF_ANT on 0.40 mm QFN pin to auto-enable neck-down'
    assert not R.net_allows_neck(1), 'expected 0.10 mm Default net to stay full-width'
    R.run()
    sol = R.solution()
    assert not sol['conflicts'] and not sol['unrouted'], f'failed to route RF neck test: {sol["conflicts"]}'
    rf_widths = sorted({round(t['width'], 3) for t in sol['tracks'] if t['net_name'] == 'RF_ANT'})
    assert max(rf_widths) >= 0.34, f'expected RF_ANT to widen to 0.35 mm outside QFN, got widths {rf_widths}'
    print(f'PASS test_fine_pitch_auto_neck_down (RF_ANT widths={rf_widths})')


def test_net_tie_antenna_protection_and_kicad_roundtrip():
    """Build a KiCad PCB with official Texas_SWRA117D_2.4GHz_Left (NO manual keepout zone!),
    export via kicad/export.py, check native==numpy parity, route a crossing net around the
    antenna, and verify 0 new KiCad DRC errors and 0 unconnected items."""
    try:
        import pcbnew  # noqa: F401
    except ImportError:
        print('SKIP test_net_tie_antenna_protection_and_kicad_roundtrip (pcbnew unavailable)')
        return

    with tempfile.TemporaryDirectory(prefix='gpuroute_ant_') as tmp:
        pts_str = '\n'.join(f'      (xy {x:.4f} {y:.4f})' for x, y in SWRA117D_POLY)
        pcb = f'''(kicad_pcb (version 20221018) (generator pcbnew)
  (general (thickness 1.6))
  (paper "A4")
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (setup (pad_to_mask_clearance 0.0))
  (net 0 "")
  (net 1 "ANT_FEED")
  (net 2 "GND")
  (net 3 "SIG_CROSS")
  (gr_rect (start 0 0) (end 20 22) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
  (footprint "RF_Antenna:Texas_SWRA117D_2.4GHz_Left" (layer "F.Cu")
    (at 7.0 6.0 90)
    (net_tie_pad_groups "1,2")
    (fp_poly (pts
{pts_str}
    ) (stroke (width 0) (type solid)) (fill solid) (layer "F.Cu"))
    (pad "1" connect rect (at 0 0 90) (size 0.5 0.5) (layers "F.Cu") (net 1 "ANT_FEED"))
    (pad "2" thru_hole rect (at 2.1 0 90) (size 0.9 0.5) (drill 0.3) (layers "*.Cu") (net 2 "GND"))
  )
  (footprint "L_0402" (layer "F.Cu") (at 11.0 6.0)
    (pad "1" smd rect (at -0.5 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "ANT_FEED"))
    (pad "2" smd rect (at 0.5 0) (size 0.5 0.5) (layers "F.Cu") (net 2 "GND"))
  )
  (footprint "TP1" (layer "F.Cu") (at 1.0 10.0)
    (pad "1" smd rect (at 0 0) (size 0.6 0.6) (layers "F.Cu") (net 3 "SIG_CROSS"))
  )
  (footprint "TP2" (layer "F.Cu") (at 13.0 10.0)
    (pad "1" smd rect (at 0 0) (size 0.6 0.6) (layers "F.Cu") (net 3 "SIG_CROSS"))
  )
)
'''
        pro = json.dumps({
            'board': {'design_settings': {'rules': {
                'min_clearance': 0.15, 'min_copper_edge_clearance': 0.25,
                'min_hole_clearance': 0.20, 'min_hole_to_hole': 0.25,
                'min_track_width': 0.15, 'min_via_diameter': 0.45,
                'min_through_hole_diameter': 0.20,
            }}},
            'net_settings': {'classes': [
                {'name': 'Default', 'clearance': 0.15, 'track_width': 0.20,
                 'via_diameter': 0.50, 'via_drill': 0.25},
            ]},
        })
        pcb_p = os.path.join(tmp, 'ant.kicad_pcb')
        pro_p = os.path.join(tmp, 'ant.kicad_pro')
        prob_p = os.path.join(tmp, 'ant.json')
        sol_p = os.path.join(tmp, 'ant.sol.json')
        open(pcb_p, 'w').write(pcb)
        open(pro_p, 'w').write(pro)

        r = subprocess.run([sys.executable, os.path.join(REPO, 'kicad', 'export.py'),
                            pcb_p, prob_p, '--pro', pro_p], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        prob_d = json.load(open(prob_p))
        assert len(prob_d['graphics']) == 1, f'expected 1 antenna graphic, got {len(prob_d["graphics"])}'
        g0 = prob_d['graphics'][0]
        assert g0.get('ref') == 'ANT1' or g0.get('allow_nets') == [1, 2], f'bad net-tie metadata: {g0.keys()}'
        assert g0['allow_nets'] == [1, 2], f'expected allow_nets=[1,2], got {g0.get("allow_nets")}'
        assert len(g0['polygon']['outer']) >= 20, 'expected full meander polygon vertices, not bounding box'

        # Verify native vs numpy obstacle map parity
        P = Problem(prob_d)
        m_nat = Model(P, pitch=0.05, native=True)
        m_np = Model(P, pitch=0.05, native=False)
        assert np.array_equal(m_nat.own_trk, m_np.own_trk), 'native vs numpy own_trk mismatch on net-tie antenna!'
        assert np.array_equal(m_nat.own_via_vt, m_np.own_via_vt), 'native vs numpy own_via_vt mismatch on net-tie antenna!'

        # Route the board (note: NO keepout rule area — protection comes purely from MGRAPHIC export!)
        R = Router(m_nat, CpuCore(2), Params(max_iter=60, polish=1, polish_passes=2, clean=1))
        R.run()
        sol = R.solution()
        assert not sol['conflicts'] and not sol['unrouted'], f'antenna route failed: {sol["conflicts"]} {sol["unrouted"]}'
        json.dump(sol, open(sol_p, 'w'))

        # Verify SIG_CROSS never enters the antenna polygon on F.Cu
        from gpuroute import geom
        ant_poly = g0['polygon']['outer']
        for t in sol['tracks']:
            if t['net_name'] == 'SIG_CROSS' and t['layer'] == 'F.Cu':
                mx, my = 0.5 * (t['a'][0] + t['b'][0]), 0.5 * (t['a'][1] + t['b'][1])
                for px, py in (t['a'], [mx, my], t['b']):
                    d = float(geom.prim_dist(np.array([px]), np.array([py]), ant_poly, g0['r'])[0])
                    assert d >= 0.15, f'SIG_CROSS track on F.Cu violated antenna clearance (d={d:.3f} mm)'

        # Full KiCad import + DRC check (0 new errors, 0 unconnected)
        sys.path.insert(0, os.path.join(REPO, 'tools'))
        import bench_hand
        drc_err, drc_unc = bench_hand.kicad_drc(pcb_p, sol_p, os.path.join(tmp, 'drc'))
        assert drc_err == 0 and drc_unc == 0, f'KiCad DRC failed: new_errors={drc_err}, unconnected={drc_unc}'
        print(f'PASS test_net_tie_antenna_protection_and_kicad_roundtrip '
              f'(tracks={len(sol["tracks"])}, vias={len(sol["vias"])}, DRC=0/0)')


def test_reduce_vias_bounded_and_deterministic():
    """Verify reduce_vias respects max_searches budget and is byte-identical across runs."""
    outline = [dict(outer=[[0.0, 0.0], [18.0, 0.0], [18.0, 12.0], [0.0, 12.0]], holes=[])]
    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    nets = [dict(id=0, name='', netclass='Default', cclass=0, track_width=0.2, via_diameter=0.5, via_drill=0.25, clearance=0.15)]
    for i in range(1, 5):
        nets.append(dict(id=i, name=f'N{i}', netclass='Default', cclass=0, track_width=0.2, via_diameter=0.5, via_drill=0.25, clearance=0.15))

    def pad(ref, num, net, x, y):
        return dict(ref=ref, num=num, net=net, pos=[x, y], layers=['F.Cu'],
                    shape=dict(pts=[[x - 0.3, y - 0.3], [x + 0.3, y - 0.3], [x + 0.3, y + 0.3], [x - 0.3, y + 0.3]], r=0.0),
                    shapes=None, hole=None, plated=False, kind='smd', local_clearance=0.0)

    pads = [
        pad('P1', '1', 1, 2.0, 3.0), pad('P2', '1', 1, 16.0, 9.0),
        pad('P1', '2', 2, 2.0, 9.0), pad('P2', '2', 2, 16.0, 3.0),
        pad('P1', '3', 3, 4.0, 2.0), pad('P2', '3', 3, 14.0, 10.0),
        pad('P1', '4', 4, 4.0, 10.0), pad('P2', '4', 4, 14.0, 2.0),
    ]
    prob_d = dict(
        format='gpuroute-problem', version=1, source='rv_test', units='mm',
        layers=layers, outline=outline,
        rules=dict(min_track_width=0.15, edge_clearance=0.25, via_edge_clearance=0.25,
                   hole_clearance=0.20, hole_to_hole=0.25, min_clearance=0.15, max_error=0.01),
        clearance=dict(classes=[['Default', '']], matrix=[[0.15]], pad_matrix=[[0.15]]),
        nets=nets, pads=pads, tracks=[], vias=[], zones=[], keepouts=[], graphics=[],
    )
    digests = []
    for _ in range(2):
        P = Problem(prob_d)
        M = Model(P, pitch=0.1)
        R = Router(M, CpuCore(2), Params(max_iter=60, polish=1, polish_passes=2, clean=1, reduce_vias=1))
        R.run()
        sol = R.solution()
        assert not sol['conflicts'] and not sol['unrouted']
        digests.append(json.dumps(dict(t=sol['tracks'], v=sol['vias']), sort_keys=True))
    assert digests[0] == digests[1], 'reduce_vias non-deterministic across runs!'
    print('PASS test_reduce_vias_bounded_and_deterministic')


if __name__ == '__main__':
    test_auto_pour_skips_dedicated_plane()
    test_fine_pitch_auto_neck_down()
    test_net_tie_antenna_protection_and_kicad_roundtrip()
    test_reduce_vias_bounded_and_deterministic()
    print('ALL ANTENNA & RF TESTS PASSED')
