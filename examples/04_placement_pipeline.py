#!/usr/bin/env python3
"""Example 04: End-to-End Placement -> Fanout -> Autorouting Pipeline.

Starts with a deliberately poorly placed board (distant decoupling capacitors,
overlapping passives, long signal paths) and runs the full automated layout stack:
  1. `gpuroute.placecheck` (before) — detects placement/DFA/decoupling issues
  2. `gpuroute.placer` — optimizes component locations for HPWL, congestion, and DFM
  3. `gpuroute.placecheck` (after) — verifies 0 FAILs
  4. `gpuroute.fanout` — adds plane/escape vias automatically
  5. `gpuroute.route` — routes the placed board and renders before/after PNGs

Usage:
    python3 examples/04_placement_pipeline.py --backend cpu
"""
import argparse
import copy
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gpuroute import Model, Params, Problem, Router, fanout, placecheck, placer, rules, signoff
from gpuroute.devices import detect_backend
from gpuroute.render import render, write_png


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def build_scattered_board():
    """Create a 42 x 28 mm 4-layer board with locked QFN + connectors and poorly placed passives."""
    w, h = 42.0, 28.0
    nets = [dict(id=0, name='', netclass='Default'), dict(id=1, name='/GND', netclass='Default')]
    netid = {'': 0, '/GND': 1}
    pads, footprints = [], []

    def net(name):
        if name not in netid:
            netid[name] = len(nets)
            nets.append(dict(id=len(nets), name=name, netclass='Default'))
        return netid[name]

    def add_pad(ref, num, nname, x, y, pw, ph, shape='rect', layer='F.Cu'):
        nid = net(nname)
        s = dict(pts=_rect(round(x - pw / 2, 6), round(y - ph / 2, 6),
                           round(x + pw / 2, 6), round(y + ph / 2, 6)), r=0.0)
        pads.append(dict(
            ref=ref, num=str(num), net=nid, pos=[round(x, 6), round(y, 6)],
            layers=[layer], shape=s, shapes=None, hole=None, plated=False,
            zone_conn=-1, spoke_angle=0.0, kind='smd', local_clearance=0.0,
            mask_margin=0.05, fp_value='',
        ))

    def add_fp(ref, lib, x, y, fw, fh, side='F', locked=False, value=''):
        footprints.append(dict(
            ref=ref, value=value, lib=lib, pos=[x, y], rot=0.0, side=side,
            locked=locked, smd=True, tht=False, board_only=False, no_pos=False, no_bom=False,
            courtyard=[dict(outer=_rect(x - fw / 2, y - fh / 2, x + fw / 2, y + fh / 2), holes=[])],
            bbox=[x - fw / 2, y - fh / 2, x + fw / 2, y + fh / 2],
            n_pads=0, n_pth=0, n_npth=0, models=[],
        ))

    def add_chip(ref, x, y, n1, n2, value='', locked=False):
        add_pad(ref, 1, n1, x - 0.5, y, 0.5, 0.6)
        add_pad(ref, 2, n2, x + 0.5, y, 0.5, 0.6)
        lib = 'Capacitor_SMD:C_0402_1005Metric' if ref.startswith('C') else 'Resistor_SMD:R_0402_1005Metric'
        add_fp(ref, lib, x, y, 1.86, 0.96, locked=locked, value=value)

    # Locked QFN-16 IC at (16, 14) with 2 power pins and 4 series-resistor signal pins
    cx, cy, half, pitch = 16.0, 14.0, 2.2, 0.65
    pin_nets = [
        '/+3V3', '/SIG0', '/SIG1', '/GND',
        '/SIG2', '/SIG3', '/+3V3', '/GND',
        '/AUX0', '/AUX1', '/AUX2', '/GND',
        '/AUX3', '/AUX4', '/AUX5', '/GND',
    ]
    num = 1
    for side in range(4):
        for k in range(4):
            t = (k - 1.5) * pitch
            if side == 0:
                x, y, pw, ph = cx - half + 0.4, cy + t, 0.8, 0.3
            elif side == 1:
                x, y, pw, ph = cx + t, cy + half - 0.4, 0.3, 0.8
            elif side == 2:
                x, y, pw, ph = cx + half - 0.4, cy - t, 0.8, 0.3
            else:
                x, y, pw, ph = cx - t, cy - half + 0.4, 0.3, 0.8
            add_pad('U1', num, pin_nets[num - 1], x, y, pw, ph)
            num += 1
    add_pad('U1', 17, '/GND', cx, cy, 2.0, 2.0)
    add_fp('U1', 'Package_DFN_QFN:QFN-16-1EP_4x4mm', cx, cy, 5.4, 5.4, locked=True, value='MCU')

    # Locked connector J1 on left edge (receives series-terminated SIG0..3 + power)
    for k, nm in enumerate(['/+3V3', '/OUT0', '/OUT1', '/OUT2', '/OUT3', '/GND']):
        add_pad('J1', k + 1, nm, 4.5, 9.0 + k * 2.0, 1.4, 0.9)
    add_fp('J1', 'Connector_PinHeader_2.00mm:PinHeader_1x06', 4.5, 14.0, 2.6, 12.6, locked=True)

    # Locked connector J2 on right edge (receives AUX0..5)
    for k, nm in enumerate([f'/AUX{i}' for i in range(6)]):
        add_pad('J2', k + 1, nm, 37.5, 9.0 + k * 2.0, 1.4, 0.9)
    add_fp('J2', 'Connector_PinHeader_2.00mm:PinHeader_1x06', 37.5, 14.0, 2.6, 12.6, locked=True)

    # Three locked global fiducials in non-collinear corners (satisfies PL-FID-1)
    for k, (fx, fy) in enumerate(((3.0, 3.0), (39.0, 3.0), (3.0, 25.0)), 1):
        add_fp(f'FID{k}', 'Fiducial:Fiducial_1mm_Mask2mm', fx, fy, 2.0, 2.0, locked=True)

    # Deliberately BAD initial placement for movable passives:
    # - Decoupling caps C1/C2 placed way across the board (> 15 mm from U1 power pins)
    # - Series resistors R1..R4 clustered far away and even overlapping R2/R3!
    add_chip('C1', 33.0, 5.0, '/+3V3', '/GND', value='100nF')
    add_chip('C2', 33.0, 23.0, '/+3V3', '/GND', value='100nF')
    add_chip('R1', 28.0, 6.0, '/SIG0', '/OUT0', value='33R')
    add_chip('R2', 28.5, 6.2, '/SIG1', '/OUT1', value='33R')   # overlaps R1 courtyard!
    add_chip('R3', 28.0, 22.0, '/SIG2', '/OUT2', value='33R')
    add_chip('R4', 31.0, 22.0, '/SIG3', '/OUT3', value='33R')

    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='In1.Cu', id=1, type='plane', routable=False),
        dict(name='In2.Cu', id=2, type='plane', routable=False),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    plane = [dict(outer=_rect(0.3, 0.3, w - 0.3, h - 0.3), holes=[])]
    zones = [dict(net=1, layers=[L], priority=0, clearance=0.2, min_width=0.2,
                  thermal_gap=0.25, spoke_width=0.3, thermal=True, outline=plane)
             for L in ('In1.Cu', 'In2.Cu')]
    net_list = [dict(n, cclass=0, track_width=0.15, via_diameter=0.6, via_drill=0.3,
                     clearance=0.15, matched=False) for n in nets]
    return dict(
        format='gpuroute-problem', version=1, source='example_04_placement', units='mm',
        layers=layers, outline=[dict(outer=_rect(0, 0, w, h), holes=[])],
        rules=dict(min_track_width=0.127, edge_clearance=0.3, hole_clearance=0.25,
                   hole_to_hole=0.25, min_clearance=0.15, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.15]], matrix_pad=[[0.15]], note='example'),
        netclasses=dict(Default=dict(name='Default', clearance=0.15, track_width=0.15,
                                     via_diameter=0.6, via_drill=0.3)),
        nets=net_list, pads=sorted(pads, key=lambda p: (p['ref'], p['num'], p['pos'])),
        footprints=sorted(footprints, key=lambda f: f['ref']),
        tracks=[], vias=[], zones=zones, keepouts=[], graphics=[],
    )


def make_core(backend, threads):
    be = detect_backend() if backend == 'auto' else backend
    if be == 'cpu':
        from gpuroute.core import CpuCore
        return CpuCore(threads), be
    from gpuroute.gpu import GpuCore
    return GpuCore(be), be


def main():
    ap = argparse.ArgumentParser(description='End-to-end placement, fanout, and autorouting pipeline.')
    ap.add_argument('--backend', default='auto', choices=('auto', 'cpu', 'cuda', 'hip'))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default='/tmp/gpuroute-examples/04_placement')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    t0 = time.perf_counter()
    raw = build_scattered_board()
    sidecar = {'board': {'double_sided': False, 'rails': True}}

    # 1. Placement check BEFORE optimization
    rep_before = signoff.Report()
    placecheck.check_placement(raw, rep_before, sidecar, log=lambda s: None)
    img_before, _ = render(Problem(raw), None, ppm=20)
    write_png(os.path.join(a.out, '01_before_placement.png'), img_before)

    # 2. Congestion- and DFM-aware placement
    be = detect_backend() if a.backend == 'auto' else a.backend
    pl = placer.Placer(copy.deepcopy(raw), sidecar, backend=be, log=lambda s: None)
    m_before, m_after, moves = pl.run()

    # 3. Placement check AFTER optimization
    rep_after = signoff.Report()
    placecheck.check_placement(pl.d, rep_after, sidecar, log=lambda s: None)

    # 4. Automatic plane/escape fanout on the placed board
    fo = fanout.Fanout(copy.deepcopy(pl.d), rules.load('fanout'), fab='jlc_std', log=lambda s: None)
    fo.run()
    fanned = fo.apply()

    # 5. Autoroute the placed + fanned-out board
    prob = Problem(fanned)
    model = Model(prob, pitch=0.10)
    core, be = make_core(be, a.threads)
    router = Router(model, core, Params(max_iter=120, pref='h,v', polish=1, polish_passes=2, clean=1))
    ok = router.run()
    sol = router.solution()
    dt = time.perf_counter() - t0

    total_len = sum(math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1]) for t in sol['tracks'])
    img_after, _ = render(prob, sol, ppm=20)
    after_png = os.path.join(a.out, '02_after_placed_routed.png')
    write_png(after_png, img_after)

    print(f'Example 04 (Placement -> Fanout -> Route, backend={be}): {dt:.2f} s')
    print(f'  placecheck before: {rep_before.summary()}')
    print(f'  placecheck after : {rep_after.summary()}')
    print(f'  HPWL (mm)        : {m_before["hpwl"]:.2f} -> {m_after["hpwl"]:.2f} ({len(moves)} parts moved)')
    print(f'  routed ok        : {ok} ({len(sol["tracks"])} tracks, {total_len:.1f} mm, {len(sol["vias"])} vias)')
    print(f'  preview PNGs     : {os.path.join(a.out, "01_before_placement.png")}, {after_png}')

    if rep_after.summary().get('FAIL', 0) > 0 or not ok or sol['unrouted'] or sol['conflicts']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
