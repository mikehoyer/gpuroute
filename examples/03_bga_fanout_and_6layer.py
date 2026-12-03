#!/usr/bin/env python3
"""Example 03: 6-Layer 0.5 mm BGA Via-in-Pad Fanout & Multi-Layer Autorouting.

Demonstrates:
  1. Constructing a 6-layer HDI stackup (4 routable signal layers: F.Cu, In2.Cu,
     In3.Cu, B.Cu; plus 2 GND planes on In1.Cu and In4.Cu).
  2. Running rules-driven BGA via-in-pad fanout (`gpuroute.fanout`, `jlc_vip` fab profile)
     on a 0.5 mm-pitch 6x6 BGA package.
  3. Autorouting all escaped signal nets across all 4 signal layers and rendering a PNG.

Usage:
    python3 examples/03_bga_fanout_and_6layer.py --backend cpu
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gpuroute import Model, Params, Problem, Router, fanout, rules
from gpuroute.devices import detect_backend
from gpuroute.render import render, write_png


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def build_6layer_bga_board():
    """Create a 32 x 28 mm 6-layer board with a 6x6 0.5 mm BGA and perimeter receiver pads."""
    w, h = 32.0, 28.0
    cx, cy = w / 2.0, h / 2.0
    nets = [dict(id=0, name='', netclass='Default'), dict(id=1, name='/GND', netclass='Default')]
    netid = {'': 0, '/GND': 1}
    pads = []

    def net(name):
        if name not in netid:
            netid[name] = len(nets)
            nets.append(dict(id=len(nets), name=name, netclass='Default'))
        return netid[name]

    def add_pad(ref, num, nname, x, y, pw, ph, shape='rect', layer='F.Cu'):
        nid = net(nname)
        if shape == 'circle':
            s = dict(pts=[[round(x, 6), round(y, 6)]], r=round(pw / 2, 6))
        else:
            s = dict(pts=_rect(round(x - pw / 2, 6), round(y - ph / 2, 6),
                               round(x + pw / 2, 6), round(y + ph / 2, 6)), r=0.0)
        pads.append(dict(
            ref=ref, num=str(num), net=nid, pos=[round(x, 6), round(y, 6)],
            layers=[layer], shape=s, shapes=None, hole=None, plated=False,
            zone_conn=-1, spoke_angle=0.0, kind='smd', local_clearance=0.0,
            mask_margin=0.04, fp_value='',
        ))

    # 6x6 BGA at 0.5 mm pitch, 0.25 mm NSMD circular lands
    n, pitch, land = 6, 0.50, 0.25
    sigs = []
    for row in range(n):
        for col in range(n):
            x = cx + (col - (n - 1) / 2.0) * pitch
            y = cy + (row - (n - 1) / 2.0) * pitch
            is_center = abs(col - (n - 1) / 2.0) < 1.0 and abs(row - (n - 1) / 2.0) < 1.0
            is_gnd = is_center or ((row * n + col) % 5 == 0)
            nm = '/GND' if is_gnd else f'/B{row}_{col}'
            add_pad('U1', f'{chr(65 + row)}{col + 1}', nm, x, y, land, land, shape='circle')
            if nm != '/GND':
                sigs.append((math.atan2(y - cy, x - cx), nm))

    # Destination pads arranged in angular order around the BGA
    sigs.sort()
    for k, (_, nm) in enumerate(sigs):
        ang = -math.pi + 2.0 * math.pi * (k + 0.5) / len(sigs)
        add_pad('RX', k + 1, nm, cx + 10.5 * math.cos(ang), cy + 10.0 * math.sin(ang), 0.55, 0.55)

    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='In1.Cu', id=1, type='plane', routable=False),
        dict(name='In2.Cu', id=2, type='signal', routable=True),
        dict(name='In3.Cu', id=3, type='signal', routable=True),
        dict(name='In4.Cu', id=4, type='plane', routable=False),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    plane_poly = [dict(outer=_rect(0.3, 0.3, w - 0.3, h - 0.3), holes=[])]
    zones = [
        dict(net=1, layers=[L], priority=0, clearance=0.15, min_width=0.15,
             thermal_gap=0.2, spoke_width=0.25, thermal=True, outline=plane_poly)
        for L in ('In1.Cu', 'In4.Cu')
    ]
    # 3 mil / 3 mil HDI rules matching jlc_vip
    net_list = [dict(n, cclass=0, track_width=0.09, via_diameter=0.25, via_drill=0.15,
                     clearance=0.09, matched=False) for n in nets]
    return dict(
        format='gpuroute-problem', version=1, source='example_03_6layer_bga05', units='mm',
        layers=layers, outline=[dict(outer=_rect(0, 0, w, h), holes=[])],
        rules=dict(min_track_width=0.09, edge_clearance=0.3, hole_clearance=0.15,
                   hole_to_hole=0.15, min_clearance=0.09, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.09]], matrix_pad=[[0.09]], note='hdi'),
        netclasses=dict(Default=dict(name='Default', clearance=0.09, track_width=0.09,
                                     via_diameter=0.25, via_drill=0.15)),
        nets=net_list, pads=sorted(pads, key=lambda p: (p['ref'], p['num'], p['pos'])),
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
    ap = argparse.ArgumentParser(description='6-layer 0.5 mm BGA VIP fanout and autorouting example.')
    ap.add_argument('--backend', default='auto', choices=('auto', 'cpu', 'cuda', 'hip'))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default='/tmp/gpuroute-examples/03_bga_6layer')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    t0 = time.perf_counter()
    raw = build_6layer_bga_board()

    # Step 1: Rules-driven via-in-pad BGA fanout (jlc_vip capability profile)
    fo = fanout.Fanout(copy.deepcopy(raw), rules.load('fanout'), fab='jlc_vip',
                       signals='plane', log=lambda s: print('  [fanout]', s))
    fo.run(['U1'])
    fanned = fo.apply()

    # Step 2: Autoroute across all 4 signal layers (F.Cu, In2.Cu, In3.Cu, B.Cu)
    prob = Problem(fanned)
    model = Model(prob, pitch=0.05)
    core, be = make_core(a.backend, a.threads)
    params = Params(
        max_iter=120,
        pref='h,v,h,v',
        wrong_way=1.25,
        diag_cost=1.5,
        via_cost=2.0,
        polish=1,
        polish_passes=1,
        clean=1,
    )
    router = Router(model, core, params)
    ok = router.run()
    sol = router.solution()
    dt = time.perf_counter() - t0

    by_layer = Counter(t['layer'] for t in sol['tracks'])
    with open(os.path.join(a.out, 'problem_fanned.json'), 'w') as f:
        json.dump(fanned, f)
    with open(os.path.join(a.out, 'solution.json'), 'w') as f:
        json.dump(sol, f)
    img, _ = render(prob, sol, ppm=24)
    png_path = os.path.join(a.out, 'bga05_6layer.png')
    write_png(png_path, img)

    print(f'Example 03 (6-layer 0.5 mm BGA VIP, backend={be}): {dt:.2f} s')
    print(f'  fanout vias     : {len(fo.vias)} (tracks: {len(fo.tracks)})')
    print(f'  routed ok       : {ok} ({len(sol["tracks"])} tracks, {len(sol["vias"])} vias)')
    print(f'  tracks by layer : {dict(sorted(by_layer.items()))}')
    print(f'  unrouted/confl. : {len(sol["unrouted"])} unrouted islands, {len(sol["conflicts"])} conflicts')
    print(f'  preview PNG     : {png_path}')

    if not ok or sol['unrouted'] or sol['conflicts']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
