#!/usr/bin/env python3
"""Example 06: 12-Layer HDI Stackup with Blind, Buried, and Laser Microvias.

Demonstrates:
  1. Constructing a 12-layer HDI stackup (6 routable signal layers: F.Cu, In2.Cu,
     In4.Cu, In6.Cu, In8.Cu, B.Cu; 6 reference/power planes: In1/In3/In7/In10 GND,
     In5 +3V3, In9 +1V8).
  2. Declaring explicit `via_types`: laser microvias (F.Cu->In1.Cu, F.Cu->In2.Cu,
     In10.Cu->B.Cu, allow_in_pad=True), buried core vias (In2.Cu->In8.Cu), and
     mechanical through vias (F.Cu->B.Cu).
  3. Running HDI via-in-pad BGA fanout (`gpuroute.fanout`), multi-layer routing
     across all 6 signal layers (`gpuroute.Router`), DFM sign-off (including
     per-span drill clearances and microvia aspect ratio), and PNG rendering.

Usage:
    python3 examples/06_hdi_12layer_microvias.py --backend cpu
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

from gpuroute import Model, Params, Problem, Router, fanout, rules, signoff
from gpuroute.devices import detect_backend
from gpuroute.render import render, write_png


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def build_12layer_hdi_board():
    """Create a 36 x 30 mm 12-layer HDI board with a 0.5 mm 6x6 BGA and top/bottom receivers."""
    w, h = 36.0, 30.0
    cx, cy = w / 2.0, h / 2.0
    nets = [
        dict(id=0, name='', netclass='Default'),
        dict(id=1, name='/GND', netclass='Default'),
        dict(id=2, name='/+3V3', netclass='Default'),
        dict(id=3, name='/+1V8', netclass='Default'),
    ]
    netid = {n['name']: n['id'] for n in nets}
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

    # 6x6 0.65 mm BGA with center GND balls and 28 escaped signal nets
    n, pitch, land = 6, 0.65, 0.32
    sigs = []
    for row in range(n):
        for col in range(n):
            x = cx + (col - (n - 1) / 2.0) * pitch
            y = cy + (row - (n - 1) / 2.0) * pitch
            is_center = abs(col - (n - 1) / 2.0) < 1.0 and abs(row - (n - 1) / 2.0) < 1.0
            if is_center or (row * n + col) % 6 == 0:
                nm = '/GND'
            else:
                nm = f'/HDI_{row}_{col}'
            add_pad('U1', f'{chr(65 + row)}{col + 1}', nm, x, y, land, land, shape='circle')
            if nm.startswith('/HDI_'):
                sigs.append((math.atan2(y - cy, x - cx), nm))

    # Perimeter destination pads split between F.Cu and B.Cu to exercise top/bottom/buried spans
    sigs.sort()
    for k, (_, nm) in enumerate(sigs):
        ang = -math.pi + 2.0 * math.pi * (k + 0.5) / len(sigs)
        lay = 'B.Cu' if k % 3 == 0 else 'F.Cu'
        add_pad('RX', k + 1, nm, cx + 12.5 * math.cos(ang), cy + 10.5 * math.sin(ang), 0.6, 0.6, layer=lay)

    # Bottom-side decoupling GND/3V3 pads (use bottom microvia to In10.Cu / buried via)
    add_pad('C1', 1, '/GND', cx - 4.0, cy + 6.0, 0.65, 0.65, layer='B.Cu')
    add_pad('C1', 2, '/+3V3', cx - 2.2, cy + 6.0, 0.65, 0.65, layer='B.Cu')

    layers = [
        dict(name='F.Cu',    id=0,  type='signal', routable=True),
        dict(name='In1.Cu',  id=1,  type='plane',  routable=False),  # GND
        dict(name='In2.Cu',  id=2,  type='signal', routable=True),
        dict(name='In3.Cu',  id=3,  type='plane',  routable=False),  # GND
        dict(name='In4.Cu',  id=4,  type='signal', routable=True),
        dict(name='In5.Cu',  id=5,  type='plane',  routable=False),  # +3V3
        dict(name='In6.Cu',  id=6,  type='signal', routable=True),
        dict(name='In7.Cu',  id=7,  type='plane',  routable=False),  # GND
        dict(name='In8.Cu',  id=8,  type='signal', routable=True),
        dict(name='In9.Cu',  id=9,  type='plane',  routable=False),  # +1V8
        dict(name='In10.Cu', id=10, type='plane',  routable=False),  # GND
        dict(name='B.Cu',    id=31, type='signal', routable=True),
    ]
    plane_poly = [dict(outer=_rect(0.3, 0.3, w - 0.3, h - 0.3), holes=[])]
    zones = []
    for lname, nid in (('In1.Cu', 1), ('In3.Cu', 1), ('In5.Cu', 2),
                       ('In7.Cu', 1), ('In9.Cu', 3), ('In10.Cu', 1)):
        zones.append(dict(net=nid, layers=[lname], priority=0, clearance=0.15, min_width=0.15,
                          thermal_gap=0.2, spoke_width=0.25, thermal=True, outline=plane_poly))

    via_types = [
        dict(name='through',     kind='through',  span=['F.Cu', 'B.Cu'],    diameter=0.60, drill=0.30, cost=1.15, allow_in_pad=False),
        dict(name='u_gnd_top',   kind='microvia', span=['F.Cu', 'In1.Cu'],  diameter=0.24, drill=0.10, cost=0.80, allow_in_pad=True),
        dict(name='u_sig_top',   kind='microvia', span=['F.Cu', 'In2.Cu'],  diameter=0.24, drill=0.10, cost=0.85, allow_in_pad=True),
        dict(name='u_bot',       kind='microvia', span=['In10.Cu', 'B.Cu'], diameter=0.24, drill=0.10, cost=0.80, allow_in_pad=True),
        dict(name='buried_core', kind='buried',   span=['In2.Cu', 'In8.Cu'], diameter=0.50, drill=0.20, cost=0.95, allow_in_pad=False),
    ]

    net_list = [dict(n, cclass=0, track_width=0.15, via_diameter=0.60, via_drill=0.30,
                     clearance=0.15, matched=False) for n in nets]
    return dict(
        format='gpuroute-problem', version=1, source='example_06_hdi_12layer', units='mm',
        layers=layers, outline=[dict(outer=_rect(0, 0, w, h), holes=[])],
        via_types=via_types,
        rules=dict(min_track_width=0.127, edge_clearance=0.3, hole_clearance=0.25,
                   hole_to_hole=0.25, min_clearance=0.15, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.15]], matrix_pad=[[0.15]], note='hdi12'),
        netclasses=dict(Default=dict(name='Default', clearance=0.15, track_width=0.15,
                                     via_diameter=0.60, via_drill=0.30)),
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--backend', default='auto', choices=('auto', 'cpu', 'hip', 'cuda'))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default='/tmp/gpuroute-examples/06_hdi_12layer')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    d = build_12layer_hdi_board()
    with open(os.path.join(args.out, 'problem.json'), 'w') as f:
        json.dump(d, f)

    # Step 1: HDI via-in-pad BGA fanout (emits microvia spans automatically)
    t0 = time.perf_counter()
    fo = fanout.Fanout(copy.deepcopy(d), rules.load('fanout'), fab='jlc_vip',
                       signals='plane', log=lambda s: print('  [fanout]', s))
    fo.run(['U1'])
    fanout_sol = fo.solution()
    d_fo = fo.apply()
    print(f'HDI fanout (jlc_vip): {len(fanout_sol["vias"])} microvias, '
          f'{len(fanout_sol["tracks"])} escape stubs ({time.perf_counter() - t0:.2f} s)')

    # Step 2: 12-layer HDI autorouting
    core, be = make_core(args.backend, args.threads)
    print(f'Backend: {be}')
    P = Problem(d_fo)
    M = Model(P, pitch=0.10, skip_nets=set())
    params = Params(
        max_iter=80, polish=1, polish_passes=1, clean=1,
        pref='h,v,h,v,h,v', microvia_cost=0.80, buried_via_cost=0.95,
    )
    R = Router(M, core, params)
    R.run()
    sol = R.solution()
    combined = dict(sol, tracks=fanout_sol['tracks'] + sol['tracks'],
                    vias=fanout_sol['vias'] + sol['vias'])

    sol_path = os.path.join(args.out, 'solution.json')
    with open(sol_path, 'w') as f:
        json.dump(combined, f, indent=1)

    # Step 3: DFM sign-off (verifies microvia aspect ratios and per-span drill clearances)
    _, rep, _ = signoff.run(d, combined, ('dfm',), backend='cpu', log=lambda *a: None)
    fails = [r for r in rep.rows if r['status'] == 'FAIL']

    by_layer = Counter(t['layer'] for t in combined['tracks'])
    by_vtype = Counter(v.get('via_type', 'through') for v in combined['vias'])
    print(f'\nRouted 12-layer HDI board ({len(P.layers)} layers, {len(P.routable)} signal):')
    print(f'  Tracks:     {len(combined["tracks"])} segments across {dict(sorted(by_layer.items()))}')
    print(f'  Vias:       {len(combined["vias"])} total by type {dict(sorted(by_vtype.items()))}')
    print(f'  Unrouted:   {len(sol["unrouted"])}, conflicts: {len(sol["conflicts"])}')
    print(f'  DFM signoff: {len(fails)} FAIL(s), {len(rep.rows)} check(s)')

    png_path = os.path.join(args.out, 'hdi_12layer.png')
    img, _ = render(Problem(d), combined, ppm=24)
    write_png(png_path, img)
    print(f'  Preview:    {png_path}')

    assert not sol['unrouted'], f'unrouted islands remain: {sol["unrouted"]}'
    assert not sol['conflicts'], f'conflicts remain: {sol["conflicts"]}'
    assert len(fails) == 0, f'DFM sign-off failures: {fails}'


if __name__ == '__main__':
    main()
