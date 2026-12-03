#!/usr/bin/env python3
"""Example 05: Physics-Aware Routing & Sign-Off (Controlled Impedance, 3 A Buck, Thermal/IR).

Demonstrates:
  1. Solving 50-ohm microstrip trace width with the 2-D Laplace solver (`gpuroute.fieldsolve`,
     when `scipy` is installed).
  2. Merging a physics sidecar (3 A power rail with IR source/sink, fast clock net,
     and 0.8 W power IC thermal dissipation) into a 4-layer board via `physics.merge` + `physics.prepare`.
  3. Autorouting with ampacity-sized traces, expanding high-current vias into 2x2 via arrays
     (`physroute.expand_via_arrays`), and inserting GND return vias near signal transitions
     (`physroute.add_return_vias`).
  4. Running `gpuroute.signoff` (current / IR drop, SI, 3-D thermal, DFM) and saving a Markdown report.

Usage:
    python3 examples/05_physics_signoff.py --backend cpu
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gpuroute import Model, Params, Problem, Router, physics, physroute, signoff
from gpuroute.devices import detect_backend
from gpuroute.render import render, write_png


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def build_buck_board():
    """Create a 36 x 24 mm 4-layer high-current buck + signal board."""
    w, h = 36.0, 24.0
    nets = [dict(id=0, name='', netclass='Default'), dict(id=1, name='/GND', netclass='Default')]
    netid = {'': 0, '/GND': 1}
    pads = []

    def net(name):
        if name not in netid:
            netid[name] = len(nets)
            nets.append(dict(id=len(nets), name=name, netclass='Default'))
        return netid[name]

    def add_pad(ref, num, nname, x, y, pw, ph, layer='F.Cu'):
        nid = net(nname)
        s = dict(pts=_rect(round(x - pw / 2, 6), round(y - ph / 2, 6),
                           round(x + pw / 2, 6), round(y + ph / 2, 6)), r=0.0)
        pads.append(dict(
            ref=ref, num=str(num), net=nid, pos=[round(x, 6), round(y, 6)],
            layers=[layer], shape=s, shapes=None, hole=None, plated=False,
            zone_conn=-1, spoke_angle=0.0, kind='smd', local_clearance=0.0,
            mask_margin=0.05, fp_value='',
        ))

    # J1: 12 V input connector (F.Cu)
    add_pad('J1', 1, '/VIN', 4.0, 9.0, 2.0, 2.2, layer='F.Cu')
    add_pad('J1', 2, '/GND', 4.0, 14.0, 2.0, 2.2, layer='F.Cu')

    # U1: Synchronous buck regulator (0.8 W dissipation, exposed thermal pad pin 5)
    add_pad('U1', 1, '/VIN', 10.5, 9.0, 1.2, 1.4, layer='F.Cu')
    add_pad('U1', 2, '/SW', 14.5, 9.0, 1.2, 1.4, layer='F.Cu')
    add_pad('U1', 3, '/FB', 14.5, 13.5, 0.8, 1.0, layer='F.Cu')
    add_pad('U1', 4, '/CLK', 10.5, 13.5, 0.8, 1.0, layer='F.Cu')
    add_pad('U1', 5, '/GND', 12.5, 11.25, 2.6, 2.6, layer='F.Cu')

    # L1: Power inductor between /SW and /+5V_OUT
    add_pad('L1', 1, '/SW', 19.0, 9.0, 2.2, 2.2, layer='F.Cu')
    add_pad('L1', 2, '/+5V_OUT', 23.5, 9.0, 2.2, 2.2, layer='F.Cu')

    # C1 / C2: Input and output bulk capacitors
    add_pad('C1', 1, '/VIN', 8.0, 6.0, 1.2, 1.2, layer='F.Cu')
    add_pad('C1', 2, '/GND', 8.0, 14.0, 1.2, 1.2, layer='F.Cu')
    add_pad('C2', 1, '/+5V_OUT', 26.5, 12.5, 1.4, 1.4, layer='F.Cu')
    add_pad('C2', 2, '/GND', 26.5, 16.5, 1.4, 1.4, layer='F.Cu')

    # J2: 5 V / 3 A load connector on B.Cu (forces high-current layer transition -> 2x2 via array!)
    add_pad('J2', 1, '/+5V_OUT', 32.0, 9.0, 2.2, 2.2, layer='B.Cu')
    add_pad('J2', 2, '/GND', 32.0, 14.0, 2.2, 2.2, layer='B.Cu')

    # J3: Feedback & fast clock load on B.Cu (forces signal transition -> GND return via!)
    add_pad('J3', 1, '/FB', 20.0, 19.0, 0.9, 0.9, layer='F.Cu')
    add_pad('J3', 2, '/CLK', 16.0, 19.5, 0.9, 0.9, layer='B.Cu')

    # 2x2 thermal vias inside U1's exposed GND pad (conducts 0.8 W into In1/In2 GND planes)
    thermal_vias = [
        dict(net=1, pos=[round(12.5 + dx, 4), round(11.25 + dy, 4)], diameter=0.6, drill=0.3,
             layers=['F.Cu', 'B.Cu'])
        for dx in (-0.6, 0.6) for dy in (-0.6, 0.6)
    ]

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
    net_list = [dict(n, cclass=0, track_width=0.20, via_diameter=0.6, via_drill=0.3,
                     clearance=0.18, matched=False) for n in nets]
    return dict(
        format='gpuroute-problem', version=1, source='example_05_physics_buck', units='mm',
        layers=layers, outline=[dict(outer=_rect(0, 0, w, h), holes=[])],
        rules=dict(min_track_width=0.15, edge_clearance=0.3, hole_clearance=0.25,
                   hole_to_hole=0.25, min_clearance=0.18, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.18]], matrix_pad=[[0.18]], note='example'),
        netclasses=dict(Default=dict(name='Default', clearance=0.18, track_width=0.20,
                                     via_diameter=0.6, via_drill=0.3)),
        nets=net_list, pads=sorted(pads, key=lambda p: (p['ref'], p['num'], p['pos'])),
        tracks=[], vias=thermal_vias, zones=zones, keepouts=[], graphics=[],
    )


def make_core(backend, threads):
    be = detect_backend() if backend == 'auto' else backend
    if be == 'cpu':
        from gpuroute.core import CpuCore
        return CpuCore(threads), be
    from gpuroute.gpu import GpuCore
    return GpuCore(be), be


def main():
    ap = argparse.ArgumentParser(description='Physics-aware buck routing and sign-off example.')
    ap.add_argument('--backend', default='auto', choices=('auto', 'cpu', 'cuda', 'hip'))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default='/tmp/gpuroute-examples/05_physics')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Optional 2-D Laplace controlled-impedance demo (requires scipy)
    try:
        from gpuroute import fieldsolve
        w50 = fieldsolve.width_for(50.0, H=0.21, t=0.035, er=4.6)
        z_chk = fieldsolve.impedance(H=0.21, t=0.035, w=w50, er=4.6)
        print(f'2-D Laplace 50-ohm microstrip (H=0.21 mm, 1 oz Cu, er=4.6): w={w50:.3f} mm -> Z0={z_chk["z0"]:.2f} ohm')
    except ImportError:
        print('note: scipy not installed; skipping 2-D Laplace fieldsolve demo')

    # 2. Build board and attach physics sidecar
    prob_d = build_buck_board()
    sidecar = {
        'defaults': {'ambient_c': 40.0, 'max_dt_c': 15.0, 'current_derate': 1.2},
        'nets': {
            '/VIN': {'kind': 'power', 'current_a': 1.5, 'voltage_v': 12.0},
            '/SW': {'kind': 'switch', 'current_a': 3.0, 'voltage_v': 12.0},
            '/+5V_OUT': {
                'kind': 'power', 'current_a': 3.0, 'voltage_v': 5.0,
                'ir': {'source': ['L1.2'], 'sinks': {'J2.1': 3.0}},
            },
            '/CLK': {'kind': 'fast', 'rise_ns': 2.0},
        },
        'parts': {
            'U1': {'power_w': 0.8, 'ep': '5', 'tj_max_c': 125.0},
        },
    }
    prob_d['physics'] = physics.merge(prob_d, sidecar)
    physics.prepare(prob_d, log=lambda s: None)

    # 3. Route with ampacity-derived trace widths
    prob = Problem(prob_d)
    model = Model(prob, pitch=0.10)
    core, be = make_core(a.backend, a.threads)
    router = Router(model, core, Params(max_iter=120, pref='h,v', polish=1, polish_passes=2, clean=1))
    ok = router.run()
    sol = router.solution()

    # 4. Post-route physics passes: high-current via arrays + GND return vias
    va = physroute.expand_via_arrays(prob_d, sol, log=lambda s: None)
    cv = physroute.add_current_vias(prob_d, sol, log=lambda s: None)
    rv = physroute.add_return_vias(prob_d, sol, log=lambda s: None)

    # 5. Full electrical, thermal, and DFM sign-off
    _, rep, times = signoff.run(prob_d, sol, ('current', 'si', 'thermal', 'dfm'),
                                backend=be, ir_pitch=0.10, th_pitch=0.40, log=lambda s: None)
    md = rep.markdown('Example 05: 4-Layer 3 A Buck Physics Sign-Off', [f'Backend: {be}', f'Times (s): {times}'])
    md_path = os.path.join(a.out, 'signoff_report.md')
    with open(md_path, 'w') as f:
        f.write(md)

    img, _ = render(prob, sol, ppm=20)
    png_path = os.path.join(a.out, 'buck_physics.png')
    write_png(png_path, img)
    dt = time.perf_counter() - t0

    print(f'Example 05 (4-layer 3 A buck + physics sign-off, backend={be}): {dt:.2f} s')
    print(f'  routed ok       : {ok} ({len(sol["tracks"])} tracks, {len(sol["vias"])} vias)')
    print(f'  via arrays      : expanded={va["expanded"]}, extra_current_vias={cv["added"]}')
    print(f'  GND return vias : added={rv["added"]} / needed={rv["needed"]}')
    print(f'  signoff summary : {rep.summary()}')
    print(f'  report / PNG    : {md_path}, {png_path}')

    if not ok or sol['unrouted'] or sol['conflicts']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
