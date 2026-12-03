#!/usr/bin/env python3
"""Example 07: Coupled Differential-Pair Routing & Serpentine Length Tuning.

Demonstrates:
  1. Routing coupled 90 Ohm USB (/USB_D+ / /USB_D-) and 100 Ohm LVDS
     (/LVDS_P / /LVDS_N, with layer change + symmetric via pairs) differential pairs
     with constant intra-pair spacing and 45-degree mitered corners.
  2. Matching a 4-bit parallel data bus (/D0..D3) from 12.0 mm raw skew down to
     < 0.1 mm via 45-degree chamfered trombone/serpentine meanders.
  3. Adding GND stitching return vias next to signal layer transitions
     (`physroute.add_return_vias`) and running full SI + DFM `signoff`.

Usage:
    python3 examples/07_diffpair_and_length_tuning.py --backend cpu
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gpuroute import Model, Params, Problem, Router, physroute, signoff
from gpuroute.devices import detect_backend
from gpuroute.length_tune import net_total_length
from gpuroute.render import render, write_png


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def build_highspeed_board():
    """Create a 50 x 34 mm 4-layer board with 2 diff pairs + 4-bit length-matched bus."""
    w, h = 50.0, 34.0
    nets = [
        dict(id=0, name='', netclass='Default'),
        dict(id=1, name='/GND', netclass='Default'),
        dict(id=2, name='/+3V3', netclass='Default'),
        dict(id=3, name='/USB_D+', netclass='Diff90'),
        dict(id=4, name='/USB_D-', netclass='Diff90'),
        dict(id=5, name='/LVDS_P', netclass='Diff100'),
        dict(id=6, name='/LVDS_N', netclass='Diff100'),
        dict(id=7, name='/D0', netclass='Default'),
        dict(id=8, name='/D1', netclass='Default'),
        dict(id=9, name='/D2', netclass='Default'),
        dict(id=10, name='/D3', netclass='Default'),
    ]
    netid = {n['name']: n['id'] for n in nets}
    pads = []

    def add_pad(ref, num, nname, x, y, pw=0.6, ph=0.6, layer='F.Cu'):
        pads.append(dict(
            ref=ref, num=str(num), net=netid[nname], pos=[round(x, 6), round(y, 6)],
            layers=[layer],
            shape=dict(pts=_rect(round(x - pw / 2, 6), round(y - ph / 2, 6),
                                 round(x + pw / 2, 6), round(y + ph / 2, 6)), r=0.0),
            shapes=None, hole=None, plated=False, zone_conn=-1, spoke_angle=0.0,
            kind='smd', local_clearance=0.0, mask_margin=0.04, fp_value='',
        ))

    # 90 Ohm USB differential pair (F.Cu -> F.Cu, routed around central keepout)
    add_pad('U1', 1, '/USB_D+', 4.0, 6.0)
    add_pad('U1', 2, '/USB_D-', 4.0, 7.2)
    add_pad('J1', 1, '/USB_D+', 46.0, 6.0)
    add_pad('J1', 2, '/USB_D-', 46.0, 7.2)

    # 100 Ohm LVDS differential pair (F.Cu -> B.Cu with symmetric via pair)
    add_pad('U1', 3, '/LVDS_P', 4.0, 12.0, layer='F.Cu')
    add_pad('U1', 4, '/LVDS_N', 4.0, 13.2, layer='F.Cu')
    add_pad('J2', 1, '/LVDS_P', 46.0, 12.0, layer='B.Cu')
    add_pad('J2', 2, '/LVDS_N', 46.0, 13.2, layer='B.Cu')

    # 4-bit parallel data bus with 12.0 mm raw length skew (staggered endpoints)
    for k, x1 in enumerate((46.0, 42.0, 38.0, 34.0)):
        y = 19.0 + k * 3.5
        add_pad('U1', 10 + k, f'/D{k}', 4.0, y)
        add_pad('U2', 10 + k, f'/D{k}', x1, y)

    # GND reference pads near LVDS driver/receiver
    add_pad('U1', 20, '/GND', 4.0, 15.0)
    add_pad('J2', 20, '/GND', 46.0, 15.0, layer='B.Cu')

    layers = [
        dict(name='F.Cu',   id=0,  type='signal', routable=True),
        dict(name='In1.Cu', id=1,  type='plane',  routable=False),
        dict(name='In2.Cu', id=2,  type='plane',  routable=False),
        dict(name='B.Cu',   id=31, type='signal', routable=True),
    ]
    plane_poly = [dict(outer=_rect(0.3, 0.3, w - 0.3, h - 0.3), holes=[])]
    zones = [
        dict(net=1, layers=['In1.Cu'], priority=0, clearance=0.15, min_width=0.15,
             thermal_gap=0.2, spoke_width=0.25, thermal=True, outline=plane_poly),
        dict(net=2, layers=['In2.Cu'], priority=0, clearance=0.15, min_width=0.15,
             thermal_gap=0.2, spoke_width=0.25, thermal=True, outline=plane_poly),
    ]
    # Small keepout obstacle in the USB corridor to demonstrate 45-degree mitered coupled detour
    keepouts = [dict(
        name='shield_can_pin', layers=['F.Cu'], no_tracks=True, no_vias=True,
        no_pads=False, no_pour=False, outline=[dict(outer=_rect(22.0, 5.2, 26.0, 7.6), holes=[])],
    )]

    net_list = []
    for n in nets:
        is_dp = n['netclass'] in ('Diff90', 'Diff100')
        net_list.append(dict(
            n, cclass=0, track_width=0.20 if is_dp else 0.15,
            via_diameter=0.55, via_drill=0.25, clearance=0.15,
            matched=(is_dp or n['name'].startswith('/D')),
        ))

    return dict(
        format='gpuroute-problem', version=1, source='example_07_diffpair_serpentine', units='mm',
        layers=layers, outline=[dict(outer=_rect(0, 0, w, h), holes=[])],
        diff_pairs=[
            dict(name='USB_D', p='/USB_D+', n='/USB_D-', width=0.20, gap=0.15,
                 via_gap=0.25, max_skew=0.15, z0_diff=90.0),
            dict(name='LVDS',  p='/LVDS_P', n='/LVDS_N', width=0.18, gap=0.18,
                 via_gap=0.25, max_skew=0.15, z0_diff=100.0),
        ],
        length_groups=[
            dict(name='DATA_BUS', nets=['/D0', '/D1', '/D2', '/D3'], max_skew=0.15),
        ],
        rules=dict(min_track_width=0.127, edge_clearance=0.3, hole_clearance=0.20,
                   hole_to_hole=0.20, min_clearance=0.15, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.15]], matrix_pad=[[0.15]], note='hs'),
        netclasses=dict(
            Default=dict(name='Default', clearance=0.15, track_width=0.15, via_diameter=0.55, via_drill=0.25),
            Diff90=dict(name='Diff90', clearance=0.15, track_width=0.20, via_diameter=0.55, via_drill=0.25),
            Diff100=dict(name='Diff100', clearance=0.15, track_width=0.18, via_diameter=0.55, via_drill=0.25),
        ),
        nets=net_list, pads=sorted(pads, key=lambda p: (p['ref'], p['num'], p['pos'])),
        tracks=[], vias=[], zones=zones, keepouts=keepouts, graphics=[],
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
    ap.add_argument('--out', default='/tmp/gpuroute-examples/07_diffpair_serpentine')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    d = build_highspeed_board()
    with open(os.path.join(args.out, 'problem.json'), 'w') as f:
        json.dump(d, f)

    core, be = make_core(args.backend, args.threads)
    print(f'Backend: {be}')
    t0 = time.perf_counter()
    P = Problem(d)
    M = Model(P, pitch=0.10, skip_nets=set())
    params = Params(
        max_iter=80, polish=1, polish_passes=1, clean=1,
        diff_pairs=1, length_tune=1,
    )
    R = Router(M, core, params)
    R.run()
    sol = R.solution()

    # Add GND return vias adjacent to LVDS layer-change vias
    ret = physroute.add_return_vias(d, sol)
    if ret.get('added'):
        print(f'Added {ret["added"]} GND return-path stitching via(s)')

    sol_path = os.path.join(args.out, 'solution.json')
    with open(sol_path, 'w') as f:
        json.dump(sol, f, indent=1)

    # Print differential-pair & bus length summaries
    print(f'\nCompleted in {time.perf_counter() - t0:.2f} s:')
    for dp in d['diff_pairs']:
        lp = net_total_length(R, P.net_by_name[dp['p']]['id'])
        ln = net_total_length(R, P.net_by_name[dp['n']]['id'])
        print(f'  Diff pair {dp["name"]:6s} ({dp["z0_diff"]:.0f} Ohm): '
              f'P={lp:.2f} mm, N={ln:.2f} mm, skew={abs(lp - ln):.3f} mm (limit {dp["max_skew"]:.2f} mm)')
    bus_lens = [net_total_length(R, P.net_by_name[f'/D{k}']['id']) for k in range(4)]
    bus_skew = max(bus_lens) - min(bus_lens)
    print(f'  DATA_BUS lengths: {[round(x, 2) for x in bus_lens]} mm -> skew {bus_skew:.3f} mm (from 12.000 mm raw)')

    # SI + DFM sign-off
    _, rep, _ = signoff.run(d, sol, ('si', 'dfm'), backend='cpu', log=lambda *a: None)
    fails = [r for r in rep.rows if r['status'] == 'FAIL']
    print(f'  SI + DFM signoff: {len(fails)} FAIL(s), {len(rep.rows)} check(s)')

    png_path = os.path.join(args.out, 'diffpair_serpentine.png')
    img, _ = render(P, sol, ppm=24)
    write_png(png_path, img)
    print(f'  Preview:          {png_path}')

    assert not sol['unrouted'], f'unrouted islands remain: {sol["unrouted"]}'
    assert not sol['conflicts'], f'conflicts remain: {sol["conflicts"]}'
    assert bus_skew <= 0.15, f'DATA_BUS skew {bus_skew:.3f} > 0.15 mm'
    assert len(fails) == 0, f'signoff failures: {fails}'


if __name__ == '__main__':
    main()
