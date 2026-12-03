#!/usr/bin/env python3
"""Example 02: Pure-Python API — 2-Layer MCU Board with Parallel Bus & Keepout.

Demonstrates building a gpuroute problem dictionary directly in Python (no KiCad
required), routing on a 2-layer stackup (F.Cu + B.Cu, no inner planes) with
direction-aware 45-degree polish, staircase/jog cleanup, and parallel bus spacing,
checking via-to-pad wicking clearances, and rendering a PNG preview.

Usage:
    python3 examples/02_python_api_2layer.py --backend cpu
"""
import argparse
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gpuroute import Model, Params, Problem, Router
from gpuroute.devices import detect_backend
from gpuroute.render import render, write_png
from gpuroute.viapad import violations as viapad_violations


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def build_2layer_mcu_board():
    """Create a 44 x 30 mm 2-layer board with a QFP-32 MCU, SPI flash, headers, and a keepout."""
    w, h = 44.0, 30.0
    nets = [dict(id=0, name='', netclass='Default')]
    netid = {'': 0}
    pads = []

    def net(name):
        if name not in netid:
            netid[name] = len(nets)
            nets.append(dict(id=len(nets), name=name, netclass='Default'))
        return netid[name]

    def add_pad(ref, num, nname, x, y, pw, ph, shape='rect', layer='F.Cu', hole=None):
        nid = net(nname)
        if shape == 'circle':
            s = dict(pts=[[round(x, 6), round(y, 6)]], r=round(pw / 2, 6))
        else:
            s = dict(pts=_rect(round(x - pw / 2, 6), round(y - ph / 2, 6),
                               round(x + pw / 2, 6), round(y + ph / 2, 6)), r=0.0)
        layers = ['F.Cu', 'B.Cu'] if hole else [layer]
        pads.append(dict(
            ref=ref, num=str(num), net=nid, pos=[round(x, 6), round(y, 6)],
            layers=layers, shape=s, shapes=None,
            hole=dict(pts=[[round(x, 6), round(y, 6)]], r=round(hole / 2.0, 6)) if hole else None,
            plated=bool(hole), zone_conn=-1, spoke_angle=0.0,
            kind='tht' if hole else 'smd', local_clearance=0.0, mask_margin=0.05, fp_value='',
        ))

    # U1: 32-pin QFP MCU (8 pins per side, 0.8 mm pitch) centered at (16, 15)
    cx, cy, pitch, body = 16.0, 15.0, 0.8, 8.2
    bus_nets = [f'/BUS{i}' for i in range(8)]
    spi_nets = ['/SPI_CS', '/SPI_CLK', '/SPI_MOSI', '/SPI_MISO']
    gpio_nets = [f'/IO{i}' for i in range(6)]

    # Left side -> J1 GPIO header; Bottom -> SPI flash U2; Right -> J2 parallel 8-bit bus; Top -> power/misc
    left = ['/GND', '/+3V3'] + gpio_nets
    bottom = ['/GND', '/+3V3'] + spi_nets + ['/RST', '/BOOT']
    right = bus_nets
    top = ['/GND', '/+3V3', '/UART_TX', '/UART_RX', '/I2C_SDA', '/I2C_SCL', '/LED0', '/LED1']

    for k, nm in enumerate(left):
        add_pad('U1', k + 1, nm, cx - body / 2, cy + (k - 3.5) * pitch, 1.1, 0.42)
    for k, nm in enumerate(bottom):
        add_pad('U1', 9 + k, nm, cx + (k - 3.5) * pitch, cy + body / 2, 0.42, 1.1)
    for k, nm in enumerate(right):
        add_pad('U1', 17 + k, nm, cx + body / 2, cy + (3.5 - k) * pitch, 1.1, 0.42)
    for k, nm in enumerate(top):
        add_pad('U1', 25 + k, nm, cx + (3.5 - k) * pitch, cy - body / 2, 0.42, 1.1)

    # J1: 8-pin GPIO + power header on left edge (THT 2.54 mm pitch)
    for k, nm in enumerate(['/GND', '/+3V3'] + gpio_nets):
        add_pad('J1', k + 1, nm, 4.0, 6.0 + k * 2.54, 1.6, 1.6, shape='circle', hole=0.9)

    # J2: 8-pin parallel bus header on right edge (reversed order to keep bus clean around keepout)
    for k, nm in enumerate(reversed(bus_nets)):
        add_pad('J2', k + 1, nm, 40.0, 6.0 + k * 2.54, 1.6, 1.6, shape='circle', hole=0.9)

    # U2: SOIC-8 SPI flash at bottom center
    soic_l = ['/SPI_CS', '/SPI_MISO', '/+3V3', '/GND']
    soic_r = ['/SPI_MOSI', '/SPI_CLK', '/RST', '/BOOT']
    for k, nm in enumerate(soic_l):
        add_pad('U2', k + 1, nm, 24.5, 22.8 + k * 1.27, 1.4, 0.55)
    for k, nm in enumerate(soic_r):
        add_pad('U2', 5 + k, nm, 29.8, 22.8 + (3 - k) * 1.27, 1.4, 0.55)

    # J3: Top debug/comms header (UART + I2C + LEDs)
    for k, nm in enumerate(['/UART_TX', '/UART_RX', '/I2C_SDA', '/I2C_SCL', '/LED0', '/LED1']):
        add_pad('J3', k + 1, nm, 18.0 + k * 2.54, 3.5, 1.5, 1.5, shape='circle', hole=0.8)

    # Decoupling cap C1 near U1
    add_pad('C1', 1, '/+3V3', 10.5, 9.0, 0.6, 0.7)
    add_pad('C1', 2, '/GND', 11.7, 9.0, 0.6, 0.7)

    # Copper keepout (e.g. antenna / fiducial clearance window) between U1 and J2 on F.Cu
    keepouts = [dict(layers=['F.Cu'], no_tracks=True, no_vias=True, no_pours=True,
                     outline=[dict(outer=_rect(26.5, 9.0, 32.5, 14.5), holes=[])])]

    net_list = [dict(n, cclass=0, track_width=0.20, via_diameter=0.6, via_drill=0.3,
                     clearance=0.18, matched=False) for n in nets]
    return dict(
        format='gpuroute-problem', version=1, source='example_02_2layer_mcu', units='mm',
        layers=[
            dict(name='F.Cu', id=0, type='signal', routable=True),
            dict(name='B.Cu', id=31, type='signal', routable=True),
        ],
        outline=[dict(outer=_rect(0, 0, w, h), holes=[])],
        rules=dict(min_track_width=0.15, edge_clearance=0.4, hole_clearance=0.25,
                   hole_to_hole=0.25, min_clearance=0.18, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.18]], matrix_pad=[[0.18]], note='example'),
        netclasses=dict(Default=dict(name='Default', clearance=0.18, track_width=0.20,
                                     via_diameter=0.6, via_drill=0.3)),
        nets=net_list, pads=sorted(pads, key=lambda p: (p['ref'], p['num'], p['pos'])),
        tracks=[], vias=[], zones=[], keepouts=keepouts, graphics=[],
    )


def make_core(backend, threads):
    be = detect_backend() if backend == 'auto' else backend
    if be == 'cpu':
        from gpuroute.core import CpuCore
        return CpuCore(threads), be
    from gpuroute.gpu import GpuCore
    return GpuCore(be), be


def main():
    ap = argparse.ArgumentParser(description='Route a 2-layer MCU board using the gpuroute Python API.')
    ap.add_argument('--backend', default='auto', choices=('auto', 'cpu', 'cuda', 'hip'))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default='/tmp/gpuroute-examples/02_2layer')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    t0 = time.perf_counter()
    prob_d = build_2layer_mcu_board()
    prob = Problem(prob_d)
    model = Model(prob, pitch=0.10)
    core, be = make_core(a.backend, a.threads)

    params = Params(
        max_iter=120,
        hist_inc=2.0,
        pref='h,v',
        wrong_way=1.35,
        diag_cost=1.55,
        via_cost=2.5,
        b45=0.7,
        b90=1.8,
        bexit=0.6,
        polish=1,
        polish_passes=2,
        clean=1,
        bus_space=1,
    )
    router = Router(model, core, params)
    ok = router.run()
    sol = router.solution()
    dt = time.perf_counter() - t0

    vp = viapad_violations(prob_d, sol['vias'])
    total_len = sum(math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1]) for t in sol['tracks'])

    with open(os.path.join(a.out, 'problem.json'), 'w') as f:
        json.dump(prob_d, f)
    with open(os.path.join(a.out, 'solution.json'), 'w') as f:
        json.dump(sol, f)
    img, _ = render(prob, sol, ppm=20)
    png_path = os.path.join(a.out, 'board_2layer.png')
    write_png(png_path, img)

    print(f'Example 02 (2-layer MCU, backend={be}): {dt:.2f} s')
    print(f'  routed ok       : {ok}')
    print(f'  tracks / vias   : {len(sol["tracks"])} tracks ({total_len:.1f} mm), {len(sol["vias"])} vias')
    print(f'  unrouted/confl. : {len(sol["unrouted"])} unrouted islands, {len(sol["conflicts"])} conflicts')
    print(f'  via-pad issues  : {len(vp)}')
    print(f'  preview PNG     : {png_path}')

    if not ok or sol['unrouted'] or sol['conflicts'] or vp:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
