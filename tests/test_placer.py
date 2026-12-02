#!/usr/bin/env python3
"""Congestion-aware placer on a SYNTHETIC board (tests/synth_boards.py): demand-map parity GPU vs numpy (identical
integers), determinism, a scattered start legalised into a better placement (wirelength, no courtyard overlap, DFA
chip spacing, decoupling caps at their pins), channel sizing, part moves (rotation / translation of pads and
courtyards), and (--route) the placed board routing at least as well as the scattered one.

    python3 tests/test_placer.py [--route] [--backend hip|cuda|numpy]
"""
import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tests'))
import numpy as np  # noqa: E402
import synth_boards as S  # noqa: E402
from gpuroute import placecheck, placer, rules, signoff  # noqa: E402

# the scattered start is a placement from scratch: lift the refinement radius (PL-PLACER-9)
FREE = dict(rules=[dict(id='PL-PLACER-9', key='place.placer.max_move', value=100.0)])

FAILS = []


def ok(cond, msg):
    print(('OK   ' if cond else 'FAIL ') + msg)
    if not cond:
        FAILS.append(msg)


def soic(B, ref, x, y, nets):
    """SOIC-8 at (x, y), pins 1-4 bottom row left to right, 8-5 top row; nets[0..7] for pins 1..8."""
    for k in range(4):
        B.pad(ref, k + 1, nets[k], x - 1.905 + 1.27 * k, y + 2.7, 0.6, 1.5)
        B.pad(ref, 8 - k, nets[7 - k], x - 1.905 + 1.27 * k, y - 2.7, 0.6, 1.5)
    S.footprint(B, ref, 'Package_SO:SOIC-8_3.9x4.9mm_P1.27mm', x, y, 6.0, 7.4, value='IC')


def board(seed=5):
    """50 x 34 mm, three SOIC-8 (fixed) in a row, each with a 100n decap on its +3V3 pin 8 and series resistors from
    its pins 1-3 to the next IC's pins 5-7; the passives start scattered at random (seeded)."""
    B = S.Board(50, 34)
    rnd = random.Random(seed)
    xs = (10.0, 25.0, 40.0)
    for n, x in enumerate(xs):
        nets = [f'/A{n}_{k}' for k in range(3)] + ['/GND'] + [f'/B{n}_{k}' for k in range(3)] + ['/+3V3']
        soic(B, f'U{n + 1}', x, 17.0, nets)
    k = 1
    spots = set()

    def spot():
        while True:
            x, y = rnd.uniform(4, 46), rnd.choice([rnd.uniform(3, 10), rnd.uniform(24, 31)])
            key = (round(x / 3), round(y / 3))
            if key not in spots:
                spots.add(key)
                return x, y
    for n in range(3):
        x, y = spot()
        S.chip(B, f'C{n + 1}', '0402', x, y, '/+3V3', '/GND', value='100n')
    for n in range(2):
        for j in range(3):
            x, y = spot()
            S.chip(B, f'R{k}', '0402', x, y, f'/A{n}_{j}', f'/B{n + 1}_{j}', value='33')
            k += 1
    # a +3V3 input pad at the left edge
    B.pad('J1', 1, '/+3V3', 2.0, 17.0, 1.5, 1.5)
    S.footprint(B, 'J1', 'Connector_PinHeader_2.54mm:PinHeader_1x01_P2.54mm_Vertical', 2.0, 17.0, 2.0, 2.0)
    return B.problem()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--route', action='store_true')
    ap.add_argument('--backend', default='auto')
    a = ap.parse_args()
    d = board()
    be = placer.resolve_backend(a.backend)
    # 1. demand parity
    pl = placer.Placer(d, backend='numpy', log=lambda s: None)
    dm_np = pl.demand()
    if be in ('hip', 'cuda'):
        pl_g = placer.Placer(d, backend=be, log=lambda s: None)
        dm_g = pl_g.demand()
        same = all(np.array_equal(dm_np[k], dm_g[k]) for k in ('R', 'H', 'V'))
        ok(same, f'demand maps {be} == numpy, bit for bit (int64 fixed point)')
        dm_g2 = pl_g.demand()
        ok(all(np.array_equal(dm_g[k], dm_g2[k]) for k in ('R', 'H', 'V')), f'{be} demand repeats exactly')
    else:
        print('skip GPU parity (no GPU backend)')
    ok(dm_np['hpwl'] > 0 and dm_np['R'].sum() > 0, f"demand: HPWL {dm_np['hpwl']:.1f} mm, RUDY total "
       f"{dm_np['R'].sum() / placer.FIX:.1f}")
    # 2. move_part round trip
    dd = copy.deepcopy(d)
    p0 = [p['pos'] for p in dd['pads'] if p['ref'] == 'R1']
    pos0 = [f for f in dd['footprints'] if f['ref'] == 'R1'][0]['pos']
    placer.move_part(dd, 'R1', (20.0, 5.0), 90.0)
    placer.move_part(dd, 'R1', pos0, 270.0)
    p1 = [p['pos'] for p in dd['pads'] if p['ref'] == 'R1']
    ok(all(math.dist(u, v) < 1e-5 for u, v in zip(p0, p1)), 'move_part: +90 then back -90 restores the pads')
    # 3. place
    pl = placer.Placer(d, R=rules.load('placement', FREE), backend=be, log=lambda s: None)
    mov = pl.movable()
    ok(sorted(mov) == sorted([f['ref'] for f in d['footprints'] if f['ref'][0] in 'CR']),
       f'movable = the 9 passives ({len(mov)})')
    before, after, moves = pl.run()
    ok(after['hpwl'] < 0.6 * before['hpwl'], f"HPWL {before['hpwl']:.1f} -> {after['hpwl']:.1f} mm (< 60 %)")
    R = signoff.Report()
    placecheck.check_placement(pl.d, R, None, log=lambda s: None)
    rr = {r['check']: r for r in R.rows}
    for c in ('space: courtyard overlap', 'space: chip-to-chip (DFA table)', 'edge: part to board edge'):
        ok(rr[c]['status'] in ('PASS', 'WARN'), f'placed: {c} {rr[c]["status"]} {rr[c]["detail"][:3]}')
    ok(rr['decap: cap distance to IC power pin']['status'] == 'PASS',
       f"placed: decaps within 3 mm of their pins {rr['decap: cap distance to IC power pin']['detail'][:3]}")
    R0 = signoff.Report()
    placecheck.check_placement(d, R0, None, log=lambda s: None)
    ok({r['check']: r for r in R0.rows}['decap: cap distance to IC power pin']['status'] == 'FAIL',
       'scattered start: decap check FAILs (the test has teeth)')
    # 4. determinism
    pl2 = placer.Placer(d, R=rules.load('placement', FREE), backend=be, log=lambda s: None)
    pl2.run()
    ok(json.dumps(pl.d, sort_keys=True) == json.dumps(pl2.d, sort_keys=True), 'placer: same input -> same output')
    pl3 = placer.Placer(d, R=rules.load('placement', FREE), backend='numpy', log=lambda s: None)
    pl3.run()
    ok(json.dumps(pl.d['placement']['moves'], sort_keys=True) == json.dumps(pl3.d['placement']['moves'], sort_keys=True),
       f'placer moves {be} == numpy')
    # 5. channel sizing: a dense synthetic demand gives a margin
    dm = dict(after)
    dm['h'] = dm['h'] + 50.0
    marg = pl.margins(mov, dm)
    ok(all(v > pl.dfa_margin(pl.PL.parts[r]) for r, v in marg.items()), 'channels grow where demand exceeds capacity')
    # 6. route
    if a.route:
        res = {}
        with tempfile.TemporaryDirectory() as tmp:
            for name, prob in (('scattered', d), ('placed', pl.d)):
                pj = os.path.join(tmp, f'{name}.json')
                with open(pj, 'w') as f:
                    json.dump(prob, f)
                sj = os.path.join(tmp, f'{name}_sol.json')
                r = subprocess.run([sys.executable, '-m', 'gpuroute.route', pj, sj, '--backend', 'cpu', '--param',
                                    'max_iter=120'], cwd=HERE, capture_output=True, text=True)
                print('     ' + name + ': ' + r.stdout.strip().splitlines()[-1].split(': ', 1)[-1])
                with open(sj) as f:
                    s = json.load(f)
                res[name] = (len(s['unrouted']), len(s.get('conflicts') or {}), sum(math.dist(t['a'], t['b']) for t in s['tracks']),
                             len(s['vias']))
        ok(res['placed'][0] <= res['scattered'][0] and res['placed'][1] == 0,
           f"placed board routes completely: unrouted/conflicts {res['placed'][:2]} (scattered {res['scattered'][:2]})")
        ok(res['placed'][2] < res['scattered'][2], f"routed length {res['scattered'][2]:.0f} -> {res['placed'][2]:.0f} mm, "
           f"vias {res['scattered'][3]} -> {res['placed'][3]}")
    print(f'\n{len(FAILS)} failure(s)')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
