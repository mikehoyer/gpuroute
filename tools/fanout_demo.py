#!/usr/bin/env python3
"""Fanout demo images on the SYNTHETIC parts of tests/test_fanout.py and the carrier24 CM4 footprint.

    python3 tools/fanout_demo.py OUTDIR [--route-backend hip|cpu]

Writes OUTDIR/<case>_<profile>.png per part, a summary.md, and (with --route-backend) the 0.8 mm BGA routed without
and with its fanout (route_raw.png / route_fanout.png).
"""
import argparse
import copy
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tests'))
import synth_boards as S  # noqa: E402
from gpuroute import fanout, rules  # noqa: E402


def cases():
    B = S.Board(24, 24)
    S.receivers(B, S.bga(B, 'U1', 12, 12, 6, 0.8, 0.40), 12, 12, 10.5)
    yield 'bga08', B.problem(), 'U1', ('jlc_std', 'jlc_bga')
    B = S.Board(20, 20)
    S.receivers(B, S.bga(B, 'U1', 10, 10, 8, 0.5, 0.25), 10, 10, 8.5)
    yield 'bga05', B.problem(), 'U1', ('jlc_bga', 'jlc_vip')
    B = S.Board(24, 24)
    S.receivers(B, S.qfn(B, 'U1', 12, 12, 12, 0.5, 0.25, 0.8, 7.0, 5.2, gnd_pins=(6, 18, 30, 42)), 12, 12, 10.5)
    yield 'qfn48', B.problem(), 'U1', ('jlc_std',)
    B = S.Board(40, 20)
    nm = S.df40(B, 'J1', 20, 10)
    order = [v[2] for p, v in sorted(nm.items()) if v[2] != '/GND']
    random.Random(1).shuffle(order)
    for k, n_ in enumerate(order):
        B.pad('RX', k + 1, n_, 2 + 36 * k / len(order), 1.5 if k % 2 else 18.5, 0.6, 0.6)
    yield 'df40_shuffled', B.problem(), 'J1', ('jlc_std',)
    yield 'carrier24_U2', json.load(open(os.path.join(HERE, 'tests', 'carrier24', 'problem.json'))), 'U2', ('jlc_std',)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--route-backend')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    md = ['| case | profile | result | vias | images |', '|---|---|---|---|---|']
    keep = {}
    for name, d, ref, fabs in cases():
        for fab in fabs:
            fo = fanout.Fanout(copy.deepcopy(d), rules.load('fanout'), fab, log=lambda s: None)
            fo.run([ref])
            e = fo.summary()['parts'][ref]
            imgs = fanout.render_clusters(d, fo, ref, os.path.join(a.out, f'{name}_{fab}.png'))
            if not imgs:
                p = os.path.join(a.out, f'{name}_{fab}.png')
                fanout.render(d, fo, ref, p)
                imgs = [p]
            md.append(f"| {name} | {fab} | {e['result']} | {len(fo.vias)} | {', '.join(os.path.basename(i) for i in imgs)} |")
            keep[(name, fab)] = (d, fo)
    if a.route_backend:
        d, fo = keep[('bga08', 'jlc_bga')]
        for tag, prob in (('raw', d), ('fanout', fo.apply())):
            pj = os.path.join(a.out, f'route_{tag}.json')
            json.dump(prob, open(pj, 'w'))
            sj = os.path.join(a.out, f'route_{tag}_sol.json')
            r = subprocess.run([sys.executable, '-m', 'gpuroute.route', pj, sj, '--backend', a.route_backend,
                                '--param', 'max_iter=200'], cwd=HERE, capture_output=True, text=True)
            md.append(f"\nroute {tag}: {r.stdout.strip().splitlines()[-1].split(': ', 1)[-1]}")
            subprocess.run([sys.executable, '-m', 'gpuroute.render', pj, os.path.join(a.out, f'route_{tag}.png'),
                            '--solution', sj, '--px-per-mm', '40'], cwd=HERE, capture_output=True)
    open(os.path.join(a.out, 'summary.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
