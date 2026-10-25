#!/usr/bin/env python3
"""Sheet-network solver: numpy PCG and the GPU PCG (csrc/gpu_sheet.cu) against scipy's direct solve, on random
multilayer networks with Dirichlet cells, convection terms and floating islands; GPU repeatability.

    python3 tests/test_sheet.py [--backend hip|cuda|none]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuroute import sheet  # noqa: E402


def random_net(rng, L, ny, nx, dirichlet=True, conv=False):
    n = sheet.Network(L, ny, nx)
    cu = rng.random((L, ny, nx)) < 0.7
    n.active = cu.copy()
    for g in (n.gx, n.gy):
        g[:] = rng.uniform(0.5, 2.0, g.shape)
    n.gx[:, :, :-1] *= cu[:, :, :-1] & cu[:, :, 1:]
    n.gy[:, :-1, :] *= cu[:, :-1, :] & cu[:, 1:, :]
    n.gz[:] = rng.uniform(0.1, 1.0, n.gz.shape) * (rng.random(n.gz.shape) < 0.05)
    n.gz[:-1] *= cu[:-1] & cu[1:]
    if conv:
        n.gd[0] = 0.01 * cu[0]
        n.gd[-1] = 0.01 * cu[-1]
    if dirichlet:
        js, is_ = np.nonzero(cu[0])
        k = rng.integers(len(js))
        n.active[0, js[k], is_[k]] = False          # source: V = 0
    n.b[:] = rng.normal(0, 1, n.b.shape) * n.active
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', default='hip')
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    fails = 0
    for case in range(6):
        L, ny, nx = (1, 2, 4)[case % 3], 30 + 7 * case, 41 + 5 * case
        net = random_net(rng, L, ny, nx, dirichlet=case % 2 == 0, conv=case % 2 == 1)
        dropped = net.trim()
        ref = sheet.solve(net, backend='direct')[0]
        sc = np.abs(ref).max() or 1.0
        xn, inf = sheet.solve(net, tol=1e-12, backend='numpy')
        e = np.abs(xn - ref).max() / sc
        ok = e < 1e-8
        line = f'case {case}: {L}x{ny}x{nx}, {int(net.active.sum())} unknowns, {dropped} floating dropped; numpy ' \
               f'{inf["iters"]} it err {e:.1e}'
        if a.backend != 'none':
            xg, ig = sheet.solve(net, tol=1e-12, backend=a.backend)
            eg = np.abs(xg - ref).max() / sc
            xg2, _ = sheet.solve(net, tol=1e-12, backend=a.backend)
            rep = bool((xg2 == xg).all())
            ok &= eg < 1e-8 and rep
            line += f'; {a.backend} {ig["iters"]} it err {eg:.1e}, repeat identical {rep}'
        print(line, 'OK' if ok else 'FAIL')
        fails += not ok
    print('PASS' if not fails else f'FAIL ({fails})')
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main())
