#!/usr/bin/env python3
"""25 Oct 2026 route-quality fixes on SYNTHETIC boards (hand-built problems, not real designs), CPU backend:

1. repath: a bundle of three nets whose routes are hand-drawn staircases of one-cell steps (what the negotiation's
   bend-blind search leaves on a diagonal bundle) between pads where a straight 45-degree route is obvious. After
   repath every net is free of staircase windows, legal, conflict-free and not longer.
2. via-to-pad gap: the model blocks via sites whose copper would come within via_pad_gap of an SMD pad (own net
   too); a two-layer net routes with its via >= the gap off its pads; physroute.Legal refuses a via at a pad edge;
   the sign-off's 'via-to-pad wicking' check fails a hand-placed via at 0.02 mm and passes at 0.3 mm.
3. bus spacing: three parallel nets at uneven pitch (0.5 / 1.0 mm) are re-spaced to one pitch.
4. busmetrics: buses and wiggles are found in a hand-made track list.
5. decap_first: a supply pad far west of an IC pin with its cap just east of the pin: the supply joins at the cap,
   the pin only through its cap link (without decap_first the supply route ends at the pin).

    python3 tests/test_repath.py
"""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_boards import Board  # noqa: E402
from gpuroute.core import CpuCore  # noqa: E402
from gpuroute.model import Model  # noqa: E402
from gpuroute.problem import Problem  # noqa: E402
from gpuroute.router import Params, Router  # noqa: E402
from gpuroute import repath as RP, viapad, busmetrics  # noqa: E402
from gpuroute.optimize import space_buses  # noqa: E402

quiet = dict(log=lambda *a: None)


def make_router(d, **kw):
    M = Model(Problem(d), 0.05, **quiet)
    p = dict(b45=0.8, b90=2.0, bexit=0.8, polish_via_cost=10.0, polish_gpu=0)
    p.update(kw)
    return M, Router(M, CpuCore(1), Params(**p), **quiet)


def walk(G, x, y, steps):
    """Grid cells from (x, y) along steps [(di, dj, n)]."""
    i, j = G.ij(x, y)
    out = [j * G.nx + i]
    for di, dj, n in steps:
        for _ in range(n):
            i += di
            j += dj
            out.append(j * G.nx + i)
    return out


def test_repath():
    B = Board(16.0, 12.0)
    nets = ['/S0', '/S1', '/S2']
    for k, n in enumerate(nets):
        B.pad('A', k + 1, n, 2.0, 3.0 + 0.6 * k, 0.5, 0.5)
        B.pad('B', k + 1, n, 12.0, 8.0 + 0.6 * k, 0.5, 0.5)
    d = B.problem()
    M, R = make_router(d)
    G = M.grid
    ids = [M.prob.net_by_name[n]['id'] for n in nets]
    for k, net in enumerate(ids):
        # right 2 mm, then 100 one-cell steps right / down (a 45-degree staircase), then right to the pad
        st = []
        for _ in range(100):
            st += [(1, 0, 1), (0, 1, 1)]
        cells = walk(G, 2.0, 3.0 + 0.6 * k, [(1, 0, 40)] + st + [(1, 0, 60)])
        R.routes[net] = [np.array(cells, np.int64)]
        R.stamp(net, +1)
    bad0 = [n for n in ids if R.conflicts(n)]
    R.pour_ok()
    d0 = [RP.defect_count(R, n, 1.5, 3.0) for n in ids]
    m0 = [R.polish_metric(n) for n in ids]
    st = RP.repath(R, ids)
    d1 = [RP.defect_count(R, n, 1.5, 3.0) for n in ids]
    m1 = [R.polish_metric(n) for n in ids]
    bad1 = [n for n in ids if R.conflicts(n)]
    unr = [n for n in ids if R.unrouted.get(n)]
    segs = [len(R.net_geometry(n)[0]) for n in ids]
    ok = not bad0 and not bad1 and not unr and all(x > 0 for x in d0) and all(x == 0 for x in d1) \
        and all(b <= a + 1e-6 for a, b in zip(m0, m1)) and max(segs) <= 4
    print(f'repath: defect segments {d0} -> {d1}, polish metric {[round(x, 1) for x in m0]} -> '
          f'{[round(x, 1) for x in m1]}, segments after {segs}, {st}:', 'PASS' if ok else 'FAIL')
    return ok


def test_via_pad_gap():
    ok_all = True
    B = Board(10.0, 8.0)
    B.pad('C1', 1, '/X', 3.0, 4.0, 0.6, 0.5, layer='F.Cu')
    B.pad('C2', 1, '/X', 7.0, 4.0, 0.6, 0.5, layer='B.Cu')
    d = B.problem()
    gap = viapad.default_gap()
    M, R = make_router(copy.deepcopy(d), polish=1)
    R.run()
    sol = R.solution()
    vs = [dict(pos=v['pos'], diameter=v['diameter'], layers=['F.Cu', 'B.Cu']) for v in sol['vias']]
    viol = viapad.violations(d, vs)
    ok = len(sol['vias']) >= 1 and not viol and not sol['unrouted']
    print(f'via-pad gap {gap} mm: routed with {len(sol["vias"])} via(s), violations {viol}:', 'PASS' if ok else 'FAIL')
    ok_all &= ok
    # the model's via map: no via site of /X closer than the gap to C1 (copper edge to copper edge)
    G = M.grid
    rc = M.net_rcs[M.prob.net_by_name['/X']['id']][0]
    rv = M.rc_via_r(rc)
    ov = M.own_via[rc]
    jj, ii = np.nonzero((ov == -1) | (ov == M.prob.net_by_name['/X']['id']))
    X, Y = G.x0 + ii * G.g, G.y0 + jj * G.g
    from gpuroute import geom
    pts = np.asarray(d['pads'][0]['shape']['pts'])
    dmin = float((geom.prim_dist(X, Y, pts, 0.0) - rv).min())
    ok = dmin >= gap - 1e-6
    print(f'model via map: nearest legal via edge to C1 {dmin:.3f} mm:', 'PASS' if ok else 'FAIL')
    ok_all &= ok
    # physroute's exact check and the sign-off
    from gpuroute.physroute import Legal
    L = Legal(d, dict(tracks=[], vias=[]))
    xid = M.prob.net_by_name['/X']['id']
    near = (3.0 + 0.3 + 0.3 + 0.02, 4.0)       # pad edge at x 3.3, via r 0.3: 0.02 mm edge gap
    far = (3.0 + 0.3 + 0.3 + 0.30, 4.0)
    ok = (not L.via_ok(xid, near, 0.6, 0.3)) and L.via_ok(xid, far, 0.6, 0.3)
    print('physroute Legal.via_ok near / far:', 'PASS' if ok else 'FAIL')
    ok_all &= ok
    from gpuroute import signoff
    res = []
    for pos in (near, far):
        dd = copy.deepcopy(d)
        dd['vias'].append(dict(net=xid, pos=list(pos), diameter=0.6, drill=0.3, layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
                               span=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'], locked=True))
        _, rep, _ = signoff.run(dd, None, groups=('dfm',), backend='numpy', log=lambda *a: None)
        row = [r for r in rep.rows if r['check'].startswith('via-to-pad wicking')]
        res.append(row[0]['status'] if row else None)
    ok = res == ['FAIL', 'PASS']
    print(f'sign-off via-to-pad wicking near / far: {res}:', 'PASS' if ok else 'FAIL')
    ok_all &= ok
    return ok_all


def test_bus_spacing():
    B = Board(16.0, 10.0)
    ys = [3.0, 3.5, 4.5]                      # pitches 0.5 / 1.0 (minimum 0.3)
    nets = ['/B0', '/B1', '/B2']
    for k, (n, y) in enumerate(zip(nets, ys)):
        B.pad('A', k + 1, n, 1.0, y, 0.3, 0.3)
        B.pad('B', k + 1, n, 15.0, y, 0.3, 0.3)
    d = B.problem()
    M, R = make_router(d)
    G = M.grid
    ids = [M.prob.net_by_name[n]['id'] for n in nets]
    for k, (net, y) in enumerate(zip(ids, ys)):
        # out to x 3, a 45-degree rise of 2 mm, the bus run to x 13, back down, in to the pad
        cells = walk(G, 1.0, y, [(1, 0, 40), (1, -1, 40), (1, 0, 120), (1, 1, 40), (1, 0, 40)])
        R.routes[net] = [np.array(cells, np.int64)]
        R.stamp(net, +1)
    R.pour_ok()
    bad0 = [n for n in ids if R.conflicts(n)]
    nb, nm = space_buses(R, ids)
    bad1 = [n for n in ids if R.conflicts(n)]
    tr = []
    for n in ids:
        for (li, x1, y1, x2, y2, w) in R.net_geometry(n)[0]:
            tr.append(dict(net=n, layer='F.Cu', a=(x1, y1), b=(x2, y2), w=w))
    # the bus of the three middle runs (the end runs at the pads cannot move: their ends are the pads)
    bs = [b for b in busmetrics.buses(tr) if b['dir'] == 0 and len(b['members']) == 3 and b['extent'] > 5]
    pitches = bs[0]['pitches'] if bs else []
    if not bs:
        print('  buses found:', [(b['dir'], b['pitches'], b['extent']) for b in busmetrics.buses(tr)])
    ok = not bad0 and not bad1 and nb >= 1 and pitches and max(pitches) - min(pitches) < 0.051
    print(f'bus spacing: {nb} bus(es), {nm} moves, pitches {pitches}:', 'PASS' if ok else 'FAIL')
    return ok


def test_busmetrics():
    tr = [dict(net=1, layer='F.Cu', a=(0, 0), b=(10, 0), w=0.15),
          dict(net=2, layer='F.Cu', a=(0, 0.3), b=(10, 0.3), w=0.15),
          dict(net=3, layer='F.Cu', a=(0, 0.9), b=(10, 0.9), w=0.15),
          # net 4: a run with a 0.2 mm wiggle in the middle
          dict(net=4, layer='F.Cu', a=(0, 3), b=(4, 3), w=0.15),
          dict(net=4, layer='F.Cu', a=(4, 3), b=(4.2, 3.2), w=0.15),
          dict(net=4, layer='F.Cu', a=(4.2, 3.2), b=(10, 3.2), w=0.15)]
    s, bs, wg = busmetrics.summary(tr, lambda n, w: w + 0.15)
    ok = s['buses'] == 1 and abs(bs[0]['spread'] - 0.3) < 1e-6 and s['wiggles'] == 1
    print(f'busmetrics: {s}:', 'PASS' if ok else 'FAIL')
    return ok


def test_decap_first():
    B = Board(14.0, 8.0)
    B.pad('U1', 1, '/P', 6.0, 4.0, 0.6, 0.4)
    B.pad('U1', 2, '/X1', 6.0, 3.0, 0.6, 0.4)
    B.pad('U1', 3, '/X2', 6.0, 5.0, 0.6, 0.4)
    B.pad('C1', 1, '/P', 7.6, 4.0, 0.5, 0.5)
    B.pad('C1', 2, '/GND', 8.6, 4.0, 0.5, 0.5)
    B.pad('J1', 1, '/P', 1.5, 4.0, 0.8, 0.8)
    d = B.problem()
    out = []
    for flag in (0, 1):
        M, R = make_router(copy.deepcopy(d), polish=1, decap_first=flag)
        R.run()
        net = M.prob.net_by_name['/P']['id']
        isl = M.net_islands[net]
        ku = next(k for k, s in enumerate(isl) if 'U1.1' in s['refs'])
        cu = set((M.attach[net][ku] % R.N).tolist())
        touching = sum(1 for p in R.routes[net] if cu & set((np.asarray(p) % R.N).tolist()))
        out.append((touching, bool(R.unrouted.get(net))))
    ok = out[1] == (1, False)
    print(f'decap_first: paths touching U1.1 without / with: {out}:', 'PASS' if ok else 'FAIL')
    return ok


def main():
    res = [test_busmetrics(), test_via_pad_gap(), test_bus_spacing(), test_repath(), test_decap_first()]
    print('test_repath:', 'PASS' if all(res) else f'{res.count(False)} FAIL')
    return 0 if all(res) else 1


if __name__ == '__main__':
    raise SystemExit(main())
