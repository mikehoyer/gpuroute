#!/usr/bin/env python3
"""gr_stamp (C++, all routing classes in one call, radius de-duplication) equals the per-class capsule rasterisation
of the reference (router.stamp before M6) on random geometry.  python3 tests/test_stamp.py [problem.json]"""
import os
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuroute.core import CpuCore
from gpuroute.model import Model, MARGIN
from gpuroute.problem import Problem
from gpuroute.router import Router, Params
M = Model(Problem(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'carrier24', 'problem.json')), 0.05, pour_nets=['/+5V'])
core = CpuCore()
R = Router(M, core, Params())
P, G = M.prob, M.grid
bx0, by0, bx1, by1 = P.outline_bbox()
bw, bh = max(1.0, bx1 - bx0 - 4.0), max(1.0, by1 - by0 - 4.0)
rng = np.random.default_rng(1)
bad = 0
for net in M.route_nets[:30]:
    segs = []
    for k in range(5):
        li = int(rng.integers(0, M.nr))
        x = bx0 + 2.0 + rng.random() * min(20.0, bw)
        y = by0 + 2.0 + rng.random() * min(10.0, bh)
        segs.append((li, round(x, 2), round(y, 2), round(x + rng.random() * 3, 2), round(y, 2), 0.2 if k % 2 else 0.127))
    vias = [(round(bx0 + 0.4 * (bx1 - bx0), 2), round(by0 + 0.4 * (by1 - by0), 2)),
            (round(bx0 + 0.4 * (bx1 - bx0) + 1.0, 2), round(by0 + 0.4 * (by1 - by0) + 1.0, 2))]
    nB = P.nets[net]
    sigB, vrB, vdB = nB['cclass'], nB['via_diameter'] / 2, nB['via_drill'] / 2
    hc, h2h = P.rules['hole_clearance'], P.rules['hole_to_hole']
    ref = {}
    for rc, (sig, w, vd, vdr) in enumerate(M.rcs):
        c = float(R.cmat[sig, sigB])
        for li in range(M.nr):
            caps = [(x1, y1, x2, y2, w / 2 + c + sw / 2 + MARGIN) for (l, x1, y1, x2, y2, sw) in segs if l == li]
            caps += [(x, y, x, y, w / 2 + c + vrB + MARGIN) for (x, y) in vias]
            ref[rc * M.nr + li] = core.capsule_spans(G, np.array(caps))
        caps = [(x1, y1, x2, y2, max(vd / 2 + c, vdr / 2 + hc) + sw / 2 + MARGIN) for (l, x1, y1, x2, y2, sw) in segs]
        caps += [(x, y, x, y, max(vd / 2 + c + vrB, vdr / 2 + vdB + h2h) + MARGIN) for (x, y) in vias]
        ref[len(M.rcs) * M.nr + rc] = core.capsule_spans(G, np.array(caps))
    rcp = np.array([(w, float(R.cmat[sig, sigB]), vd, vdr) for (sig, w, vd, vdr) in M.rcs])
    sp = core.stamp(G, np.array(segs, float), np.array(vias, float), rcp, M.nr, vrB, vdB, hc, h2h, MARGIN, R.cnt_trk, R.cnt_via, 0)
    for m, r in ref.items():
        got = sp[sp[:, 0] == m][:, 1:]
        if not np.array_equal(got, r):
            bad += 1
            print('mismatch net', net, 'map', m, len(got), len(r)); break
print(f'{bad} mismatching maps')
sys.exit(1 if bad else 0)
