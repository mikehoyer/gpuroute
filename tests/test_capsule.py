#!/usr/bin/env python3
"""capsule_cells / capsule_spans / capsule_hit (C++) vs a brute-force distance test on random capsules."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuroute.core import CpuCore
from gpuroute.grid import Grid
from gpuroute import geom

core = CpuCore()
G = Grid(0.0, 0.0, 400, 300, 0.05)
rng = np.random.default_rng(3)
extra = miss = 0
for t in range(300):
    caps = []
    for k in range(rng.integers(1, 5)):
        a = rng.uniform(0, 20, 2)
        b = a + (rng.uniform(-5, 5, 2) if rng.random() < 0.8 else 0)
        if rng.random() < 0.2:
            b[1] = a[1]
        if rng.random() < 0.2:
            b[0] = a[0]
        caps.append((a[0], a[1], b[0], b[1], rng.uniform(0.05, 2.5)))
    got = set(core.capsule_cells(G, np.array(caps)).tolist())
    X, Y = G.coords(0, 0, G.nx, G.ny)
    m = np.zeros((G.ny, G.nx), bool)
    for (ax, ay, bx, by, R) in caps:
        m |= geom.seg_dist(X, Y, ax, ay, bx, by) < R
    ref = set(np.flatnonzero(m).tolist())
    miss += len(ref - got)
    ex = got - ref
    for c in ex:     # extra cells must be within 1e-6 mm of a capsule boundary
        x, y = G.xy(c % G.nx, c // G.nx)
        d = min(float(geom.seg_dist(np.array(x), np.array(y), ax, ay, bx, by)) - R for (ax, ay, bx, by, R) in caps)
        assert d < 1e-6, d
    extra += len(ex)
assert miss == 0, f'missing {miss} cells'
print('missing cells', miss, 'extra boundary cells', extra)

# spans and capsule_hit cover exactly the same cells
for t in range(200):
    caps = []
    for k in range(rng.integers(1, 6)):
        a = rng.uniform(0, 20, 2)
        b = a + rng.uniform(-5, 5, 2)
        caps.append((a[0], a[1], b[0], b[1], rng.uniform(0.05, 2.5)))
    caps_arr = np.array(caps)
    cells = set(core.capsule_cells(G, caps_arr).tolist())
    sp = core.capsule_spans(G, caps_arr)
    m = np.zeros((G.ny, G.nx), np.int32)
    core.span_add(m, sp, 1)
    assert m.max() <= 1 and set(np.flatnonzero(m).tolist()) == cells
    # verify capsule_hit matches membership in `cells`
    probe = np.unique(rng.integers(0, G.nx * G.ny, size=500, dtype=np.int64))
    got_hit = core.capsule_hit(G, caps_arr, probe)
    ref_hit = np.array([int(c) in cells for c in probe], bool)
    assert np.array_equal(got_hit, ref_hit)
print('spans == cells == capsule_hit: ok')
