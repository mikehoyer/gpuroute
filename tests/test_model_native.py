#!/usr/bin/env python3
"""The C++ model build (gr_static_copper / gr_static_holes / gr_region_dist) equals the numpy reference exactly:
owner maps, plane sites, attach cells.   python3 tests/test_model_native.py [problem.json ...]"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuroute.model import Model  # noqa: E402
from gpuroute.problem import Problem  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
bad = 0
for path in sys.argv[1:] or [os.path.join(HERE, 'carrier24', 'problem.json')]:
    P = Problem(path)
    t0 = time.perf_counter()
    a = Model(P, 0.05, pour_nets=['/+5V'], native=True, log=lambda *x: None)
    t1 = time.perf_counter()
    b = Model(P, 0.05, pour_nets=['/+5V'], native=False, log=lambda *x: None)
    t2 = time.perf_counter()
    res = dict(own_trk=np.array_equal(a.own_trk, b.own_trk), own_via=np.array_equal(a.own_via, b.own_via),
               inside=np.array_equal(a.inside, b.inside),
               plane_site=a.plane_site.keys() == b.plane_site.keys() and
               all(np.array_equal(a.plane_site[k], b.plane_site[k]) for k in a.plane_site),
               attach=a.attach.keys() == b.attach.keys() and all(
                   len(a.attach[k]) == len(b.attach[k]) and
                   all(np.array_equal(p, q) for p, q in zip(a.attach[k], b.attach[k]))
                   for k in a.attach))
    if not all(res.values()):
        bad += 1
        print('cells differing: trk', int((a.own_trk != b.own_trk).sum()), 'via', int((a.own_via != b.own_via).sum()))
    print(f'{path}: {res}; native {t1 - t0:.1f} s, numpy {t2 - t1:.1f} s')
sys.exit(1 if bad else 0)
