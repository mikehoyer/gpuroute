#!/usr/bin/env python3
"""Regression fixture for the owner's 25 Oct 2026 review of the REAL carrier (tests/carrier25, see its README):
staircases / micro-stairs in the CM4 bundle and the /+3V3_GPS staircase at U6 / C24, vias touching their own pads.

From the checkpoint after smoothing (what master's polish started from), run route_pcb.py's settings plus the
25 Oct passes (repath, bus spacing, via_pad_gap) and require: complete and conflict-free; no router via closer than
the gap to an SMD pad; staircase segments on the whole board <= 60 (master's final route of this checkpoint: 247 in
19 staircases); tiny jogs <= 30 (master: 174); 90-degree bends <= 20 (master: 144); every /+3V3_GPS via >= the gap
from U6 / C24; the /+3V3_GPS supply reaches U6.5 only through C24.1 (one path touches U6.5's pad: supply -> cap ->
pin, the owner's 'L' instead of the drop to a via beside U6.5).

    python3 tests/test_owner_case.py [--backend hip|cpu]       (HIP ~5 min on the 7900 XTX)
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tools'))

ARGS = ('--param max_iter=200 --param hist_inc=3.0 --param pref=-,v --param wrong_way=1.3 --param diag_cost=1.6 '
        '--param pour_penalty=3.0 --pour-net /+5V --pour-net /+5V_PD --param via_cost=4.0 --param b45=0.8 '
        '--param b90=2.0 --param bexit=0.8 --param polish=1 --param polish_passes=3 --param polish_via_cost=10 '
        '--param polish_wchange=1.0 --param clean=1 --param chamfer_mm=0.5 --param stair_mm=0.15 '
        '--param via_near_mm=0.8 --param via_far_cost=6 --param repath=1 --param bus_space=1 --param via_pad_gap=0.25 '
        '--param decap_first=1 --param via_head=1')


def main():
    import argparse
    import shutil
    from gpuroute.devices import detect_backend
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backend', default='auto')
    ap.add_argument('--keep', action='store_true', help='keep temporary output directory')
    a = ap.parse_args()
    backend = detect_backend() if a.backend == 'auto' else a.backend
    fx = os.path.join(HERE, 'carrier25')
    out = tempfile.mkdtemp(prefix='gpuroute-owner-')
    try:
        sol_p = os.path.join(out, 'solution.json')
        cmd = [sys.executable, '-m', 'gpuroute.route', os.path.join(fx, 'problem.json'), sol_p, '--backend', backend,
               '--resume', os.path.join(fx, 'routes_smooth.npz')] + ARGS.split()
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        with open(os.path.join(out, 'route.log'), 'w') as f:
            f.write(r.stdout + r.stderr)
        if r.returncode not in (0, 1) or not os.path.exists(sol_p):
            print('route failed, see', out)
            a.keep = True
            return 1
        with open(sol_p) as f:
            sol = json.load(f)
        import route_quality as RQ
        import sol_stats
        with open(os.path.join(fx, 'problem.json')) as f:
            P = RQ.merge_solution(json.load(f), sol)
        sv = RQ.survey(P)
        ex = RQ.extra_metrics(P)
        st = sol_stats.stats(sol)
        router_vp = [x for x in ex['viapad'] if not x['fixed']]
        stair_segs = sum(x['n'] for x in sv['stairs'])
        from gpuroute import viapad
        gps = [dict(pos=v['pos'], diameter=v['diameter'], layers=['F.Cu', 'B.Cu']) for v in sol['vias']
               if v['net_name'] == '/+3V3_GPS']
        gps_bad = [x for x in viapad.violations(P, gps) if not x[3]]
        # tracks of /+3V3_GPS that touch U6.5's pad copper
        from gpuroute import geom
        import numpy as np
        u65 = next(p for p in P['pads'] if p['ref'] == 'U6' and p['num'] == '5')
        sh = u65['shape'] or u65['shapes']['B.Cu']
        ends = [t for t in sol['tracks'] if t['net_name'] == '/+3V3_GPS' and t['layer'] == 'B.Cu' and any(
            geom.prim_dist(np.array([q[0]]), np.array([q[1]]), np.asarray(sh['pts']), sh['r'])[0] <= 1e-6
            for q in (t['a'], t['b']))]
        outside = [t for t in ends if not all(geom.prim_dist(np.array([q[0]]), np.array([q[1]]), np.asarray(sh['pts']),
                                                             sh['r'])[0] <= 1e-6 for q in (t['a'], t['b']))]
        checks = [('complete', not sol['unrouted']), ('conflict-free', not sol['conflicts']),
                  (f'/+3V3_GPS tracks leaving U6.5: {len(outside)} (only the link to C24.1)', len(outside) == 1),
                  (f'router vias under the pad gap: {len(router_vp)}', not router_vp),
                  (f'staircase segments {stair_segs} <= 60', stair_segs <= 60),
                  (f"tiny jogs {st['tiny_jogs']} <= 30", st['tiny_jogs'] <= 30),
                  (f"90-degree bends {st['bends90']} <= 20", st['bends90'] <= 20),
                  (f'/+3V3_GPS vias under the gap: {len(gps_bad)}', not gps_bad)]
        for name, ok in checks:
            print(('PASS ' if ok else 'FAIL ') + name)
        print(f"({st['segments']} segments, {st['vias']} vias, {st['length_mm']} mm)")
        ok = all(c[1] for c in checks)
        print('test_owner_case:', 'PASS' if ok else 'FAIL')
        return 0 if ok else 1
    finally:
        if not a.keep:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == '__main__':
    raise SystemExit(main())
