#!/usr/bin/env python3
"""gpuroute command line: problem.json -> solution.json

    python3 -m gpuroute.route problem.json solution.json [--pitch 0.05] [--backend cpu|cuda|hip] [--device N] [--skip-net NAME]
        [--param name=value ...]
"""
import argparse
import json
import time

from .model import Model
from .problem import Problem
from .router import Params, Router


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problem')
    ap.add_argument('solution')
    ap.add_argument('--pitch', type=float, default=0.05)
    ap.add_argument('--backend', default='cpu')
    ap.add_argument('--skip-net', action='append', default=[])
    ap.add_argument('--pour-net', action='append', default=[],
                    help="net whose copper pour on a routing layer counts as its plane (tracks end in it, no via)")
    ap.add_argument('--param', action='append', default=[])
    ap.add_argument('--threads', type=int, default=1, help='CPU backend: worker threads (owner rule: <= 8)')
    ap.add_argument('--save-routes', help='write a routes checkpoint (npz) after smoothing')
    ap.add_argument('--save-final', help='write a routes checkpoint (npz) of the final routes')
    ap.add_argument('--resume', help='start from a routes checkpoint: polish and later passes only')
    ap.add_argument('--device', type=int, default=None,
                    help='GPU backends: device index among the visible ones (default $GPUROUTE_DEVICE or 0)')
    a = ap.parse_args()
    kw = {}
    for s in a.param:
        k, v = s.split('=', 1)
        kw[k] = type(getattr(Params, k))(v)
    t0 = time.perf_counter()
    prob = Problem(a.problem)
    model = Model(prob, a.pitch, skip_nets=a.skip_net, pour_nets=a.pour_net)
    t1 = time.perf_counter()
    if a.backend == 'cpu':
        from .core import CpuCore
        core = CpuCore(min(a.threads, 8))
    elif a.backend in ('cuda', 'hip'):
        from .gpu import GpuCore
        core = GpuCore(a.backend, a.device)
        print(f'{a.backend}: {core.device}')
    else:
        raise SystemExit(f'unknown backend {a.backend}')
    r = Router(model, core, Params(**kw))
    ok = r.run(resume=a.resume, save=a.save_routes)
    if a.save_final:
        r.save_routes(a.save_final)
    sol = r.solution()
    t2 = time.perf_counter()
    sol['stats'].update(model_s=t1 - t0, route_s=t2 - t1, wall_s=t2 - t0, backend=a.backend, pitch=a.pitch)
    json.dump(sol, open(a.solution, 'w'))
    print(f"{a.solution}: {len(sol['tracks'])} tracks, {len(sol['vias'])} vias, {len(sol['unrouted'])} unrouted "
          f"islands, {len(sol['conflicts'])} nets in conflict; model {t1 - t0:.1f} s, route {t2 - t1:.1f} s "
          f"({r.stats['searches']:.0f} searches, {r.stats['search_s']:.1f} s in search, "
          f"{r.stats['expanded'] / 1e6:.1f} M states expanded)")
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
