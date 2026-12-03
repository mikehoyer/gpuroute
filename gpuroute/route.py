#!/usr/bin/env python3
"""gpuroute command line: problem.json -> solution.json

    python3 -m gpuroute.route problem.json solution.json [--pitch 0.05] [--backend auto|cpu|cuda|hip] [--device N]
        [--skip-net NAME] [--pour-net NAME] [--param name=value ...]
"""
import argparse
import hashlib
import json
import time

from . import __version__
from .devices import detect_backend
from .model import Model
from .problem import Problem
from .router import Params, Router


def timing_path(solution):
    return (solution[:-5] if solution.endswith('.json') else solution) + '.timing.json'


def split_timing(sol):
    """Move the run-dependent numbers out of the solution (into <solution>.timing.json): wall times, and the GPU
    work counters (sweeps / tiles depend on how the hardware schedules the tiles, not on the result). What stays is a
    function of (problem, parameters, backend) alone, so the same inputs give a byte-identical solution.json."""
    st = sol['stats']
    timing = {k: st.pop(k) for k in list(st) if k.endswith('_s') or k.startswith('gpu_')}
    timing['iter_seconds'] = [h.pop('seconds', None) for h in sol.get('history', [])]
    return timing


def digest(sol):
    """sha256 of the routed result (tracks, vias, unrouted islands, conflicts) in canonical JSON."""
    keep = {k: sol[k] for k in ('tracks', 'vias', 'unrouted', 'conflicts')}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _parse_param(spec):
    if '=' not in spec:
        raise SystemExit(f'invalid --param {spec!r}: expected name=value')
    k, v = spec.split('=', 1)
    if not hasattr(Params, k):
        raise SystemExit(f'unknown --param {k!r}')
    t = type(getattr(Params, k))
    lv = v.strip().lower()
    if t is bool:
        if lv in ('1', 'true', 'yes', 'on'):
            return k, True
        if lv in ('0', 'false', 'no', 'off'):
            return k, False
        raise SystemExit(f'invalid boolean value {v!r} for --param {k}')
    if t is int:
        if lv in ('true', 'yes', 'on'):
            return k, 1
        if lv in ('false', 'no', 'off'):
            return k, 0
    return k, t(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('problem', help='input problem.json path')
    ap.add_argument('solution', help='output solution.json path')
    ap.add_argument('--pitch', type=float, default=0.05, help='routing grid pitch in mm (default: 0.05)')
    ap.add_argument('--backend', default='auto', choices=('auto', 'cpu', 'cuda', 'hip'),
                    help='compute backend (default: auto; prefers CUDA/HIP when available, else CPU)')
    ap.add_argument('--skip-net', action='append', default=[], help='net name to skip routing (repeatable)')
    ap.add_argument('--pour-net', action='append', default=[],
                    help="net whose copper pour on a routing layer counts as its plane (tracks end in it, no via)")
    ap.add_argument('--param', action='append', default=[], help='override router parameter name=value (repeatable)')
    ap.add_argument('--threads', type=int, default=1, help='CPU backend: worker threads (default: 1)')
    ap.add_argument('--save-routes', help='write a routes checkpoint (npz) after smoothing')
    ap.add_argument('--save-final', help='write a routes checkpoint (npz) of the final routes')
    ap.add_argument('--resume', help='start from a routes checkpoint: polish and later passes only')
    ap.add_argument('--device', type=int, default=None,
                    help='GPU backends: device index among the visible ones (default $GPUROUTE_DEVICE or 0)')
    ap.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    a = ap.parse_args()
    if a.threads < 1:
        raise SystemExit(f'--threads must be >= 1 (got {a.threads})')
    if a.pitch <= 0:
        raise SystemExit(f'--pitch must be > 0 (got {a.pitch})')
    backend = detect_backend() if a.backend == 'auto' else a.backend
    kw = dict(_parse_param(s) for s in a.param)
    t0 = time.perf_counter()
    with open(a.problem) as f:
        prob_d = json.load(f)
    if kw.get('via_pad_gap', -1.0) >= 0:
        prob_d.setdefault('rules', {})['via_pad_gap'] = kw['via_pad_gap']
    phys_on = bool(prob_d.get('physics')) and kw.get('physics', Params.physics)
    if phys_on:
        from .physics import prepare
        prepare(prob_d)
    prob = Problem(prob_d)
    model = Model(prob, a.pitch, skip_nets=a.skip_net, pour_nets=a.pour_net)
    t1 = time.perf_counter()
    if backend == 'cpu':
        from .core import CpuCore
        core = CpuCore(a.threads)
    elif backend in ('cuda', 'hip'):
        from .gpu import GpuCore
        core = GpuCore(backend, a.device)
        print(f'{backend}: {core.device}')
    else:
        raise SystemExit(f'unknown backend {backend}')
    r = Router(model, core, Params(**kw))
    ok = r.run(resume=a.resume, save=a.save_routes)
    if a.save_final:
        r.save_routes(a.save_final)
    sol = r.solution()
    if phys_on and ok:
        from . import physroute
        st = {}
        if r.p.current_vias:
            st['phys_via_arrays'] = physroute.expand_via_arrays(prob_d, sol)['expanded']
            c = physroute.add_current_vias(prob_d, sol)
            st.update(phys_current_vias=c['added'], phys_current_short=len(c['short']))
        if r.p.return_vias:
            c = physroute.add_return_vias(prob_d, sol)
            st.update(phys_return_vias=c['added'], phys_return_needed=c['needed'], phys_return_failed=c['failed'])
        sol['stats'].update(st)
    t2 = time.perf_counter()
    sol['stats'].update(backend=backend, pitch=a.pitch)
    timing = split_timing(sol)
    timing.update(model_s=t1 - t0, route_s=t2 - t1, wall_s=t2 - t0)
    sol['digest'] = digest(sol)
    with open(a.solution, 'w') as f:
        json.dump(sol, f)
    with open(timing_path(a.solution), 'w') as f:
        json.dump(timing, f)
    print(f"{a.solution}: {len(sol['tracks'])} tracks, {len(sol['vias'])} vias, {len(sol['unrouted'])} unrouted "
          f"islands, {len(sol['conflicts'])} nets in conflict; model {t1 - t0:.1f} s, route {t2 - t1:.1f} s "
          f"({r.stats['searches']:.0f} searches, {r.stats['search_s']:.1f} s in search, "
          f"{r.stats['expanded'] / 1e6:.1f} M states expanded); digest {sol['digest'][:16]}")
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
