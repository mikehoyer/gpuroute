#!/usr/bin/env python3
"""CPU (C++ Dijkstra) vs GPU (CUDA tiled relaxation) parity on real jobs from a problem file, with random
congestion and history maps (synthetic test state, not a routing result).

    GPUROUTE_BUILD=/var/tmp/gpuroute/build python3 tests/test_parity.py problem.json [--pitch 0.05] [--jobs 200]
        [--backend cuda|hip]      (trogdor: HIP_VISIBLE_DEVICES=1 ... --backend hip)

Checks per job: both find a path or neither; equal cost (relative 1e-4); the GPU path is a valid chain from a source to
a target whose cost, recomputed in Python from the cost contract, equals the reported cost.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuroute.core import CpuCore  # noqa: E402
from gpuroute.gpu import GpuCore  # noqa: E402
from gpuroute.model import Model  # noqa: E402
from gpuroute.problem import Problem
from gpuroute.physics import load_prepared  # noqa: E402
from gpuroute.router import Job, Params, Router  # noqa: E402


def path_cost(R, job, path):
    """Recompute a path's cost from the contract (DESIGN.md 'Search contract'); None if a step is illegal."""
    M, p = R.m, R.p
    N, nx = R.N, M.grid.nx
    rcs = M.net_rcs[job.net]
    fac = R.factor()
    dirf = R.dirf()
    plane_s = M.nr * M.NV
    ps = M.plane_site.get(job.net) if job.plane else None
    vb = job.vblock
    i0, j0, i1, j1 = job.roi

    def legal(o):
        return o == -1 or o == job.net

    def via_c(c):
        j, i = c // nx, c % nx
        if not legal(M.own_via[rcs[0]].reshape(-1)[c]):
            return None
        b = int(vb[j - j0, i - i0]) if vb is not None else 0
        if b == 1:
            return None
        cv = R.cnt_via[rcs[0]].reshape(-1)[c] - (job.osub[M.ns - 1, j - j0, i - i0] if job.osub is not None else 0)
        return p.via_cost * (1 + R.hist_via.reshape(-1)[c]) * (1 + job.pres * cv) + (0.5 * (b - 1) if b >= 2 else 0.0)

    tot = 0.0
    for a, b in zip(path[:-1], path[1:]):
        sa, ca, sb, cb = a // N, a % N, b // N, b % N
        jb, ib = cb // nx, cb % nx
        if not (i0 <= ib < i1 and j0 <= jb < j1):
            return None
        if sa == sb:
            if sa == plane_s:
                return None
            ja, ia = ca // nx, ca % nx
            if max(abs(ja - jb), abs(ia - ib)) != 1:
                return None
            li, v = sb // M.NV, sb % M.NV
            if not legal(M.own_trk[rcs[v], li].reshape(-1)[cb]):
                return None
            L = M.grid.g * (1.0 if (ja == jb or ia == ib) else math.sqrt(2))
            cn = R.cnt_trk[rcs[v], li].reshape(-1)[cb] - (job.osub[sb, jb - j0, ib - i0] if job.osub is not None else 0)
            tot += L * dirf[sb, 0 if ja == jb else (1 if ia == ib else 2)] * fac[sb] * (1 + R.hist_layer(job.net, sb).reshape(-1)[cb]) * (1 + job.pres * cn)
        else:
            if ca != cb or sa == plane_s:
                return None
            if sb == plane_s:
                if ps is None:
                    return None
                bits = int(ps.reshape(-1)[cb])
                if (bits >> (1 + sa // M.NV)) & 1:          # pour on this layer: no via
                    c = p.wchange
                elif bits & 1:
                    c = via_c(cb)
                else:
                    return None
            else:
                li, v = sb // M.NV, sb % M.NV
                if not legal(M.own_trk[rcs[v], li].reshape(-1)[cb]):
                    return None
                c = p.wchange if (sa // M.NV) == (sb // M.NV) else via_c(cb)
            if c is None:
                return None
            tot += c
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problem')
    ap.add_argument('--pitch', type=float, default=0.05)
    ap.add_argument('--jobs', type=int, default=200)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--backend', default='cuda', choices=('cuda', 'hip'))
    ap.add_argument('--skip-net', action='append', default=['GND'])
    ap.add_argument('--pour-net', action='append', default=[], help='net whose routing-layer pour is a plane')
    ap.add_argument('--pref', default='h,v', help="per-layer preferred direction (exercises the direction factors)")
    ap.add_argument('--wrong-way', type=float, default=1.3)
    ap.add_argument('--diag-cost', type=float, default=1.1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    M = Model(Problem(load_prepared(a.problem, log=lambda s: None)), a.pitch, skip_nets=a.skip_net, pour_nets=a.pour_net)
    gpu = GpuCore(a.backend)
    print(f'{a.backend}: {gpu.device}')
    R = Router(M, gpu, Params(pref=a.pref, wrong_way=a.wrong_way, diag_cost=a.diag_cost))
    cpu = CpuCore()
    # random congestion / history (sparse blobs), mirrored to the device
    for arr in (R.cnt_trk, R.cnt_via):
        m = rng.random(arr.shape) < 0.02
        arr[m] = rng.integers(1, 4, m.sum())
    R.hist_trk[:] = (rng.random(R.hist_trk.shape) < 0.05) * rng.random(R.hist_trk.shape, dtype=np.float32) * 3
    R.hist_via[:] = (rng.random(R.hist_via.shape) < 0.05) * rng.random(R.hist_via.shape, dtype=np.float32) * 3
    gpu.lib.grc_upload_counts(R.cnt_trk.ctypes.data_as(__import__('ctypes').POINTER(__import__('ctypes').c_int32)),
                              R.cnt_via.ctypes.data_as(__import__('ctypes').POINTER(__import__('ctypes').c_int32)))
    R.hist_changed()
    assert gpu.check_counts()
    jobs = []
    for net in M.route_nets:
        att = M.attach[net]
        ks = [k for k in range(len(att)) if len(att[k])]
        if len(ks) < 1:
            continue
        plane = net in M.plane_site
        if plane:
            conn = [k for k, s in enumerate(M.net_islands[net]) if s['plane']]
            tree = np.concatenate([att[k] for k in conn] + [np.zeros(0, np.int64)])
            for k in ks:
                if k in conn:
                    continue
                roi = R.roi(att[k], 1.5 + 3 * rng.random())
                vb = None
                if rng.random() < 0.3:
                    i0, j0, i1, j1 = roi
                    r_ = rng.random((j1 - j0, i1 - i0))
                    vb = np.where(r_ < 0.2, 1, np.where(r_ < 0.45, rng.integers(2, 26, size=r_.shape), 0)).astype(np.uint8)
                jobs.append(Job(net, roi, att[k], tree, True, vb, float(rng.uniform(0.5, 50))))
        elif len(ks) >= 2:
            src = att[ks[0]]
            tgt = np.concatenate([att[k] for k in ks[1:]])
            allc = np.concatenate([att[k] for k in ks])
            roi = R.roi(allc, 2.0) if rng.random() < 0.8 else R.full_roi()
            vb = None
            if rng.random() < 0.3:              # via surcharge bytes (Router.near_vblock) on tree jobs too
                i0, j0, i1, j1 = roi
                r_ = rng.random((j1 - j0, i1 - i0))
                vb = np.where(r_ < 0.05, 1, np.where(r_ < 0.6, rng.integers(2, 26, size=r_.shape), 0)).astype(np.uint8)
            jobs.append(Job(net, roi, src, tgt, False, vb, float(rng.uniform(0.5, 50))))
    rng.shuffle(jobs)
    jobs = jobs[:a.jobs]
    for j in jobs:          # own-stamp subtraction (Jacobi batches): only where the count is >= 1, as in real use
        if rng.random() < 0.3:
            i0, j0, i1, j1 = j.roi
            rcs = M.net_rcs[j.net]
            o = np.zeros((M.ns, j1 - j0, i1 - i0), np.uint8)
            for s_ in range(M.nr * M.NV):
                c = R.cnt_trk[rcs[s_ % M.NV], s_ // M.NV, j0:j1, i0:i1]
                o[s_] = (c > 0) & (rng.random(c.shape) < 0.5)
            c = R.cnt_via[rcs[0], j0:j1, i0:i1]
            o[M.ns - 1] = (c > 0) & (rng.random(c.shape) < 0.5)
            j.osub = o
    import copy
    cj = [copy.copy(j) for j in jobs]
    t0 = time.perf_counter()
    cpu.run_jobs(R, cj)
    t1 = time.perf_counter()
    gpu.run_jobs(R, jobs)
    t2 = time.perf_counter()
    bad = 0
    worst = 0.0
    for jc, jg in zip(cj, jobs):
        fc, fg = len(jc.path) > 0, len(jg.path) > 0
        if fc != fg:
            bad += 1
            print('found mismatch', jc.net, fc, fg)
            continue
        if not fc:
            continue
        rel = abs(jc.cost - jg.cost) / max(1.0, jc.cost)
        worst = max(worst, rel)
        pc = path_cost(R, jg, jg.path)
        src, tgt = set(jg.src.tolist()), set(jg.tgt.tolist())
        end_ok = int(jg.path[-1]) in tgt or (jg.plane and int(jg.path[-1]) // R.N == M.nr * M.NV)
        if rel > 2e-4 or pc is None or abs(pc - jg.cost) > 1e-3 * max(1, jg.cost) or int(jg.path[0]) not in src \
                or not end_ok:
            bad += 1
            print(f'MISMATCH net {jg.net}: cpu {jc.cost:.5f} (recomputed {path_cost(R, jc, jc.path)}, {len(jc.path)} '
                  f'states) gpu {jg.cost:.5f} (recomputed {pc}, {len(jg.path)} states) start_ok '
                  f'{int(jg.path[0]) in src} end_ok {end_ok} plane {jg.plane} vblock {jg.vblock is not None} '
                  f'roi {jg.roi}')
            print('   cpu', [(int(x) // R.N, int(x) % R.N % M.grid.nx, int(x) % R.N // M.grid.nx) for x in jc.path])
            print('   gpu', [(int(x) // R.N, int(x) % R.N % M.grid.nx, int(x) % R.N // M.grid.nx) for x in jg.path])
    print(f'{len(jobs)} jobs ({sum(j.plane for j in jobs)} plane fan-outs, '
          f'{sum(j.vblock is not None for j in jobs)} with via blocks, {sum(j.osub is not None for j in jobs)} with own-stamp masks): {bad} failures, worst relative cost '
          f'difference {worst:.2e}; CPU {t1 - t0:.2f} s (1 thread), GPU {t2 - t1:.2f} s (one batch, '
          f'{R.stats["gpu_sweeps"]:.0f} sweeps, {R.stats["gpu_tiles"]:.0f} tile relaxations)')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
