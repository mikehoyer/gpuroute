#!/usr/bin/env python3
"""Direction-aware search (polish): CPU reference gr_search_dir vs the GPU twin (grc_search_dir_batch), on real jobs
from a problem file with random hard occupancy, history, first-move masks (sources) and arrival masks (targets)
(synthetic test state, not a routing result).

    HIP_VISIBLE_DEVICES=1 python3 tests/test_parity_dir.py problem.json --backend hip [--jobs 120] [--seed 3]

Per job: both find a path or neither; equal cost (relative 2e-4); the GPU path, recomputed in Python from the
contract (cpu_core.cpp gr_search_dir header), is legal, starts at a source, ends at an accepted target and costs what
the GPU reported.
"""
import argparse
import copy
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuroute.core import CpuCore, target_box  # noqa: E402
from gpuroute.gpu import GpuCore, run_jobs_dir  # noqa: E402
from gpuroute.model import Model  # noqa: E402
from gpuroute.problem import Problem
from gpuroute.physics import load_prepared  # noqa: E402
from gpuroute.router import ANG, STEP_K, Job, Params, Router  # noqa: E402


def via_block(rng, roi):
    """Random via-block bytes: 0 free, 1 no via (10 %), 2..25 via with a (b - 1) * 0.5 mm surcharge (30 %)."""
    i0, j0, i1, j1 = roi
    r = rng.random((j1 - j0, i1 - i0))
    vb = np.zeros(r.shape, np.uint8)
    vb[r < 0.4] = rng.integers(2, 26, size=int((r < 0.4).sum())).astype(np.uint8)
    vb[r < 0.1] = 1
    return vb


def dir_cost(R, j, path):
    """Cost of a direction-aware path per the contract, or a string saying why it is illegal."""
    M, p = R.m, R.p
    N, nx = R.N, M.grid.nx
    g = M.grid.g
    rcs = M.net_rcs[j.net]
    fac, dirf = R.factor(), R.dirf()
    plane_s = M.nr * M.NV
    i0, j0, i1, j1 = j.roi
    ps = M.plane_site.get(j.net) if j.plane else None
    smask = {int(a): int(b) for a, b in zip(j.src, j.smask)} if j.smask is not None else {}
    tset = {int(a) for a in j.tgt}
    tmask = {int(a): int(b) for a, b in zip(j.tgt, j.tmask)} if j.tmask is not None else {}

    def legal(s, c):
        li, v = s // M.NV, s % M.NV
        if v > 0 and not R.net_allows_neck(j.net):
            return False
        o = M.own_trk[rcs[v], li].reshape(-1)[c]
        return (o == -1 or o == j.net) and (R.cnt_trk[rcs[v], li].reshape(-1)[c] <= 0 or j.pres > 0)

    def soft(s, c):
        li, v = s // M.NV, s % M.NV
        n = R.cnt_trk[rcs[v], li].reshape(-1)[c]
        return 1 + j.pres * n if n > 0 else 1.0

    wch = R.pol_wchange()
    vtc = R.vt_costs(R.pol_via_cost(j.net))

    def is_pth_portal(c):
        if j.vblock is None:
            return False
        jj, ii = c // nx, c % nx
        return int(j.vblock[0, jj - j0, ii - i0] if j.vblock.ndim == 3 else j.vblock[jj - j0, ii - i0]) == 255

    def via_c_layers(c, la, lb):
        jj, ii = c // nx, c % nx
        need = (1 << la) | (1 << lb)
        best = None
        for vt in range(M.nvt):
            if (int(M.vt_rl_mask[vt]) & need) != need:
                continue
            o = M.own_via_vt[rcs[0], vt].reshape(-1)[c]
            n = R.cnt_via_vt[rcs[0], vt].reshape(-1)[c]
            vb = int(j.vblock[vt, jj - j0, ii - i0] if j.vblock.ndim == 3 else j.vblock[jj - j0, ii - i0]) if j.vblock is not None else 0
            if not ((o == -1 or o == j.net) and (n <= 0 or j.pres > 0) and vb != 1):
                continue
            cand = float(vtc[vt]) * (1 + j.pres * n if n > 0 else 1.0) + (0.5 * (vb - 1) if 2 <= vb < 255 else 0.0)
            if best is None or cand < best:
                best = cand
        return best

    def via_c_plane(c, la, bits):
        jj, ii = c // nx, c % nx
        lbit = 1 << la
        best = None
        for vt in range(M.nvt):
            if not ((int(M.vt_rl_mask[vt]) & lbit) and (bits & int(M.vt_plane_mask[vt]))):
                continue
            o = M.own_via_vt[rcs[0], vt].reshape(-1)[c]
            n = R.cnt_via_vt[rcs[0], vt].reshape(-1)[c]
            vb = int(j.vblock[vt, jj - j0, ii - i0] if j.vblock.ndim == 3 else j.vblock[jj - j0, ii - i0]) if j.vblock is not None else 0
            if not ((o == -1 or o == j.net) and (n <= 0 or j.pres > 0) and vb != 1):
                continue
            cand = float(vtc[vt]) * (1 + j.pres * n if n > 0 else 1.0) + (0.5 * (vb - 1) if 2 <= vb < 255 else 0.0)
            if best is None or cand < best:
                best = cand
        return best

    if int(path[0]) not in set(int(a) for a in j.src):
        return 'start not a source'
    head = 8
    tot = 0.0
    for a, b in zip(path[:-1], path[1:]):
        a, b = int(a), int(b)
        sa, ca, sb, cb = a // N, a % N, b // N, b % N
        jb, ib = cb // nx, cb % nx
        if not (i0 <= ib < i1 and j0 <= jb < j1):
            return 'outside roi'
        if sa == sb:
            if sa == plane_s:
                return 'move on plane'
            k = STEP_K.get((ib - ca % nx, jb - ca // nx))
            if k is None:
                return 'not a neighbour'
            if not legal(sb, cb):
                return 'illegal cell'
            if head == 8:
                if not (smask.get(a, 0xFF) >> k) & 1:
                    return 'first move masked'
                bend = p.bexit if k >= 4 else 0.0
            else:
                t = abs(ANG[head] - ANG[k])
                t = min(t, 8 - t)
                if t >= 3:
                    return 'turn > 90'
                bend = (0.0, p.b45, p.b90)[t]
            c = g * (1.0 if k < 4 else math.sqrt(2)) * dirf[sb, 0 if k < 2 else (1 if k < 4 else 2)] * fac[sb] * \
                (1 + R.hist_layer(j.net, sb).reshape(-1)[cb]) * soft(sb, cb) + bend
            if b in tset and k >= 4:
                c += p.bexit
            tot += c
            head = k
        else:
            if ca != cb or sa == plane_s:
                return 'bad transition'
            pth = is_pth_portal(cb)
            if sb == plane_s:
                if ps is None:
                    return 'no plane'
                bits = int(ps.reshape(-1)[cb])
                if (bits >> int(M.rl_phys[sa // M.NV])) & 1:
                    tot += wch
                elif pth and bits != 0:
                    pass
                else:
                    vc = via_c_plane(cb, sa // M.NV, bits)
                    if vc is None:
                        return 'no plane entry'
                    tot += vc
                head = 8
            else:
                if not legal(sb, cb):
                    return 'illegal transition cell'
                if sa // M.NV == sb // M.NV:
                    tot += wch
                elif pth:
                    if (sa % M.NV) != (sb % M.NV):
                        tot += wch
                    head = 8
                else:
                    vc = via_c_layers(cb, sa // M.NV, sb // M.NV)
                    if vc is None:
                        return 'via not allowed'
                    tot += vc
                    if not p.via_head:
                        head = 8                         # (via_head: the heading carries through the via)
    last = int(path[-1])
    if last // N == plane_s:
        return tot if ps is not None else 'plane end without plane'
    if last not in tset:
        return 'end not a target'
    if head != 8 and not (tmask.get(last, 0xFF) >> head) & 1:
        return 'arrival heading masked'
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problem')
    ap.add_argument('--pitch', type=float, default=0.05)
    ap.add_argument('--jobs', type=int, default=120)
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--backend', default='hip', choices=('cuda', 'hip'))
    ap.add_argument('--pour-net', action='append', default=['/+5V'])
    ap.add_argument('--pres', type=float, default=0.0, help='soft occupancy (shove trials) instead of hard')
    ap.add_argument('--plane-prob', type=float, default=0.5, help='share of plane nets tested as fan-outs')
    ap.add_argument('--via-head', type=int, default=0, help='heading carried through vias (Params.via_head)')
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    M = Model(Problem(load_prepared(a.problem, log=lambda s: None)), a.pitch, pour_nets=a.pour_net)
    gpu = GpuCore(a.backend)
    print(f'{a.backend}: {gpu.device}')
    R = Router(M, gpu, Params(pref='-,v', wrong_way=1.3, diag_cost=1.6, b45=0.8, b90=2.0, bexit=0.8, via_cost=2.0, via_head=a.via_head,
                              pour_penalty=3.0))
    cpu = CpuCore()
    # hard occupancy: sparse blobs of other nets' copper; history on top of the pour floor
    for arr in (R.cnt_trk, R.cnt_via_vt):
        m = rng.random(arr.shape) < 0.01
        arr[m] = 1
    R.hist_trk += (rng.random(R.hist_trk.shape) < 0.05) * rng.random(R.hist_trk.shape, dtype=np.float32) * 2
    import ctypes
    i32 = ctypes.POINTER(ctypes.c_int32)
    gpu.lib.grc_upload_counts(R.cnt_trk.ctypes.data_as(i32), R.cnt_via_vt.ctypes.data_as(i32))
    R.hist_changed()
    jobs = []
    for net in M.route_nets:
        att = M.attach[net]
        ks = [k for k in range(len(att)) if len(att[k])]
        if not ks:
            continue
        if net in M.plane_site and rng.random() < a.plane_prob:
            conn = [k for k, s in enumerate(M.net_islands[net]) if s['plane']]
            tree = np.concatenate([att[k] for k in conn] + [np.zeros(0, np.int64)])
            for k in ks:
                if k in conn:
                    continue
                roi = R.roi(att[k], 1.5 + 3 * rng.random())
                vb = None
                if rng.random() < 0.3:
                    i0, j0, i1, j1 = roi
                    vb = via_block(rng, roi)
                jobs.append(Job(net, roi, att[k], tree, True, vb, a.pres))
        elif len(ks) >= 2:
            src = att[ks[0]]
            tgt = np.concatenate([att[k] for k in ks[1:]])
            roi = R.roi(np.concatenate([att[k] for k in ks]), 1.0 + 3 * rng.random())
            j = Job(net, roi, src, tgt, False, via_block(rng, roi) if rng.random() < 0.4 else None, a.pres)
            j.tboxes = np.array([R.cell_box(att[k]) for k in ks[1:]], np.int32)
            jobs.append(j)
    rng.shuffle(jobs)
    jobs = jobs[:a.jobs]
    for j in jobs:                     # random first-move / arrival masks on part of the jobs
        if rng.random() < 0.5:
            j.smask = np.where(rng.random(len(j.src)) < 0.5, 0xFF,
                               rng.integers(0, 256, len(j.src))).astype(np.uint8)
            j.tmask = np.where(rng.random(len(j.tgt)) < 0.5, 0xFF,
                               rng.integers(0, 256, len(j.tgt))).astype(np.uint8)
    p = R.p
    cj = [copy.copy(j) for j in jobs]
    t0 = time.perf_counter()
    for j in cj:
        ps = M.plane_site.get(j.net) if j.plane else None
        vb = np.ascontiguousarray(j.vblock) if j.vblock is not None else None
        via_c = R.pol_via_cost(j.net)
        j.path, j.cost, _ = cpu.search_dir(R.S(j.net), j.net, j.roi, j.src, j.tgt, via_c, R.pol_wchange(), M.grid.g,
                                           p.b45, p.b90, p.bexit, ps, vb, target_box(R, j), j.smask, j.tmask,
                                           j.pres, via_head=p.via_head, vt_cost=R.vt_costs(via_c))
    t1 = time.perf_counter()
    half = len(jobs) // 2
    for k in range(0, half, 8):                # first half in batches of 8 (as plane rounds), the rest one by one
        run_jobs_dir(gpu, R, jobs[k:min(k + 8, half)])
    for j in jobs[half:]:
        run_jobs_dir(gpu, R, [j])
    t2 = time.perf_counter()
    bad, worst, found = 0, 0.0, 0
    for jc, jg in zip(cj, jobs):
        fc, fg = len(jc.path) > 0, len(jg.path) > 0
        if fc != fg:
            bad += 1
            print('found mismatch', jc.net, jc.plane, fc, fg, jc.cost, jg.cost)
            continue
        if not fc:
            continue
        found += 1
        rel = abs(jc.cost - jg.cost) / max(1.0, jc.cost)
        worst = max(worst, rel)
        rc = dir_cost(R, jg, jg.path)
        rcc = dir_cost(R, jc, jc.path)
        if rel > 2e-4 or isinstance(rc, str) or abs(rc - jg.cost) > 1e-3 * max(1, jg.cost):
            bad += 1
            print(f'MISMATCH net {jg.net} plane {jg.plane}: cpu {jc.cost:.5f} (recomputed {rcc}) gpu {jg.cost:.5f} '
                  f'(recomputed {rc}), {len(jc.path)} / {len(jg.path)} states, masks {jg.smask is not None}')
    print(f'{len(jobs)} direction-aware jobs ({sum(j.plane for j in jobs)} plane fan-outs, '
          f'{sum(j.smask is not None for j in jobs)} with masks, {found} paths): {bad} failures, worst relative cost '
          f'difference {worst:.2e}; CPU {t1 - t0:.2f} s, GPU {t2 - t1:.2f} s; pres {a.pres}, mean cost '
          f'{np.mean([j.cost for j in jobs if len(j.path)]):.4f}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
