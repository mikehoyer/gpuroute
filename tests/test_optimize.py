#!/usr/bin/env python3
"""Geometry edits of the post-route clean-up (gpuroute/optimize.py) on synthetic cell runs (no board, every cell
legal): micro-chamfer growth, plain 90-degree chamfers, staircase straightening.

    python3 tests/test_optimize.py
"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuroute.optimize import Cleaner, BusSpacer, pieces  # noqa: E402
from gpuroute.router import Router  # noqa: E402

NX = NY = 200


class FreeCleaner(BusSpacer):
    def __init__(self):
        grid = SimpleNamespace(nx=NX, ny=NY)
        M = SimpleNamespace(grid=grid, nr=2, NV=1)
        self.R = SimpleNamespace(m=M, N=NX * NY, octi_cells=Router.octi_cells)
        self.M, self.N, self.nx, self.ny = M, NX * NY, NX, NY
        self.plane = 2
        from collections import Counter
        self.why = Counter()
        self.blocked = set()

    def legal(self, net, s, cells):
        return not any(c in self.blocked for c in cells)


def walk(start, steps):
    """Cells from start (i, j) along steps [(di, dj, n)]."""
    i, j = start
    out = [j * NX + i]
    for di, dj, n in steps:
        for _ in range(n):
            i += di
            j += dj
            out.append(j * NX + i)
    return out


def shape(cells):
    return [(k, b - a) for k, a, b in pieces(cells, NX)]


def main():
    C = FreeCleaner()
    fails = 0
    # 1. a corner with a one-cell chamfer (what the polish leaves) grows to the 10-cell maximum
    run = walk((20, 20), [(1, 0, 30), (1, 1, 1), (0, 1, 30)])
    new = next(C.chamfer(0, 0, run, set(), 0, 10), None)
    ok = new is not None and shape(new) == [(0, 21), (4, 10), (2, 21)] and (new[0], new[-1]) == (run[0], run[-1])
    print('micro-chamfer grown:', ok, shape(new) if new else None)
    fails += not ok
    # 2. a plain 90-degree corner gets a chamfer
    run = walk((20, 20), [(1, 0, 30), (0, 1, 30)])
    new = next(C.chamfer(0, 0, run, set(), 0, 10), None)
    ok = new is not None and shape(new) == [(0, 20), (4, 10), (2, 20)]
    print('90-degree chamfered:', ok, shape(new) if new else None)
    fails += not ok
    # 3. a chamfer already at the maximum is left alone
    run = walk((20, 20), [(1, 0, 30), (1, 1, 10), (0, 1, 30)])
    ok = next(C.chamfer(0, 0, run, set(), 0, 10), None) is None
    print('full chamfer kept:', ok)
    fails += not ok
    # 4. a staircase of 1-cell steps between two long runs becomes a 45-degree run
    st = []
    for _ in range(8):
        st += [(1, 0, 1), (0, 1, 1)]
    run = walk((20, 20), [(1, 0, 20)] + st + [(0, 1, 20)])
    new = next(C.destair(0, 0, run, set(), 0, 3), None)
    ok = new is not None and all(k in (0, 2, 4) for k, _ in shape(new)) and len(shape(new)) <= 3 \
        and (new[0], new[-1]) == (run[0], run[-1])
    print('staircase straightened:', ok, shape(new) if new else None)
    fails += not ok
    # 5. a pinned cell inside the staircase blocks the edit
    pin = {(0, run[25])}
    ok = all(run[25] in n for n in C.destair(0, 0, run, pin, 0, 3))
    print('pinned staircase cell kept:', ok)
    fails += not ok
    # 6. 25 Oct: diagonal / orthogonal micro-stairs (smoothing's approximation of a slope of ~40 degrees) become one
    #    octilinear 2-segment path
    st = []
    for _ in range(6):
        st += [(1, 1, 3), (1, 0, 1)]
    run = walk((20, 20), [(1, 0, 20)] + st + [(0, 1, 20)])
    new = next(C.destair(0, 0, run, set(), 0, 4), None)
    ok = new is not None and len(shape(new)) <= 4 and (new[0], new[-1]) == (run[0], run[-1])
    print('diagonal micro-stair straightened:', ok, shape(new) if new else None)
    fails += not ok
    # 7. lateral shift of the middle piece of a U (corners slide along the legs): offset +3 and -3
    run = walk((50, 50), [(0, 1, 20), (1, 0, 30), (0, -1, 20)])
    out = []
    for d in (3, -3):
        new = C.shift(run, 1, d)
        out.append(new is not None and shape(new) == [(2, 20 + d), (0, 30), (3, 20 + d)]
                   and (new[0], new[-1]) == (run[0], run[-1]))
    # with 45-degree legs the piece keeps its direction and the legs keep theirs
    run = walk((50, 50), [(1, 1, 10), (1, 0, 30), (1, -1, 10)])
    new = C.shift(run, 1, 2)
    out.append(new is not None and [k for k, _ in shape(new)] == [4, 0, 5] and (new[0], new[-1]) == (run[0], run[-1]))
    ok = all(out)
    print('lateral piece shift:', ok, out)
    fails += not ok
    # 8. end-piece shift (pad-terminated straight run): preserves exact endpoints with crisp 45-degree dog-legs
    run = walk((50, 20), [(0, 1, 60)])
    ep_ok = []
    for d in (4, -4):
        new = C.shift(run, 0, d)
        ep_ok.append(new is not None and (new[0], new[-1]) == (run[0], run[-1])
                     and len(shape(new)) == 5 and all(k in (2, 4, 5, 6, 7) for k, _ in shape(new)))
    ok = all(ep_ok)
    print('end-piece 45-deg dog-leg shift:', ok, ep_ok)
    fails += not ok

    # 5. reduce_bends collapses redundant 3-piece S-bend (vert, diag, vert) -> 2 pieces without introducing 90-deg turns
    sbend = C.line(10, 10, 10, 16) + C.line(10, 16, 15, 21) + C.line(15, 21, 15, 24)
    sbend = [10 * NX + 10] + sbend
    rb = next(C.reduce_bends(1, 0, sbend, set(), 0), None)
    ok_rb = rb is not None and (rb[0], rb[-1]) == (sbend[0], sbend[-1]) and len(shape(rb)) == 2
    chamf = [10 * NX + 10] + C.line(10, 10, 16, 10) + C.line(16, 10, 20, 14) + C.line(20, 14, 20, 22)
    # With an obstacle inside the bend (why a chamfered 90 exists), reduce_bends must preserve the chamfer (never revert to 90)
    C.blocked = {14 * NX + 14, 16 * NX + 16, 12 * NX + 10}
    rb_keep = next(C.reduce_bends(1, 0, chamf, set(), 0), None)
    C.blocked = set()
    ok_keep = rb_keep is None
    print('reduce_bends S-bend & chamfer preserve:', ok_rb and ok_keep, (shape(rb) if rb else None), rb_keep is None)
    fails += not (ok_rb and ok_keep)

    # 10. long-run staircase across open space (straight -> short diag -> long straight -> short diag -> straight)
    #     collapses to a single jog (2 pieces) even when the middle straight piece is >> step_cells
    long_stair = walk((20, 20), [(0, 1, 40), (1, 1, 4), (0, 1, 50), (1, 1, 4), (0, 1, 40)])
    ds_long = next(C.destair(0, 0, long_stair, set(), 0, 3), None)
    ok_long = (ds_long is not None and (ds_long[0], ds_long[-1]) == (long_stair[0], long_stair[-1])
               and len(shape(ds_long)) == 2)
    print('long-run staircase collapsed (5 -> 2):', ok_long, shape(ds_long) if ds_long else None)
    fails += not ok_long

    # 11. long-run staircase with obstacles near both ends (blocking 2-segment candidates) still collapses
    #     into a single 3-segment straight -> combined diag -> straight path (5 -> 3 pieces)
    #     Block diag-first from (20,20) at (22,22) and diag-last into (28,158) at (26,156)
    C.blocked = {22 * NX + 22, 156 * NX + 26}
    ds_3seg = next(C.destair(0, 0, long_stair, set(), 0, 3), None)
    C.blocked = set()
    ok_3seg = (ds_3seg is not None and (ds_3seg[0], ds_3seg[-1]) == (long_stair[0], long_stair[-1])
               and len(shape(ds_3seg)) == 3)
    print('corner-blocked long staircase collapsed (5 -> 3):', ok_3seg, shape(ds_3seg) if ds_3seg else None)
    fails += not ok_3seg

    # 12. 7-piece staircase with an obstacle forcing the first jog still collapses the remaining 2 jogs via sub-run
    stair7 = walk((20, 20), [(0, 1, 20), (1, 1, 4), (0, 1, 30), (1, 1, 4), (0, 1, 30), (1, 1, 4), (0, 1, 20)])
    # Block every path that tries to pull the first jog rightward or downward across (21..24, 38..42)
    C.blocked = {40 * NX + 25, 45 * NX + 23, 50 * NX + 21, 55 * NX + 20, 30 * NX + 24, 22 * NX + 22}
    ds_sub = next(C.destair(0, 0, stair7, set(), 0, 3), None)
    C.blocked = set()
    ok_sub = (ds_sub is not None and (ds_sub[0], ds_sub[-1]) == (stair7[0], stair7[-1])
              and len(shape(ds_sub)) < len(shape(stair7)))
    print('partial-obstacle 7-piece staircase sub-run collapsed:', ok_sub,
          len(shape(stair7)), '->', len(shape(ds_sub)) if ds_sub else None)
    fails += not ok_sub

    # 13. destair must not introduce a 90-degree corner against an adjacent perpendicular piece
    #     (0, 1) [down] -> (1, 1) [SE] -> (1, 0) [right] -> (1, 1) [SE] -> (1, 0) [right]
    #     replacing the last 4 pieces with (1, 0) first would create a 90-deg turn after (0, 1); must put (1, 1) first
    adj90 = walk((20, 20), [(0, 1, 15), (1, 1, 4), (1, 0, 25), (1, 1, 4), (1, 0, 25)])
    ds_90 = next(C.destair(0, 0, adj90, set(), 0, 3), None)
    ok_90 = (ds_90 is not None and (ds_90[0], ds_90[-1]) == (adj90[0], adj90[-1])
             and len(shape(ds_90)) == 3 and C._bad_turns(pieces(ds_90, NX)) == (0, 0))
    print('destair avoids introducing 90-deg corner:', ok_90, shape(ds_90) if ds_90 else None)
    fails += not ok_90

    # 14. 5-piece Z-bump in open space (straight -> +45 -> straight -> -45 -> straight) collapses to 1 straight piece
    zbump = walk((20, 20), [(0, 1, 20), (1, 1, 4), (0, 1, 20), (-1, 1, 4), (0, 1, 20)])
    rb_z = next(C.reduce_bends(1, 0, zbump, set(), 0), None)
    ok_zb = (rb_z is not None and (rb_z[0], rb_z[-1]) == (zbump[0], zbump[-1]) and len(shape(rb_z)) == 1)
    print('reduce_bends 5-piece Z-bump collapsed (5 -> 1):', ok_zb, shape(rb_z) if rb_z else None)
    fails += not ok_zb

    # 15. dg-st-dg staircase where only a non-quarter split (sp=10 of m=24) threads between obstacles
    dg_stair = walk((10, 80), [(0, -1, 15), (1, -1, 15), (1, 0, 50), (1, -1, 9), (1, 0, 50)])
    # Endpoints of the 4-piece staircase (pieces 1..4): (10, 65) -> (134, 41), m=24, r=100.
    # Block every horizontal row y in 41..65 EXCEPT y = 65 - 10 = 55 at x = 70 (forcing dg-st-dg sp=10).
    C.blocked = {y * NX + 70 for y in range(41, 66) if y != 55}
    ds_dg = next(C.destair(0, 0, dg_stair, set(), 0, 3), None)
    C.blocked = set()
    ok_dg = (ds_dg is not None and (ds_dg[0], ds_dg[-1]) == (dg_stair[0], dg_stair[-1])
             and len(shape(ds_dg)) == 4 and C._bad_turns(pieces(ds_dg, NX)) == (0, 0))
    print('dg-st-dg fine-split staircase collapsed (5 -> 4):', ok_dg, shape(ds_dg) if ds_dg else None)
    fails += not ok_dg

    # 16. 60-piece completely-blocked staircase worst case must finish quickly (no O(run_len^4) stall)
    import time
    blk_stair = walk((10, 10), [(0, 1, 3), (1, 1, 2)] * 30)
    run_set = set(blk_stair)
    C.blocked = {j * NX + i for j in range(0, NX) for i in range(0, NX) if (j * NX + i) not in run_set}
    t0 = time.perf_counter()
    ds_blk = list(C.destair(0, 0, blk_stair, set(), 0, 3))
    dt_blk = time.perf_counter() - t0
    C.blocked = set()
    ok_perf = (len(ds_blk) == 0 and dt_blk < 0.25)
    print(f'60-piece blocked staircase worst-case fast ({dt_blk:.3f} s < 0.25 s):', ok_perf)
    fails += not ok_perf

    print('test_optimize:', 'PASS' if not fails else f'{fails} FAIL')
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main())
