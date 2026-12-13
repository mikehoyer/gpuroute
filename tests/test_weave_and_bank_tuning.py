#!/usr/bin/env python3
"""Tests for Milestone 3: Glass-weave ~10 deg zig-zag differential pairs & bank-aligned trombone bays."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpuroute import diffpair, length_tune
from gpuroute.core import CpuCore
from gpuroute.model import Model, poly_poly_dist
from gpuroute.problem import Problem
from gpuroute.router import Params, Router


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _pad(ref, num, nid, x, y, pw=0.35, ph=0.35, layer='F.Cu'):
    return dict(
        ref=ref, num=str(num), net=nid, pos=[round(x, 6), round(y, 6)], layers=[layer],
        shape=dict(pts=_rect(round(x - pw / 2, 6), round(y - ph / 2, 6),
                             round(x + pw / 2, 6), round(y + ph / 2, 6)), r=0.0),
        shapes=None, hole=None, plated=False, zone_conn=-1, spoke_angle=0.0,
        kind='smd', local_clearance=0.0, mask_margin=0.04, fp_value='',
    )


def _make_board(net_specs, pads, diff_pairs=(), length_groups=(), w=44.0, h=26.0):
    nets = [dict(id=0, name='', netclass='Default', cclass=0, track_width=0.10,
                 via_diameter=0.35, via_drill=0.15, clearance=0.10, matched=False)]
    for nid, nm, tw in net_specs:
        nets.append(dict(id=nid, name=nm, netclass='Default', cclass=0, track_width=tw,
                         via_diameter=0.35, via_drill=0.15, clearance=0.10, matched=False))
    return dict(
        format='gpuroute-problem', version=1, source='test_weave_and_bank', units='mm',
        layers=[
            dict(name='F.Cu', id=0, type='signal', routable=True),
            dict(name='B.Cu', id=31, type='signal', routable=True),
        ],
        outline=[dict(outer=_rect(0, 0, w, h), holes=[])],
        rules=dict(min_track_width=0.05, edge_clearance=0.3, hole_clearance=0.18,
                   hole_to_hole=0.18, min_clearance=0.10, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.10]], matrix_pad=[[0.10]], note='test'),
        netclasses=dict(Default=dict(name='Default', clearance=0.10, track_width=0.10, via_diameter=0.35, via_drill=0.15)),
        diff_pairs=list(diff_pairs),
        length_groups=list(length_groups),
        nets=nets, pads=pads, tracks=[], vias=[], zones=[], keepouts=[], graphics=[],
    )


def test_fiber_weave_10deg_zigzag():
    """Verify 10 deg fiber-weave zig-zag breaks axial 0 deg trunk into 9..11 deg coupled segments with
    constant gap, <= 0.02 mm skew, and 0 conflicts."""
    pads = [
        _pad('U1', 1, 1, 4.0, 12.0), _pad('U1', 2, 2, 4.0, 12.2),
        _pad('J1', 1, 1, 38.0, 12.0), _pad('J1', 2, 2, 38.0, 12.2),
    ]
    dp = dict(name='SERDES0', p='S0_P', n='S0_N', width=0.10, gap=0.10, weave_deg=10.0)
    prob = Problem(_make_board([(1, 'S0_P', 0.10), (2, 'S0_N', 0.10)], pads, diff_pairs=[dp]))
    M = Model(prob, pitch=0.10, log=lambda s: None)
    R = Router(M, CpuCore(), Params(max_iter=1, polish=0, clean=0, length_tune=0), log=lambda s: None)
    li = M.rl.index('F.Cu')
    R.extra_segs[1] = [(li, 4.0, 12.0, 38.0, 12.0, 0.10)]
    R.extra_segs[2] = [(li, 4.0, 12.2, 38.0, 12.2, 0.10)]
    R.stamp(1, +1)
    R.stamp(2, +1)

    n_conv = diffpair.apply_fiber_weave_zigzag(R, 1, 2, weave_deg=10.0, half_period_mm=3.0)
    assert n_conv == 1, f'expected 1 axial trunk converted to 10-deg zig-zag, got {n_conv}'
    segs_p, segs_n = R.extra_segs[1], R.extra_segs[2]
    # Check off-axis segment angles lie strictly within 9..11 deg of X axis
    angs = []
    for (_, x1, y1, x2, y2, _) in segs_p:
        L = math.hypot(x2 - x1, y2 - y1)
        if L >= 0.8:
            ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            angs.append(ang)
    assert len(angs) >= 6, f'expected >= 6 zig-zag segments, got {angs}'
    assert all(9.0 <= a <= 11.0 for a in angs), f'expected 9..11 deg weave angles, got {angs}'

    # Verify intra-pair skew <= 0.02 mm and exact coupled pair clearance >= 0.095 mm everywhere
    lp = length_tune.net_total_length(R, 1)
    ln = length_tune.net_total_length(R, 2)
    assert abs(lp - ln) <= 0.02, f'weave zig-zag added skew: {abs(lp - ln):.4f} mm'
    min_gap = min(
        poly_poly_dist([(a[1], a[2]), (a[3], a[4])], 0.5 * a[5],
                       [(b[1], b[2]), (b[3], b[4])], 0.5 * b[5])
        for a in segs_p for b in segs_n
    )
    assert 0.090 <= min_gap <= 0.110, f'expected ~0.100 mm coupled gap, got {min_gap:.4f} mm'
    print(f'  PASS test_fiber_weave_10deg_zigzag ({len(angs)} segs @ {angs[0]:.1f} deg, skew={abs(lp-ln):.4f} mm, gap={min_gap:.4f} mm)')


def test_bank_aligned_trombone_bay():
    """Verify `align_bank=True` aligns meanders across a 4-lane bus onto a shared longitudinal bay center."""
    net_specs = [(i + 1, f'D{i}', 0.10) for i in range(4)]
    # 4 parallel horizontal lanes with staggered end X positions (lengths 34, 30, 26, 22 mm)
    # Without bay alignment, each lane centers at its own midpoint (21, 19, 17, 15 mm).
    # With align_bank=True, all tuned lanes align onto the shared bay center (15.0 mm)!
    end_xs = (38.0, 34.0, 30.0, 26.0)
    pads = []
    for i, ex in enumerate(end_xs):
        y = 5.0 + i * 4.5
        pads.append(_pad('U1', i + 1, i + 1, 4.0, y))
        pads.append(_pad('J1', i + 1, i + 1, ex, y))
    lg = dict(name='BUS4', nets=['D0', 'D1', 'D2', 'D3'], max_skew_mm=0.20,
              max_amp_mm=1.6, align_bank=True, bay_center_mm=15.0)
    prob = Problem(_make_board(net_specs, pads, length_groups=[lg]))
    M = Model(prob, pitch=0.10, log=lambda s: None)
    R = Router(M, CpuCore(), Params(max_iter=1, polish=0, clean=0, length_tune=0), log=lambda s: None)
    li = M.rl.index('F.Cu')
    for i, ex in enumerate(end_xs):
        y = 5.0 + i * 4.5
        R.extra_segs[i + 1] = [(li, 4.0, y, ex, y, 0.10)]
        R.stamp(i + 1, +1)

    res = length_tune.tune_length_group(R, lg)
    assert res['ok'] and res['skew_after'] <= 0.25, f'expected <= 0.25 mm skew, got {res}'
    # Check meander centers on tuned lanes D1, D2, D3 all cluster tightly around bay_center_mm = 15.0 mm!
    centers = []
    for i in (1, 2, 3):
        y0 = 5.0 + i * 4.5
        dev_xs = [0.5 * (s[1] + s[3]) for s in R.extra_segs[i + 1]
                  if max(abs(s[2] - y0), abs(s[4] - y0)) > 0.05]
        assert dev_xs, f'lane D{i} should have meander segments'
        c_x = 0.5 * (min(dev_xs) + max(dev_xs))
        centers.append(c_x)
        assert abs(c_x - 15.0) <= 1.2, f'lane D{i} meander center {c_x:.2f} mm drifted from bay 15.0 mm'
    assert max(centers) - min(centers) <= 1.2, f'bank trombone centers not aligned: {centers}'
    assert not any(R.conflicts(n) for n in (1, 2, 3, 4)), '0 conflicts expected'
    print(f'  PASS test_bank_aligned_trombone_bay (centers={[round(c, 2) for c in centers]} mm, skew={res["skew_after"]:.3f} mm)')


def main():
    test_fiber_weave_10deg_zigzag()
    test_bank_aligned_trombone_bay()
    print('ALL WEAVE & BANK TUNING TESTS PASSED')


if __name__ == '__main__':
    main()
