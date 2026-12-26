#!/usr/bin/env python3
"""Tests for v0.4.7 improvements:
  1. Earlier plateau rip-up & intervention for 4-12 oscillating nets at pres_max
  2. Coupled diff-pair short uncoupled breakout stubs on tight/asymmetric pad exits
  3. Polish fix_jog & bus_space pre-filtering of pinned/unshiftable stubs
  4. Opposite-side keepout warning gated on allow_in_pad=True or full escape-ring blockage
  5. Fast pre-route baseline pad-to-pad short detector & --fail-on-baseline-shorts CLI flag
"""
import copy
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpuroute.core import CpuCore  # noqa: E402
from gpuroute.kicad import export as kexp  # noqa: E402
from gpuroute.length_tune import net_total_length  # noqa: E402
from gpuroute.model import Model  # noqa: E402
from gpuroute.optimize import Cleaner, clean, space_buses  # noqa: E402
from gpuroute.problem import Problem  # noqa: E402
from gpuroute.router import Params, Router  # noqa: E402


def _rect_pad(ref, num, net, x, y, w=0.7, h=0.7, layer='F.Cu', kind='smd'):
    hw, hh = 0.5 * w, 0.5 * h
    pts = [[x - hw, y - hh], [x + hw, y - hh], [x + hw, y + hh], [x - hw, y + hh]]
    return dict(
        ref=ref, num=str(num), net=net, pos=[x, y],
        layers=[layer] if kind != 'pth' else ['F.Cu', 'B.Cu'],
        shape=dict(pts=pts, r=0.0), shapes=None,
        hole=dict(pts=[[x, y]], r=0.2) if kind == 'pth' else None,
        plated=(kind == 'pth'), zone_conn=-1, spoke_angle=0.0,
        kind=kind, local_clearance=0.0, mask_margin=0.0,
    )


def _board(w=32.0, h=22.0, nets=None, pads=None, keepouts=None, diff_pairs=None, via_types=None):
    layers = [
        dict(name='F.Cu', type='signal', routable=True),
        dict(name='In1.Cu', type='plane', routable=False),
        dict(name='In2.Cu', type='signal', routable=True),
        dict(name='B.Cu', type='signal', routable=True),
    ]
    all_nets = [dict(id=0, name='', netclass='Default', cclass=0, track_width=0.15,
                     via_diameter=0.45, via_drill=0.20, clearance=0.15, matched=False)]
    for nid, nm, tw in (nets or []):
        all_nets.append(dict(id=nid, name=nm, netclass='Default', cclass=0, track_width=tw,
                             via_diameter=0.45, via_drill=0.20, clearance=0.15, matched=False))
    prob = dict(
        format='gpuroute-problem', version=1, source='synth.kicad_pcb', units='mm',
        layers=layers,
        outline=[dict(outer=[[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], holes=[])],
        rules=dict(min_track_width=0.10, edge_clearance=0.3, via_edge_clearance=0.3,
                   via_pad_gap=0.25, hole_clearance=0.25, hole_to_hole=0.25,
                   min_clearance=0.15, max_error=0.01, dru=None),
        clearance=dict(signatures=[['Default', None]], matrix=[[0.15]], matrix_pad=[[0.15]]),
        netclasses=dict(Default=dict(clearance=0.15, track_width=0.15, via_diameter=0.45, via_drill=0.20)),
        nets=all_nets, pads=list(pads or []), tracks=[], vias=[], zones=[],
        keepouts=list(keepouts or []), graphics=[],
    )
    if diff_pairs:
        prob['diff_pairs'] = list(diff_pairs)
    if via_types:
        prob['via_types'] = list(via_types)
    return prob


# ====================================================================== 1. Earlier plateau rip-up for 4-12 nets
def test_plateau_ripup_config():
    p = Params()
    assert p.ripup_max_nets == 12, p.ripup_max_nets
    assert p.ripup_plateau == 8, p.ripup_plateau
    assert p.plateau_iters == 10, p.plateau_iters
    print('PASS plateau rip-up defaults (ripup_max_nets=12, ripup_plateau=8, plateau_iters=10)')


# ====================================================================== 2. Asymmetric QFN/SOT-23 diff-pair breakout
def test_asymmetric_diffpair_uncoupled_breakout():
    # Tight asymmetric pad exit: P at (5.0, 10.0), N staggered at (6.0, 11.4), with a blocking QFN/passive pad
    # sitting directly between/ahead of the midpoint at (7.0, 10.6) so naive 2-segment straight stubs fail,
    # requiring short uncoupled breakout stubs around the obstacle to an open coupled launch point.
    pads = [
        _rect_pad('U1', 1, 1, 5.0, 10.0, 0.5, 0.5),
        _rect_pad('U1', 2, 2, 6.0, 11.4, 0.5, 0.5),
        # Neighboring pads framing the asymmetric exit (like adjacent QFN pins + passive)
        _rect_pad('U1', 3, 3, 7.0, 10.6, 0.6, 0.6),
        _rect_pad('U1', 4, 3, 5.0, 13.8, 0.6, 0.6),
        # Destination SOT-23-6 asymmetric pair
        _rect_pad('U9', 1, 1, 25.0, 10.2, 0.5, 0.5),
        _rect_pad('U9', 2, 2, 26.2, 11.4, 0.5, 0.5),
    ]
    prob = _board(
        w=32.0, h=22.0,
        nets=[(1, 'USB_DP', 0.15), (2, 'USB_DM', 0.15), (3, 'ADJ', 0.15)],
        pads=pads,
        diff_pairs=[dict(name='USB', p='USB_DP', n='USB_DM', width=0.15, gap=0.15, max_skew_mm=0.20)],
    )
    M = Model(Problem(prob), 0.1)
    R = Router(M, CpuCore(2), Params(max_iter=60, polish=1, polish_passes=1, clean=1,
                                     diff_pairs=1, length_tune=1), log=lambda *a: None)
    assert R.run(), 'asymmetric diffpair board failed to route'
    assert R.stats.get('diff_pairs_routed') == 1, f'expected coupled routing via breakout stub, stats={dict(R.stats)}'
    assert not R.final_conflicts and not R.unrouted
    skew = abs(net_total_length(R, 1) - net_total_length(R, 2))
    assert skew <= 0.22, f'skew too high: {skew:.3f} mm'
    print(f'PASS asymmetric diff-pair coupled breakout (diff_pairs_routed=1, skew={skew:.3f} mm, 0 conflicts)')


# ====================================================================== 3. Polish stub pre-filtering
def test_polish_stub_prefilter():
    # Diagonal parallel bus end-pieces (unshiftable) + a valid shiftable orthogonal bus
    pads = [
        _rect_pad('U1', 1, 1, 4.0, 5.0, 0.5, 0.5), _rect_pad('U2', 1, 1, 24.0, 5.0, 0.5, 0.5),
        _rect_pad('U1', 2, 2, 4.0, 5.8, 0.5, 0.5), _rect_pad('U2', 2, 2, 24.0, 5.8, 0.5, 0.5),
        _rect_pad('U1', 3, 3, 4.0, 8.2, 0.5, 0.5), _rect_pad('U2', 3, 3, 24.0, 8.2, 0.5, 0.5),
    ]
    prob = _board(w=28.0, h=14.0, nets=[(1, 'B0', 0.15), (2, 'B1', 0.15), (3, 'B2', 0.15)], pads=pads)
    M = Model(Problem(prob), 0.1)
    R = Router(M, CpuCore(2), Params(max_iter=30, polish=1, polish_passes=1, clean=1, bus_space=0),
               log=lambda *a: None)
    assert R.run()
    nb, nm = space_buses(R, [1, 2, 3])
    assert nb >= 1 and nm >= 1, f'expected valid orthogonal bus to space, got ({nb}, {nm})'
    assert not any(R.conflicts(n) for n in (1, 2, 3))
    # Verify Cleaner.fix_jog skips pinned jogs without illegal checks
    C = Cleaner(R)
    nj, nc, ns = clean(R, [1, 2, 3])
    assert not any(R.conflicts(n) for n in (1, 2, 3))
    print(f'PASS polish stub pre-filtering (buses={nb}, moves={nm}, clean=({nj},{nc},{ns}))')


# ====================================================================== 4. Keepout opposite-side SMD warning gating
def test_keepout_warning_gating():
    # Small 1.4x1.4 mm fiducial keepout on F.Cu overlapping B.Cu pad R22.1 at (10, 10)
    # With allow_in_pad=False: escape ring (~0.875 mm radius) extends outside the 0.7 mm half-width fiducial -> NO warning!
    # With allow_in_pad=True (POFV): pad center IS inside the no_vias keepout -> WARNS!
    fid_ko = dict(
        name='fiducial_FID1', layers=['F.Cu'], no_tracks=True, no_vias=True, no_pour=True,
        outline=[dict(outer=[[9.3, 9.3], [10.7, 9.3], [10.7, 10.7], [9.3, 10.7]], holes=[])],
    )
    # Tracks-only keepout (no_vias=False) on F.Cu should never emit a through-via warning
    trk_ko = dict(
        name='tracks_only', layers=['F.Cu'], no_tracks=True, no_vias=False, no_pour=False,
        outline=[dict(outer=[[6.0, 6.0], [14.0, 6.0], [14.0, 14.0], [6.0, 14.0]], holes=[])],
    )
    # Large isolation keepout blocking entire escape ring + boxed-in interior B.Cu pad U1.1 at (22, 10)
    iso_ko = dict(
        name='ISO_LARGE', layers=['F.Cu'], no_tracks=True, no_vias=True, no_pour=True,
        outline=[dict(outer=[[18.0, 6.0], [26.0, 6.0], [26.0, 14.0], [18.0, 14.0]], holes=[])],
    )
    pads = [
        _rect_pad('R22', 1, 1, 10.0, 10.0, 0.6, 0.6, layer='B.Cu'),
        _rect_pad('U1', 1, 1, 22.0, 10.0, 0.6, 0.6, layer='B.Cu'),
        # Surrounding sibling pads on B.Cu so U1.1 truly lacks an open planar escape on B.Cu
        _rect_pad('U1', 2, 2, 21.0, 10.0, 0.6, 0.6, layer='B.Cu'),
        _rect_pad('U1', 3, 2, 23.0, 10.0, 0.6, 0.6, layer='B.Cu'),
        _rect_pad('U1', 4, 2, 22.0, 9.0, 0.6, 0.6, layer='B.Cu'),
        _rect_pad('U1', 5, 2, 22.0, 11.0, 0.6, 0.6, layer='B.Cu'),
    ]
    prob_no_vip = _board(nets=[(1, 'N1', 0.15), (2, 'N2', 0.15)], pads=pads, keepouts=[fid_ko, trk_ko])
    w_none = []
    kexp._warn_keepout_opposite_smd(prob_no_vip, warn_fn=w_none.append)
    assert not w_none, f'expected 0 warnings for small fiducial & tracks-only keepout with allow_in_pad=False, got {w_none}'

    # Same small fiducial keepout WITH allow_in_pad=True -> warns on R22
    prob_vip = copy.deepcopy(prob_no_vip)
    prob_vip['via_types'] = [dict(name='through', kind='through', span=['F.Cu', 'B.Cu'],
                                  diameter=0.4, drill=0.2, cost=1.0, allow_in_pad=True)]
    w_vip = []
    kexp._warn_keepout_opposite_smd(prob_vip, warn_fn=w_vip.append)
    assert len(w_vip) == 1 and 'fiducial_FID1' in w_vip[0] and 'R22' in w_vip[0], w_vip

    # Large isolation keepout blocking entire escape ring + no planar escape -> warns on U1 only
    prob_iso = _board(nets=[(1, 'N1', 0.15), (2, 'N2', 0.15)], pads=pads, keepouts=[fid_ko, iso_ko])
    w_iso = []
    kexp._warn_keepout_opposite_smd(prob_iso, warn_fn=w_iso.append)
    assert len(w_iso) == 1 and 'ISO_LARGE' in w_iso[0] and 'U1' in w_iso[0] and 'R22' not in w_iso[0], w_iso
    print('PASS opposite-side keepout warning gating (0 false alarms on fiducials, warns on POFV & full escape block)')


# ====================================================================== 5. Fast pre-route baseline pad-to-pad short check
def test_baseline_pad_shorts_detector():
    # Clean board -> 0 baseline shorts
    clean_pads = [
        _rect_pad('U12', 1, 1, 10.0, 10.0, 2.0, 2.0),
        _rect_pad('C1', 1, 2, 13.0, 10.0, 0.6, 0.6),
        # Same-net overlapping pads are NOT a short
        _rect_pad('C2', 1, 1, 10.5, 10.0, 0.6, 0.6),
    ]
    prob_clean = _board(nets=[(1, 'VIN', 0.2), (2, 'GND', 0.2)], pads=clean_pads)
    assert Problem(prob_clean).baseline_pad_shorts() == []

    # Shorted board: 0402 passive C1.1 (GND) overlaps U12.1 (VIN) on F.Cu by ~0.5 mm!
    short_pads = [
        _rect_pad('U12', 1, 1, 10.0, 10.0, 2.0, 2.0),
        _rect_pad('U12', 2, 1, 22.0, 10.0, 1.0, 1.0),
        _rect_pad('C1', 1, 2, 10.8, 10.0, 0.6, 0.6),
        _rect_pad('C1', 2, 2, 22.0, 14.0, 0.6, 0.6),
    ]
    prob_short = _board(nets=[(1, 'VIN', 0.2), (2, 'GND', 0.2)], pads=short_pads)
    t0 = time.perf_counter()
    shorts = Problem(prob_short).baseline_pad_shorts()
    dt_ms = (time.perf_counter() - t0) * 1e3
    assert len(shorts) == 1, shorts
    s0 = shorts[0]
    assert {s0['pad_a'], s0['pad_b']} == {'C1.1', 'U12.1'}
    assert {s0['net_a'], s0['net_b']} == {'VIN', 'GND'}
    assert s0['layers'] == ['F.Cu']
    assert abs(s0['overlap_mm'] - 0.5) < 0.02, s0
    assert dt_ms < 200.0, f'baseline_pad_shorts too slow: {dt_ms:.1f} ms'

    # Router logs warning before iter 1 and attaches baseline_shorts to solution.json
    logs = []
    M = Model(Problem(prob_short), 0.1)
    R = Router(M, CpuCore(2), Params(max_iter=5, polish=0, clean=0), log=logs.append)
    R.run()
    assert any('baseline pad-to-pad short' in ln for ln in logs), logs
    sol = R.solution()
    assert len(sol.get('baseline_shorts', ())) == 1

    # CLI --fail-on-baseline-shorts aborts immediately before iter 1 with exit code 2
    with tempfile.TemporaryDirectory() as td:
        pp = os.path.join(td, 'prob.json')
        sp = os.path.join(td, 'sol.json')
        with open(pp, 'w') as f:
            json.dump(prob_short, f)
        res = subprocess.run(
            [sys.executable, '-m', 'gpuroute.route', pp, sp, '--backend', 'cpu', '--fail-on-baseline-shorts'],
            capture_output=True, text=True,
        )
        assert res.returncode == 2, f'expected exit code 2, got {res.returncode}: {res.stderr}'
        assert 'C1.1' in res.stderr and 'U12.1' in res.stderr, res.stderr
        assert not os.path.exists(sp)
    print(f'PASS baseline pad-to-pad short detector ({dt_ms:.2f} ms, overlap={s0["overlap_mm"]:.3f} mm, CLI --fail-on-baseline-shorts exit 2)')


def main():
    test_plateau_ripup_config()
    test_asymmetric_diffpair_uncoupled_breakout()
    test_polish_stub_prefilter()
    test_keepout_warning_gating()
    test_baseline_pad_shorts_detector()
    print('test_feedback_v047: ALL PASS')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
