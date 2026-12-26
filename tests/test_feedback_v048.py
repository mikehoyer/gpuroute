#!/usr/bin/env python3
"""Tests for v0.4.8 improvements:
  1. Cross-layer / tight-pitch (0.40 mm) coupled diff-pair fanout via launch, polarity-swap crossover,
     multi-pad coupled trunk + intermediate pad stubs, and diff_pairs summary logging
  2. Polish pass early-stop (`polish_min_gain`) and deterministic `reduce_vias` yield cutoff
  3. Galvanic isolation transformer planar-escape check (0 false-positive opposite-side keepout warnings)
  4. `space_buses` trapezoid trunk sliding across short 45-degree chamfer neighbors (orthogonal + diagonal)
  5. `Cleaner.chamfer` stepped fallback (`cmax -> ... -> 2 -> 1` cell) and 90-degree diagonal corner chamfering
"""
import copy
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpuroute.core import CpuCore  # noqa: E402
from gpuroute.kicad import export as kexp  # noqa: E402
from gpuroute.model import Model  # noqa: E402
from gpuroute.optimize import Cleaner, clean, pieces, reduce_vias, space_buses  # noqa: E402
from gpuroute.problem import Problem  # noqa: E402
from gpuroute.router import Params, Router  # noqa: E402


def _rect_pad(ref, num, net, x, y, w=0.5, h=0.5, layer='F.Cu', kind='smd'):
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


def _board(w=32.0, h=20.0, nets=None, pads=None, keepouts=None, diff_pairs=None, via_types=None,
           buses=None, layers=None, min_cl=0.10, via_d=0.40, via_h=0.20, via_pad_gap=0.15):
    if layers is None:
        layers = [
            dict(name='F.Cu', type='signal', routable=True),
            dict(name='In1.Cu', type='plane', routable=False),
            dict(name='In2.Cu', type='signal', routable=True),
            dict(name='In3.Cu', type='signal', routable=True),
            dict(name='In4.Cu', type='plane', routable=False),
            dict(name='B.Cu', type='signal', routable=True),
        ]
    all_nets = [dict(id=0, name='', netclass='Default', cclass=0, track_width=0.12,
                     via_diameter=via_d, via_drill=via_h, clearance=min_cl, matched=False)]
    for nid, nm, tw in (nets or []):
        all_nets.append(dict(id=nid, name=nm, netclass='Default', cclass=0, track_width=tw,
                             via_diameter=via_d, via_drill=via_h, clearance=min_cl, matched=False))
    prob = dict(
        format='gpuroute-problem', version=1, source='synth.kicad_pcb', units='mm',
        layers=layers,
        outline=[dict(outer=[[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], holes=[])],
        rules=dict(min_track_width=0.10, edge_clearance=0.3, via_edge_clearance=0.3,
                   via_pad_gap=via_pad_gap, hole_clearance=0.20, hole_to_hole=0.20,
                   min_clearance=min_cl, max_error=0.01, dru=None),
        clearance=dict(signatures=[['Default', None]], matrix=[[min_cl]], matrix_pad=[[min_cl]]),
        netclasses=dict(Default=dict(clearance=min_cl, track_width=0.12, via_diameter=via_d, via_drill=via_h)),
        nets=all_nets, pads=list(pads or []), tracks=[], vias=[], zones=[],
        keepouts=list(keepouts or []), graphics=[],
    )
    if diff_pairs:
        prob['diff_pairs'] = list(diff_pairs)
    if via_types:
        prob['via_types'] = list(via_types)
    if buses:
        prob['buses'] = list(buses)
    return prob


# ====================================================================== 1. Cross-layer, polarity swap, multi-pad diffpair
def test_cross_layer_tight_pitch_polarity_swap_and_multipad_diffpairs():
    # Subtest A: 0.40 mm pitch opposite-layer (B.Cu -> F.Cu) diff pair with inverted polarity
    # Framed by neighboring 0.40 mm connector/QFN pads so direct outer-layer coupled exits are tight.
    pads_a = [
        # B.Cu 0.40 mm pitch connector H1: P at y=10.4, N at y=10.0, framed at y=9.6 and y=10.8
        _rect_pad('H1', 1, 3, 4.0, 9.6, 0.55, 0.22, layer='B.Cu'),
        _rect_pad('H1', 2, 2, 4.0, 10.0, 0.55, 0.22, layer='B.Cu'),
        _rect_pad('H1', 3, 1, 4.0, 10.4, 0.55, 0.22, layer='B.Cu'),
        _rect_pad('H1', 4, 4, 4.0, 10.8, 0.55, 0.22, layer='B.Cu'),
        # F.Cu 0.40 mm pitch QFN U1 with INVERTED polarity: P at y=10.0, N at y=10.4!
        _rect_pad('U1', 1, 3, 24.0, 9.6, 0.55, 0.22, layer='F.Cu'),
        _rect_pad('U1', 2, 1, 24.0, 10.0, 0.55, 0.22, layer='F.Cu'),
        _rect_pad('U1', 3, 2, 24.0, 10.4, 0.55, 0.22, layer='F.Cu'),
        _rect_pad('U1', 4, 4, 24.0, 10.8, 0.55, 0.22, layer='F.Cu'),
    ]
    # Keepout wall across outer F.Cu/B.Cu mid-board forcing the pair onto inner In2.Cu / In3.Cu via fanout vias!
    kos_a = [
        dict(name='OUTER_WALL', layers=['F.Cu', 'B.Cu'], no_tracks=True, no_vias=True, no_pour=False,
             outline=[dict(outer=[[12.0, 1.0], [16.0, 1.0], [16.0, 19.0], [12.0, 19.0]], holes=[])]),
    ]
    prob_a = _board(
        w=28.0, h=20.0,
        nets=[(1, 'USB_DP', 0.12), (2, 'USB_DM', 0.12), (3, 'ADJ_L', 0.12), (4, 'ADJ_H', 0.12)],
        pads=pads_a, keepouts=kos_a,
        diff_pairs=[dict(name='USB', p='USB_DP', n='USB_DM', width=0.12, gap=0.12, max_skew_mm=0.50)],
    )
    logs_a = []
    M_a = Model(Problem(prob_a), 0.1)
    R_a = Router(M_a, CpuCore(2), Params(max_iter=60, polish=1, polish_passes=1, clean=1,
                                         diff_pairs=1, length_tune=1), log=logs_a.append)
    assert R_a.run(), 'cross-layer polarity-swap board failed to route'
    assert R_a.stats.get('diff_pairs_routed') == 1, f'expected coupled routing via via-escape crossover, logs={logs_a}'
    assert not R_a.final_conflicts and not R_a.unrouted
    assert any('diff_pairs: 1/1 coupled' in ln for ln in logs_a), logs_a
    sol_a = R_a.solution()
    assert not sol_a['conflicts'] and not sol_a['unrouted']
    print(f"PASS cross-layer 0.40 mm polarity-swap diff pair (vias={len(sol_a['vias'])}, 0 conflicts)")

    # Subtest B: 3-pad multi-pad diff pair (L2 -> R3/R4 -> U2) routed coupled + summary log with skipped pair
    pads_b = [
        _rect_pad('L2', 1, 1, 4.0, 9.5, 0.5, 0.5, layer='F.Cu'),
        _rect_pad('L2', 2, 2, 4.0, 10.9, 0.5, 0.5, layer='F.Cu'),
        _rect_pad('R3', 1, 1, 14.0, 7.6, 0.5, 0.5, layer='F.Cu'),
        _rect_pad('R4', 1, 2, 14.0, 12.8, 0.5, 0.5, layer='F.Cu'),
        _rect_pad('U2', 1, 1, 24.0, 9.5, 0.5, 0.5, layer='F.Cu'),
        _rect_pad('U2', 2, 2, 24.0, 10.9, 0.5, 0.5, layer='F.Cu'),
        # Unpaired pair (3 pads on P vs 2 on N) -> skipped cleanly and reported in summary
        _rect_pad('J9', 1, 3, 4.0, 4.0, 0.5, 0.5, layer='F.Cu'),
        _rect_pad('J9', 2, 4, 4.0, 5.2, 0.5, 0.5, layer='F.Cu'),
        _rect_pad('TP9', 1, 3, 14.0, 3.5, 0.5, 0.5, layer='F.Cu'),
        _rect_pad('U9', 1, 3, 24.0, 4.0, 0.5, 0.5, layer='F.Cu'),
        _rect_pad('U9', 2, 4, 24.0, 5.2, 0.5, 0.5, layer='F.Cu'),
    ]
    prob_b = _board(
        w=28.0, h=18.0,
        nets=[(1, 'ETH_TX_P', 0.12), (2, 'ETH_TX_N', 0.12), (3, 'AUX_P', 0.12), (4, 'AUX_N', 0.12)],
        pads=pads_b,
        diff_pairs=[
            dict(name='ETH_TX', p='ETH_TX_P', n='ETH_TX_N', width=0.12, gap=0.12),
            dict(name='AUX', p='AUX_P', n='AUX_N', width=0.12, gap=0.12),
        ],
    )
    logs_b = []
    M_b = Model(Problem(prob_b), 0.1)
    R_b = Router(M_b, CpuCore(2), Params(max_iter=50, polish=1, polish_passes=1, clean=1,
                                         diff_pairs=1, length_tune=1), log=logs_b.append)
    assert R_b.run(), 'multi-pad diff-pair board failed to route'
    assert R_b.stats.get('diff_pairs_routed') == 1, f'expected 3-pad ETH_TX coupled, logs={logs_b}'
    assert not R_b.final_conflicts and not R_b.unrouted
    assert any('diff_pairs: 1/2 coupled (1 skipped: unpaired pads)' in ln for ln in logs_b), logs_b
    print('PASS multi-pad coupled diff pair (3-pad trunk + taps) & summary log')


# ====================================================================== 2. Polish early-stop & reduce_vias yield cutoff
def test_polish_early_stop_and_reduce_vias_yield_cutoff():
    # Subtest A: Polish early-stop when relative cost drop < polish_min_gain
    pads = [
        _rect_pad('U1', 1, 1, 4.0, 6.0, 0.5, 0.5),
        _rect_pad('U2', 1, 1, 22.0, 6.0, 0.5, 0.5),
        _rect_pad('U1', 2, 2, 4.0, 10.0, 0.5, 0.5),
        _rect_pad('U2', 2, 2, 22.0, 12.0, 0.5, 0.5),
    ]
    prob = _board(w=26.0, h=18.0, nets=[(1, 'A', 0.15), (2, 'B', 0.15)], pads=pads,
                  layers=[dict(name='F.Cu', type='signal', routable=True),
                          dict(name='B.Cu', type='signal', routable=True)])
    # With polish_min_gain=0.95 (unattainable after clean pass 1), pass 2 & 3 are skipped early
    logs_es = []
    R_es = Router(Model(Problem(prob), 0.1), CpuCore(1),
                  Params(max_iter=20, polish=1, polish_passes=3, polish_min_gain=0.95, clean=0),
                  log=logs_es.append)
    assert R_es.run()
    assert R_es.stats.get('polish_passes_run') == 1, R_es.stats
    assert Params().polish_min_gain == 0.015
    print(f"PASS polish early-stop (default polish_min_gain={Params().polish_min_gain}, ran {R_es.stats['polish_passes_run']}/3 passes)")

    # Subtest B: Deterministic yield cutoff in reduce_vias when no net can lose vias
    # Create 8 independent nets each forced to hop across a keepout wall on F.Cu (2 vias each, irreducible)
    pads_v = []
    nets_v = []
    for k in range(8):
        y = 3.0 + k * 2.0
        nid = k + 1
        nets_v.append((nid, f'NV{k}', 0.15))
        pads_v.append(_rect_pad(f'L{k}', 1, nid, 3.0, y, 0.5, 0.5, layer='F.Cu'))
        pads_v.append(_rect_pad(f'R{k}', 1, nid, 19.0, y, 0.5, 0.5, layer='F.Cu'))
    ko_v = [
        dict(name='WALL_F', layers=['F.Cu'], no_tracks=True, no_vias=True, no_pour=False,
             outline=[dict(outer=[[9.0, 0.0], [13.0, 0.0], [13.0, 20.0], [9.0, 20.0]], holes=[])]),
    ]
    prob_v = _board(w=22.0, h=20.0, nets=nets_v, pads=pads_v, keepouts=ko_v,
                    layers=[dict(name='F.Cu', type='signal', routable=True),
                            dict(name='B.Cu', type='signal', routable=True)])
    M1 = Model(Problem(prob_v), 0.1)
    R1 = Router(M1, CpuCore(1), Params(max_iter=30, polish=0, clean=0), log=lambda *a: None)
    assert R1.run()
    s_before = R1.stats.get('searches', 0)
    vr1, vp1 = reduce_vias(R1, list(M1.route_nets), max_stale_nets=3, max_pair_misses=3, max_searches=60)
    used_cut = R1.stats.get('searches', 0) - s_before

    M2 = Model(Problem(prob_v), 0.1)
    R2 = Router(M2, CpuCore(1), Params(max_iter=30, polish=0, clean=0), log=lambda *a: None)
    assert R2.run()
    s_before2 = R2.stats.get('searches', 0)
    vr2, vp2 = reduce_vias(R2, list(M2.route_nets), max_stale_nets=0, max_pair_misses=0, max_searches=60)
    used_full = R2.stats.get('searches', 0) - s_before2

    assert vr1 == 0 and vp1 == 0 and vr2 == 0 and vp2 == 0
    assert used_cut < used_full, f'expected yield cutoff to save searches: {used_cut} vs {used_full}'
    print(f'PASS deterministic reduce_vias yield cutoff ({used_cut} searches vs {used_full} uncapped)')


# ====================================================================== 3. Isolation transformer planar-escape check
def test_isolation_transformer_planar_escape_no_false_warning():
    # Wide B.Cu isolation moat under galvanic isolation transformers T1 & T2 on F.Cu
    moat = dict(
        name='keepout#2', layers=['B.Cu'], no_tracks=True, no_vias=True, no_pour=True,
        outline=[dict(outer=[[6.0, 2.0], [18.0, 2.0], [18.0, 18.0], [6.0, 18.0]], holes=[])],
    )
    # Transformer pads along left & right edges of T1/T2 straddling the moat on F.Cu (open planar escape!)
    pads = [
        _rect_pad('T1', 1, 1, 8.5, 6.0, 0.9, 0.7, layer='F.Cu'),
        _rect_pad('T1', 2, 2, 8.5, 8.5, 0.9, 0.7, layer='F.Cu'),
        _rect_pad('T1', 3, 3, 15.5, 6.0, 0.9, 0.7, layer='F.Cu'),
        _rect_pad('T2', 1, 4, 8.5, 12.5, 0.9, 0.7, layer='F.Cu'),
        _rect_pad('T2', 2, 5, 15.5, 12.5, 0.9, 0.7, layer='F.Cu'),
    ]
    prob_iso = _board(
        w=26.0, h=20.0,
        nets=[(1, 'P1', 0.15), (2, 'P2', 0.15), (3, 'S1', 0.15), (4, 'P3', 0.15), (5, 'S2', 0.15), (6, 'BGA_C', 0.15), (7, 'BGA_R', 0.15)],
        pads=pads, keepouts=[moat],
    )
    warns_tx = []
    kexp._warn_keepout_opposite_smd(prob_iso, warn_fn=warns_tx.append)
    assert not warns_tx, f'expected 0 false-positive warnings for isolation transformers with planar F.Cu escape, got {warns_tx}'

    # Add a genuinely boxed-in interior BGA pad U_BGA.5 on F.Cu inside the same moat -> warns on U_BGA ONLY!
    prob_bga = copy.deepcopy(prob_iso)
    prob_bga['pads'].extend([
        _rect_pad('U_BGA', 5, 6, 12.0, 10.0, 0.5, 0.5, layer='F.Cu'),
        _rect_pad('U_BGA', 1, 7, 11.1, 10.0, 0.5, 0.5, layer='F.Cu'),
        _rect_pad('U_BGA', 2, 7, 12.9, 10.0, 0.5, 0.5, layer='F.Cu'),
        _rect_pad('U_BGA', 3, 7, 12.0, 9.1, 0.5, 0.5, layer='F.Cu'),
        _rect_pad('U_BGA', 4, 7, 12.0, 10.9, 0.5, 0.5, layer='F.Cu'),
    ])
    warns_bga = []
    kexp._warn_keepout_opposite_smd(prob_bga, warn_fn=warns_bga.append)
    assert len(warns_bga) == 1 and 'U_BGA' in warns_bga[0] and 'T1' not in warns_bga[0] and 'T2' not in warns_bga[0], warns_bga

    # With allow_in_pad=True (POFV), T1/T2 DO warn since POFV wants through-vias inside the pads
    prob_pofv = copy.deepcopy(prob_bga)
    prob_pofv['via_types'] = [dict(name='through', kind='through', span=['F.Cu', 'B.Cu'],
                                   diameter=0.4, drill=0.2, cost=1.0, allow_in_pad=True)]
    warns_pofv = []
    kexp._warn_keepout_opposite_smd(prob_pofv, warn_fn=warns_pofv.append)
    assert len(warns_pofv) == 1 and 'T1' in warns_pofv[0] and 'T2' in warns_pofv[0] and 'U_BGA' in warns_pofv[0], warns_pofv
    print('PASS isolation transformer planar-escape check (0 false alarms on T1/T2, warns on boxed-in U_BGA & POFV)')


# ====================================================================== 4. bus_spacing trapezoid sliding
def test_bus_spacing_sliding_with_short_45deg_neighbors():
    # 4-wire SPI bus on 0.05 mm grid with short 3-cell (0.15 mm) 45-deg chamfer neighbors at BOTH ends
    # and uneven trunk gaps (0.15, 0.15, 0.75 mm -> spread 0.60 mm).
    # Previously C.shift() returned None ("neighbour too short / off grid") on inward shifts;
    # trapezoid trunk sliding now spaces the bundle cleanly!
    ys_trunk = [4.00, 4.35, 4.70, 5.65]  # track width 0.10 -> gaps 0.25, 0.25, 0.85 mm (spread 0.60 mm)
    pads = []
    nets = []
    tracks = []
    for idx, yt in enumerate(ys_trunk):
        nid = idx + 1
        nets.append((nid, f'SPI_{idx}', 0.10))
        # Short 3-cell (0.15 mm) 45-deg chamfer entry and exit at both ends
        y_pad = round(yt - 0.15, 4)
        pads.append(_rect_pad('U1', nid, nid, 2.0, y_pad, 0.24, 0.18, layer='F.Cu'))
        pads.append(_rect_pad('U2', nid, nid, 14.0, y_pad, 0.24, 0.18, layer='F.Cu'))
        tracks.extend([
            dict(net_name=f'SPI_{idx}', layer='F.Cu', a=[2.0, y_pad], b=[2.15, yt], width=0.10),
            dict(net_name=f'SPI_{idx}', layer='F.Cu', a=[2.15, yt], b=[13.85, yt], width=0.10),
            dict(net_name=f'SPI_{idx}', layer='F.Cu', a=[13.85, yt], b=[14.0, y_pad], width=0.10),
        ])
    prob = _board(
        w=16.0, h=10.0, nets=nets, pads=pads,
        buses=[dict(name='SPI1', nets=['SPI_0', 'SPI_1', 'SPI_2', 'SPI_3'])],
        layers=[dict(name='F.Cu', type='signal', routable=True)],
        min_cl=0.10,
    )
    M = Model(Problem(prob), 0.05)
    R = Router(M, CpuCore(1), Params(max_iter=10, polish=0, clean=0), log=lambda *a: None)
    R.load_solution(dict(tracks=tracks, vias=[]))
    assert not any(R.conflicts(n) for n in (1, 2, 3, 4))
    nb, nm = space_buses(R, [1, 2, 3, 4])
    assert nb >= 1 and nm >= 1, f'expected short-chamfer SPI bus to space via trapezoid sliding, got ({nb}, {nm})'
    assert not any(R.conflicts(n) for n in (1, 2, 3, 4))
    # Verify middle traces moved toward uniform spacing across [4.00 .. 5.35]
    sol = R.solution()
    # Extract longest horizontal trunk y per net
    mid_ys = {}
    for t in sol['tracks']:
        if abs(t['a'][1] - t['b'][1]) < 1e-4 and abs(t['b'][0] - t['a'][0]) > 2.0:
            mid_ys[t['net_name']] = t['a'][1]
    ys_after = [mid_ys[f'SPI_{i}'] for i in range(4)]
    gaps_after = [ys_after[i + 1] - ys_after[i] - 0.10 for i in range(3)]
    spread_after = max(gaps_after) - min(gaps_after)
    assert spread_after < 0.25, f'expected reduced bus gap spread (<0.25 mm), got {spread_after:.3f} mm (ys={ys_after})'
    print(f'PASS bus_spacing trapezoid sliding with short 45-deg chamfers (buses={nb}, moves={nm}, spread 0.60 -> {spread_after:.2f} mm)')

    # Diagonal 3-wire bus sliding test (45-deg trunks with short orthogonal stubs)
    pads_d, nets_d, tracks_d = [], [], []
    # Diagonal y = x + c with uneven c offsets: 0.0, 0.30, 1.20 mm
    cs = [0.0, 0.30, 1.20]
    for idx, c_off in enumerate(cs):
        nid = idx + 1
        nets_d.append((nid, f'DG_{idx}', 0.10))
        x0, y0 = 3.0, 3.0 + c_off
        x1, y1 = 10.0, 10.0 + c_off
        pads_d.append(_rect_pad('J1', nid, nid, x0 - 0.15, y0, 0.25, 0.20, layer='F.Cu'))
        pads_d.append(_rect_pad('J2', nid, nid, x1 + 0.15, y1, 0.25, 0.20, layer='F.Cu'))
        tracks_d.extend([
            dict(net_name=f'DG_{idx}', layer='F.Cu', a=[x0 - 0.15, y0], b=[x0, y0], width=0.10),
            dict(net_name=f'DG_{idx}', layer='F.Cu', a=[x0, y0], b=[x1, y1], width=0.10),
            dict(net_name=f'DG_{idx}', layer='F.Cu', a=[x1, y1], b=[x1 + 0.15, y1], width=0.10),
        ])
    prob_d = _board(w=15.0, h=15.0, nets=nets_d, pads=pads_d,
                    layers=[dict(name='F.Cu', type='signal', routable=True)], min_cl=0.10)
    Md = Model(Problem(prob_d), 0.05)
    Rd = Router(Md, CpuCore(1), Params(max_iter=10, polish=0, clean=0), log=lambda *a: None)
    Rd.load_solution(dict(tracks=tracks_d, vias=[]))
    nb_d, nm_d = space_buses(Rd, [1, 2, 3])
    assert nb_d >= 1 and nm_d >= 1, f'expected diagonal bus to space, got ({nb_d}, {nm_d})'
    assert not any(Rd.conflicts(n) for n in (1, 2, 3))
    print(f'PASS diagonal bus trapezoid sliding (buses={nb_d}, moves={nm_d}, 0 conflicts)')


# ====================================================================== 5. Chamfer stepped fallback & diag-90
def test_chamfer_stepped_fallback_and_diag90():
    # Subtest A: 90-deg corner on 0.05 mm grid with a tight obstacle pad right inside the corner so
    # c=5,4,3 fail clearance while c=2/1 (0.10/0.05 mm) succeeds cleanly!
    # Corner at (6.00, 6.00): horizontal from (3.00, 6.00) -> (6.00, 6.00) -> vertical to (6.00, 9.00).
    # Obstacle pad on net 2 placed at (5.60, 6.40) (size 0.30x0.30 -> corner at (5.75, 6.25)):
    #   track width 0.10, clearance 0.10 -> need >= 0.15 mm from center to pad edge (5.75, 6.25).
    #   At c=5 (0.25 mm): diag passes through (5.875, 6.125), dist to (5.75, 6.25) = 0.177 (tight) / at pad (5.65, 6.35) -> blocks c>=3!
    pads_a = [
        _rect_pad('U1', 1, 1, 3.0, 6.0, 0.30, 0.30, layer='F.Cu'),
        _rect_pad('U2', 1, 1, 6.0, 9.0, 0.30, 0.30, layer='F.Cu'),
        # Obstacle pad tucked tightly into the inner quadrant of corner (6.0, 6.0)
        _rect_pad('Q1', 1, 2, 5.60, 6.40, 0.42, 0.42, layer='F.Cu'),
        _rect_pad('Q1', 2, 2, 4.00, 8.00, 0.30, 0.30, layer='F.Cu'),
    ]
    prob_a = _board(w=12.0, h=12.0, nets=[(1, 'SIG', 0.10), (2, 'OBS', 0.10)], pads=pads_a,
                    layers=[dict(name='F.Cu', type='signal', routable=True)], min_cl=0.10)
    Ma = Model(Problem(prob_a), 0.05)
    Ra = Router(Ma, CpuCore(1), Params(max_iter=10, polish=0, clean=0), log=lambda *a: None)
    Ra.load_solution(dict(tracks=[
        dict(net_name='OBS', layer='F.Cu', a=[5.6, 6.4], b=[4.0, 8.0], width=0.10),
    ], vias=[]))
    # Build single contiguous 90-deg path: (3.0, 6.0) -> (6.0, 6.0) -> (6.0, 9.0) on F.Cu
    nx_a = Ma.grid.nx
    i0, j0 = Ma.grid.ij(3.0, 6.0)
    ic, jc = Ma.grid.ij(6.0, 6.0)
    i1, j1 = Ma.grid.ij(6.0, 9.0)
    pts_a = [j0 * nx_a + i for i in range(i0, ic + 1)] + [j * nx_a + ic for j in range(jc + 1, j1 + 1)]
    Ra.routes[1] = [np.array(pts_a, np.int64)]
    Ra._set_unrouted(1, [])
    Ra.stamp(1, +1)
    assert not Ra.conflicts(1) and not Ra.conflicts(2)
    # Count 90-deg turns before clean
    C = Cleaner(Ra)
    cells_before = [c % Ra.N for c in Ra.routes[1][0].tolist()]
    ac0, n90_0 = C._bad_turns(pieces(cells_before, Ma.grid.nx))
    assert n90_0 == 1, f'expected 1 initial 90-deg corner, got {n90_0}'
    nj, nc, ns = clean(Ra, [1], jog_mm=0.0, chamfer_mm=0.25, stair_mm=0.0, passes=1)
    assert nc >= 1, f'expected stepped fallback chamfer (c=2 or 1) to succeed, got nc={nc}'
    cells_after = [c % Ra.N for c in Ra.routes[1][0].tolist()]
    ac1, n90_1 = C._bad_turns(pieces(cells_after, Ma.grid.nx))
    assert n90_1 == 0 and ac1 == 0, f'expected 0 remaining 90-deg/acute corners, got ({n90_1}, {ac1})'
    assert not Ra.conflicts(1) and not Ra.conflicts(2)
    print(f'PASS stepped fallback chamfer (nc={nc}, 90-deg corners {n90_0} -> {n90_1}, 0 conflicts)')

    # Subtest B: 90-deg diagonal-to-diagonal corner (NE 45 deg -> SE -45 deg) chamfered with orthogonal bridge
    pads_b = [
        _rect_pad('U1', 1, 1, 3.0, 6.0, 0.30, 0.30, layer='F.Cu'),
        _rect_pad('U2', 1, 1, 9.0, 6.0, 0.30, 0.30, layer='F.Cu'),
    ]
    prob_b = _board(w=12.0, h=12.0, nets=[(1, 'DIAG90', 0.10)], pads=pads_b,
                    layers=[dict(name='F.Cu', type='signal', routable=True)], min_cl=0.10)
    Mb = Model(Problem(prob_b), 0.05)
    Rb = Router(Mb, CpuCore(1), Params(max_iter=10, polish=0, clean=0), log=lambda *a: None)
    nx_b = Mb.grid.nx
    i0, j0 = Mb.grid.ij(3.0, 6.0)
    steps = 60  # 3.0 mm
    pts_b = [(j0 + k) * nx_b + (i0 + k) for k in range(steps + 1)] + \
            [(j0 + steps - k) * nx_b + (i0 + steps + k) for k in range(1, steps + 1)]
    Rb.routes[1] = [np.array(pts_b, np.int64)]
    Rb._set_unrouted(1, [])
    Rb.stamp(1, +1)
    Cb = Cleaner(Rb)
    _, n90_b0 = Cb._bad_turns(pieces([c % Rb.N for c in Rb.routes[1][0].tolist()], Mb.grid.nx))
    assert n90_b0 == 1
    nj_b, nc_b, ns_b = clean(Rb, [1], jog_mm=0.0, chamfer_mm=0.25, stair_mm=0.0, passes=1)
    assert nc_b >= 1
    _, n90_b1 = Cb._bad_turns(pieces([c % Rb.N for c in Rb.routes[1][0].tolist()], Mb.grid.nx))
    assert n90_b1 == 0 and not Rb.conflicts(1)
    print(f'PASS diagonal-to-diagonal 90-deg chamfer (nc={nc_b}, 90-deg corners {n90_b0} -> {n90_b1}, 0 conflicts)')


def main():
    test_cross_layer_tight_pitch_polarity_swap_and_multipad_diffpairs()
    test_polish_early_stop_and_reduce_vias_yield_cutoff()
    test_isolation_transformer_planar_escape_no_false_warning()
    test_bus_spacing_sliding_with_short_45deg_neighbors()
    test_chamfer_stepped_fallback_and_diag90()
    print('test_feedback_v048: ALL PASS')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
