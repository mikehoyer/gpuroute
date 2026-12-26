#!/usr/bin/env python3
"""Tests for diff-pair layer symmetry & series-chain skew matching, direct plane-pad POFV/stub via drops,
plateau rip-up & enriched hotspot blockers, keepout opposite-SMD export warnings, declarative POFV/via
export flags, and polish cleanup efficiency & declared/component-pair bus spacing."""
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpuroute import physics, viapad  # noqa: E402
from gpuroute.core import CpuCore  # noqa: E402
from gpuroute.kicad import export as kexp, sexpr_pcb  # noqa: E402
from gpuroute.length_tune import net_total_length  # noqa: E402
from gpuroute.model import Model  # noqa: E402
from gpuroute.optimize import clean, space_buses  # noqa: E402
from gpuroute.problem import Problem  # noqa: E402
from gpuroute.router import Params, Router  # noqa: E402


def _rect_pad(ref, num, net, x, y, w=0.8, h=0.8, layer='F.Cu', kind='smd'):
    hw, hh = 0.5 * w, 0.5 * h
    pts = [[x - hw, y - hh], [x + hw, y - hh], [x + hw, y + hh], [x - hw, y + hh]]
    return dict(
        ref=ref, num=str(num), net=net, pos=[x, y],
        layers=[layer] if kind != 'pth' else ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
        shape=dict(pts=pts, r=0.0), shapes=None,
        hole=dict(pts=[[x, y]], r=0.2) if kind == 'pth' else None,
        plated=(kind == 'pth'), zone_conn=-1, spoke_angle=0.0,
        kind=kind, local_clearance=0.0, mask_margin=0.0,
    )


def _base_4l_problem(w=36.0, h=24.0, nets=None, pads=None, zones=None, keepouts=None,
                     diff_pairs=None, series_diff_pairs=None, via_types=None, via_pad_gap=0.25,
                     in1_type='plane', in2_type='signal'):
    layers = [
        dict(name='F.Cu', type='signal', routable=True),
        dict(name='In1.Cu', type=in1_type, routable=(in1_type == 'signal')),
        dict(name='In2.Cu', type=in2_type, routable=(in2_type == 'signal')),
        dict(name='B.Cu', type='signal', routable=True),
    ]
    all_nets = [dict(id=0, name='', netclass='Default', cclass=0, track_width=0.15,
                     via_diameter=0.45, via_drill=0.20, clearance=0.15, matched=False)]
    for nid, nm, tw in (nets or []):
        all_nets.append(dict(id=nid, name=nm, netclass='Default', cclass=0, track_width=tw,
                             via_diameter=0.45, via_drill=0.20, clearance=0.15, matched=False))
    rules = dict(
        min_track_width=0.10, edge_clearance=0.3, via_edge_clearance=0.3,
        via_pad_gap=via_pad_gap, hole_clearance=0.25, hole_to_hole=0.25,
        min_clearance=0.15, max_error=0.01, dru=None,
    )
    prob = dict(
        format='gpuroute-problem', version=1, source='synth.kicad_pcb', units='mm',
        layers=layers,
        outline=[dict(outer=[[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], holes=[])],
        rules=rules,
        clearance=dict(signatures=[['Default', None]], matrix=[[0.15]], matrix_pad=[[0.15]]),
        netclasses=dict(Default=dict(clearance=0.15, track_width=0.15, via_diameter=0.45, via_drill=0.20)),
        nets=all_nets,
        pads=list(pads or []),
        tracks=[], vias=[],
        zones=list(zones or []),
        keepouts=list(keepouts or []),
        graphics=[],
    )
    if diff_pairs:
        prob['diff_pairs'] = list(diff_pairs)
    if series_diff_pairs:
        prob['series_diff_pairs'] = list(series_diff_pairs)
    if via_types:
        prob['via_types'] = list(via_types)
    return prob


# ====================================================================== 1. Diff-pair symmetry & series-chain skew
def test_fallback_diffpair_layer_symmetry_and_series_chain_skew():
    # Part A: fallback diff pair (unpaired test-point pad triggers single-ended fallback) stays on same
    # layer & via count as its mate
    pads_a = [
        _rect_pad('J1', 1, 1, 4.0, 10.0, 0.7, 0.7),
        _rect_pad('D1', 1, 1, 14.0, 10.0, 0.6, 0.6),
        _rect_pad('TP1', 1, 1, 14.0, 9.1, 0.5, 0.5),
        _rect_pad('U1', 1, 1, 28.0, 10.0, 0.7, 0.7),
        _rect_pad('J1', 2, 2, 4.0, 11.4, 0.7, 0.7),
        _rect_pad('D1', 2, 2, 14.0, 11.4, 0.6, 0.6),
        _rect_pad('U1', 2, 2, 28.0, 11.4, 0.7, 0.7),
        # Blocking pad on F.Cu slightly below D1.2 that might otherwise push TX_N to B.Cu if unpenalized
        _rect_pad('R9', 1, 3, 21.0, 11.4, 0.8, 1.0),
        _rect_pad('R9', 2, 3, 21.0, 15.0, 0.8, 0.8),
    ]
    prob_a = _base_4l_problem(
        w=34.0, h=20.0,
        nets=[(1, 'TX_P', 0.15), (2, 'TX_N', 0.15), (3, 'BLK', 0.15)],
        pads=pads_a,
        diff_pairs=[dict(name='TX', p='TX_P', n='TX_N', width=0.15, gap=0.15, max_skew_mm=0.15)],
    )
    M = Model(Problem(prob_a), 0.1)
    R = Router(M, CpuCore(2), Params(max_iter=60, polish=1, polish_passes=2, clean=1,
                                     diff_pairs=1, length_tune=1), log=lambda *a: None)
    assert R.run(), 'Part A routing failed'
    assert 1 in R.fallback_diff_pairs and R.fallback_diff_pairs[1] == 2
    assert R.net_used_layers(1) == R.net_used_layers(2), (
        f'fallback diff pair split layers: {R.net_used_layers(1)} vs {R.net_used_layers(2)}'
    )
    assert R.net_via_count(1) == R.net_via_count(2), (
        f'fallback diff pair split via counts: {R.net_via_count(1)} vs {R.net_via_count(2)}'
    )
    skew_a = abs(net_total_length(R, 1) - net_total_length(R, 2))
    assert skew_a <= 0.18, f'fallback diff pair intra-pair skew too high: {skew_a:.3f} mm'
    print(f'PASS fallback diff-pair symmetry (layers={R.net_used_layers(1)}, vias={R.net_via_count(1)}/{R.net_via_count(2)}, skew={skew_a:.3f} mm)')

    # Part B: Series-chain diff pair across series resistors: USB_DP + USB_DP_R vs USB_DM + USB_DM_R
    # USB_DM_R is ~3.5 mm longer than USB_DP_R on a tight hop; the longer USB_DP leg absorbs the end-to-end skew!
    pads_b = [
        # Long trunk USB_DP / USB_DM: U1 -> R1/R2
        _rect_pad('U1', 1, 1, 4.0, 9.0, 0.7, 0.7),
        _rect_pad('R1', 1, 1, 24.0, 9.0, 0.7, 0.7),
        _rect_pad('U1', 2, 2, 4.0, 14.0, 0.7, 0.7),
        _rect_pad('R2', 1, 2, 24.0, 14.0, 0.7, 0.7),
        # Short asymmetric resistor-to-connector hops: USB_DP_R (2.5 mm) vs USB_DM_R (6.0 mm)
        _rect_pad('R1', 2, 3, 25.5, 9.0, 0.7, 0.7),
        _rect_pad('J1', 1, 3, 28.0, 9.0, 0.7, 0.7),
        _rect_pad('R2', 2, 4, 25.5, 14.0, 0.7, 0.7),
        _rect_pad('J1', 2, 4, 31.5, 14.0, 0.7, 0.7),
    ]
    prob_b = _base_4l_problem(
        w=36.0, h=24.0,
        nets=[(1, 'USB_DP', 0.15), (2, 'USB_DM', 0.15), (3, 'USB_DP_R', 0.15), (4, 'USB_DM_R', 0.15)],
        pads=pads_b,
    )
    sidecar = dict(
        diff_pairs=[dict(
            name='USB_CHAIN',
            p_chain=['USB_DP', 'USB_DP_R'],
            n_chain=['USB_DM', 'USB_DM_R'],
            max_skew_mm=0.25,
        )],
    )
    prob_b['physics'] = physics.merge(prob_b, sidecar)
    P_b = Problem(prob_b)
    assert len(P_b.series_diff_pairs) == 1, P_b.series_diff_pairs
    M_b = Model(P_b, 0.1)
    R_b = Router(M_b, CpuCore(2), Params(max_iter=60, polish=1, polish_passes=1, clean=1,
                                         diff_pairs=1, length_tune=1), log=lambda *a: None)
    assert R_b.run(), 'Part B routing failed'
    lp_tot = net_total_length(R_b, 1) + net_total_length(R_b, 3)
    ln_tot = net_total_length(R_b, 2) + net_total_length(R_b, 4)
    skew_b = abs(lp_tot - ln_tot)
    assert skew_b <= 0.28, f'series-chain end-to-end skew too high: P={lp_tot:.3f}, N={ln_tot:.3f}, skew={skew_b:.3f} mm'
    assert not R_b.final_conflicts and not R_b.unrouted
    print(f'PASS series-chain diff-pair skew (P={lp_tot:.2f} mm, N={ln_tot:.2f} mm, end-to-end skew={skew_b:.3f} mm)')


# ====================================================================== 2. Direct plane-pad via drops
def test_direct_plane_pad_via_drops_pofv_and_offplane():
    # 4-layer board: In1.Cu = GND plane [2..20, 2..20], In2.Cu = 3V3 plane [2..20, 2..20]
    # Six GND pads + four 3V3 pads inside the plane region + one floating GND pad outside at x=27 mm.
    pads = [
        _rect_pad('J1', 1, 1, 3.5, 4.0, 1.0, 1.0, kind='pth'),  # PTH GND anchor on plane
        _rect_pad('J1', 2, 2, 3.5, 18.0, 1.0, 1.0, kind='pth'), # PTH 3V3 anchor on plane
    ]
    for i, x in enumerate((6.0, 7.8, 9.6, 11.4, 13.2, 15.0), start=1):
        pads.append(_rect_pad(f'C{i}', 1, 1, x, 8.0, 0.9, 0.9, layer='F.Cu'))
    for i, x in enumerate((6.0, 7.8, 9.6, 11.4), start=1):
        pads.append(_rect_pad(f'R{i}', 1, 2, x, 14.0, 0.9, 0.9, layer='F.Cu'))
    # Floating off-plane GND pad (outside x=20 plane edge)
    pads.append(_rect_pad('U_TIP', 1, 1, 27.0, 8.0, 0.9, 0.9, layer='F.Cu'))

    plane_poly = [dict(outer=[[2.0, 2.0], [20.0, 2.0], [20.0, 20.0], [2.0, 20.0]], holes=[])]
    zones = [
        dict(net=1, layers=['In1.Cu'], priority=0, clearance=0.2, min_width=0.2, thermal=True, outline=plane_poly),
        dict(net=2, layers=['In2.Cu'], priority=0, clearance=0.2, min_width=0.2, thermal=True, outline=plane_poly),
    ]
    # Case A: POFV enabled (allow_in_pad=True, via_pad_gap=0.0)
    vtypes_pofv = [dict(name='through', kind='through', span=['F.Cu', 'B.Cu'],
                        diameter=0.40, drill=0.20, cost=1.0, allow_in_pad=True)]
    prob_pofv = _base_4l_problem(
        w=32.0, h=22.0, nets=[(1, 'GND', 0.25), (2, '3V3', 0.25)], pads=pads, zones=zones,
        via_types=vtypes_pofv, via_pad_gap=0.0, in1_type='plane', in2_type='plane',
    )
    # Baseline without direct drops (legacy daisy-chain)
    m_leg = Model(Problem(prob_pofv), 0.1)
    r_leg = Router(m_leg, CpuCore(2), Params(max_iter=40, polish=1, clean=1,
                                             plane_direct_drop=0, plane_via_cost=-1.0), log=lambda *a: None)
    assert r_leg.run()
    sol_leg = r_leg.solution()
    sig_3v3_leg = sum(math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1])
                      for t in sol_leg['tracks'] if t['net_name'] == '3V3')

    # New direct POFV plane drops
    m_vip = Model(Problem(prob_pofv), 0.1)
    r_vip = Router(m_vip, CpuCore(2), Params(max_iter=40, polish=1, clean=1), log=lambda *a: None)
    assert r_vip.run()
    sol_vip = r_vip.solution()
    assert not sol_vip['conflicts'] and not sol_vip['unrouted']
    sig_3v3_vip = sum(math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1])
                      for t in sol_vip['tracks'] if t['net_name'] == '3V3')
    sig_gnd_vip = sum(math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1])
                      for t in sol_vip['tracks'] if t['net_name'] == 'GND')
    assert sig_3v3_vip < 0.05, f'expected 0 mm signal track for POFV plane-covered 3V3 pads, got {sig_3v3_vip:.2f} mm'
    assert sig_3v3_vip < sig_3v3_leg, f'expected POFV drop ({sig_3v3_vip:.2f}) < legacy ({sig_3v3_leg:.2f})'
    # Off-plane U_TIP pad at x=27 mm MUST still be routed (~7 mm track to x<=20 plane)
    assert 5.0 <= sig_gnd_vip <= 12.0, f'expected only off-plane GND pad routed (~7 mm), got {sig_gnd_vip:.2f} mm'
    print(f'PASS POFV plane-pad drops (3V3 signal mm: {sig_3v3_leg:.2f} -> {sig_3v3_vip:.2f}; GND incl. off-plane tip: {sig_gnd_vip:.2f} mm)')

    # Case B: Non-POFV (allow_in_pad=False, via_pad_gap=0.25) -> short local plane fanout stubs, 0 wicking violations
    prob_std = _base_4l_problem(
        w=32.0, h=22.0, nets=[(1, 'GND', 0.25), (2, '3V3', 0.25)], pads=pads, zones=zones,
        via_pad_gap=0.25, in1_type='plane', in2_type='plane',
    )
    m_std = Model(Problem(prob_std), 0.1)
    r_std = Router(m_std, CpuCore(2), Params(max_iter=40, polish=1, clean=1), log=lambda *a: None)
    assert r_std.run()
    sol_std = r_std.solution()
    assert not sol_std['conflicts'] and not sol_std['unrouted']
    sig_3v3_std = sum(math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1])
                      for t in sol_std['tracks'] if t['net_name'] == '3V3')
    v_3v3_std = [v for v in sol_std['vias'] if v['net_name'] == '3V3']
    assert len(v_3v3_std) >= 4, f'expected >= 4 direct 3V3 plane vias, got {len(v_3v3_std)}'
    assert sig_3v3_std < 5.0, f'expected short local fanout stubs (< 5 mm total for 4 pads), got {sig_3v3_std:.2f} mm'
    wick_viols = [v for v in viapad.violations(prob_std, sol_std['vias']) if not v[3]]
    assert not wick_viols, f'unexpected via-to-pad wicking violations: {wick_viols}'
    print(f'PASS non-POFV direct plane stubs (3V3: {len(v_3v3_std)} vias, {sig_3v3_std:.2f} mm total stub, 0 wicking violations)')


# ====================================================================== 3. Plateau rip-up, hotspots, keepout warning
def test_plateau_ripup_hotspot_blockers_and_keepout_warning():
    p_def = Params()
    assert p_def.ripup_plateau == 8
    assert p_def.plateau_iters == 10

    # Hotspot blocker annotation (blocking_pads, blocking_keepouts, blocking_nets)
    pads = [
        _rect_pad('U1', 1, 1, 10.0, 10.0, 0.8, 0.8),
        _rect_pad('U1', 2, 2, 10.0, 11.2, 0.8, 0.8),
        _rect_pad('R5', 1, 3, 11.0, 10.5, 0.8, 0.8),
        _rect_pad('U2', 1, 1, 20.0, 10.0, 0.8, 0.8),
        _rect_pad('U2', 2, 2, 20.0, 11.2, 0.8, 0.8),
        _rect_pad('R5', 2, 3, 20.0, 14.0, 0.8, 0.8),
    ]
    keepouts = [dict(
        name='ISO_BOT', layers=['B.Cu'], no_tracks=True, no_vias=True, no_pour=True,
        outline=[dict(outer=[[8.0, 8.0], [13.0, 8.0], [13.0, 13.0], [8.0, 13.0]], holes=[])],
    )]
    prob = _base_4l_problem(
        w=26.0, h=20.0, nets=[(1, 'NET_A', 0.15), (2, 'NET_B', 0.15), (3, 'NET_BLK', 0.15)],
        pads=pads, keepouts=keepouts,
    )
    M = Model(Problem(prob), 0.1)
    R = Router(M, CpuCore(2), Params(max_iter=20, polish=0, clean=0), log=lambda *a: None)
    assert R.run()
    # Synthesize a conflict cell near (10.5, 10.5) on F.Cu and a via conflict to verify rich hotspot metadata
    ci, cj = M.grid.ij(10.5, 10.5)
    cell = cj * M.grid.nx + ci
    rep = R.conflict_hotspots({1: [('t', 0, cell), ('v', cell, 0)], 2: [('t', 0, cell)]})
    assert len(rep['hotspots']) >= 2
    h_fcu = next(h for h in rep['hotspots'] if h['layer'] == 'F.Cu')
    h_via = next(h for h in rep['hotspots'] if h['layer'] == 'via')
    assert any(p.startswith('U1.') or p.startswith('R5.') for p in h_fcu['blocking_pads']), h_fcu
    assert 'NET_BLK' in h_fcu['blocking_nets'], h_fcu
    assert any('ISO_BOT' in k for k in h_via['blocking_keepouts']), h_via
    print(f'PASS hotspot blocker metadata (pads={h_fcu["blocking_pads"][:3]}, keepouts={h_via["blocking_keepouts"]}, nets={h_fcu["blocking_nets"]})')

    # Export warning for single-layer keepout overlapping opposite-side SMD pads under through-via-only rules
    # (U1.1 boxed in on all 4 cardinal sides on F.Cu so it has no planar escape outside ISO_BOT)
    prob_box = copy.deepcopy(prob)
    prob_box['pads'].extend([
        _rect_pad('U1', 3, 3, 9.0, 10.0, 0.8, 0.8),
        _rect_pad('U1', 4, 3, 11.0, 10.0, 0.8, 0.8),
        _rect_pad('U1', 5, 3, 10.0, 9.0, 0.8, 0.8),
        _rect_pad('U1', 6, 3, 10.0, 11.0, 0.8, 0.8),
    ])
    warns = []
    kexp._warn_keepout_opposite_smd(prob_box, warn_fn=warns.append)
    assert len(warns) == 1, warns
    assert 'ISO_BOT' in warns[0] and 'B.Cu' in warns[0] and 'F.Cu' in warns[0] and 'U1' in warns[0], warns[0]
    assert prob_box.get('export_warnings') == warns
    # When blind/microvias exist, through-via-only warning should not fire
    prob_hdi = copy.deepcopy(prob_box)
    prob_hdi.pop('export_warnings', None)
    prob_hdi['via_types'] = [
        dict(name='through', kind='through', span=['F.Cu', 'B.Cu'], cost=1.0, allow_in_pad=False),
        dict(name='u_top', kind='microvia', span=['F.Cu', 'In1.Cu'], diameter=0.25, drill=0.10, cost=1.0, allow_in_pad=True),
    ]
    warns_hdi = []
    kexp._warn_keepout_opposite_smd(prob_hdi, warn_fn=warns_hdi.append)
    assert not warns_hdi, f'unexpected warning on HDI board: {warns_hdi}'
    print('PASS single-layer keepout opposite-side SMD warning (through-via only vs HDI)')


# ====================================================================== 4. First-class POFV & via rule exposure
def test_export_pofv_and_via_rules_cli_and_physics_sidecar():
    pcb_src = """(kicad_pcb (version 20241229) (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (setup (pad_to_mask_clearance 0))
  (net 0 "")
  (net 1 "SIG1")
  (gr_rect (start 0 0) (end 20 20) (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))
  (footprint "R_0603" (layer "F.Cu") (at 5 5)
    (property "Reference" "R1" (at 0 0))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "SIG1"))
  )
  (zone (net 0) (net_name "") (layer "B.Cu") (name "ISO_B")
    (keepout (tracks not_allowed) (vias not_allowed) (pads allowed) (copperpour not_allowed) (footprints allowed))
    (polygon (pts (xy 2 2) (xy 10 2) (xy 10 10) (xy 2 10)))
  )
)
"""
    with tempfile.TemporaryDirectory() as td:
        pcb_path = os.path.join(td, 'board.kicad_pcb')
        out_cli = os.path.join(td, 'prob_cli.json')
        out_phys = os.path.join(td, 'prob_phys.json')
        phys_path = os.path.join(td, 'board.physics.json')
        with open(pcb_path, 'w', encoding='utf-8') as f:
            f.write(pcb_src)
        with open(phys_path, 'w', encoding='utf-8') as f:
            json.dump(dict(
                rules=dict(allow_in_pad=True, via_pad_gap=0.0, via_diameter_mm=0.40, via_drill_mm=0.20),
                buses=[dict(name='SPI1', nets=['SIG1'])],
            ), f)

        # 4A. CLI flags (--allow-in-pad --via-pad-gap 0.0 --via-diameter 0.40 --via-drill 0.20)
        res = subprocess.run(
            [sys.executable, '-m', 'gpuroute.kicad.export', pcb_path, out_cli,
             '--backend', 'sexpr', '--allow-in-pad', '--via-pad-gap', '0.0',
             '--via-diameter', '0.40', '--via-drill', '0.20'],
            capture_output=True, text=True, check=True,
        )
        assert 'ISO_B' in res.stderr, f'expected keepout warning on stderr, got: {res.stderr!r}'
        p_cli = json.load(open(out_cli))
        assert p_cli['rules']['via_pad_gap'] == 0.0
        assert viapad.gap_of(p_cli) == 0.0
        assert p_cli['via_types'][0]['allow_in_pad'] is True
        assert p_cli['via_types'][0]['diameter'] == 0.4
        assert p_cli['via_types'][0]['drill'] == 0.2
        assert p_cli['netclasses']['Default']['via_diameter'] == 0.4
        assert p_cli['netclasses']['Default']['via_drill'] == 0.2
        assert p_cli.get('export_warnings')

        # 4B. Declarative .physics.json sidecar (no CLI via flags needed!)
        p_phys = sexpr_pcb.export_problem_sexpr(pcb_path, physics_path=phys_path)
        assert p_phys['rules']['via_pad_gap'] == 0.0
        assert p_phys['via_types'][0]['allow_in_pad'] is True
        assert p_phys['via_types'][0]['diameter'] == 0.4
        assert p_phys['via_types'][0]['drill'] == 0.2

        # 4C. CLI overrides .physics.json
        p_ovr = sexpr_pcb.export_problem_sexpr(pcb_path, physics_path=phys_path, via_pad_gap=0.15, via_diameter=0.45)
        assert p_ovr['rules']['via_pad_gap'] == 0.15
        assert p_ovr['via_types'][0]['diameter'] == 0.45
        print('PASS export.py CLI POFV/via flags & .physics.json declarative rules')


# ====================================================================== 5. Polish cleanup efficiency & bus detection
def test_polish_clean_speed_and_declared_component_buses():
    # 4-wire SPI bus (U1 <-> U2) interleaved by an unrelated net (GPIO_LED between U3 <-> U4),
    # plus a 2-wire declared I2C bus (I2C_SCL, I2C_SDA) in .physics.json!
    pads = [
        # 4-wire SPI1 bus (uneven y positions: 4.0, 4.6, 7.6, 8.2; GPIO_LED sits in between at y=6.1!)
        _rect_pad('U1', 1, 1, 4.0, 4.0, 0.5, 0.5), _rect_pad('U2', 1, 1, 24.0, 4.0, 0.5, 0.5),
        _rect_pad('U1', 2, 2, 4.0, 4.8, 0.5, 0.5), _rect_pad('U2', 2, 2, 24.0, 4.8, 0.5, 0.5),
        _rect_pad('U1', 3, 3, 4.0, 7.6, 0.5, 0.5), _rect_pad('U2', 3, 3, 24.0, 7.6, 0.5, 0.5),
        _rect_pad('U1', 4, 4, 4.0, 8.4, 0.5, 0.5), _rect_pad('U2', 4, 4, 24.0, 8.4, 0.5, 0.5),
        # Unrelated trace in the middle at y=6.1 (shorter overlap on F.Cu)
        _rect_pad('U3', 1, 5, 11.0, 6.1, 0.5, 0.5), _rect_pad('U4', 1, 5, 13.0, 6.1, 0.5, 0.5),
        # 2-wire I2C bus spaced widely apart (y=13.0 and y=15.0)
        _rect_pad('U1', 5, 6, 4.0, 13.0, 0.5, 0.5), _rect_pad('U5', 1, 6, 24.0, 13.0, 0.5, 0.5),
        _rect_pad('U1', 6, 7, 4.0, 15.0, 0.5, 0.5), _rect_pad('U5', 2, 7, 24.0, 15.0, 0.5, 0.5),
    ]
    prob = _base_4l_problem(
        w=28.0, h=20.0,
        nets=[
            (1, 'ETH_SCK', 0.15), (2, 'ETH_MOSI', 0.15), (3, 'ETH_MISO', 0.15), (4, 'ETH_CSn', 0.15),
            (5, 'GPIO_LED', 0.15), (6, 'I2C_SCL', 0.15), (7, 'I2C_SDA', 0.15),
        ],
        pads=pads,
    )
    sidecar = dict(buses=[
        dict(name='SPI1', nets=['ETH_SCK', 'ETH_MOSI', 'ETH_MISO', 'ETH_CSn']),
        dict(name='I2C0', nets=['I2C_SCL', 'I2C_SDA'], gap_mm=0.35),
    ])
    prob['physics'] = physics.merge(prob, sidecar)
    P = Problem(prob)
    assert len(P.buses) == 2, P.buses
    M = Model(P, 0.1)
    R = Router(M, CpuCore(2), Params(max_iter=40, polish=1, polish_passes=1, clean=1, bus_space=1),
               log=lambda *a: None)
    t0 = time.perf_counter()
    assert R.run()
    dt = time.perf_counter() - t0
    assert not R.final_conflicts and not R.unrouted
    assert R.stats.get('bus_spaced', 0) >= 1 and R.stats.get('bus_moves', 0) >= 1, (
        f'expected declared SPI1/I2C0 buses to be spaced, got stats={dict(R.stats)}'
    )
    # Verify I2C0 pair moved closer to target gap ~0.35 mm (from 1.85 mm edge gap)
    s6 = R.net_geometry(6)[0]
    s7 = R.net_geometry(7)[0]
    y6_long = max(s6, key=lambda s: math.hypot(s[3] - s[1], s[4] - s[2]))[2]
    y7_long = max(s7, key=lambda s: math.hypot(s[3] - s[1], s[4] - s[2]))[2]
    i2c_edge_gap = abs(y7_long - y6_long) - 0.15
    assert i2c_edge_gap < 1.0, f'expected declared I2C0 pair compacted from 1.85 mm, got {i2c_edge_gap:.2f} mm'
    print(f'PASS declared & component-pair bus spacing (buses={int(R.stats["bus_spaced"])}, moves={int(R.stats["bus_moves"])}, I2C gap={i2c_edge_gap:.2f} mm, {dt:.2f} s)')

    # Verify component-pair auto-detection works even WITHOUT explicit .physics.json `buses`!
    prob_auto = copy.deepcopy(prob)
    prob_auto.pop('physics', None)
    M_a = Model(Problem(prob_auto), 0.1)
    R_a = Router(M_a, CpuCore(2), Params(max_iter=40, polish=1, polish_passes=1, clean=1, bus_space=0),
                 log=lambda *a: None)
    assert R_a.run()
    nb_auto, nm_auto = space_buses(R_a, list(M_a.route_nets))
    assert nb_auto >= 1 and nm_auto >= 1, f'expected auto component-pair SPI bus to be detected, got ({nb_auto}, {nm_auto})'
    assert not any(R_a.conflicts(n) for n in M_a.route_nets)
    print(f'PASS auto component-pair bus detection without sidecar (buses={nb_auto}, moves={nm_auto})')

    # Verify fast Cleaner.clean_net determinism & performance with rejected candidates
    t1 = time.perf_counter()
    nj, nc, ns = clean(R_a, list(M_a.route_nets))
    dt_clean = time.perf_counter() - t1
    assert dt_clean < 2.0, f'clean() too slow: {dt_clean:.2f} s'
    assert not any(R_a.conflicts(n) for n in M_a.route_nets)
    print(f'PASS fast clean_net ({dt_clean:.3f} s, jogs={nj}, chamfers={nc}, stairs={ns})')


def main():
    test_fallback_diffpair_layer_symmetry_and_series_chain_skew()
    test_direct_plane_pad_via_drops_pofv_and_offplane()
    test_plateau_ripup_hotspot_blockers_and_keepout_warning()
    test_export_pofv_and_via_rules_cli_and_physics_sidecar()
    test_polish_clean_speed_and_declared_component_buses()
    print('test_feedback_v046: ALL PASS')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
