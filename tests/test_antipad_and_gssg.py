#!/usr/bin/env python3
"""Tests for Milestone 2: Reference-plane antipad cutouts, GSSG twin return vias,
exact-span via minimization, and IPC-4761 backdrill export.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpuroute import antipad


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _pad(ref, num, nid, x, y, pw, ph, layer='F.Cu'):
    return dict(
        ref=ref, num=str(num), net=nid, pos=[x, y], layers=[layer],
        shape=dict(pts=_rect(x - pw / 2, y - ph / 2, x + pw / 2, y + ph / 2), r=0.0),
        kind='smd',
    )


def _build_6l_problem():
    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='In1.Cu', id=1, type='plane', routable=False),
        dict(name='In2.Cu', id=2, type='signal', routable=True),
        dict(name='In3.Cu', id=3, type='plane', routable=False),
        dict(name='In4.Cu', id=4, type='signal', routable=True),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    nets = [
        dict(id=0, name=''),
        dict(id=1, name='TX0_P'),
        dict(id=2, name='TX0_N'),
        dict(id=3, name='GND'),
    ]
    # Wide 0.55 x 0.55 mm 0402 AC-coupling cap pads over thin 60um H_out -> strong Z0 dip -> needs antipad!
    pads = [
        _pad('C101', '1', 1, 6.0, 8.0, 0.55, 0.55, 'F.Cu'),
        _pad('C102', '1', 2, 6.0, 8.8, 0.55, 0.55, 'F.Cu'),
        _pad('U1', '1', 1, 22.0, 8.0, 0.30, 0.30, 'F.Cu'),
        _pad('U1', '2', 2, 22.0, 8.8, 0.30, 0.30, 'F.Cu'),
    ]
    return dict(
        format='gpuroute-problem', version=1, units='mm',
        layers=layers, plane_layers=['In1.Cu', 'In3.Cu'],
        outline=[dict(outer=_rect(0, 0, 28, 16), holes=[])],
        rules=dict(via_types=[
            dict(name='through', span=['F.Cu', 'B.Cu'], diameter=0.35, drill=0.15),
            dict(name='blind_in2', span=['F.Cu', 'In2.Cu'], diameter=0.25, drill=0.10),
            dict(name='buried_in2_in4', span=['In2.Cu', 'In4.Cu'], diameter=0.25, drill=0.10),
        ]),
        stackup=dict(board_t=1.60, er=3.25, h_outer=0.060, h_inner1=0.065, t_outer=0.035, t_inner=0.018),
        diff_pairs=[dict(name='TX0', p='TX0_P', n='TX0_N', width=0.075, gap=0.125)],
        length_groups=[],
        nets=nets, pads=pads, tracks=[], vias=[], zones=[],
    )


def test_pad_and_via_antipads_and_gssg():
    prob_d = _build_6l_problem()
    # Solution with diff via pair at (12.0, 8.0) and (12.0, 8.8) spanning F.Cu -> B.Cu (over-long through vias!)
    sol = dict(
        format='gpuroute-solution', version=1,
        tracks=[
            dict(net_name='TX0_P', layer='F.Cu', a=[6.0, 8.0], b=[12.0, 8.0], width=0.10),
            dict(net_name='TX0_N', layer='F.Cu', a=[6.0, 8.8], b=[12.0, 8.8], width=0.10),
            dict(net_name='TX0_P', layer='In2.Cu', a=[12.0, 8.0], b=[20.0, 8.0], width=0.075),
            dict(net_name='TX0_N', layer='In2.Cu', a=[12.0, 8.8], b=[20.0, 8.8], width=0.075),
            dict(net_name='TX0_P', layer='F.Cu', a=[20.0, 8.0], b=[22.0, 8.0], width=0.10),
            dict(net_name='TX0_N', layer='F.Cu', a=[20.0, 8.8], b=[22.0, 8.8], width=0.10),
        ],
        vias=[
            dict(net_name='TX0_P', pos=[12.0, 8.0], diameter=0.25, drill=0.10, span=['F.Cu', 'B.Cu'], via_type='through'),
            dict(net_name='TX0_N', pos=[12.0, 8.8], diameter=0.25, drill=0.10, span=['F.Cu', 'B.Cu'], via_type='through'),
            dict(net_name='TX0_P', pos=[20.0, 8.0], diameter=0.25, drill=0.10, span=['F.Cu', 'B.Cu'], via_type='through'),
            dict(net_name='TX0_N', pos=[20.0, 8.8], diameter=0.25, drill=0.10, span=['F.Cu', 'B.Cu'], via_type='through'),
        ],
    )

    # 1. Backdrill table BEFORE span minimization must detect all 4 long through-via stubs (~0.96 mm)!
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / 'backdrill.csv'
        js_p = Path(td) / 'backdrill.json'
        bd = antipad.export_backdrill_table(prob_d, sol, f_nyquist_ghz=16.0, csv_path=csv_p, json_path=js_p)
        assert len(bd) == 4, f'expected 4 backdrill entries for through vias, got {len(bd)}'
        assert all(r['side'] == 'Bottom' and r['must_not_cut_layer'] == 'In2.Cu' for r in bd)
        assert csv_p.exists() and js_p.exists()

    # 2. Exact-span via minimization shrinks all 4 vias F.Cu-B.Cu -> F.Cu-In2.Cu (0.000 mm stub!)
    min_rep = antipad.minimize_via_spans(prob_d, sol)
    assert min_rep['vias_shrunk'] == 4, f'expected 4 shrunk vias, got {min_rep}'
    assert min_rep['max_stub_after_mm'] == 0.0, f'expected 0.000 mm stub after shrinking, got {min_rep}'
    assert all(v['span'] == ['F.Cu', 'In2.Cu'] for v in sol['vias'])

    # 3. Pad antipads under C101 & C102 on In1.Cu lift pad Z0 significantly
    pad_aps = antipad.generate_pad_antipads(prob_d, pad_refs=['C101', 'C102'])
    assert len(pad_aps) == 2, f'expected 2 pad antipads on In1.Cu, got {len(pad_aps)}'
    for ap in pad_aps:
        assert ap['layer'] == 'In1.Cu'
        assert ap['z_after_ohm'] > ap['z_before_ohm'] + 10.0, f'expected strong Z0 uplift, got {ap}'

    # 4. Shared oval diff-via antipads on spanned plane In1.Cu
    via_aps = antipad.generate_diff_via_antipads(prob_d, sol)
    assert len(via_aps) == 2 and all(ap['layer'] == 'In1.Cu' for ap in via_aps)
    sol['antipads'] = pad_aps + via_aps

    # 5. GSSG twin GND return vias straddling both diff via pairs symmetrically
    added_g, stats = antipad.add_gssg_return_vias(prob_d, sol)
    assert stats['twins_placed'] == 2 and len(added_g) == 4, f'expected 2 symmetric twin GSSG pairs, got {stats}'
    # Verify exact symmetry around (12.0, 8.4): twin 1 and twin 2 equidistant from midpoint!
    g0, g1 = added_g[0]['pos'], added_g[1]['pos']
    mid_g = (0.5 * (g0[0] + g1[0]), 0.5 * (g0[1] + g1[1]))
    assert math.hypot(mid_g[0] - 12.0, mid_g[1] - 8.4) < 1e-3, f'GSSG twins not symmetric around pair center: {g0}, {g1}'
    print(f'  PASS test_pad_and_via_antipads_and_gssg (4 shrunk->0mm stub, {len(sol["antipads"])} antipads, {stats["twins_placed"]} GSSG twin pairs)')
    return prob_d, sol


def test_kicad_antipad_zone_fill_roundtrip(prob_d, sol):
    """Verify antipad rule areas import into KiCad and carve real voids in In1.Cu copper pour with 0 DRC."""
    try:
        import pcbnew
    except ImportError:
        print('  SKIP test_kicad_antipad_zone_fill_roundtrip (pcbnew not installed)')
        return
    repo = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory(prefix='gpuroute-ap-') as td:
        td = Path(td)
        board = pcbnew.BOARD()
        board.SetCopperLayerCount(6)
        ds = board.GetDesignSettings()
        ds.m_TrackMinWidth = int(0.05 * 1e6)
        ds.m_MinClearance = int(0.095 * 1e6)
        ds.m_ViasMinSize = int(0.20 * 1e6)
        ds.m_ViasMinDrill = int(0.08 * 1e6)
        ds.m_MicroViasAllowed = True
        ds.m_BlindBuriedViaAllowed = True
        for a, b in [((0, 0), (28, 0)), ((28, 0), (28, 16)), ((28, 16), (0, 16)), ((0, 16), (0, 0))]:
            sh = pcbnew.PCB_SHAPE(board)
            sh.SetShape(pcbnew.SHAPE_T_SEGMENT)
            sh.SetLayer(pcbnew.Edge_Cuts)
            sh.SetStart(pcbnew.VECTOR2I(int(a[0] * 1e6), int(a[1] * 1e6)))
            sh.SetEnd(pcbnew.VECTOR2I(int(b[0] * 1e6), int(b[1] * 1e6)))
            sh.SetWidth(int(0.1 * 1e6))
            board.Add(sh)
        nis = {}
        for idx, nm in enumerate(('TX0_P', 'TX0_N', 'GND'), 1):
            ni = pcbnew.NETINFO_ITEM(board, nm, idx)
            board.Add(ni)
            nis[nm] = ni
        # Add solid GND copper pour on In1.Cu covering whole board
        z_gnd = pcbnew.ZONE(board)
        z_gnd.SetLayer(pcbnew.In1_Cu)
        z_gnd.SetNet(nis['GND'])
        z_gnd.SetLocalClearance(int(0.10 * 1e6))
        ol = z_gnd.Outline()
        o0 = ol.NewOutline()
        for qx, qy in ((0.5, 0.5), (27.5, 0.5), (27.5, 15.5), (0.5, 15.5)):
            ol.Append(int(qx * 1e6), int(qy * 1e6), o0)
        board.Add(z_gnd)
        # Add pads C101, C102, U1
        for ref, x, y, w, h, nm in (
            ('C101', 6.0, 8.0, 0.55, 0.55, 'TX0_P'),
            ('C102', 6.0, 8.8, 0.55, 0.55, 'TX0_N'),
            ('U1', 22.0, 8.0, 0.30, 0.30, 'TX0_P'),
            ('U2', 22.0, 8.8, 0.30, 0.30, 'TX0_N'),
        ):
            fp = pcbnew.FOOTPRINT(board)
            fp.SetReference(ref)
            fp.SetPosition(pcbnew.VECTOR2I(int(x * 1e6), int(y * 1e6)))
            pad = pcbnew.PAD(fp)
            pad.SetNumber('1')
            pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
            pad.SetShape(pcbnew.PAD_SHAPE_RECT)
            pad.SetSize(pcbnew.VECTOR2I(int(w * 1e6), int(h * 1e6)))
            from gpuroute.kicad import _compat
            _compat.set_pad_pos0(pad, pcbnew.VECTOR2I(0, 0))
            pad.SetPosition(pcbnew.VECTOR2I(int(x * 1e6), int(y * 1e6)))
            pad.SetLayerSet(pad.SMDMask())
            pad.SetNet(nis[nm])
            fp.Add(pad)
            board.Add(fp)
        in_pcb = td / 'ap6.kicad_pcb'
        pcbnew.SaveBoard(str(in_pcb), board)
        pro_json = json.dumps(dict(
            board=dict(design_settings=dict(rules=dict(
                min_clearance=0.095, min_track_width=0.05, min_via_diameter=0.20,
                min_via_annular_width=0.05, min_through_hole_diameter=0.08,
                solder_mask_min_width=0.0,
            ))),
            net_settings=dict(classes=[dict(name='Default', clearance=0.095, track_width=0.10, via_diameter=0.25, via_drill=0.10)]),
        ))
        out_dir = td / 'out'
        out_dir.mkdir()
        (td / 'ap6.kicad_pro').write_text(pro_json)
        (out_dir / 'ap6.kicad_pro').write_text(pro_json)
        sol_path = td / 'sol.json'
        sol_path.write_text(json.dumps(sol))
        env = dict(os.environ, XDG_CONFIG_HOME='/tmp')
        r = subprocess.run([
            sys.executable, str(repo / 'kicad' / 'import_solution.py'),
            str(in_pcb), str(sol_path), str(out_dir),
        ], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        b2 = pcbnew.LoadBoard(str(out_dir / 'ap6.kicad_pcb'))
        rule_areas = [z for z in b2.Zones() if z.GetIsRuleArea()]
        assert len(rule_areas) == len(sol['antipads']), f'expected {len(sol["antipads"])} rule areas, got {len(rule_areas)}'
        # Verify In1.Cu GND pour is actually VOIDED directly beneath C101 pad (6.0, 8.0)!
        gnd_zones = [z for z in b2.Zones() if not z.GetIsRuleArea() and z.GetLayer() == pcbnew.In1_Cu]
        assert len(gnd_zones) == 1
        filled = gnd_zones[0].GetFilledPolysList(pcbnew.In1_Cu)
        assert filled.OutlineCount() >= 1
        pt_under_c101 = pcbnew.VECTOR2I(int(6.0 * 1e6), int(8.0 * 1e6))
        pt_open_plane = pcbnew.VECTOR2I(int(2.0 * 1e6), int(2.0 * 1e6))
        assert not filled.Contains(pt_under_c101), 'In1.Cu GND pour should be voided under C101 antipad!'
        assert filled.Contains(pt_open_plane), 'In1.Cu GND pour should remain solid away from antipad!'
        drc_txt = (out_dir / 'drc.rpt').read_text()
        assert '[clearance]' not in drc_txt and 'Found 0 unconnected pads' in drc_txt, drc_txt
        print(f'  PASS test_kicad_antipad_zone_fill_roundtrip ({len(rule_areas)} In1.Cu antipad voids verified in filled pour, 0 clearance DRC)')


def test_arc_aware_gssg_and_gnd_safe_antipad_merge():
    """Verify (1) add_gssg_return_vias avoids curved PCB_ARC bulges, and (2) generate_pad_antipads
    excludes GND pads/vias and refuses to merge two signal antipads across an intervening GND pad."""
    prob_d = _build_6l_problem()
    # Add a B2B connector J1 with signal pair TX0_P/TX0_N + adjacent GND pad + second signal pad separated by GND
    prob_d['nets'].append(dict(id=4, name='RX0_P'))
    prob_d['pads'].extend([
        _pad('J1', '1', 1, 10.0, 2.5, 0.35, 0.80, 'F.Cu'),  # TX0_P
        _pad('J1', '2', 2, 10.5, 2.5, 0.35, 0.80, 'F.Cu'),  # TX0_N (gap 0.15 mm -> SHOULD merge with TX0_P!)
        _pad('J1', '3', 3, 11.0, 2.5, 0.35, 0.80, 'F.Cu'),  # GND (MUST NOT be voided or swallowed!)
        _pad('J1', '4', 4, 11.5, 2.5, 0.35, 0.80, 'F.Cu'),  # RX0_P (separate from TX0_N across GND!)
    ])
    aps = antipad.generate_pad_antipads(prob_d, pad_refs=['J1'], margin_mm=0.04, merge_gap_mm=0.25)
    # TX0_P + TX0_N merge into 1 window; GND excluded; RX0_P stays separate -> exactly 2 windows!
    assert len(aps) == 2, f'expected 2 GND-safe antipad windows on J1, got {len(aps)}: {aps}'
    for ap in aps:
        xs = [q[0] for q in ap['polygon']]
        assert not (min(xs) <= 11.0 <= max(xs)), f'antipad swallowed GND pad at x=11.0: {ap}'

    # Test curved PCB_ARC avoidance in add_gssg_return_vias:
    # Diff via pair at (12.0, 8.0) and (12.0, 8.8); inline candidate at (12.0, 7.45) sits right on an arc bulge!
    sol_arc = dict(
        format='gpuroute-solution', version=1,
        tracks=[
            # Curved arc whose straight chord (10, 8.2)-(14, 8.2) is far from (12.0, 7.45),
            # but whose arc midpoint bulges directly through (12.0, 7.45)!
            dict(net_name='RX0_P', layer='In2.Cu', a=[10.0, 8.2], mid=[12.0, 7.45], b=[14.0, 8.2], width=0.10, arc=True),
        ],
        vias=[
            dict(net_name='TX0_P', pos=[12.0, 8.0], diameter=0.25, drill=0.10, span=['F.Cu', 'In2.Cu']),
            dict(net_name='TX0_N', pos=[12.0, 8.8], diameter=0.25, drill=0.10, span=['F.Cu', 'In2.Cu']),
        ],
    )
    added, stats = antipad.add_gssg_return_vias(prob_d, sol_arc, offsets=(0.55, 0.90))
    assert len(added) >= 1, stats
    for gv in added:
        gx, gy = gv['pos']
        assert math.hypot(gx - 12.0, gy - 7.45) > 0.30, f'GSSG via clipped curved PCB_ARC bulge at (12.0, 7.45): {gv}'
    print(f'  PASS test_arc_aware_gssg_and_gnd_safe_antipad_merge ({len(aps)} GND-safe windows, {len(added)} arc-clear GSSG vias)')


def test_route_cli_tier1_flags():
    """Verify --exact-span, --antipads, --gssg, --neckdowns, and --backdrill-out on gpuroute.route CLI."""
    prob_d = _build_6l_problem()
    prob_d['rules'].update(
        min_track_width=0.075, edge_clearance=0.3, hole_clearance=0.15,
        hole_to_hole=0.15, min_clearance=0.10, max_error=0.005, dru=None,
    )
    prob_d['clearance'] = dict(signatures=[['Default', '']], matrix=[[0.10]], matrix_pad=[[0.10]])
    prob_d['netclasses'] = dict(Default=dict(name='Default', clearance=0.10, track_width=0.10, via_diameter=0.30, via_drill=0.15))
    for n in prob_d['nets']:
        n.update(netclass='Default', cclass=0, track_width=0.10, via_diameter=0.30, via_drill=0.15, clearance=0.10, matched=False)
    for p in prob_d['pads']:
        p.update(shapes=None, hole=None, plated=False, zone_conn=-1, spoke_angle=0.0, local_clearance=0.0, mask_margin=0.04, fp_value='')
    prob_d.update(keepouts=[], graphics=[])
    repo = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory(prefix='gpuroute-cli-si-') as td:
        td = Path(td)
        prob_p = td / 'p.json'
        sol_p = td / 's.json'
        bd_p = td / 'bd.csv'
        prob_p.write_text(json.dumps(prob_d))
        r = subprocess.run([
            sys.executable, '-m', 'gpuroute.route', str(prob_p), str(sol_p),
            '--backend', 'cpu', '--threads', '2', '--pitch', '0.1',
            '--exact-span', '--antipads', '--antipad-ref', 'C101', '--antipad-ref', 'C102',
            '--gssg', '--neckdowns', '--backdrill-out', str(bd_p), '--f-nyquist', '16.0',
            '--param', 'max_iter=20',
        ], cwd=str(repo), capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        sol = json.loads(sol_p.read_text())
        assert sol['stats'].get('antipads_added', 0) >= 1, sol['stats']
        assert 'exact_span_shrunk' in sol['stats'] and 'gssg_added' in sol['stats'], sol['stats']
        assert bd_p.exists(), 'expected backdrill CSV to be created'
        print(f'  PASS test_route_cli_tier1_flags (antipads={sol["stats"]["antipads_added"]}, backdrill={bd_p.name})')


def main():
    prob_d, sol = test_pad_and_via_antipads_and_gssg()
    test_kicad_antipad_zone_fill_roundtrip(prob_d, sol)
    test_arc_aware_gssg_and_gnd_safe_antipad_merge()
    test_route_cli_tier1_flags()
    print('ALL ANTIPAD & GSSG TESTS PASSED')


if __name__ == '__main__':
    main()
