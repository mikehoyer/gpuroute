#!/usr/bin/env python3
"""Tests for Milestone 5: Native KiCad teardrops, tapered neckdowns, IR-drop-driven power polygons,
and automated silkscreen / Pin-1 / fiducial / fab-drawing DFM polish.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpuroute import antipad, optimize, physroute, viapad


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _pad(ref, num, nid, x, y, pw, ph, layer='F.Cu'):
    return dict(
        ref=ref, num=str(num), net=nid, pos=[x, y], layers=[layer],
        shape=dict(pts=_rect(x - pw / 2, y - ph / 2, x + pw / 2, y + ph / 2), r=0.0),
        kind='smd',
    )


def test_tapered_neckdowns():
    """Verify narrow 0.065 mm striplines get smooth stepped neckdowns entering wider 0.30 mm pads/vias."""
    prob_d = dict(
        nets=[dict(id=0, name=''), dict(id=1, name='HS0')],
        pads=[
            _pad('U1', '1', 1, 4.0, 8.0, 0.35, 0.35, 'F.Cu'),
            _pad('J1', '1', 1, 20.0, 8.0, 0.35, 0.35, 'F.Cu'),
        ],
        vias=[],
    )
    sol = dict(
        tracks=[dict(net_name='HS0', layer='F.Cu', a=[4.0, 8.0], b=[20.0, 8.0], width=0.065)],
        vias=[],
    )
    n_taper = optimize.add_tapered_neckdowns(prob_d, sol, max_narrow_mm=0.085, taper_len_mm=0.30, steps=2)
    assert n_taper == 2, f'expected 2 tapered pad entries, got {n_taper}'
    widths = sorted({round(t['width'], 4) for t in sol['tracks']})
    assert len(widths) == 3 and widths[0] == 0.065 and widths[-1] > 0.09, f'expected stepped widths, got {widths}'
    tot_len = sum(math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1]) for t in sol['tracks'])
    assert abs(tot_len - 16.0) < 1e-4, f'tapered neckdown must preserve exact trace length: {tot_len}'
    print(f'  PASS test_tapered_neckdowns ({n_taper} tapers, widths={widths})')


def test_power_polygon_ir_drop():
    """Verify synthesize_power_polygon creates a low-IR-drop copper pour + via farm verified by gpuroute.sheet."""
    # DrMOS SW pad at (6, 8) -> Inductor pad at (14, 8) carrying 20 A on 1 oz (35 um) F.Cu
    # A narrow 0.5 mm trace over 8 mm would drop ~180 mV; a 4.5 mm-wide synthesized pour drops < 8 mV!
    prob_d = dict(
        nets=[dict(id=0, name=''), dict(id=1, name='SW_PH0')],
        pads=[
            _pad('U10', '1', 1, 6.0, 8.0, 2.5, 3.0, 'F.Cu'),
            _pad('L1', '1', 1, 14.0, 8.0, 2.5, 3.0, 'F.Cu'),
        ],
        vias=[],
    )
    sol = dict(format='gpuroute-solution', version=1, tracks=[], vias=[])
    rep = physroute.synthesize_power_polygon(
        prob_d, sol, 'SW_PH0', layer='F.Cu', current_a=15.0,
        t_cu_mm=0.070, pad_margin_mm=0.8, target_plane='In3.Cu',
        via_pitch_mm=1.2, max_ir_drop_mv=10.0, max_j_a_mm2=75.0, backend='numpy',
    )
    assert rep['ok'], f'expected power polygon IR drop & J PASS, got {rep}'
    assert rep['ir_drop_mv'] < 15.0, f'IR drop too high: {rep["ir_drop_mv"]} mV'
    assert rep['vias_added'] >= 10, f'expected >= 10 stitched via-farm vias, got {rep["vias_added"]}'
    assert len(sol.get('power_pours', [])) == 1
    print(f'  PASS test_power_polygon_ir_drop (15 A -> {rep["ir_drop_mv"]:.2f} mV IR drop, J={rep["peak_j_a_mm2"]:.1f} A/mm2, +{rep["vias_added"]} vias)')


def test_kicad_teardrops_and_dfm_polish():
    """Verify native KiCad teardrops (`--teardrops`) + `kicad/dfm_polish.py` (refdes, Pin-1, 3 fiducials,
    User.Drawings fab table) with 0 routing/clearance DRC violations."""
    try:
        import pcbnew
    except ImportError:
        print('  SKIP test_kicad_teardrops_and_dfm_polish (pcbnew not installed)')
        return
    repo = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo / 'kicad'))
    import dfm_polish

    with tempfile.TemporaryDirectory(prefix='gpuroute-dfm-') as td:
        td = Path(td)
        board = pcbnew.BOARD()
        board.SetCopperLayerCount(4)
        ds = board.GetDesignSettings()
        ds.m_TrackMinWidth = int(0.05 * 1e6)
        ds.m_MinClearance = int(0.095 * 1e6)
        ds.m_ViasMinSize = int(0.20 * 1e6)
        ds.m_ViasMinDrill = int(0.08 * 1e6)
        ds.m_MicroViasAllowed = True
        ds.m_BlindBuriedViaAllowed = True
        for a, b in [((0, 0), (40, 0)), ((40, 0), (40, 26)), ((40, 26), (0, 26)), ((0, 26), (0, 0))]:
            sh = pcbnew.PCB_SHAPE(board)
            sh.SetShape(pcbnew.SHAPE_T_SEGMENT)
            sh.SetLayer(pcbnew.Edge_Cuts)
            sh.SetStart(pcbnew.VECTOR2I(int(a[0] * 1e6), int(a[1] * 1e6)))
            sh.SetEnd(pcbnew.VECTOR2I(int(b[0] * 1e6), int(b[1] * 1e6)))
            sh.SetWidth(int(0.1 * 1e6))
            board.Add(sh)
        ni1 = pcbnew.NETINFO_ITEM(board, 'SIG0', 1)
        board.Add(ni1)
        # Add 8-pin IC U1 so Pin-1 silkscreen dot is placed
        fp = pcbnew.FOOTPRINT(board)
        fp.SetReference('U1')
        fp.SetPosition(pcbnew.VECTOR2I(int(14.0 * 1e6), int(13.0 * 1e6)))
        for k in range(8):
            pad = pcbnew.PAD(fp)
            pad.SetNumber(str(k + 1))
            pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
            pad.SetShape(pcbnew.PAD_SHAPE_RECT)
            pad.SetSize(pcbnew.VECTOR2I(int(0.4 * 1e6), int(0.4 * 1e6)))
            dx = -2.0 + (k % 4) * 1.2
            dy = -1.0 if k < 4 else 1.0
            from gpuroute.kicad import _compat
            _compat.set_pad_pos0(pad, pcbnew.VECTOR2I(int(dx * 1e6), int(dy * 1e6)))
            pad.SetPosition(pcbnew.VECTOR2I(int((14.0 + dx) * 1e6), int((13.0 + dy) * 1e6)))
            pad.SetLayerSet(pad.SMDMask())
            if k == 0:
                pad.SetNet(ni1)
            fp.Add(pad)
        board.Add(fp)
        # Second single-pad target J1 on B.Cu
        fp2 = pcbnew.FOOTPRINT(board)
        fp2.SetReference('J1')
        fp2.SetPosition(pcbnew.VECTOR2I(int(26.0 * 1e6), int(12.0 * 1e6)))
        pad2 = pcbnew.PAD(fp2)
        pad2.SetNumber('1')
        pad2.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
        pad2.SetShape(pcbnew.PAD_SHAPE_RECT)
        pad2.SetSize(pcbnew.VECTOR2I(int(0.5 * 1e6), int(0.5 * 1e6)))
        _compat.set_pad_pos0(pad2, pcbnew.VECTOR2I(0, 0))
        pad2.SetPosition(pcbnew.VECTOR2I(int(26.0 * 1e6), int(12.0 * 1e6)))
        lset_b = pcbnew.LSET()
        lset_b.AddLayer(pcbnew.B_Cu)
        lset_b.AddLayer(pcbnew.B_Mask)
        pad2.SetLayerSet(lset_b)
        pad2.SetNet(ni1)
        fp2.Add(pad2)
        board.Add(fp2)

        in_pcb = td / 'dfm.kicad_pcb'
        pcbnew.SaveBoard(str(in_pcb), board)
        pro_json = json.dumps(dict(
            board=dict(design_settings=dict(rules=dict(
                min_clearance=0.095, min_track_width=0.05, min_via_diameter=0.20,
                min_via_annular_width=0.05, min_through_hole_diameter=0.08, solder_mask_min_width=0.0,
            ))),
            net_settings=dict(classes=[dict(name='Default', clearance=0.095, track_width=0.075, via_diameter=0.35, via_drill=0.15)]),
        ))
        out_dir = td / 'out'
        out_dir.mkdir()
        (td / 'dfm.kicad_pro').write_text(pro_json)
        (out_dir / 'dfm.kicad_pro').write_text(pro_json)
        sol = dict(
            format='gpuroute-solution', version=1,
            tracks=[
                dict(net_name='SIG0', layer='F.Cu', a=[12.0, 12.0], b=[12.0, 9.0], width=0.075),
                dict(net_name='SIG0', layer='F.Cu', a=[12.0, 9.0], b=[20.0, 9.0], width=0.075),
                dict(net_name='SIG0', layer='B.Cu', a=[20.0, 9.0], b=[26.0, 12.0], width=0.075),
            ],
            vias=[
                dict(net_name='SIG0', pos=[20.0, 9.0], diameter=0.35, drill=0.15, span=['F.Cu', 'B.Cu'], via_type='through'),
            ],
        )
        sol_path = td / 'sol.json'
        sol_path.write_text(json.dumps(sol))
        env = dict(os.environ, XDG_CONFIG_HOME='/tmp')
        r = subprocess.run([
            sys.executable, str(repo / 'kicad' / 'import_solution.py'),
            str(in_pcb), str(sol_path), str(out_dir), '--teardrops',
        ], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        assert 'added 2 native teardrop zones' in r.stdout, r.stdout

        out_pcb = out_dir / 'dfm.kicad_pcb'
        pstats = dfm_polish.polish_board(out_pcb, out_pcb, title='TEST FAB SPEC', notes=['IMPEDANCE: 85 OHM DIFF'])
        assert pstats['fiducials'] == 3, f'expected 3 global fiducials, got {pstats}'
        assert pstats['pin1_markers'] >= 1, f'expected >= 1 Pin-1 marker, got {pstats}'
        assert pstats['fab_lines'] >= 4, f'expected >= 4 fab drawing lines, got {pstats}'
        assert pstats['refdes_hidden'] == 0 and pstats['refdes_placed'] == 2, f'expected 100% refdes placed, got {pstats}'

        b2 = pcbnew.LoadBoard(str(out_pcb))
        td_zones = [
            z for z in b2.Zones()
            if (hasattr(z, 'IsTeardropArea') and z.IsTeardropArea())
            or (hasattr(z, 'GetZoneName') and z.GetZoneName() == 'gpuroute_teardrop')
        ]
        assert len(td_zones) == 2, f'expected 2 teardrop zones on board, got {len(td_zones)}'
        drc_rpt = out_dir / 'drc_polished.rpt'
        _compat.run_drc(str(out_pcb), str(drc_rpt), board=b2, pcbnew_mod=pcbnew)
        drc_txt = drc_rpt.read_text()
        assert '[clearance]' not in drc_txt and 'Found 0 unconnected pads' in drc_txt and '[silk_over_copper]' not in drc_txt, drc_txt
        print(f'  PASS test_kicad_teardrops_and_dfm_polish ({len(td_zones)} teardrops, {pstats}, 0 clearance/silk/unconnected DRC)')


def test_silkscreen_modes_all_ics_none():
    """Verify dfm_polish never half-labels passive arrays: all (100% placed even over masked F.Cu tracks),
    ics (100% ICs/connectors, 0% passives), and none (0% refdes)."""
    try:
        import pcbnew
    except ImportError:
        print('  SKIP test_silkscreen_modes_all_ics_none (pcbnew not installed)')
        return
    repo = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo / 'kicad'))
    import dfm_polish

    with tempfile.TemporaryDirectory(prefix='gpuroute-silk-') as td:
        td = Path(td)
        board = pcbnew.BOARD()
        board.SetCopperLayerCount(2)
        for a, b in [((0, 0), (45, 0)), ((45, 0), (45, 25)), ((45, 25), (0, 25)), ((0, 25), (0, 0))]:
            sh = pcbnew.PCB_SHAPE(board)
            sh.SetShape(pcbnew.SHAPE_T_SEGMENT)
            sh.SetLayer(pcbnew.Edge_Cuts)
            sh.SetStart(pcbnew.VECTOR2I(int(a[0] * 1e6), int(a[1] * 1e6)))
            sh.SetEnd(pcbnew.VECTOR2I(int(b[0] * 1e6), int(b[1] * 1e6)))
            sh.SetWidth(int(0.1 * 1e6))
            board.Add(sh)
        # Major IC U1 + tight row of 8 0402 caps C101..C108 with F.Cu masked tracks running beside them
        fp_u = pcbnew.FOOTPRINT(board)
        fp_u.SetReference('U1')
        fp_u.SetPosition(pcbnew.VECTOR2I(int(10.0 * 1e6), int(10.0 * 1e6)))
        for k in range(8):
            p = pcbnew.PAD(fp_u)
            p.SetNumber(str(k + 1)); p.SetAttribute(pcbnew.PAD_ATTRIB_SMD); p.SetShape(pcbnew.PAD_SHAPE_RECT)
            p.SetSize(pcbnew.VECTOR2I(int(0.4 * 1e6), int(0.4 * 1e6)))
            dx, dy = -1.5 + (k % 4) * 1.0, (-1.0 if k < 4 else 1.0)
            from gpuroute.kicad import _compat
            _compat.set_pad_pos0(p, pcbnew.VECTOR2I(int(dx * 1e6), int(dy * 1e6)))
            p.SetPosition(pcbnew.VECTOR2I(int((10.0 + dx) * 1e6), int((10.0 + dy) * 1e6)))
            p.SetLayerSet(p.SMDMask())
            fp_u.Add(p)
        board.Add(fp_u)
        for i in range(8):
            cx = 16.0 + (i // 2) * 4.5 + (i % 2) * 1.1
            cy = 18.0
            fp_c = pcbnew.FOOTPRINT(board)
            fp_c.SetReference(f'C{101 + i}')
            fp_c.SetPosition(pcbnew.VECTOR2I(int(cx * 1e6), int(cy * 1e6)))
            for sgn, num in ((-0.45, '1'), (0.45, '2')):
                p = pcbnew.PAD(fp_c)
                p.SetNumber(num); p.SetAttribute(pcbnew.PAD_ATTRIB_SMD); p.SetShape(pcbnew.PAD_SHAPE_RECT)
                p.SetSize(pcbnew.VECTOR2I(int(0.48 * 1e6), int(0.50 * 1e6)))
                _compat.set_pad_pos0(p, pcbnew.VECTOR2I(0, int(sgn * 1e6)))
                p.SetPosition(pcbnew.VECTOR2I(int(cx * 1e6), int((cy + sgn) * 1e6)))
                p.SetLayerSet(p.SMDMask())
                fp_c.Add(p)
            board.Add(fp_c)
            # Masked F.Cu track running straight north from each cap (must NOT hide its refdes!)
            tr = pcbnew.PCB_TRACK(board)
            tr.SetStart(pcbnew.VECTOR2I(int(cx * 1e6), int((cy - 0.5) * 1e6)))
            tr.SetEnd(pcbnew.VECTOR2I(int(cx * 1e6), int(12.0 * 1e6)))
            tr.SetWidth(int(0.10 * 1e6)); tr.SetLayer(pcbnew.F_Cu)
            board.Add(tr)

        base_pcb = td / 'silk.kicad_pcb'
        pcbnew.SaveBoard(str(base_pcb), board)

        st_all = dfm_polish.polish_board(base_pcb, td / 'all.kicad_pcb', add_fids=False, add_fab=False, silk_mode='all')
        assert st_all['refdes_placed'] == 9 and st_all['refdes_hidden'] == 0, st_all
        b_all = pcbnew.LoadBoard(str(td / 'all.kicad_pcb'))
        rpt = td / 'drc_all.rpt'
        _compat.run_drc(str(td / 'all.kicad_pcb'), str(rpt), board=b_all, pcbnew_mod=pcbnew)
        dtxt = rpt.read_text()
        assert '[silk_overlap]' not in dtxt and '[silk_over_copper]' not in dtxt, dtxt

        st_ics = dfm_polish.polish_board(base_pcb, td / 'ics.kicad_pcb', add_fids=False, add_fab=False, silk_mode='ics')
        assert st_ics['refdes_placed'] == 1 and st_ics['refdes_hidden'] == 8, st_ics

        st_none = dfm_polish.polish_board(base_pcb, td / 'none.kicad_pcb', add_fids=False, add_fab=False, silk_mode='none')
        assert st_none['refdes_placed'] == 0 and st_none['refdes_hidden'] == 9, st_none
        print(f'  PASS test_silkscreen_modes_all_ics_none (all={st_all["refdes_placed"]}/9, ics=1/9, none=0/9, 0 silk DRC)')


def test_prune_dangling_vias_and_stubs():
    """Verify import_solution.py --prune-dangling removes unused pre-placed signal vias and orphaned
    F.Cu fanout stubs while preserving active signal vias and GND/power vias (0 DRC warnings)."""
    try:
        import pcbnew
    except ImportError:
        print('  SKIP test_prune_dangling_vias_and_stubs (pcbnew not installed)')
        return
    repo = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory(prefix='gpuroute-prune-') as td:
        td = Path(td)
        board = pcbnew.BOARD()
        board.SetCopperLayerCount(4)
        ds = board.GetDesignSettings()
        ds.m_TrackMinWidth = int(0.05 * 1e6)
        ds.m_MinClearance = int(0.095 * 1e6)
        ds.m_ViasMinSize = int(0.20 * 1e6)
        ds.m_ViasMinDrill = int(0.08 * 1e6)
        ds.m_BlindBuriedViaAllowed = True
        for a, b in [((0, 0), (30, 0)), ((30, 0), (30, 20)), ((30, 20), (0, 20)), ((0, 20), (0, 0))]:
            sh = pcbnew.PCB_SHAPE(board)
            sh.SetShape(pcbnew.SHAPE_T_SEGMENT); sh.SetLayer(pcbnew.Edge_Cuts)
            sh.SetStart(pcbnew.VECTOR2I(int(a[0] * 1e6), int(a[1] * 1e6)))
            sh.SetEnd(pcbnew.VECTOR2I(int(b[0] * 1e6), int(b[1] * 1e6)))
            sh.SetWidth(int(0.1 * 1e6)); board.Add(sh)
        ni_s = pcbnew.NETINFO_ITEM(board, 'SIG0', 1); board.Add(ni_s)
        ni_g = pcbnew.NETINFO_ITEM(board, 'GND', 2); board.Add(ni_g)
        for ref, x, y in (('U1', 8.0, 10.0), ('U2', 22.0, 10.0)):
            fp = pcbnew.FOOTPRINT(board); fp.SetReference(ref)
            fp.SetPosition(pcbnew.VECTOR2I(int(x * 1e6), int(y * 1e6)))
            p = pcbnew.PAD(fp); p.SetNumber('1'); p.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
            p.SetShape(pcbnew.PAD_SHAPE_RECT); p.SetSize(pcbnew.VECTOR2I(int(0.5 * 1e6), int(0.5 * 1e6)))
            from gpuroute.kicad import _compat
            _compat.set_pad_pos0(p, pcbnew.VECTOR2I(0, 0)); p.SetPosition(pcbnew.VECTOR2I(int(x * 1e6), int(y * 1e6)))
            p.SetLayerSet(p.SMDMask()); p.SetNet(ni_s); fp.Add(p); board.Add(fp)
        # Pre-placed unused fanout stub + unused blind via north of U1 pad (router won't use them!)
        tr_stub = pcbnew.PCB_TRACK(board)
        tr_stub.SetStart(pcbnew.VECTOR2I(int(8.0 * 1e6), int(10.0 * 1e6)))
        tr_stub.SetEnd(pcbnew.VECTOR2I(int(8.0 * 1e6), int(8.5 * 1e6)))
        tr_stub.SetWidth(int(0.12 * 1e6)); tr_stub.SetLayer(pcbnew.F_Cu); tr_stub.SetNet(ni_s)
        board.Add(tr_stub)
        v_unused = pcbnew.PCB_VIA(board)
        v_unused.SetPosition(pcbnew.VECTOR2I(int(8.0 * 1e6), int(8.5 * 1e6)))
        _, vt_blind, _, _ = _compat.via_type_codes(pcbnew)
        v_unused.SetViaType(vt_blind); v_unused.SetLayerPair(pcbnew.F_Cu, pcbnew.In1_Cu)
        _compat.set_via_width_nm(v_unused, int(0.30 * 1e6), pcbnew.F_Cu)
        _compat.set_via_drill_nm(v_unused, int(0.15 * 1e6), pcbnew.F_Cu)
        v_unused.SetNet(ni_s); board.Add(v_unused)
        # Add GND planes on In1.Cu & In2.Cu so the GND stitching via connects two real planes (0 via_dangling!)
        for zlay in (pcbnew.In1_Cu, pcbnew.In2_Cu):
            z = pcbnew.ZONE(board); z.SetNet(ni_g); z.SetLayer(zlay)
            ol = z.Outline(); i0 = ol.NewOutline()
            for qx, qy in ((1, 1), (29, 1), (29, 19), (1, 19)):
                ol.Append(int(qx * 1e6), int(qy * 1e6), i0)
            board.Add(z)
        # GND stitching via (MUST be preserved!)
        v_gnd = pcbnew.PCB_VIA(board)
        v_gnd.SetPosition(pcbnew.VECTOR2I(int(15.0 * 1e6), int(5.0 * 1e6)))
        v_gnd.SetWidth(int(0.60 * 1e6)); v_gnd.SetDrill(int(0.30 * 1e6))
        v_gnd.SetNet(ni_g); board.Add(v_gnd)

        in_pcb = td / 'p.kicad_pcb'
        pcbnew.SaveBoard(str(in_pcb), board)
        sol = dict(format='gpuroute-solution', version=1,
                   tracks=[dict(net_name='SIG0', layer='F.Cu', a=[8.0, 10.0], b=[22.0, 10.0], width=0.15)],
                   vias=[])
        sol_p = td / 'sol.json'; sol_p.write_text(json.dumps(sol))
        out_dir = td / 'out'
        r = subprocess.run([
            sys.executable, str(repo / 'kicad' / 'import_solution.py'),
            str(in_pcb), str(sol_p), str(out_dir), '--prune-dangling',
        ], env=dict(os.environ, XDG_CONFIG_HOME='/tmp'), capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        assert 'pruned 1 dangling signal vias and 1 orphaned fanout stubs' in r.stdout, r.stdout
        b2 = pcbnew.LoadBoard(str(out_dir / 'p.kicad_pcb'))
        vias_left = [t for t in b2.GetTracks() if isinstance(t, pcbnew.PCB_VIA)]
        assert len(vias_left) == 1 and vias_left[0].GetNetname() == 'GND', vias_left
        dtxt = (out_dir / 'drc.rpt').read_text()
        assert '[via_dangling]' not in dtxt and '[track_dangling]' not in dtxt and 'Found 0 unconnected pads' in dtxt, dtxt
        print('  PASS test_prune_dangling_vias_and_stubs (1 unused via + 1 orphaned stub pruned, GND preserved, 0 dangling DRC)')


def test_star_ground_island_and_inductor_keepout():
    """Verify synthesize_star_ground_island builds a tight pad-aligned star-GND copper island +
    paste-clear stitching via cluster, and audit_inductor_keepout flags unshielded traces under L*."""
    from gpuroute.physroute import synthesize_star_ground_island, audit_inductor_keepout

    prob_d = dict(
        layers=[dict(name='F.Cu', id=0), dict(name='In1.Cu', id=1), dict(name='In2.Cu', id=2), dict(name='B.Cu', id=3)],
        nets=[dict(id=1, name='GND'), dict(id=2, name='VSTOR'), dict(id=3, name='LX'),
              dict(id=4, name='+3V0'), dict(id=5, name='EN')],
        pads=[
            dict(ref='U3', num='3', net=1, pos=[16.95, 8.95], layers=['F.Cu'], shape=dict(w=0.68, h=0.34)),
            dict(ref='U3', num='2', net=3, pos=[16.95, 9.60], layers=['F.Cu'], shape=dict(w=0.68, h=0.34)),
            dict(ref='C8', num='2', net=1, pos=[16.78, 7.50], layers=['F.Cu'], shape=dict(w=0.80, h=0.95)),
            dict(ref='C9', num='1', net=1, pos=[18.75, 9.07], layers=['F.Cu'], shape=dict(w=0.62, h=0.56)),
            dict(ref='C11', num='2', net=1, pos=[20.45, 8.78], layers=['F.Cu'], shape=dict(w=0.95, h=0.80)),
            dict(ref='L2', num='1', net=2, pos=[15.05, 12.25], layers=['F.Cu'], shape=dict(w=0.90, h=1.35)),
            dict(ref='L2', num='2', net=3, pos=[16.95, 12.25], layers=['F.Cu'], shape=dict(w=0.90, h=1.35)),
        ],
        vias=[],
    )
    sol = dict(tracks=[], vias=[])
    rep = synthesize_star_ground_island(
        prob_d, sol, refs=('U3', 'C8', 'C9', 'C11'),
        net_name='GND', layer='F.Cu', target_plane='In1.Cu',
        pad_margin_mm=0.35, via_pitch_mm=1.0,
    )
    assert rep['ok'], rep
    assert set(rep['refs']) == {'U3', 'C8', 'C9', 'C11'}, rep
    assert rep['vias_added'] >= 2, f'expected clustered stitching vias inside star-GND island, got {rep}'
    assert len(sol.get('power_pours', [])) == 1
    assert sol['power_pours'][0]['solid_pads'] is True
    assert sol['power_pours'][0]['kind'] == 'star_ground_island'

    # Audit inductor keepout: 1) clean trace beside L2 -> 0 findings; 2) EN under L2 on 2L -> error; 3) 4L opposite side -> warning
    sol_clean = dict(tracks=[dict(net_name='EN', layer='F.Cu', a=[13.2, 10.7], b=[15.0, 10.25], width=0.18)])
    a_clean = audit_inductor_keepout(prob_d, sol_clean, sensitive_nets=('EN',))
    assert a_clean['ok'] and len(a_clean['findings']) == 0, a_clean

    sol_bad = dict(tracks=[dict(net_name='EN', layer='B.Cu', a=[16.0, 11.2], b=[16.0, 13.5], width=0.18)])
    prob_2l = dict(prob_d, layers=[dict(name='F.Cu', id=0), dict(name='B.Cu', id=1)])
    a_2l = audit_inductor_keepout(prob_2l, sol_bad, sensitive_nets=('EN',))
    assert not a_2l['ok'] and a_2l['findings'][0]['severity'] == 'error', a_2l

    a_4l = audit_inductor_keepout(prob_d, sol_bad, sensitive_nets=('EN',))
    assert a_4l['ok'] and len(a_4l['findings']) == 1 and a_4l['findings'][0]['severity'] == 'warning', a_4l
    print(f"  PASS test_star_ground_island_and_inductor_keepout (island={rep['island_mm2']} mm2, {rep['vias_added']} vias, keepout audit ok)")


def test_dfm_rotated_silk_pin1_and_fiducial_clearance():
    """Verify dfm_polish compensates rotated footprints for true 0-deg world horizontal silkscreen,
    places Pin-1 dots on 6-pin U* regulators, and sets 0.65 mm fiducial clearance (0 solder_mask_bridge with F.Cu pour)."""
    try:
        import pcbnew
    except ImportError:
        print('  SKIP test_dfm_rotated_silk_pin1_and_fiducial_clearance (pcbnew not installed)')
        return
    from gpuroute.kicad import dfm_polish

    with tempfile.TemporaryDirectory(prefix='gpuroute-dfm-fix-') as td:
        td = Path(td)
        board = pcbnew.BOARD()
        board.SetCopperLayerCount(2)
        ds = board.GetDesignSettings()
        ds.m_SolderMaskMinWidth = int(0.08 * 1e6)
        ni_g = pcbnew.NETINFO_ITEM(board, 'GND', 1)
        board.Add(ni_g)
        for a, b in [((0, 0), (30, 0)), ((30, 0), (30, 20)), ((30, 20), (0, 20)), ((0, 20), (0, 0))]:
            sh = pcbnew.PCB_SHAPE(board); sh.SetShape(pcbnew.SHAPE_T_SEGMENT); sh.SetLayer(pcbnew.Edge_Cuts)
            sh.SetStart(pcbnew.VECTOR2I(int(a[0] * 1e6), int(a[1] * 1e6)))
            sh.SetEnd(pcbnew.VECTOR2I(int(b[0] * 1e6), int(b[1] * 1e6)))
            sh.SetWidth(int(0.12 * 1e6)); board.Add(sh)

        # 6-pin regulator U3 rotated -90 deg
        fp = pcbnew.FOOTPRINT(board)
        fp.SetReference('U3')
        fp.SetPosition(pcbnew.VECTOR2I(int(15.0 * 1e6), int(10.0 * 1e6)))
        for idx, (dx, dy) in enumerate([(-0.95, -0.65), (-0.95, 0.0), (-0.95, 0.65), (0.95, 0.65), (0.95, 0.0), (0.95, -0.65)], 1):
            p = pcbnew.PAD(fp); p.SetNumber(str(idx)); p.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
            p.SetShape(pcbnew.PAD_SHAPE_RECT); p.SetSize(pcbnew.VECTOR2I(int(0.6 * 1e6), int(0.32 * 1e6)))
            from gpuroute.kicad import _compat
            _compat.set_pad_pos0(p, pcbnew.VECTOR2I(int(dx * 1e6), int(dy * 1e6)))
            p.SetPosition(pcbnew.VECTOR2I(int((15.0 + dx) * 1e6), int((10.0 + dy) * 1e6)))
            p.SetLayerSet(p.SMDMask()); fp.Add(p)
        fp.SetOrientationDegrees(-90.0)
        board.Add(fp)

        # Full F.Cu GND pour so fiducial clearance is tested against solder_mask_bridge DRC!
        z = pcbnew.ZONE(board); z.SetNet(ni_g); z.SetLayer(pcbnew.F_Cu)
        z.SetLocalClearance(int(0.20 * 1e6))
        ol = z.Outline(); i0 = ol.NewOutline()
        for qx, qy in ((1, 1), (29, 1), (29, 19), (1, 19)):
            ol.Append(int(qx * 1e6), int(qy * 1e6), i0)
        board.Add(z)

        p_in = td / 'rot.kicad_pcb'
        pcbnew.SaveBoard(str(p_in), board)
        pstats = dfm_polish.polish_board(p_in, p_in, silk_mode='all')
        assert pstats['pin1_markers'] >= 1, f'expected Pin-1 dot on 6-pin U3, got {pstats}'
        assert pstats['fiducials'] == 3, pstats

        b2 = pcbnew.LoadBoard(str(p_in))
        pcbnew.ZONE_FILLER(b2).Fill(b2.Zones())
        pcbnew.SaveBoard(str(p_in), b2)

        b3 = pcbnew.LoadBoard(str(p_in))
        u3 = b3.FindFootprintByReference('U3')
        # World angle = (fp_orientation + local_text_angle) % 180 should be 0 (horizontal)!
        fp_ang = float(u3.GetOrientationDegrees())
        txt_ang = float(u3.Reference().GetTextAngleDegrees())
        world_ang = (fp_ang + txt_ang) % 180.0
        assert min(world_ang, 180.0 - world_ang) < 1.0, f'expected horizontal world angle, got fp={fp_ang}, txt={txt_ang}, world={world_ang}'

        drc_p = td / 'drc.rpt'
        _compat.run_drc(str(p_in), str(drc_p), board=b3, pcbnew_mod=pcbnew)
        dtxt = drc_p.read_text()
        assert '[solder_mask_bridge]' not in dtxt, dtxt
        print(f'  PASS test_dfm_rotated_silk_pin1_and_fiducial_clearance (world_ang={world_ang:.1f} deg, pin1={pstats["pin1_markers"]}, 0 solder_mask_bridge)')


def test_via_pad_solder_wicking_enforcement():
    """Verify FO-CLR-2 non-VIPPO solder-mask dam enforcement (>= 0.25 mm from EVERY SMD pad,
    own net included) across synthesize_power_polygon, synthesize_star_ground_island (both outer
    layers), add_gssg_return_vias (avoiding same-net GND SMD pads), and viapad.audit_solder_wicking."""
    # 1. audit_solder_wicking catches a same-net via crowding an SMD pad and passes once pulled onto a dog-bone
    prob_a = dict(
        layers=[dict(name='F.Cu'), dict(name='In1.Cu'), dict(name='In2.Cu'), dict(name='B.Cu')],
        nets=[dict(id=0, name=''), dict(id=1, name='EN')],
        pads=[_pad('U3', '6', 1, 16.35, 9.05, 0.34, 0.68, 'F.Cu')],
        vias=[],
    )
    sol_bad = dict(vias=[dict(net_name='EN', pos=[16.05, 8.70], diameter=0.50, drill=0.25, span=['F.Cu', 'B.Cu'])])
    aud_bad = viapad.audit_solder_wicking(prob_a, sol_bad)
    assert not aud_bad['ok'] and len(aud_bad['violations']) == 1, aud_bad
    assert aud_bad['violations'][0]['pad'] == 'U3.6' and aud_bad['violations'][0]['edge_gap_mm'] < 0.0

    sol_ok = dict(vias=[dict(net_name='EN', pos=[15.60, 8.35], diameter=0.50, drill=0.25, span=['F.Cu', 'B.Cu'])])
    aud_ok = viapad.audit_solder_wicking(prob_a, sol_ok)
    assert aud_ok['ok'] and len(aud_ok['violations']) == 0, aud_ok

    # 2. synthesize_power_polygon never places stitched vias inside or < 0.25 mm from same-net SMD pads
    prob_p = dict(
        layers=[dict(name='F.Cu'), dict(name='In1.Cu'), dict(name='In2.Cu'), dict(name='B.Cu')],
        nets=[dict(id=0, name=''), dict(id=1, name='SW_PH0')],
        pads=[
            _pad('U10', '1', 1, 6.0, 8.0, 2.5, 3.0, 'F.Cu'),
            _pad('L1', '1', 1, 14.0, 8.0, 2.5, 3.0, 'F.Cu'),
        ],
        vias=[],
    )
    sol_p = dict(tracks=[], vias=[])
    rep_p = physroute.synthesize_power_polygon(
        prob_p, sol_p, 'SW_PH0', layer='F.Cu', current_a=15.0,
        t_cu_mm=0.070, pad_margin_mm=0.8, target_plane='In2.Cu',
        via_pitch_mm=1.2, max_ir_drop_mv=10.0, max_j_a_mm2=75.0, backend='numpy',
    )
    assert rep_p['vias_added'] >= 10, rep_p
    aud_p = viapad.audit_solder_wicking(prob_p, sol_p)
    assert aud_p['ok'], f'power polygon stitched vias violated FO-CLR-2: {aud_p}'

    # 3. synthesize_star_ground_island avoids BOTH F.Cu and B.Cu SMD pads for through-vias
    prob_g = dict(
        layers=[dict(name='F.Cu'), dict(name='In1.Cu'), dict(name='In2.Cu'), dict(name='B.Cu')],
        nets=[dict(id=0, name=''), dict(id=1, name='GND')],
        pads=[
            _pad('U3', '3', 1, 10.0, 10.0, 0.8, 0.8, 'F.Cu'),
            _pad('C8', '2', 1, 15.0, 10.0, 0.8, 0.8, 'F.Cu'),
            _pad('C11', '2', 1, 12.5, 14.0, 0.8, 0.8, 'F.Cu'),
            _pad('R99', '1', 1, 12.5, 11.5, 1.2, 1.2, 'B.Cu'),  # bottom-side GND SMD pad under island!
        ],
        vias=[],
    )
    sol_g = dict(tracks=[], vias=[])
    rep_g = physroute.synthesize_star_ground_island(prob_g, sol_g, refs=['U3', 'C8', 'C11'])
    assert rep_g['ok'] and rep_g['vias_added'] >= 1, rep_g
    aud_g = viapad.audit_solder_wicking(prob_g, sol_g)
    assert aud_g['ok'], f'star-GND through-vias violated FO-CLR-2 against F.Cu/B.Cu SMD pads: {aud_g}'

    # 4. add_gssg_return_vias refuses to place GND twin via within < 0.25 mm of a same-net GND SMD pad
    prob_gs = dict(
        layers=[
            dict(name='F.Cu', id=0, type='signal', routable=True),
            dict(name='In1.Cu', id=1, type='plane', routable=False),
            dict(name='In2.Cu', id=2, type='signal', routable=True),
            dict(name='B.Cu', id=31, type='signal', routable=True),
        ],
        outline=[dict(outer=_rect(0, 0, 28, 16), holes=[])],
        nets=[dict(id=0, name=''), dict(id=1, name='TX_P'), dict(id=2, name='TX_N'), dict(id=3, name='GND')],
        diff_pairs=[dict(name='TX0', p='TX_P', n='TX_N', width=0.075, gap=0.125)],
        pads=[
            # Same-net GND SMD pad placed directly at the first inline GSSG candidate (12.0, 7.45),
            # while remaining >= 0.30 mm clear of TX_P via at (12.0, 8.0)!
            _pad('C1', '2', 3, 12.0, 7.35, 0.50, 0.40, 'F.Cu'),
        ],
        tracks=[], vias=[],
    )
    sol_gs = dict(
        tracks=[],
        vias=[
            dict(net_name='TX_P', pos=[12.0, 8.0], diameter=0.25, drill=0.10, span=['F.Cu', 'In2.Cu']),
            dict(net_name='TX_N', pos=[12.0, 8.8], diameter=0.25, drill=0.10, span=['F.Cu', 'In2.Cu']),
        ],
    )
    added_gs, stats_gs = antipad.add_gssg_return_vias(prob_gs, sol_gs)
    assert stats_gs['twins_placed'] == 1 and len(added_gs) == 2, stats_gs
    aud_gs = viapad.audit_solder_wicking(prob_gs, sol_gs)
    assert aud_gs['ok'], f'GSSG twin GND vias violated FO-CLR-2 against same-net GND SMD pad: {aud_gs}'
    print(f'  PASS test_via_pad_solder_wicking_enforcement (audit, power_pour={rep_p["vias_added"]}v, star_gnd={rep_g["vias_added"]}v, gssg={len(added_gs)}v: 0 wicking)')


def main():
    test_tapered_neckdowns()
    test_power_polygon_ir_drop()
    test_kicad_teardrops_and_dfm_polish()
    test_silkscreen_modes_all_ics_none()
    test_prune_dangling_vias_and_stubs()
    test_star_ground_island_and_inductor_keepout()
    test_dfm_rotated_silk_pin1_and_fiducial_clearance()
    test_via_pad_solder_wicking_enforcement()
    print('ALL DFM & PDN POLISH TESTS PASSED')


if __name__ == '__main__':
    main()
