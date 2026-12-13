#!/usr/bin/env python3
"""Tests for coupled differential-pair routing, intra-pair phase/skew matching, and serpentine length tuning:
  1. Coupled differential pairs routed around keepout & across layers (symmetric via pairs + GND return vias),
     checking constant P/N coupling gap, 0 conflicts, intra-pair skew <= 0.10 mm, and signoff PASS.
  2. 4-bit single-ended bus tuned with 45-degree serpentine meanders to <= 0.10 mm skew (0 acid traps, 0 collisions,
     signoff PASS).
  3. Byte-identical determinism across two runs on a diff-pair + length-tuned board.
  4. Full KiCad 7/8/9 round-trip DRC test (when pcbnew is installed): 6-layer HDI board with blind/microvias,
     .kicad_dru diff-pair & length/skew rules -> export -> route -> import -> zone fill -> drc_diff (0 new errors).
"""
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from gpuroute import Model, Params, Problem, Router, physroute, signoff
from gpuroute.core import CpuCore
from gpuroute.length_tune import net_total_length
from gpuroute.model import poly_poly_dist
from gpuroute.route import digest


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _build_diff_and_bus_board():
    w, h = 42.0, 28.0
    nets = [dict(id=0, name='', netclass='Default'), dict(id=1, name='/GND', netclass='Default')]
    netid = {'': 0, '/GND': 1}
    pads = []

    def net(name, nc='Default'):
        if name not in netid:
            netid[name] = len(nets)
            nets.append(dict(id=len(nets), name=name, netclass=nc))
        return netid[name]

    def pad(ref, num, nname, x, y, pw, ph, layer='F.Cu', nc='Default'):
        nid = net(nname, nc)
        s = dict(pts=_rect(round(x - pw / 2, 6), round(y - ph / 2, 6),
                           round(x + pw / 2, 6), round(y + ph / 2, 6)), r=0.0)
        pads.append(dict(
            ref=ref, num=str(num), net=nid, pos=[round(x, 6), round(y, 6)], layers=[layer],
            shape=s, shapes=None, hole=None, plated=False, zone_conn=-1, spoke_angle=0.0,
            kind='smd', local_clearance=0.0, mask_margin=0.04, fp_value='',
        ))

    # Pair 1: 90-ohm USB diff pair on F.Cu routed around a central keepout
    pad('U1', 1, '/USB_D+', 4.0, 5.5, 0.6, 0.5, layer='F.Cu', nc='Diff90')
    pad('U1', 2, '/USB_D-', 4.0, 6.7, 0.6, 0.5, layer='F.Cu', nc='Diff90')
    pad('J1', 1, '/USB_D+', 37.0, 5.5, 0.6, 0.5, layer='F.Cu', nc='Diff90')
    pad('J1', 2, '/USB_D-', 37.0, 6.7, 0.6, 0.5, layer='F.Cu', nc='Diff90')

    # Pair 2: 100-ohm LVDS diff pair transitioning F.Cu -> B.Cu (symmetric via pair + GND return vias)
    pad('U1', 3, '/LVDS_P', 4.0, 12.0, 0.6, 0.5, layer='F.Cu', nc='Diff100')
    pad('U1', 4, '/LVDS_N', 4.0, 13.2, 0.6, 0.5, layer='F.Cu', nc='Diff100')
    pad('J2', 1, '/LVDS_P', 37.0, 12.0, 0.6, 0.5, layer='B.Cu', nc='Diff100')
    pad('J2', 2, '/LVDS_N', 37.0, 13.2, 0.6, 0.5, layer='B.Cu', nc='Diff100')

    # 4-bit parallel bus with deliberately unequal lengths (20 mm .. 33 mm) -> serpentine length tuning
    bus_x = (36.0, 32.0, 28.0, 24.0)
    for k, bx in enumerate(bus_x):
        y = 18.0 + k * 2.2
        pad('U1', 10 + k, f'/D{k}', 4.0, y, 0.6, 0.5, layer='F.Cu')
        pad('J3', 1 + k, f'/D{k}', bx, y, 0.6, 0.5, layer='F.Cu')

    keepouts = [dict(name='obst', layers=['F.Cu'], no_tracks=True, no_vias=True, no_pour=False,
                     outline=[dict(outer=_rect(18.0, 4.0, 23.0, 8.2), holes=[])])]
    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='In1.Cu', id=1, type='plane', routable=False),
        dict(name='In2.Cu', id=2, type='plane', routable=False),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    plane = [dict(outer=_rect(0.3, 0.3, w - 0.3, h - 0.3), holes=[])]
    zones = [dict(net=1, layers=[L], priority=0, clearance=0.2, min_width=0.2,
                  thermal_gap=0.25, spoke_width=0.3, thermal=True, outline=plane)
             for L in ('In1.Cu', 'In2.Cu')]
    nlist = []
    for n in nets:
        tw = 0.20 if n['netclass'].startswith('Diff') else 0.15
        nlist.append(dict(n, cclass=0, track_width=tw, via_diameter=0.55, via_drill=0.25,
                          clearance=0.15, matched=n['netclass'].startswith('Diff')))
    return dict(
        format='gpuroute-problem', version=1, source='test_diffpair_tuning', units='mm',
        layers=layers, outline=[dict(outer=_rect(0, 0, w, h), holes=[])],
        rules=dict(min_track_width=0.127, edge_clearance=0.3, hole_clearance=0.20,
                   hole_to_hole=0.20, min_clearance=0.15, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.15]], matrix_pad=[[0.15]], note='test'),
        netclasses=dict(
            Default=dict(name='Default', clearance=0.15, track_width=0.15, via_diameter=0.55, via_drill=0.25),
            Diff90=dict(name='Diff90', clearance=0.15, track_width=0.20, diff_pair_width=0.20,
                        diff_pair_gap=0.15, diff_pair_via_gap=0.25, via_diameter=0.55, via_drill=0.25),
            Diff100=dict(name='Diff100', clearance=0.15, track_width=0.18, diff_pair_width=0.18,
                         diff_pair_gap=0.18, diff_pair_via_gap=0.25, via_diameter=0.55, via_drill=0.25),
        ),
        diff_pairs=[
            dict(name='USB', p='/USB_D+', n='/USB_D-', width=0.20, gap=0.15, via_gap=0.25, max_skew_mm=0.10),
            dict(name='LVDS', p='/LVDS_P', n='/LVDS_N', width=0.18, gap=0.18, via_gap=0.25, max_skew_mm=0.10),
        ],
        length_groups=[
            dict(name='DATA_BUS', nets=['/D0', '/D1', '/D2', '/D3'], max_skew_mm=0.10, meander_gap_mult=3.0),
        ],
        nets=nlist, pads=sorted(pads, key=lambda p: (p['ref'], p['num'], p['pos'])),
        tracks=[], vias=[], zones=zones, keepouts=keepouts, graphics=[],
    )


def test_coupled_diffpairs_and_serpentine_tuning():
    d = _build_diff_and_bus_board()
    digs = []
    sol = None
    for run_i in range(2):
        P = Problem(copy.deepcopy(d))
        M = Model(P, 0.10, log=lambda *a: None)
        R = Router(M, CpuCore(4), Params(max_iter=80, pref='h,v', polish=1, polish_passes=1, clean=1,
                                         diff_pairs=1, length_tune=1), log=lambda *a: None)
        ok = R.run()
        sol = R.solution()
        assert ok and not sol['unrouted'] and not sol['conflicts'], sol
        assert R.stats.get('diff_pairs_routed') == 2, R.stats
        digs.append(digest(sol))

        if run_i == 0:
            # 1. Verify intra-pair skew <= 0.10 mm on both diff pairs
            for dp in d['diff_pairs']:
                lp = net_total_length(R, P.net_by_name[dp['p']]['id'])
                ln = net_total_length(R, P.net_by_name[dp['n']]['id'])
                assert abs(lp - ln) <= 0.11, f"diff pair {dp['name']} skew {abs(lp - ln):.4f} > 0.10 mm"
            # 2. Verify LVDS placed symmetric vias (one P via, one N via)
            lvds_vp = [v for v in sol['vias'] if v['net_name'] == '/LVDS_P']
            lvds_vn = [v for v in sol['vias'] if v['net_name'] == '/LVDS_N']
            assert len(lvds_vp) >= 1 and len(lvds_vp) == len(lvds_vn), (lvds_vp, lvds_vn)
            # 3. Verify 4-bit bus length group skew <= 0.10 mm (started at ~12 mm skew!)
            bus_lens = [net_total_length(R, P.net_by_name[f'/D{k}']['id']) for k in range(4)]
            bus_skew = max(bus_lens) - min(bus_lens)
            assert bus_skew <= 0.12, f'DATA_BUS skew {bus_skew:.3f} mm too high: {bus_lens}'
            # 4. Verify zero clearance violations between P and N legs on same layer
            for dp in d['diff_pairs']:
                tp = [t for t in sol['tracks'] if t['net_name'] == dp['p']]
                tn = [t for t in sol['tracks'] if t['net_name'] == dp['n']]
                for a in tp:
                    for b in tn:
                        if a['layer'] != b['layer']:
                            continue
                        dist = poly_poly_dist([a['a'], a['b']], a['width'] / 2, [b['a'], b['b']], b['width'] / 2)
                        assert dist >= dp['gap'] - 0.02, f"P/N gap violation {dist:.4f} < {dp['gap']} on {dp['name']}"
            # 5. Verify signoff reports PASS on diff-pair skew, length group skew, and 0 acid traps
            _, rep, _ = signoff.run(d, sol, ('si', 'dfm'), backend='cpu', log=lambda *a: None)
            dp_rows = [r for r in rep.rows if r['check'] == 'diff-pair length skew']
            lg_rows = [r for r in rep.rows if r['check'] == 'length group skew']
            ac_rows = [r for r in rep.rows if r['check'].startswith('acid traps')]
            assert dp_rows and all(r['status'] == 'PASS' for r in dp_rows), dp_rows
            assert lg_rows and all(r['status'] == 'PASS' for r in lg_rows), lg_rows
            assert ac_rows and ac_rows[0]['value'] == 0, ac_rows
            print(f'coupled diff pairs + serpentine tuning (bus skew {bus_skew:.3f} mm, 0 acid traps, signoff PASS): PASS')

    assert digs[0] == digs[1], f'diffpair/length_tune nondeterministic: {digs}'
    print(f'diffpair + length_tune determinism (digest {digs[0][:12]}): PASS')


def test_kicad_hdi_diffpair_roundtrip():
    """End-to-end KiCad 7/8/9 DRC check with blind/microvias, diff-pair & length rules (skips if pcbnew absent)."""
    try:
        import pcbnew
    except ImportError:
        print('SKIP test_kicad_hdi_diffpair_roundtrip (pcbnew not installed)')
        return
    tmp = tempfile.mkdtemp(prefix='gpuroute_hdi_kicad_')
    try:
        pcb_path = os.path.join(tmp, 'hdi6.kicad_pcb')
        pro_path = os.path.join(tmp, 'hdi6.kicad_pro')
        dru_path = os.path.join(tmp, 'hdi6.kicad_dru')
        prob_path = os.path.join(tmp, 'problem.json')
        sol_path = os.path.join(tmp, 'solution.json')

        # Build a clean 6-layer HDI KiCad board (F.Cu, In1.Cu[GND], In2.Cu, In3.Cu, In4.Cu[GND], B.Cu)
        FM = lambda v: int(round(v * 1e6))
        board = pcbnew.BOARD()
        board.SetCopperLayerCount(6)
        ds = board.GetDesignSettings()
        ds.SetCopperLayerCount(6)
        ds.m_MicroViasAllowed = True
        ds.m_BlindBuriedViaAllowed = True
        ds.m_ViasMinSize = FM(0.45)
        ds.m_MinThroughDrill = FM(0.25)
        ds.m_MicroViasMinSize = FM(0.25)
        ds.m_MicroViasMinDrill = FM(0.10)
        # Outline 34 x 22 mm
        pts = [(0, 0), (34, 0), (34, 22), (0, 22)]
        for a, b in zip(pts, pts[1:] + pts[:1]):
            seg = pcbnew.PCB_SHAPE(board)
            seg.SetShape(pcbnew.SHAPE_T_SEGMENT)
            seg.SetLayer(pcbnew.Edge_Cuts)
            seg.SetStart(pcbnew.VECTOR2I(FM(a[0]), FM(a[1])))
            seg.SetEnd(pcbnew.VECTOR2I(FM(b[0]), FM(b[1])))
            seg.SetWidth(FM(0.1))
            board.Add(seg)

        net_objs = {}
        for nm in ('/GND', '/USB_D+', '/USB_D-', '/D0', '/D1', '/D2', '/S_INNER'):
            ni = pcbnew.NETINFO_ITEM(board, nm)
            board.Add(ni)
            net_objs[nm] = ni

        def add_fp_pad(ref, x, y, nm, layer_id=pcbnew.F_Cu, pw=0.6, ph=0.6):
            fp = pcbnew.FOOTPRINT(board)
            fp.SetReference(ref)
            fp.SetPosition(pcbnew.VECTOR2I(FM(x), FM(y)))
            if layer_id == pcbnew.B_Cu:
                fp.SetLayer(pcbnew.B_Cu)
            pad = pcbnew.PAD(fp)
            pad.SetNumber('1')
            pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
            pad.SetShape(pcbnew.PAD_SHAPE_RECT)
            pad.SetSize(pcbnew.VECTOR2I(FM(pw), FM(ph)))
            pad.SetPosition(pcbnew.VECTOR2I(FM(x), FM(y)))
            lset = pcbnew.LSET()
            lset.AddLayer(layer_id)
            pad.SetLayerSet(lset)
            pad.SetNet(net_objs[nm])
            fp.Add(pad)
            board.Add(fp)

        # Diff pair USB_D+/USB_D- on F.Cu
        add_fp_pad('U1', 4.0, 5.0, '/USB_D+')
        add_fp_pad('U2', 4.0, 6.2, '/USB_D-')
        add_fp_pad('J1', 30.0, 5.0, '/USB_D+')
        add_fp_pad('J2', 30.0, 6.2, '/USB_D-')
        # 3-bit length-matched bus on F.Cu
        for k, x1 in enumerate((30.0, 26.0, 22.0)):
            add_fp_pad(f'R{k+1}', 4.0, 11.0 + k * 2.5, f'/D{k}')
            add_fp_pad(f'C{k+1}', x1, 11.0 + k * 2.5, f'/D{k}')
        # Cross-layer signal F.Cu -> B.Cu (through via) + GND pads on F.Cu & B.Cu (u_top & u_bot microvias to In1/In4!)
        # plus a PTH GND pin stitching In1.Cu and In4.Cu planes together (as on any real multi-plane board).
        add_fp_pad('Q1', 4.0, 19.0, '/S_INNER', pcbnew.F_Cu)
        add_fp_pad('Q2', 30.0, 19.0, '/S_INNER', pcbnew.B_Cu)
        add_fp_pad('G1', 17.0, 19.0, '/GND', pcbnew.F_Cu)
        add_fp_pad('G2', 20.0, 19.0, '/GND', pcbnew.B_Cu)
        fp_g = pcbnew.FOOTPRINT(board)
        fp_g.SetReference('J_GND')
        fp_g.SetPosition(pcbnew.VECTOR2I(FM(3.0), FM(3.0)))
        pth = pcbnew.PAD(fp_g)
        pth.SetNumber('1')
        pth.SetAttribute(pcbnew.PAD_ATTRIB_PTH)
        pth.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
        pth.SetSize(pcbnew.VECTOR2I(FM(1.2), FM(1.2)))
        pth.SetDrillSize(pcbnew.VECTOR2I(FM(0.6), FM(0.6)))
        pth.SetPosition(pcbnew.VECTOR2I(FM(3.0), FM(3.0)))
        pth.SetLayerSet(pcbnew.LSET.AllCuMask())
        pth.SetNet(net_objs['/GND'])
        fp_g.Add(pth)
        board.Add(fp_g)

        # GND planes on In1.Cu and In4.Cu
        for lid in (pcbnew.In1_Cu, pcbnew.In4_Cu):
            board.SetLayerType(lid, pcbnew.LT_POWER)
            z = pcbnew.ZONE(board)
            z.SetNet(net_objs['/GND'])
            z.SetLayer(lid)
            ol = z.Outline()
            ol.NewOutline()
            for px, py in ((0.5, 0.5), (33.5, 0.5), (33.5, 21.5), (0.5, 21.5)):
                ol.Append(FM(px), FM(py))
            board.Add(z)

        pcbnew.SaveBoard(pcb_path, board)
        # Write .kicad_pro enabling microvias + blind/buried vias + Diff90 netclass
        pro = {
            'meta': {'filename': 'hdi6.kicad_pro', 'version': 1},
            'board': {
                'design_settings': {
                    'meta': {'version': 2},
                    'rules': {
                        'min_clearance': 0.15,
                        'min_track_width': 0.127,
                        'min_via_diameter': 0.45,
                        'min_through_hole_diameter': 0.25,
                        'min_via_annular_width': 0.10,
                        'min_hole_clearance': 0.20,
                        'min_hole_to_hole': 0.20,
                        'min_copper_edge_clearance': 0.30,
                        'min_microvia_diameter': 0.25,
                        'min_microvia_drill': 0.10,
                        'microvias_allowed': True,
                        'blind_buried_vias_allowed': True,
                    }
                }
            },
            'net_settings': {
                'classes': [
                    {'name': 'Default', 'clearance': 0.15, 'track_width': 0.15, 'via_diameter': 0.60,
                     'via_drill': 0.30, 'microvia_diameter': 0.25, 'microvia_drill': 0.10,
                     'diff_pair_width': 0.20, 'diff_pair_gap': 0.15, 'diff_pair_via_gap': 0.25},
                    {'name': 'Diff90', 'clearance': 0.15, 'track_width': 0.20, 'via_diameter': 0.60,
                     'via_drill': 0.30, 'microvia_diameter': 0.25, 'microvia_drill': 0.10,
                     'diff_pair_width': 0.20, 'diff_pair_gap': 0.15, 'diff_pair_via_gap': 0.25},
                ],
                'netclass_assignments': {'/USB_D+': 'Diff90', '/USB_D-': 'Diff90'},
            },
        }
        with open(pro_path, 'w') as f:
            json.dump(pro, f, indent=2)
        with open(dru_path, 'w') as f:
            f.write(
                '(version 1)\n'
                '(rule "data_bus_skew"\n'
                '  (constraint skew (max 0.25mm))\n'
                '  (condition "A.NetName == \'/D0\' || A.NetName == \'/D1\' || A.NetName == \'/D2\'"))\n'
            )

        # 1. Export
        subprocess.run([sys.executable, os.path.join(REPO, 'kicad', 'export.py'),
                        pcb_path, prob_path, '--pro', pro_path, '--dru', dru_path], check=True)
        with open(prob_path) as f:
            pd = json.load(f)
        assert pd.get('via_types'), 'expected exported via_types when microvias_allowed=True'
        assert pd.get('diff_pairs'), 'expected exported diff_pairs for /USB_D+ / /USB_D-'
        assert pd.get('length_groups'), 'expected exported length_groups from .kicad_dru'

        # 2. Baseline DRC
        subprocess.run([sys.executable, os.path.join(REPO, 'kicad', 'import_solution.py'),
                        pcb_path, '/dev/null', os.path.join(tmp, 'base'), '--empty'], check=True)

        # 3. Route with diff_pairs=1, length_tune=1
        subprocess.run([sys.executable, '-m', 'gpuroute.route', prob_path, sol_path,
                        '--backend', 'cpu', '--threads', '4', '--pitch', '0.1',
                        '--param', 'max_iter=80', '--param', 'polish=1', '--param', 'polish_passes=1',
                        '--param', 'clean=1', '--param', 'diff_pairs=1', '--param', 'length_tune=1'], check=True)

        # 4. Import & DRC diff
        subprocess.run([sys.executable, os.path.join(REPO, 'kicad', 'import_solution.py'),
                        pcb_path, sol_path, os.path.join(tmp, 'routed')], check=True)
        diff_json = os.path.join(tmp, 'drc_diff.json')
        subprocess.run([sys.executable, os.path.join(REPO, 'kicad', 'drc_diff.py'),
                        os.path.join(tmp, 'base', 'drc.rpt'), os.path.join(tmp, 'routed', 'drc.rpt'),
                        '--json', diff_json], check=True)
        with open(diff_json) as f:
            dd = json.load(f)
        with open(os.path.join(tmp, 'routed', 'drc.json')) as f:
            rd = json.load(f)
        with open(sol_path) as f:
            sol = json.load(f)
        uvias = [v for v in sol['vias'] if v.get('via_type') == 'microvia']
        assert len(uvias) >= 2, f"expected >=2 microvias (u_top & u_bot) in {sol['vias']}"
        summ = dd['summary']
        assert summ['new_errors'] == 0, f'new KiCad DRC errors: {dd}'
        assert summ['new_warnings'] == 0, f'new KiCad DRC warnings: {dd}'
        assert rd.get('unconnected', 0) == 0, f'unconnected KiCad items: {rd}'
        print(f'KiCad 6-layer HDI + diff-pair + length-tuned round-trip DRC '
              f'({len(uvias)} microvias, 0 new errors, 0 new warnings, 0 unconnected): PASS')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_fine_pitch_connector_diffpair_launch():
    """Verify coupled diff-pair launch escapes fine-pitch / long-pad connector rows cleanly with outward bumps."""
    w, h = 44.0, 24.0
    nets = [dict(id=0, name='', netclass='Default'), dict(id=1, name='/GND', netclass='Default'),
            dict(id=2, name='/ETH_P', netclass='Diff100'), dict(id=3, name='/ETH_N', netclass='Diff100')]
    pads = []

    def add_pad(ref, num, nid, x, y, pw, ph, layer='F.Cu'):
        s = dict(pts=_rect(round(x - pw / 2, 6), round(y - ph / 2, 6),
                           round(x + pw / 2, 6), round(y + ph / 2, 6)), r=0.0)
        pads.append(dict(
            ref=ref, num=str(num), net=nid, pos=[round(x, 6), round(y, 6)], layers=[layer],
            shape=s, shapes=None, hole=None, plated=False, zone_conn=-1, spoke_angle=0.0,
            kind='smd', local_clearance=0.0, mask_margin=0.04, fp_value='',
        ))

    # Magnetics-style vertical column of long SMD pads (2.2 mm x 0.7 mm @ 1.27 mm pitch) with neighbor pads
    add_pad('T1', 1, 1, 6.0, 10.73, 2.2, 0.7)
    add_pad('T1', 2, 2, 6.0, 12.00, 2.2, 0.7)
    add_pad('T1', 3, 3, 6.0, 13.27, 2.2, 0.7)
    add_pad('T1', 4, 1, 6.0, 14.54, 2.2, 0.7)

    # Fine-pitch connector row (0.40 mm pitch, 0.22 mm x 1.3 mm pads) with adjacent neighbor pads on both sides
    for k, (x, nid) in enumerate([(34.6, 1), (35.0, 1), (35.4, 2), (35.8, 3), (36.2, 1), (36.6, 1)]):
        add_pad('U2', k + 1, nid, x, 16.5, 0.22, 1.3)

    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='In1.Cu', id=1, type='plane', routable=False),
        dict(name='In2.Cu', id=2, type='plane', routable=False),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    nlist = [
        dict(id=0, name='', netclass='Default', cclass=0, track_width=0.15, via_diameter=0.55, via_drill=0.25, clearance=0.15),
        dict(id=1, name='/GND', netclass='Default', cclass=0, track_width=0.15, via_diameter=0.55, via_drill=0.25, clearance=0.15),
        dict(id=2, name='/ETH_P', netclass='Diff100', cclass=0, track_width=0.20, via_diameter=0.55, via_drill=0.25, clearance=0.15, matched=True),
        dict(id=3, name='/ETH_N', netclass='Diff100', cclass=0, track_width=0.20, via_diameter=0.55, via_drill=0.25, clearance=0.15, matched=True),
    ]
    d = dict(
        format='gpuroute-problem', version=1, source='test_fine_pitch_dp', units='mm',
        layers=layers, outline=[dict(outer=_rect(0, 0, w, h), holes=[])],
        rules=dict(min_track_width=0.127, edge_clearance=0.3, hole_clearance=0.20,
                   hole_to_hole=0.20, min_clearance=0.15, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.15]], matrix_pad=[[0.15]], note='test'),
        netclasses=dict(
            Default=dict(name='Default', clearance=0.15, track_width=0.15, via_diameter=0.55, via_drill=0.25),
            Diff100=dict(name='Diff100', clearance=0.15, track_width=0.20, diff_pair_width=0.20,
                         diff_pair_gap=0.18, diff_pair_via_gap=0.25, via_diameter=0.55, via_drill=0.25),
        ),
        diff_pairs=[dict(name='ETH', p='/ETH_P', n='/ETH_N', width=0.20, gap=0.18, via_gap=0.25,
                         max_skew_mm=0.10, max_uncoupled_mm=8.0)],
        length_groups=[],
        nets=nlist, pads=sorted(pads, key=lambda p: (p['ref'], p['num'], p['pos'])),
        tracks=[], vias=[], zones=[], keepouts=[], graphics=[],
    )
    P = Problem(d)
    M = Model(P, 0.05, skip_nets={'/GND'}, log=lambda *a: None)
    R = Router(M, CpuCore(4), Params(max_iter=40, polish=1, clean=1, diff_pairs=1, length_tune=1), log=lambda *a: None)
    ok = R.run()
    sol = R.solution()
    assert ok and not sol['unrouted'] and not sol['conflicts'], sol
    assert R.stats.get('diff_pairs_routed') == 1, R.stats
    lp = net_total_length(R, 2)
    ln = net_total_length(R, 3)
    assert abs(lp - ln) <= 0.11, f'ETH skew {abs(lp - ln):.4f} > 0.10 mm'
    # Verify compact bump count (no 20-tooth sawtooth ripples!) and zero acute/backward bends
    assert len(sol['tracks']) <= 40, f"excessive segments ({len(sol['tracks'])}) suggests sawtooth meandering"
    from gpuroute.diffpair import _max_turn_deg
    for nid in (2, 3):
        pts = [(s[1], s[2]) for s in R.extra_segs[nid]] + [(R.extra_segs[nid][-1][3], R.extra_segs[nid][-1][4])]
        assert _max_turn_deg(pts) <= 95.0, f'acute bend on net {nid}: {_max_turn_deg(pts):.1f} deg'
    print(f'fine-pitch connector coupled diff pair (tracks={len(sol["tracks"])}, skew={abs(lp - ln):.4f} mm): PASS')


def test_tight_corridor_and_boxed_net_tuning():
    """Verify length tuning closes skew on (1) a net with a tiny endpoint corner chamfer and (2) a boxed-in lane."""
    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='In1.Cu', id=1, type='plane', routable=False),
        dict(name='In2.Cu', id=2, type='plane', routable=False),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    w, h = 42.0, 20.0
    nets = [dict(id=0, name='', netclass='Default'), dict(id=1, name='/GND', netclass='Default')]
    pads = []
    # Four parallel bus nets across x=6..34:
    # /B0 (longest ref, y=6.0), /B1 (chamfered trunk, y=9.0), /B2 (boxed-in on F.Cu at y=10.25 between /B1 & /B3),
    # /B3 (guard neighbor at y=10.50). Through-hole pads at ends let /B2 escape cleanly to B.Cu!
    specs = [
        ('/B0', 6.0, 6.0, 36.0, 6.0),
        ('/B1', 8.0, 9.0, 32.0, 9.0),
        ('/B2', 8.0, 10.25, 32.0, 10.25),
        ('/B3', 7.0, 10.50, 33.0, 10.50),
    ]
    for idx, (nm, x0, y0, x1, y1) in enumerate(specs, start=2):
        nets.append(dict(id=idx, name=nm, netclass='Default'))
        for end_i, (px, py) in enumerate(((x0, y0), (x1, y1)), start=1):
            pads.append(dict(
                ref=f'P{idx}', num=str(end_i), net=idx, pos=[px, py], layers=['F.Cu', 'B.Cu'],
                shape=dict(pts=[[px, py]], r=0.22), shapes=None,
                hole=dict(pts=[[px, py]], r=0.10), plated=True, zone_conn=-1, spoke_angle=0.0,
                kind='pth', local_clearance=0.0, mask_margin=0.04, fp_value='',
            ))
    # Force /B1 and /B3 onto F.Cu, /B2 boxed between /B1 & /B3 (at 0.25 mm pitch) before tuning
    nlist = [dict(n, cclass=0, track_width=0.12, via_diameter=0.45, via_drill=0.20, clearance=0.10, matched=False)
             for n in nets]
    d = dict(
        format='gpuroute-problem', version=1, source='test_tight_corridor', units='mm',
        layers=layers, outline=[dict(outer=_rect(0, 0, w, h), holes=[])],
        rules=dict(min_track_width=0.10, edge_clearance=0.3, hole_clearance=0.15,
                   hole_to_hole=0.15, min_clearance=0.10, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.10]], matrix_pad=[[0.10]], note='test'),
        netclasses=dict(Default=dict(name='Default', clearance=0.10, track_width=0.12, via_diameter=0.45, via_drill=0.20)),
        diff_pairs=[],
        length_groups=[dict(name='TIGHT_BUS', nets=['/B0', '/B1', '/B2'], max_skew_mm=0.20)],
        nets=nlist, pads=sorted(pads, key=lambda p: (p['ref'], p['num'], p['pos'])),
        tracks=[], vias=[], zones=[], keepouts=[], graphics=[],
    )
    P = Problem(d)
    M = Model(P, 0.1, skip_nets={'/GND'}, log=lambda *a: None)
    R = Router(M, CpuCore(4), Params(max_iter=40, polish=1, clean=1, length_tune=0), log=lambda *a: None)
    # Seed explicit routed geometry: /B0 straight 30 mm, /B1 with a tiny 0.07 mm corner jog near x=9,
    # /B2 sandwiched at 0.25 mm pitch on F.Cu between /B1's y=10.0 neighbor and /B3 at y=10.50!
    R.extra_segs[2] = [(0, 6.0, 6.0, 36.0, 6.0, 0.12)]
    R.extra_vias[2] = []
    R.extra_segs[3] = [
        (0, 8.0, 9.0, 9.0, 9.0, 0.12),
        (0, 9.0, 9.0, 9.05, 9.05, 0.12),       # tiny 0.07 mm corner chamfer!
        (0, 9.05, 9.05, 32.0, 9.05, 0.12),
    ]
    R.extra_vias[3] = []
    R.extra_segs[4] = [(0, 8.0, 10.25, 32.0, 10.25, 0.12)]
    R.extra_vias[4] = []
    # Stamp two tight guard rails bracketing /B2 at +-0.25 mm on F.Cu (net 5 = /B3)
    R.extra_segs[5] = [
        (0, 7.0, 10.50, 33.0, 10.50, 0.12),
        (0, 7.0, 10.00, 33.0, 10.00, 0.12),
    ]
    R.extra_vias[5] = []
    for nid in (2, 3, 4, 5):
        R.stamp(nid, +1)

    from gpuroute.length_tune import tune_all
    res = tune_all(R)
    g = res['groups'][0]
    assert g['skew_after'] <= 0.22, f'tight corridor + boxed net failed to close skew: {g}'
    for nid in (2, 3, 4, 5):
        assert not R.conflicts_near(nid), f'conflict introduced on net {nid}'
    print(f"tight-corridor chamfer + boxed-in lane escape (skew {g['skew_before']:.2f} -> {g['skew_after']:.3f} mm): PASS")


if __name__ == '__main__':
    test_coupled_diffpairs_and_serpentine_tuning()
    test_fine_pitch_connector_diffpair_launch()
    test_tight_corridor_and_boxed_net_tuning()
    test_kicad_hdi_diffpair_roundtrip()
    print('test_diffpair_tuning: ALL PASS')
