#!/usr/bin/env python3
"""Tests for Feature 5:
  1. Multi-net cooperative via reduction (reduce_vias=1) eliminating redundant via pairs
  2. Exact-clearance tangent-arc corner filleting (fillet_mm > 0) + KiCad PCB_ARC import & DRC
  3. Predefined multi-via fallback from .kicad_pro board.design_settings.via_dimensions
"""
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from gpuroute.core import CpuCore
from gpuroute.model import Model
from gpuroute.optimize import reduce_vias
from gpuroute.problem import Problem
from gpuroute.router import Params, Router


def _make_via_swap_board():
    """2-layer board where PTH net (N_PTH) runs horizontally on F.Cu across SMD net (N_SMD) on F.Cu.
    Initial route gives N_SMD 2 vias; cooperative reduce_vias swaps N_PTH to B.Cu -> 0 total vias!"""
    outline = [dict(outer=[[0.0, 0.0], [18.0, 0.0], [18.0, 14.0], [0.0, 14.0]], holes=[])]
    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    nets = [
        dict(id=0, name='', netclass='Default', cclass=0, track_width=0.2, via_diameter=0.6, via_drill=0.3, clearance=0.2),
        dict(id=1, name='N_PTH', netclass='Default', cclass=0, track_width=0.2, via_diameter=0.6, via_drill=0.3, clearance=0.2),
        dict(id=2, name='N_SMD', netclass='Default', cclass=0, track_width=0.2, via_diameter=0.6, via_drill=0.3, clearance=0.2),
    ]

    def pad(ref, num, net, x, y, pth=False):
        return dict(
            ref=ref, num=str(num), net=net, pos=[x, y], kind='pth' if pth else 'smd',
            layers=['F.Cu', 'B.Cu'] if pth else ['F.Cu'],
            shape=dict(pts=[[x, y]], r=0.4), shapes={},
            hole=dict(pts=[[x, y]], r=0.2) if pth else None,
            plated=pth, local_clearance=0.0, zone_conn=1,
        )

    # Keepout walls reaching right up to J1/J2 pads on F.Cu so N_SMD CANNOT detour around N_PTH on F.Cu;
    # only cooperatively moving N_PTH onto B.Cu can eliminate N_SMD's 2 vias!
    keepouts = [
        dict(name='w_left', layers=['F.Cu'], no_tracks=True, no_vias=True, no_pads=False, no_pour=False,
             outline=[dict(outer=[[0.0, 5.5], [4.1, 5.5], [4.1, 8.5], [0.0, 8.5]], holes=[])]),
        dict(name='w_right', layers=['F.Cu'], no_tracks=True, no_vias=True, no_pads=False, no_pour=False,
             outline=[dict(outer=[[13.9, 5.5], [18.0, 5.5], [18.0, 8.5], [13.9, 8.5]], holes=[])]),
    ]
    pads = [
        pad('J1', 1, 1, 4.5, 7.0, pth=True), pad('J2', 1, 1, 13.5, 7.0, pth=True),
        pad('U1', 1, 2, 9.0, 3.0, pth=False), pad('U2', 1, 2, 9.0, 11.0, pth=False),
    ]
    return dict(
        format='gpuroute-problem', version=1, source='synth_via_swap',
        layers=layers, outline=outline, nets=nets, pads=pads,
        tracks=[], vias=[], zones=[], keepouts=keepouts, graphics=[],
        clearance=dict(signatures=[['Default', '']], matrix=[[0.2]], matrix_pad=[[0.2]]),
        rules=dict(min_track_width=0.15, min_clearance=0.15, min_via_diameter=0.5, min_via_drill=0.25,
                   edge_clearance=0.3, hole_clearance=0.25, hole_to_hole=0.25, dru=False),
    )


def _make_tight_via_corridor_board(with_fallback_via=True):
    """2-layer board where an SMD net must transition F.Cu -> B.Cu through a narrow 0.85 mm corridor between two
    keepout walls: a 0.60 mm via (0.60/2 + 0.20 = 0.50 mm clearance each side -> needs 1.02 mm) does NOT fit,
    whereas a 0.35 mm fallback via (0.175 + 0.20 = 0.375 mm -> needs 0.77 mm) fits cleanly!"""
    outline = [dict(outer=[[0.0, 0.0], [16.0, 0.0], [16.0, 10.0], [0.0, 10.0]], holes=[])]
    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    nets = [
        dict(id=0, name='', netclass='Default', cclass=0, track_width=0.15, via_diameter=0.6, via_drill=0.3, clearance=0.15),
        dict(id=1, name='TIGHT', netclass='Default', cclass=0, track_width=0.15, via_diameter=0.6, via_drill=0.3, clearance=0.15),
    ]
    pads = [
        dict(ref='U1', num='1', net=1, pos=[3.0, 5.0], kind='smd', layers=['F.Cu'],
             shape=dict(pts=[[3.0, 5.0]], r=0.3), shapes={}, hole=None, plated=False, local_clearance=0.0, zone_conn=1),
        dict(ref='U2', num='1', net=1, pos=[13.0, 5.0], kind='smd', layers=['B.Cu'],
             shape=dict(pts=[[13.0, 5.0]], r=0.3), shapes={}, hole=None, plated=False, local_clearance=0.0, zone_conn=1),
    ]
    # Via keepout covering the whole board EXCEPT a narrow 0.56 mm vertical window x in [7.72, 8.28]:
    # 0.60 mm via needs radius 0.30 + 0.01 = 0.31 > 0.28 (blocked everywhere!);
    # 0.35 mm fallback via needs radius 0.175 + 0.01 = 0.185 < 0.28 (fits cleanly at x=8.0!).
    keepouts = [
        dict(name='vko_l', layers=['F.Cu', 'B.Cu'], no_tracks=False, no_vias=True, no_pads=False, no_pour=False,
             outline=[dict(outer=[[0.0, 0.0], [7.72, 0.0], [7.72, 10.0], [0.0, 10.0]], holes=[])]),
        dict(name='vko_r', layers=['F.Cu', 'B.Cu'], no_tracks=False, no_vias=True, no_pads=False, no_pour=False,
             outline=[dict(outer=[[8.28, 0.0], [16.0, 0.0], [16.0, 10.0], [8.28, 10.0]], holes=[])]),
    ]
    d = dict(
        format='gpuroute-problem', version=1, source='synth_tight_via',
        layers=layers, outline=outline, nets=nets, pads=pads,
        tracks=[], vias=[], zones=[], keepouts=keepouts, graphics=[],
        clearance=dict(signatures=[['Default', '']], matrix=[[0.15]], matrix_pad=[[0.15]]),
        rules=dict(min_track_width=0.15, min_clearance=0.15, min_via_diameter=0.35, min_via_drill=0.2,
                   edge_clearance=0.3, hole_clearance=0.2, hole_to_hole=0.2, dru=False),
    )
    if with_fallback_via:
        d['via_types'] = [
            dict(name='through', kind='through', span=['F.Cu', 'B.Cu'], diameter=None, drill=None, cost=1.0, allow_in_pad=False),
            dict(name='through_350_200', kind='through', span=['F.Cu', 'B.Cu'], diameter=0.35, drill=0.20, cost=1.2, allow_in_pad=False),
        ]
    return d


def main():
    tmp = tempfile.mkdtemp(prefix='gpuroute-f5-')
    try:
        # 1. Cooperative multi-net via reduction (2 vias -> 0 vias!)
        prob = Problem(_make_via_swap_board())
        m = Model(prob, 0.1)
        rt = Router(m, CpuCore(1), Params(max_iter=30, polish=1, clean=1, reduce_vias=0), log=lambda s: None)
        # Force an initial solution where N_PTH sits on F.Cu and N_SMD hops via B.Cu (2 vias)
        init_sol = dict(tracks=[
            dict(net_name='N_PTH', layer='F.Cu', a=[4.5, 7.0], b=[13.5, 7.0], width=0.2),
            dict(net_name='N_SMD', layer='F.Cu', a=[9.0, 3.0], b=[9.0, 5.5], width=0.2),
            dict(net_name='N_SMD', layer='B.Cu', a=[9.0, 5.5], b=[9.0, 8.5], width=0.2),
            dict(net_name='N_SMD', layer='F.Cu', a=[9.0, 8.5], b=[9.0, 11.0], width=0.2),
        ], vias=[
            dict(net_name='N_SMD', pos=[9.0, 5.5], diameter=0.6, drill=0.3, span=['F.Cu', 'B.Cu']),
            dict(net_name='N_SMD', pos=[9.0, 8.5], diameter=0.6, drill=0.3, span=['F.Cu', 'B.Cu']),
        ])
        rt.load_solution(init_sol)
        sol_before = rt.solution()
        assert len(sol_before['vias']) == 2
        vr, vp = reduce_vias(rt, list(m.route_nets))
        sol_after = rt.solution()
        assert vr == 2 and vp >= 1, f'expected 2 vias removed via cooperative swap, got vr={vr}, vp={vp}'
        assert len(sol_after['vias']) == 0, f'expected 0 vias after reduce_vias, got {sol_after["vias"]}'
        assert not sol_after['conflicts'] and not sol_after['unrouted']
        print(f'PASS cooperative multi-net via reduction (2 -> 0 vias, {vp} swap)')

        # 2. Exact-clearance tangent-arc corner filleting (fillet_mm=0.6)
        prob_f = Problem({
            'format': 'gpuroute-problem', 'version': 1, 'source': 'synth_fillet',
            'layers': [{'name': 'F.Cu', 'id': 0, 'type': 'signal', 'routable': True}],
            'outline': [{'outer': [[0, 0], [16, 0], [16, 12], [0, 12]], 'holes': []}],
            'nets': [
                {'id': 0, 'name': '', 'netclass': 'Default', 'cclass': 0, 'track_width': 0.25, 'via_diameter': 0.6, 'via_drill': 0.3, 'clearance': 0.2},
                {'id': 1, 'name': 'BENT', 'netclass': 'Default', 'cclass': 0, 'track_width': 0.25, 'via_diameter': 0.6, 'via_drill': 0.3, 'clearance': 0.2},
            ],
            'pads': [
                {'ref': 'P1', 'num': '1', 'net': 1, 'pos': [3.0, 3.0], 'kind': 'smd', 'layers': ['F.Cu'],
                 'shape': {'pts': [[3.0, 3.0]], 'r': 0.4}, 'shapes': {}, 'hole': None, 'plated': False, 'local_clearance': 0.0, 'zone_conn': 1},
                {'ref': 'P2', 'num': '1', 'net': 1, 'pos': [12.0, 9.0], 'kind': 'smd', 'layers': ['F.Cu'],
                 'shape': {'pts': [[12.0, 9.0]], 'r': 0.4}, 'shapes': {}, 'hole': None, 'plated': False, 'local_clearance': 0.0, 'zone_conn': 1},
            ],
            'tracks': [], 'vias': [], 'zones': [], 'keepouts': [], 'graphics': [],
            'clearance': {'signatures': [['Default', '']], 'matrix': [[0.2]], 'matrix_pad': [[0.2]]},
            'rules': {'min_track_width': 0.15, 'min_clearance': 0.15, 'min_via_diameter': 0.5, 'min_via_drill': 0.25,
                      'edge_clearance': 0.3, 'hole_clearance': 0.25, 'hole_to_hole': 0.25, 'dru': False},
        })
        mf = Model(prob_f, 0.1)
        rf = Router(mf, CpuCore(1), Params(max_iter=15, polish=1, clean=1, fillet_mm=0.6), log=lambda s: None)
        assert rf.run()
        sol_arc = rf.solution()
        arcs = [t for t in sol_arc['tracks'] if t.get('arc')]
        assert len(arcs) >= 1 and sol_arc['stats'].get('arcs_filleted', 0) >= 1, f'expected arcs, got {sol_arc["tracks"]}'
        for a in arcs:
            assert 'mid' in a and len(a['mid']) == 2
            # mid must not equal a or b
            assert math.hypot(a['mid'][0] - a['a'][0], a['mid'][1] - a['a'][1]) > 1e-3
            assert math.hypot(a['mid'][0] - a['b'][0], a['mid'][1] - a['b'][1]) > 1e-3
        print(f'PASS exact-clearance tangent-arc filleting ({len(arcs)} arcs emitted)')

        # 3. Predefined fallback via routing in tight corridor
        p_no_fb = Problem(_make_tight_via_corridor_board(with_fallback_via=False))
        r_no_fb = Router(Model(p_no_fb, 0.1), CpuCore(1), Params(max_iter=10, polish=0), log=lambda s: None)
        r_no_fb.run()
        assert len(r_no_fb.solution()['unrouted']) > 0, '0.6 mm default via must not fit in 0.56 mm corridor'

        p_fb = Problem(_make_tight_via_corridor_board(with_fallback_via=True))
        r_fb = Router(Model(p_fb, 0.1), CpuCore(1), Params(max_iter=10, polish=1, clean=1), log=lambda s: None)
        assert r_fb.run(), 'fallback 0.35/0.20 via must route cleanly through 0.56 mm corridor'
        sol_fb = r_fb.solution()
        assert not sol_fb['unrouted'] and not sol_fb['conflicts']
        assert len(sol_fb['vias']) == 1 and abs(sol_fb['vias'][0]['diameter'] - 0.35) < 1e-5
        print('PASS fallback multi-via routing in tight corridor (auto-selected 0.35/0.20 via)')

        # 4. KiCad pcbnew tests: PCB_ARC import + DRC AND .kicad_pro via_dimensions export
        try:
            import pcbnew
        except ImportError:
            pcbnew = None
        if pcbnew is not None:
            spec_e = importlib.util.spec_from_file_location('exp', os.path.join(REPO, 'kicad', 'export.py'))
            exp_mod = importlib.util.module_from_spec(spec_e)
            spec_e.loader.exec_module(exp_mod)
            spec_i = importlib.util.spec_from_file_location('imp', os.path.join(REPO, 'kicad', 'import_solution.py'))
            imp_mod = importlib.util.module_from_spec(spec_i)
            spec_i.loader.exec_module(imp_mod)

            # Build small KiCad board matching prob_f + .kicad_pro with via_dimensions
            b = pcbnew.BOARD()
            b.GetDesignSettings().m_ViasMinSize = int(0.35 * 1e6)
            b.GetDesignSettings().m_ViasMinAnnularWidth = int(0.075 * 1e6)
            if hasattr(b.GetDesignSettings(), 'm_MinThroughDrill'):
                b.GetDesignSettings().m_MinThroughDrill = int(0.20 * 1e6)
            pts = [(0, 0), (16, 0), (16, 12), (0, 12)]
            for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
                seg = pcbnew.PCB_SHAPE(b)
                seg.SetShape(pcbnew.SHAPE_T_SEGMENT)
                seg.SetLayer(pcbnew.Edge_Cuts)
                seg.SetStart(pcbnew.VECTOR2I(int(x0 * 1e6), int(y0 * 1e6)))
                seg.SetEnd(pcbnew.VECTOR2I(int(x1 * 1e6), int(y1 * 1e6)))
                seg.SetWidth(int(0.1 * 1e6))
                b.Add(seg)
            nb = pcbnew.NETINFO_ITEM(b, 'BENT')
            b.Add(nb)
            for ref, (x, y) in (('P1', (3.0, 3.0)), ('P2', (12.0, 9.0))):
                fp = pcbnew.FOOTPRINT(b)
                fp.SetReference(ref)
                fp.SetPosition(pcbnew.VECTOR2I(int(x * 1e6), int(y * 1e6)))
                pad = pcbnew.PAD(fp)
                pad.SetNumber('1')
                pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
                pad.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
                pad.SetSize(pcbnew.VECTOR2I(int(0.8 * 1e6), int(0.8 * 1e6)))
                lset_f = pcbnew.LSET()
                lset_f.AddLayer(pcbnew.F_Cu)
                pad.SetLayerSet(lset_f)
                pad.SetPosition(pcbnew.VECTOR2I(int(x * 1e6), int(y * 1e6)))
                pad.SetNet(nb)
                fp.Add(pad)
                b.Add(fp)

            pcb_p = os.path.join(tmp, 'arc_test.kicad_pcb')
            pro_p = os.path.join(tmp, 'arc_test.kicad_pro')
            pcbnew.SaveBoard(pcb_p, b)
            with open(pro_p, 'w') as f:
                json.dump({
                    'board': {'design_settings': {
                        'rules': {'min_via_diameter': 0.35, 'min_through_hole_diameter': 0.20, 'min_via_annular_width': 0.075},
                        'via_dimensions': [
                            {'diameter': 0.0, 'drill': 0.0},
                            {'diameter': 0.45, 'drill': 0.25},
                            {'diameter': 0.35, 'drill': 0.20},
                        ],
                    }},
                    'net_settings': {'classes': [{'name': 'Default', 'track_width': 0.25, 'clearance': 0.2,
                                                  'via_diameter': 0.6, 'via_drill': 0.3}]},
                }, f)

            # Verify .kicad_pro via_dimensions export
            b_exp = pcbnew.LoadBoard(pcb_p)
            exported = exp_mod.build_problem(b_exp, pcb_p, pro_p, '')
            vt_names = [v['name'] for v in exported.get('via_types', [])]
            assert 'through' in vt_names and 'through_450_250' in vt_names and 'through_350_200' in vt_names, vt_names
            print(f'PASS KiCad .kicad_pro via_dimensions export ({vt_names})')

            # Import filleted arc solution into KiCad and verify PCB_ARC + 0 routing DRC + 0 unconnected
            imp_mod.apply_solution_to_board(b_exp, sol_arc)
            n_arcs = sum(1 for t in b_exp.GetTracks() if t.GetClass() == 'PCB_ARC')
            assert n_arcs == len(arcs), f'expected {len(arcs)} PCB_ARC items, got {n_arcs}'
            pcb_out = os.path.join(tmp, 'arc_routed.kicad_pcb')
            pcbnew.SaveBoard(pcb_out, b_exp)
            b_chk = pcbnew.LoadBoard(pcb_out)
            rpt = os.path.join(tmp, 'arc_drc.rpt')
            from gpuroute.kicad import _compat
            _compat.run_drc(pcb_out, rpt, board=b_chk, pcbnew_mod=pcbnew)
            drc = imp_mod.summarize_drc(rpt)
            rviols = {k: v for k, v in drc['by_type'].items() if k != 'lib_footprint_issues'}
            assert drc['unconnected'] == 0 and not rviols, f'DRC failed on PCB_ARC board: {drc}\n' + open(rpt).read()
            print(f'PASS KiCad PCB_ARC import & DRC ({n_arcs} PCB_ARCs, 0 routing DRC, 0 unconnected)')

        print('test_via_reduction_and_arcs: PASS')
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    raise SystemExit(main())
