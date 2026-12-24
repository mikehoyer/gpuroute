#!/usr/bin/env python3
"""Tests for KiCad 8 / 9 / 10 / 11 compatibility (`_compat`) and pure-Python S-expression backend (`sexpr_pcb`)."""
import json
import os
import subprocess
import sys
import tempfile
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpuroute.core import CpuCore  # noqa: E402
from gpuroute.kicad import _compat, export as kexp, import_solution as kimp, sexpr_pcb  # noqa: E402
from gpuroute.model import Model  # noqa: E402
from gpuroute.problem import Problem  # noqa: E402
from gpuroute.router import Params, Router  # noqa: E402


def _route_problem_cpu(prob_dict, pitch=0.2):
    m = Model(Problem(prob_dict), pitch, log=lambda *a: None)
    r = Router(m, CpuCore(1), Params(polish_gpu=0), log=lambda *a: None)
    r.run()
    sol = r.solution()
    n_conf = sum(1 for n in r.routes if r.conflicts(n))
    return dict(failed=len(sol.get('unrouted', ())), conflicts=n_conf), sol


# ---------------------------------------------------------------------- 1. KiCad 10 padstack PCB_VIA mock
class _MockKiCad10Via:
    """Simulates a KiCad 9/10 padstack PCB_VIA requiring layer_id on width/drill getters and setters."""

    def __init__(self, width_nm=500000, drill_nm=250000, top_layer=0):
        self._widths = {top_layer: width_nm}
        self._drills = {top_layer: drill_nm}
        self._top = top_layer

    def TopLayer(self):
        return self._top

    def GetWidth(self, layer_id=None):
        if layer_id is None:
            raise TypeError('PCB_VIA.GetWidth() requires layer_id in KiCad 10 padstack mode')
        return self._widths[layer_id]

    def SetWidth(self, *args):
        if len(args) != 2:
            raise TypeError('PCB_VIA.SetWidth(layer_id, val) requires 2 arguments')
        lid, val = args
        self._widths[lid] = int(val)

    def GetDrillValue(self, layer_id=None):
        if layer_id is None:
            raise TypeError('PCB_VIA.GetDrillValue() requires layer_id in KiCad 10 padstack mode')
        return self._drills[layer_id]

    def SetDrill(self, *args):
        if len(args) != 2:
            raise TypeError('PCB_VIA.SetDrill(layer_id, val) requires 2 arguments')
        lid, val = args
        self._drills[lid] = int(val)


def test_compat_kicad10_via_padstack():
    v = _MockKiCad10Via(width_nm=450000, drill_nm=200000, top_layer=0)
    assert _compat.via_width_nm(v) == 450000
    assert abs(_compat.via_diameter_mm(v) - 0.45) < 1e-9
    assert _compat.via_drill_nm(v) == 200000
    assert abs(_compat.via_drill_mm(v) - 0.20) < 1e-9

    _compat.set_via_width_nm(v, 350000, layer_id=0)
    _compat.set_via_drill_nm(v, 150000, layer_id=0)
    assert _compat.via_width_nm(v) == 350000
    assert _compat.via_drill_nm(v) == 150000
    print('PASS: test_compat_kicad10_via_padstack')


# ---------------------------------------------------------------------- 2. DRC dispatch (kicad-cli vs pcbnew)
def test_compat_drc_dispatch():
    with tempfile.TemporaryDirectory() as td:
        pcb = os.path.join(td, 'board.kicad_pcb')
        rpt = os.path.join(td, 'drc.rpt')
        with open(pcb, 'w') as f:
            f.write('(kicad_pcb (version 20260101))\n')

        # Case A: KiCad 8/9/10/11 kicad-cli pcb drc available -> uses CLI, never touches pcbnew
        def fake_run(cmd, **kw):
            out_i = cmd.index('--output') + 1
            with open(cmd[out_i], 'w') as fh:
                fh.write('** Found 0 DRC violations **\n** Found 0 unconnected pads **\n** Found 0 Footprint errors **\n')
            return mock.Mock(returncode=0, stdout='', stderr='')

        mock_pcbnew = mock.Mock()
        with mock.patch.object(_compat, 'has_kicad_cli_drc', return_value=True), \
                mock.patch('shutil.which', return_value='/usr/bin/kicad-cli'), \
                mock.patch('subprocess.run', side_effect=fake_run) as m_sub:
            backend = _compat.run_drc(pcb, rpt, pcbnew_mod=mock_pcbnew)
            assert backend == 'kicad-cli'
            assert m_sub.called
            assert not mock_pcbnew.WriteDRCReport.called
            s = kimp.summarize_drc(rpt)
            assert s['violations'] == 0 and s['unconnected'] == 0 and s['footprint_errors'] == 0

        # Case B: KiCad 7 (no kicad-cli pcb drc) -> falls back to pcbnew.WriteDRCReport
        rpt2 = os.path.join(td, 'drc7.rpt')
        mock_pcbnew2 = mock.Mock()
        mock_pcbnew2.EDA_UNITS_MILLIMETRES = 1
        with mock.patch.object(_compat, 'has_kicad_cli_drc', return_value=False):
            backend2 = _compat.run_drc(pcb, rpt2, board='FAKE_BOARD', pcbnew_mod=mock_pcbnew2)
            assert backend2 == 'pcbnew'
            mock_pcbnew2.WriteDRCReport.assert_called_once_with('FAKE_BOARD', rpt2, 1, True)
    print('PASS: test_compat_drc_dispatch')


# ---------------------------------------------------------------------- 3. KiCad 10 S-expression round-trip
_KICAD10_BOARD = """(kicad_pcb
  (version 20260101)
  (generator "pcbnew")
  (generator_version "10.0")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (1 "In1.Cu" power)
    (2 "In2.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
    (47 "F.CrtYd" user "F.Courtyard")
  )
  (setup
    (stackup
      (layer "F.Mask" (type "Top Solder Mask") (thickness 0.015) (epsilon_r 3.8))
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "prepreg") (thickness 0.15) (epsilon_r 4.2))
      (layer "In1.Cu" (type "copper") (thickness 0.018))
      (layer "dielectric 2" (type "core") (thickness 1.0) (epsilon_r 4.5))
      (layer "In2.Cu" (type "copper") (thickness 0.018))
      (layer "dielectric 3" (type "prepreg") (thickness 0.15) (epsilon_r 4.2))
      (layer "B.Cu" (type "copper") (thickness 0.035))
      (layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.015) (epsilon_r 3.8))
    )
  )
  (net 0 "")
  (net 1 "SIG_A")
  (net 2 "SIG_B")
  (net 3 "GND")
  (gr_rect (start 0 0) (end 30 20) (stroke (width 0.1) (type solid)) (layer "Edge.Cuts") (uuid "11111111-1111-4111-8111-111111111111"))
  (footprint "Resistor_SMD:R_0603"
    (layer "F.Cu")
    (uuid "22222222-2222-4222-8222-222222222222")
    (at 6 10)
    (property "Reference" "R1" (at 0 -1.5 0) (layer "F.SilkS") (uuid "22222222-2222-4222-8222-222222222223"))
    (property "Value" "10k" (at 0 1.5 0) (layer "F.Fab") (uuid "22222222-2222-4222-8222-222222222224"))
    (attr smd)
    (pad "1" smd roundrect (at -0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.25) (net 1 "SIG_A") (uuid "22222222-2222-4222-8222-222222222225"))
    (pad "2" smd roundrect (at 0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.25) (net 2 "SIG_B") (uuid "22222222-2222-4222-8222-222222222226"))
  )
  (footprint "Resistor_SMD:R_0603"
    (layer "F.Cu")
    (uuid "33333333-3333-4333-8333-333333333333")
    (at 24 10 90)
    (property "Reference" "R2" (at 0 -1.5 90) (layer "F.SilkS") (uuid "33333333-3333-4333-8333-333333333334"))
    (property "Value" "10k" (at 0 1.5 90) (layer "F.Fab") (uuid "33333333-3333-4333-8333-333333333335"))
    (attr smd)
    (pad "1" smd roundrect (at -0.8 0 90) (size 0.8 0.9) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.25) (net 1 "SIG_A") (uuid "33333333-3333-4333-8333-333333333336"))
    (pad "2" smd roundrect (at 0.8 0 90) (size 0.8 0.9) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.25) (net 2 "SIG_B") (uuid "33333333-3333-4333-8333-333333333337"))
  )
  (segment (start 2 2) (end 4 2) (width 0.2) (layer "F.Cu") (net 3) (locked yes) (uuid "44444444-4444-4444-8444-444444444444"))
  (segment (start 2 4) (end 4 4) (width 0.2) (layer "F.Cu") (net 3) (uuid "44444444-4444-4444-8444-444444444445"))
  (via blind (at 15 5) (size 0.35) (drill 0.15) (layers "F.Cu" "In2.Cu") (net 3) (locked yes) (uuid "55555555-5555-4555-8555-555555555555"))
  (zone (net 3) (net_name "GND") (layer "In1.Cu") (uuid "66666666-6666-4666-8666-666666666666")
    (hatch edge 0.5)
    (connect_pads (clearance 0.2))
    (min_thickness 0.2)
    (fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
    (polygon (pts (xy 0.5 0.5) (xy 29.5 0.5) (xy 29.5 19.5) (xy 0.5 19.5)))
  )
  (zone (net 0) (net_name "") (layer "F.Cu") (name "KO_TEST") (uuid "77777777-7777-4777-8777-777777777777")
    (hatch edge 0.5)
    (keepout (tracks not_allowed) (vias not_allowed) (pads allowed) (copperpour not_allowed) (footprints allowed))
    (polygon (pts (xy 13 15) (xy 17 15) (xy 17 18) (xy 13 18)))
  )
)
"""


def test_kicad10_sexpr_export_route_import_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        pcb = os.path.join(td, 'k10.kicad_pcb')
        with open(pcb, 'w', encoding='utf-8') as f:
            f.write(_KICAD10_BOARD)

        # Export with pure-Python sexpr backend (including physics & footprints & reroute_unlocked)
        prob = sexpr_pcb.export_problem_sexpr(pcb, physics_path='', footprints=True, reroute_unlocked=True)
        assert [l['name'] for l in prob['layers']] == ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu']
        assert prob['layers'][1]['type'] == 'plane' and not prob['layers'][1]['routable']
        assert len(prob['outline']) == 1
        assert len(prob['pads']) == 4
        # Check KiCad 10 `(property "Reference" ...)` parsing and rotated R2 pad positions
        r2_p1 = [p for p in prob['pads'] if p['ref'] == 'R2' and p['num'] == '1'][0]
        assert abs(r2_p1['pos'][0] - 24.0) < 1e-4 and abs(r2_p1['pos'][1] - 10.8) < 1e-4
        # Check locked vs unlocked split
        assert len(prob['tracks']) == 1 and prob['tracks'][0]['locked'] is True
        assert len(prob['unlocked_tracks']) == 1 and prob['unlocked_tracks'][0]['locked'] is False
        assert len(prob['vias']) == 1 and prob['vias'][0]['via_type'] == 'blind'
        assert len(prob['keepouts']) == 1 and prob['keepouts'][0]['name'] == 'KO_TEST'
        assert prob['physics']['stackup']['board_t'] > 1.0

        # Route the KiCad 10 board end-to-end on CPU
        stats, sol_raw = _route_problem_cpu(prob, pitch=0.2)
        assert stats['failed'] == 0 and stats['conflicts'] == 0, f'Unexpected route stats: {stats}'

        # Append an arc, an antipad, and a power pour to verify full S-expression writer coverage
        sol = dict(sol_raw)
        sol['tracks'] = list(sol['tracks']) + [dict(
            net_name='SIG_A', layer='F.Cu', a=[10.0, 3.0], mid=[11.0, 3.5], b=[12.0, 3.0], width=0.2, arc=True
        )]
        sol['antipads'] = [dict(
            name='AP_TEST', layer='In1.Cu', polygon=[[5.0, 9.0], [7.0, 9.0], [7.0, 11.0], [5.0, 11.0]]
        )]
        sol['power_pours'] = [dict(
            net_name='GND', layer='B.Cu', priority=3, clearance=0.2, min_width=0.15, solid_pads=True,
            polygon=[[1.0, 1.0], [5.0, 1.0], [5.0, 5.0], [1.0, 5.0]]
        )]

        out1 = os.path.join(td, 'out1.kicad_pcb')
        out2 = os.path.join(td, 'out2.kicad_pcb')
        seed_b = _KICAD10_BOARD.encode('utf-8')
        n_rem1, nt1, nv1, miss1 = sexpr_pcb.import_solution_sexpr(pcb, sol, out1, replace_unlocked=True, seed_bytes=seed_b)
        n_rem2, nt2, nv2, miss2 = sexpr_pcb.import_solution_sexpr(pcb, sol, out2, replace_unlocked=True, seed_bytes=seed_b)
        assert n_rem1 == 1 and nt1 == len(sol['tracks']) and nv1 == len(sol['vias']) and not miss1
        # Deterministic byte-identical output
        txt1 = open(out1, encoding='utf-8').read()
        txt2 = open(out2, encoding='utf-8').read()
        assert txt1 == txt2
        assert '(version 20260101)' in txt1
        assert '(uuid "' in txt1 and '(tstamp ' not in txt1
        assert '(arc (start 10 3)' in txt1
        assert '(name "AP_TEST")' in txt1

        # Re-export written KiCad 10 file with sexpr backend and verify everything round-trips
        prob2 = sexpr_pcb.export_problem_sexpr(out1)
        assert any(k['name'] == 'AP_TEST' and k['no_pour'] for k in prob2['keepouts'])
        assert len(prob2['zones']) == 2  # original GND In1.Cu + imported GND B.Cu
        assert any(t.get('arc') for t in prob2['tracks'])
        # Locked track preserved, unlocked track replaced
        assert sum(1 for t in prob2['tracks'] if t['locked']) == 1
    print('PASS: test_kicad10_sexpr_export_route_import_roundtrip')


# ---------------------------------------------------------------------- 3b. Native KiCad 10 (version 20260206) name-only nets
_KICAD10_NAME_ONLY_BOARD = """(kicad_pcb
  (version 20260206)
  (generator "pcbnew")
  (generator_version "10.0")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (1 "In1.Cu" power)
    (2 "In2.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (setup (pad_to_mask_clearance 0))
  (gr_rect (start 0 0) (end 30 20) (stroke (width 0.1) (type solid)) (layer "Edge.Cuts") (uuid "11111111-1111-4111-8111-111111111111"))
  (footprint "R_0603"
    (layer "F.Cu")
    (uuid "22222222-2222-4222-8222-222222222222")
    (at 6 10)
    (property "Reference" "R1" (at 0 -2 0) (layer "F.SilkS") (uuid "22222222-2222-4222-8222-222222222223"))
    (property "Value" "10k" (at 0 2 0) (layer "F.Fab") (uuid "22222222-2222-4222-8222-222222222224"))
    (attr smd)
    (pad "1" smd roundrect (at -0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.25) (net "/SIG_A") (uuid "22222222-2222-4222-8222-222222222225"))
    (pad "2" smd roundrect (at 0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.25) (net "/SIG_B") (uuid "22222222-2222-4222-8222-222222222226"))
  )
  (footprint "R_0603"
    (layer "F.Cu")
    (uuid "33333333-3333-4333-8333-333333333333")
    (at 24 10)
    (property "Reference" "R2" (at 0 -2 0) (layer "F.SilkS") (uuid "33333333-3333-4333-8333-333333333334"))
    (property "Value" "10k" (at 0 2 0) (layer "F.Fab") (uuid "33333333-3333-4333-8333-333333333335"))
    (attr smd)
    (pad "1" smd roundrect (at -0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.25) (net "/SIG_A") (uuid "33333333-3333-4333-8333-333333333336"))
    (pad "2" smd roundrect (at 0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.25) (net "/SIG_B") (uuid "33333333-3333-4333-8333-333333333337"))
  )
  (footprint "GND_TP"
    (layer "F.Cu")
    (uuid "44444444-4444-4444-8444-444444444444")
    (at 15 4)
    (property "Reference" "J1" (at 0 -2 0) (layer "F.SilkS") (uuid "44444444-4444-4444-8444-444444444445"))
    (property "Value" "GND" (at 0 2 0) (layer "F.Fab") (uuid "44444444-4444-4444-8444-444444444446"))
    (attr through_hole)
    (pad "1" thru_hole circle (at 0 0) (size 1.6 1.6) (drill 0.8) (layers "*.Cu" "*.Mask") (net "GND") (uuid "44444444-4444-4444-8444-444444444447"))
  )
  (zone (net "GND") (layer "In1.Cu") (uuid "66666666-6666-4666-8666-666666666666")
    (hatch edge 0.5)
    (connect_pads (clearance 0.2))
    (min_thickness 0.2)
    (fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
    (polygon (pts (xy 1 1) (xy 29 1) (xy 29 19) (xy 1 19)))
  )
)
"""


def test_kicad10_native_20260206_name_only_and_cli_fill():
    """Verify native KiCad 10 (version 20260206) name-only (net "NAME") export, route, import,
    direct .kicad_pcb file path argument, and SWIG-free kicad-cli --refill-zones --save-board."""
    with tempfile.TemporaryDirectory() as td:
        pcb = os.path.join(td, 'k10_native.kicad_pcb')
        with open(pcb, 'w', encoding='utf-8') as f:
            f.write(_KICAD10_NAME_ONLY_BOARD)

        prob = sexpr_pcb.export_problem_sexpr(pcb)
        net_names = {n['name'] for n in prob['nets']}
        assert {'', '/SIG_A', '/SIG_B', 'GND'} <= net_names, net_names
        assert len(prob['pads']) == 5 and len(prob['zones']) == 1
        assert prob['zones'][0]['net'] > 0

        stats, sol = _route_problem_cpu(prob, pitch=0.2)
        assert stats['failed'] == 0 and stats['conflicts'] == 0

        sol_path = os.path.join(td, 'sol.json')
        with open(sol_path, 'w') as f:
            json.dump(sol, f)

        # Pass a direct `.kicad_pcb` output file path (not a directory!) to import_solution.py
        out_pcb = os.path.join(td, 'routed_custom.kicad_pcb')
        env = os.environ.copy()
        env.setdefault('XDG_CONFIG_HOME', '/tmp/kicad_cfg')
        cmd = [sys.executable, os.path.join(ROOT, 'kicad', 'import_solution.py'),
               pcb, sol_path, out_pcb, '--backend', 'sexpr']
        if not _compat.has_kicad_cli_refill_zones():
            # KiCad 8/9 kicad-cli cannot load future KiCad 10 (version 20260206) files for DRC
            cmd.append('--no-drc')
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stdout + r.stderr
        assert os.path.isfile(out_pcb), f'Expected output file at {out_pcb}, got dir/missing'
        txt = open(out_pcb, encoding='utf-8').read()
        assert '(net "/SIG_A")' in txt and '(net "/SIG_B")' in txt
        # Must NOT emit numeric net IDs on native KiCad 10 files
        assert '(net 1)' not in txt and '(net 2)' not in txt

        # Re-export the imported file cleanly
        prob2 = sexpr_pcb.export_problem_sexpr(out_pcb)
        assert len(prob2['tracks']) == len(sol['tracks'])

        # When running inside real KiCad 10 (`kicad-cli pcb drc --refill-zones --save-board`),
        # verify headless zone fill + DRC ran completely SWIG-free with 0 routing errors!
        if _compat.has_kicad_cli_refill_zones():
            assert 'zones filled (kicad-cli)' in r.stdout, r.stdout
            assert '(filled_polygon' in txt, 'Expected filled_polygon written by kicad-cli --refill-zones --save-board'
            drc = json.load(open(os.path.join(td, 'drc.json')))
            real_errs = {k: v for k, v in drc['by_type'].items() if k != 'lib_footprint_issues'}
            assert not real_errs and drc['unconnected'] == 0, f'Expected 0 routing DRC on KiCad 10 native sexpr, got {drc}'
    print('PASS: test_kicad10_native_20260206_name_only_and_cli_fill')


def test_diagnostics_physics_snr_and_fast_polish():
    """Verify plateau/hotspot diagnostics, oval PTH thermal spoke metadata, physics sidecar matching & hints,
    inductor keepout plane-shielding SNR, and --fast-polish CLI."""
    from gpuroute import physics, physroute

    # 1. Plateau hotspot detector + --conflicts-out on a forced 1-layer crossing
    prob_x = dict(
        format='gpuroute-problem', version=1, source='cross.kicad_pcb', units='mm',
        layers=[dict(name='F.Cu', id=0, type='signal', routable=True)],
        outline=[dict(outer=[[0.0, 0.0], [12.0, 0.0], [12.0, 12.0], [0.0, 12.0]], holes=[])],
        rules=dict(min_track_width=0.2, edge_clearance=0.5, via_edge_clearance=0.5,
                   hole_clearance=0.25, hole_to_hole=0.25, min_clearance=0.2, max_error=0.005),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.2]], matrix_pad=[[0.2]]),
        netclasses=dict(Default=dict(name='Default', clearance=0.2, track_width=0.25, via_diameter=0.6, via_drill=0.3)),
        nets=[
            dict(id=0, name='', netclass='Default', cclass=0, track_width=0.25, via_diameter=0.6, via_drill=0.3, clearance=0.2, matched=False),
            dict(id=1, name='/CROSS_A', netclass='Default', cclass=0, track_width=0.25, via_diameter=0.6, via_drill=0.3, clearance=0.2, matched=False),
            dict(id=2, name='/CROSS_B', netclass='Default', cclass=0, track_width=0.25, via_diameter=0.6, via_drill=0.3, clearance=0.2, matched=False),
        ],
        pads=[
            dict(ref='U1', num='1', net=1, pos=[2.0, 6.0], layers=['F.Cu'], shape=dict(pts=[[1.7, 5.7], [2.3, 5.7], [2.3, 6.3], [1.7, 6.3]], r=0.0), shapes=None, hole=None, plated=False, zone_conn=1, spoke_angle=45.0, kind='smd', local_clearance=0.0, mask_margin=0.0),
            dict(ref='U2', num='1', net=1, pos=[10.0, 6.0], layers=['F.Cu'], shape=dict(pts=[[9.7, 5.7], [10.3, 5.7], [10.3, 6.3], [9.7, 6.3]], r=0.0), shapes=None, hole=None, plated=False, zone_conn=1, spoke_angle=45.0, kind='smd', local_clearance=0.0, mask_margin=0.0),
            dict(ref='U3', num='1', net=2, pos=[6.0, 2.0], layers=['F.Cu'], shape=dict(pts=[[5.7, 1.7], [6.3, 1.7], [6.3, 2.3], [5.7, 2.3]], r=0.0), shapes=None, hole=None, plated=False, zone_conn=1, spoke_angle=45.0, kind='smd', local_clearance=0.0, mask_margin=0.0),
            dict(ref='U4', num='1', net=2, pos=[6.0, 10.0], layers=['F.Cu'], shape=dict(pts=[[5.7, 9.7], [6.3, 9.7], [6.3, 10.3], [5.7, 10.3]], r=0.0), shapes=None, hole=None, plated=False, zone_conn=1, spoke_angle=45.0, kind='smd', local_clearance=0.0, mask_margin=0.0),
        ],
        tracks=[], vias=[], zones=[], keepouts=[], graphics=[],
    )
    with tempfile.TemporaryDirectory() as td:
        p_path = os.path.join(td, 'cross.json')
        s_path = os.path.join(td, 'sol.json')
        c_path = os.path.join(td, 'conflicts.json')
        open(p_path, 'w').write(json.dumps(prob_x))
        rc = subprocess.run(
            [sys.executable, '-m', 'gpuroute.route', p_path, s_path, '--backend', 'cpu',
             '--pitch', '0.2', '--plateau-iters', '3', '--plateau-stop',
             '--conflicts-out', c_path, '--param', 'max_iter=40', '--param', 'pres_max=20'],
            capture_output=True, text=True,
        )
        assert rc.returncode == 1
        assert 'plateau detected' in rc.stdout and '/CROSS_A' in rc.stdout and '/CROSS_B' in rc.stdout, rc.stdout
        crep = json.load(open(c_path))
        assert crep['conflict_nets'] == 2 and len(crep['hotspots']) >= 1
        h0 = crep['hotspots'][0]
        assert abs(h0['x_mm'] - 6.0) < 1.5 and abs(h0['y_mm'] - 6.0) < 1.5 and h0['layer'] == 'F.Cu', h0

        # --fast-polish CLI sanity check on a clean routable 2-layer version
        prob_ok = dict(prob_x, layers=[
            dict(name='F.Cu', id=0, type='signal', routable=True),
            dict(name='B.Cu', id=31, type='signal', routable=True),
        ])
        p_ok = os.path.join(td, 'ok.json')
        s_ok = os.path.join(td, 'sol_ok.json')
        open(p_ok, 'w').write(json.dumps(prob_ok))
        r_fp = subprocess.run(
            [sys.executable, '-m', 'gpuroute.route', p_ok, s_ok, '--backend', 'cpu',
             '--pitch', '0.2', '--preset', 'balanced', '--fast-polish'],
            capture_output=True, text=True,
        )
        assert r_fp.returncode == 0, r_fp.stdout + r_fp.stderr
        assert 'polish pass 1:' in r_fp.stdout and 'polish pass 2:' not in r_fp.stdout, r_fp.stdout

    # 2. Physics suffix switch inference, leading-slash sidecar matching, and diff_pairs promotion
    prob_ph = dict(
        layers=[dict(name='F.Cu', type='signal', routable=True), dict(name='In1.Cu', type='plane', routable=False),
                dict(name='In2.Cu', type='plane', routable=False), dict(name='B.Cu', type='signal', routable=True)],
        nets=[
            dict(id=0, name='', netclass='Default'),
            dict(id=1, name='/BUCK_SW', netclass='Default'),
            dict(id=2, name='/3V3_SW', netclass='Default'),
            dict(id=3, name='/VREG_LX', netclass='Default'),
            dict(id=4, name='/TX0_P', netclass='Default'),
            dict(id=5, name='/TX0_N', netclass='Default'),
            dict(id=6, name='/VPOE_RAW', netclass='Power'),
            dict(id=7, name='/FB_SENS', netclass='Default'),
            dict(id=8, name='GND', netclass='Default'),
            dict(id=9, name='/3V3_OUT', netclass='Power'),
        ],
        pads=[
            dict(ref='L1', num='1', net=1, pos=[10.0, 10.0], layers=['F.Cu']),
            dict(ref='L1', num='2', net=9, pos=[14.0, 10.0], layers=['F.Cu']),
        ],
        zones=[
            dict(net=8, layers=['In1.Cu'], outline=[dict(outer=[[0, 0], [30, 0], [30, 20], [0, 20]], holes=[])]),
        ],
        keepouts=[],
    )
    inf = physics.infer(prob_ph)
    assert inf['/BUCK_SW']['kind'] == 'switch'
    assert inf['/3V3_SW']['kind'] == 'switch'
    assert inf['/VREG_LX']['kind'] == 'switch'
    merged = physics.merge(prob_ph, sidecar=dict(
        nets={'BUCK_SW': {'current_a': 2.5}, 'DOES_NOT_EXIST': {'kind': 'fast'}},
        diff_pairs=[{'name': 'TX0', 'p': 'TX0_P', 'n': 'TX0_N', 'zdiff': 90.0}],
    ))
    assert merged['nets']['/BUCK_SW']['current_a'] == 2.5
    assert merged['nets']['/TX0_P']['kind'] == 'diff' and merged['nets']['/TX0_N']['kind'] == 'diff'
    assert merged['unmatched_nets'] == ['DOES_NOT_EXIST']

    # 3. audit_inductor_keepout plane-shielded SNR (DC power -> info, sensitive -> warning, unshielded -> error)
    sol_ind = dict(tracks=[
        dict(net_name='/VPOE_RAW', layer='B.Cu', a=[9.0, 10.0], b=[15.0, 10.0], width=0.4),
        dict(net_name='/FB_SENS', layer='B.Cu', a=[9.0, 10.2], b=[15.0, 10.2], width=0.15),
        dict(net_name='/FB_SENS', layer='F.Cu', a=[9.0, 9.8], b=[15.0, 9.8], width=0.15),
    ])
    aud = physroute.audit_inductor_keepout(prob_ph, sol_ind)
    by_key = {(f['net'], f['layer']): f for f in aud['findings']}
    assert by_key[('/VPOE_RAW', 'B.Cu')]['severity'] == 'info'
    assert by_key[('/VPOE_RAW', 'B.Cu')]['plane_shielded'] is True
    assert by_key[('/VPOE_RAW', 'B.Cu')]['shield_layer'] == 'In1.Cu'
    assert by_key[('/FB_SENS', 'B.Cu')]['severity'] == 'warning'
    assert by_key[('/FB_SENS', 'F.Cu')]['severity'] == 'error'
    aud_filt = physroute.audit_inductor_keepout(prob_ph, sol_ind, ignore_plane_shielded=True)
    assert len(aud_filt['findings']) == 1 and aud_filt['findings'][0]['layer'] == 'F.Cu'
    print('PASS: test_diagnostics_physics_snr_and_fast_polish')


# ---------------------------------------------------------------------- 4. Real-board pcbnew vs sexpr parity & CLI
def test_carrier_sexpr_vs_pcbnew_parity_and_cli_roundtrip():
    carrier = os.path.join(ROOT, 'tests', 'carrier', 'carrier.kicad_pcb')
    pro = os.path.join(ROOT, 'tests', 'carrier', 'carrier.kicad_pro')
    dru = os.path.join(ROOT, 'tests', 'carrier', 'carrier.kicad_dru')
    if not os.path.exists(carrier):
        print('SKIP: carrier.kicad_pcb not present')
        return

    p_sex = sexpr_pcb.export_problem_sexpr(carrier, pro_path=pro, dru_path=dru, footprints=True)
    try:
        import pcbnew
    except ImportError:
        pcbnew = None

    if pcbnew is not None:
        b = pcbnew.LoadBoard(carrier)
        p_pcb = kexp.build_problem(b, carrier, pro, dru, footprints=True)
        for key in ('layers', 'nets', 'pads', 'tracks', 'vias', 'zones', 'keepouts', 'footprints'):
            assert len(p_sex[key]) == len(p_pcb[key]), f'{key}: {len(p_sex[key])} != {len(p_pcb[key])}'
        for pa, pb in zip(p_pcb['pads'], p_sex['pads']):
            assert pa['ref'] == pb['ref'] and pa['num'] == pb['num']
            assert pa['net'] == pb['net'] and pa['layers'] == pb['layers']
            assert abs(pa['pos'][0] - pb['pos'][0]) <= 0.002
            assert abs(pa['pos'][1] - pb['pos'][1]) <= 0.002

        # Full CLI `--backend sexpr` export -> route -> `--backend sexpr` import -> KiCad DRC on a clean 4-layer board
        clean_k7 = """(kicad_pcb (version 20221018) (generator pcbnew)
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (1 "In1.Cu" power)
    (2 "In2.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (setup (pad_to_mask_clearance 0))
  (net 0 "")
  (net 1 "SIG_A")
  (net 2 "SIG_B")
  (net 3 "GND")
  (gr_rect (start 0 0) (end 30 20) (stroke (width 0.1) (type solid)) (layer "Edge.Cuts") (tstamp 11111111-1111-4111-8111-111111111111))
  (footprint "R_0603" (layer "F.Cu") (tstamp 22222222-2222-4222-8222-222222222222) (at 6 10)
    (fp_text reference "R1" (at 0 -2) (layer "F.SilkS") (effects (font (size 1 1) (thickness 0.15))) (tstamp 22222222-2222-4222-8222-222222222223))
    (fp_text value "10k" (at 0 2) (layer "F.Fab") (effects (font (size 1 1) (thickness 0.15))) (tstamp 22222222-2222-4222-8222-222222222224))
    (attr smd)
    (pad "1" smd roundrect (at -0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.25) (net 1 "SIG_A") (tstamp 22222222-2222-4222-8222-222222222225))
    (pad "2" smd roundrect (at 0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.25) (net 2 "SIG_B") (tstamp 22222222-2222-4222-8222-222222222226))
  )
  (footprint "R_0603" (layer "F.Cu") (tstamp 33333333-3333-4333-8333-333333333333) (at 24 10)
    (fp_text reference "R2" (at 0 -2) (layer "F.SilkS") (effects (font (size 1 1) (thickness 0.15))) (tstamp 33333333-3333-4333-8333-333333333334))
    (fp_text value "10k" (at 0 2) (layer "F.Fab") (effects (font (size 1 1) (thickness 0.15))) (tstamp 33333333-3333-4333-8333-333333333335))
    (attr smd)
    (pad "1" smd roundrect (at -0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.25) (net 1 "SIG_A") (tstamp 33333333-3333-4333-8333-333333333336))
    (pad "2" smd roundrect (at 0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.25) (net 2 "SIG_B") (tstamp 33333333-3333-4333-8333-333333333337))
  )
  (footprint "GND_TP" (layer "F.Cu") (tstamp 44444444-4444-4444-8444-444444444444) (at 15 4)
    (fp_text reference "J1" (at 0 -2) (layer "F.SilkS") (effects (font (size 1 1) (thickness 0.15))) (tstamp 44444444-4444-4444-8444-444444444445))
    (fp_text value "GND" (at 0 2) (layer "F.Fab") (effects (font (size 1 1) (thickness 0.15))) (tstamp 44444444-4444-4444-8444-444444444446))
    (attr through_hole)
    (pad "1" thru_hole circle (at 0 0) (size 1.6 1.6) (drill 0.8) (layers "*.Cu" "*.Mask") (net 3 "GND") (tstamp 44444444-4444-4444-8444-444444444447))
  )
  (zone (net 3) (net_name "GND") (layer "In1.Cu") (tstamp 66666666-6666-4666-8666-666666666666)
    (hatch edge 0.5)
    (connect_pads (clearance 0.2))
    (min_thickness 0.2)
    (fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))
    (polygon (pts (xy 1 1) (xy 29 1) (xy 29 19) (xy 1 19)))
  )
)
"""
        with tempfile.TemporaryDirectory() as td:
            k7_pcb = os.path.join(td, 'mini7.kicad_pcb')
            with open(k7_pcb, 'w', encoding='utf-8') as f:
                f.write(clean_k7)

            prob_json = os.path.join(td, 'prob.json')
            sol_json = os.path.join(td, 'sol.json')
            out_dir = os.path.join(td, 'out')
            env = os.environ.copy()
            env.setdefault('XDG_CONFIG_HOME', '/tmp/kicad_cfg')

            subprocess.run(
                [sys.executable, os.path.join(ROOT, 'kicad', 'export.py'),
                 k7_pcb, prob_json, '--backend', 'sexpr'],
                check=True, env=env,
            )
            stats_cli, sol_cli = _route_problem_cpu(json.load(open(prob_json)), pitch=0.2)
            assert stats_cli['failed'] == 0 and stats_cli['conflicts'] == 0
            with open(sol_json, 'w') as f:
                json.dump(sol_cli, f)

            subprocess.run(
                [sys.executable, os.path.join(ROOT, 'kicad', 'import_solution.py'),
                 k7_pcb, sol_json, out_dir, '--backend', 'sexpr', '--no-fill', '--no-drc'],
                check=True, env=env,
            )
            out_pcb = os.path.join(out_dir, 'mini7.kicad_pcb')
            # Verify KiCad pcbnew loads the sexpr-written board cleanly and passes DRC (0 routing errors, 0 unconnected)
            b_chk = pcbnew.LoadBoard(out_pcb)
            pcbnew.ZONE_FILLER(b_chk).Fill(b_chk.Zones())
            pcbnew.SaveBoard(out_pcb, b_chk)
            drc_rpt = os.path.join(out_dir, 'drc_check.rpt')
            _compat.run_drc(out_pcb, drc_rpt, pcbnew_mod=pcbnew)
            drc = kimp.summarize_drc(drc_rpt)
            # Ignore informational lib_footprint_issues warnings for inline footprints not in local fp-lib-table
            real_errs = {k: v for k, v in drc['by_type'].items() if k != 'lib_footprint_issues'}
            assert not real_errs, f'Expected 0 routing/DRC violations, got {drc}'
            assert drc['unconnected'] == 0, f'Expected 0 unconnected, got {drc}'
    print('PASS: test_carrier_sexpr_vs_pcbnew_parity_and_cli_roundtrip')


if __name__ == '__main__':
    test_compat_kicad10_via_padstack()
    test_compat_drc_dispatch()
    test_kicad10_sexpr_export_route_import_roundtrip()
    test_kicad10_native_20260206_name_only_and_cli_fill()
    test_diagnostics_physics_snr_and_fast_polish()
    test_carrier_sexpr_vs_pcbnew_parity_and_cli_roundtrip()
    print('ALL KiCad 10 compat & sexpr tests PASSED')
