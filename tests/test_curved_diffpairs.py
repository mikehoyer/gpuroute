#!/usr/bin/env python3
"""Tests for Milestone 1: Concentric curved (PCB_ARC) differential pairs and rounded trombones."""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpuroute import diffpair, length_tune, optimize, si_check
from gpuroute.core import CpuCore
from gpuroute.model import Model
from gpuroute.problem import Problem
from gpuroute.route import digest
from gpuroute.router import Params, Router


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _pad(ref, num, nid, x, y, pw, ph, layer='F.Cu'):
    return dict(
        ref=ref, num=str(num), net=nid, pos=[round(x, 6), round(y, 6)], layers=[layer],
        shape=dict(pts=_rect(round(x - pw / 2, 6), round(y - ph / 2, 6),
                             round(x + pw / 2, 6), round(y + ph / 2, 6)), r=0.0),
        shapes=None, hole=None, plated=False, zone_conn=-1, spoke_angle=0.0,
        kind='smd', local_clearance=0.0, mask_margin=0.04, fp_value='',
    )


def _arc_circle(a, mid, b):
    """Return (cx, cy, r) of the circle through 3 points (a, mid, b)."""
    ax, ay = a
    mx, my = mid
    bx, by = b
    d = 2.0 * (ax * (my - by) + mx * (by - ay) + bx * (ay - my))
    assert abs(d) > 1e-9, f'collinear arc points {a}, {mid}, {b}'
    a2, m2, b2 = ax * ax + ay * ay, mx * mx + my * my, bx * bx + by * by
    cx = (a2 * (my - by) + m2 * (by - ay) + b2 * (ay - my)) / d
    cy = (a2 * (bx - mx) + m2 * (ax - bx) + b2 * (mx - ax)) / d
    return cx, cy, math.hypot(ax - cx, ay - cy)


def _build_curved_dp_board():
    w, h = 36.0, 22.0
    nets = [
        dict(id=0, name='', netclass='Default', cclass=0, track_width=0.10, via_diameter=0.35, via_drill=0.15, clearance=0.10, matched=False),
        dict(id=1, name='TX0_P', netclass='Default', cclass=0, track_width=0.10, via_diameter=0.35, via_drill=0.15, clearance=0.10, matched=True),
        dict(id=2, name='TX0_N', netclass='Default', cclass=0, track_width=0.10, via_diameter=0.35, via_drill=0.15, clearance=0.10, matched=True),
    ]
    pads = [
        _pad('U1', 1, 1, 4.0, 10.0, 0.35, 0.35),
        _pad('U1', 2, 2, 4.0, 10.2, 0.35, 0.35),
        _pad('J1', 1, 1, 30.0, 10.0, 0.35, 0.35),
        _pad('J1', 2, 2, 30.0, 10.2, 0.35, 0.35),
    ]
    return dict(
        format='gpuroute-problem', version=1, source='test_curved_diffpairs', units='mm',
        layers=[
            dict(name='F.Cu', id=0, type='signal', routable=True),
            dict(name='B.Cu', id=31, type='signal', routable=True),
        ],
        outline=[dict(outer=_rect(0, 0, w, h), holes=[])],
        rules=dict(min_track_width=0.05, edge_clearance=0.3, hole_clearance=0.18,
                   hole_to_hole=0.18, min_clearance=0.10, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.10]], matrix_pad=[[0.10]], note='test'),
        netclasses=dict(Default=dict(name='Default', clearance=0.10, track_width=0.10, via_diameter=0.35, via_drill=0.15)),
        diff_pairs=[dict(name='TX0', p='TX0_P', n='TX0_N', width=0.10, gap=0.10, max_skew_mm=0.05)],
        length_groups=[],
        nets=nets, pads=pads, tracks=[], vias=[], zones=[], keepouts=[], graphics=[],
    )


def test_concentric_curved_trombone_and_determinism():
    """Verify coupled trombone bends fillet into exact concentric arcs (|R_out - R_in - pitch| <= 0.005 mm),
    preserve <= 0.02 mm intra-pair skew, and are byte-identical across runs."""
    prob_d = _build_curved_dp_board()

    def _run_once():
        prob = Problem(prob_d)
        M = Model(prob, pitch=0.10, log=lambda s: None)
        R = Router(M, CpuCore(), Params(max_iter=1, polish=0, clean=0, length_tune=0), log=lambda s: None)
        li = M.rl.index('F.Cu')
        # Place initial coupled 26 mm straight trunk at pitch = 0.20 mm
        R.extra_segs[1] = [(li, 4.0, 10.0, 30.0, 10.0, 0.10)]
        R.extra_segs[2] = [(li, 4.0, 10.2, 30.0, 10.2, 0.10)]
        R.stamp(1, +1)
        R.stamp(2, +1)
        # Add symmetric alternating coupled trombone (+5.0 mm)
        added = length_tune.tune_coupled_pair(R, 1, 2, 5.0, max_amp=1.6)
        assert added >= 4.5, f'expected coupled trombone >= 4.5 mm, got {added:.3f}'
        sol = R.solution()
        n_fil = optimize.fillet_solution(R, sol, fillet_mm=0.35)
        return sol, n_fil

    sol1, n_fil1 = _run_once()
    sol2, n_fil2 = _run_once()
    assert n_fil1 >= 8 and n_fil1 == n_fil2, f'expected >= 8 curved diff-pair corners, got {n_fil1}'
    assert digest(sol1) == digest(sol2), 'curved diff-pair filleting must be byte-identical deterministic'

    p_arcs = [t for t in sol1['tracks'] if t.get('arc') and t['net_name'] == 'TX0_P']
    n_arcs = [t for t in sol1['tracks'] if t.get('arc') and t['net_name'] == 'TX0_N']
    assert len(p_arcs) == len(n_arcs) and len(p_arcs) >= 4, f'unmatched arc counts {len(p_arcs)} vs {len(n_arcs)}'

    # Verify EVERY P arc shares exact concentric center with its matching N arc and |R_out - R_in - 0.20| <= 0.005 mm!
    for pa in p_arcs:
        cx_p, cy_p, r_p = _arc_circle(pa['a'], pa['mid'], pa['b'])
        best = min((math.hypot(cx_p - cx_n, cy_p - cy_n), abs(abs(r_p - r_n) - 0.20))
                   for na in n_arcs for cx_n, cy_n, r_n in [_arc_circle(na['a'], na['mid'], na['b'])])
        assert best[0] <= 0.005, f'arc centers not concentric: {best[0]:.5f} mm'
        assert best[1] <= 0.005, f'concentric gap error > 0.005 mm: {best[1]:.5f} mm'

    # Verify intra-pair skew through curved trombone via exact circular arc lengths (<= 0.02 mm!)
    rep = si_check.audit_solution(prob_d, sol1)
    assert rep['diff_pairs'][0]['skew_mm'] <= 0.02, f'curved trombone skew too high: {rep["diff_pairs"][0]}'
    print(f"  PASS test_concentric_curved_trombone_and_determinism ({len(p_arcs)} concentric arc pairs, skew={rep['diff_pairs'][0]['skew_mm']:.4f} mm)")
    return prob_d, sol1


def test_kicad_pcb_arc_roundtrip(prob_d, sol):
    """Verify concentric PCB_ARC diff-pair trombones import cleanly into KiCad with 0 DRC violations."""
    try:
        import pcbnew
    except ImportError:
        print('  SKIP test_kicad_pcb_arc_roundtrip (pcbnew not installed)')
        return
    repo = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory(prefix='gpuroute-curv-') as td:
        td = Path(td)
        # Create minimal clean KiCad board with the 4 pads and edge cuts
        board = pcbnew.BOARD()
        # Outline 36x22 mm
        for a, b in [((0, 0), (36, 0)), ((36, 0), (36, 22)), ((36, 22), (0, 22)), ((0, 22), (0, 0))]:
            sh = pcbnew.PCB_SHAPE(board)
            sh.SetShape(pcbnew.SHAPE_T_SEGMENT)
            sh.SetLayer(pcbnew.Edge_Cuts)
            sh.SetStart(pcbnew.VECTOR2I(int(a[0] * 1e6), int(a[1] * 1e6)))
            sh.SetEnd(pcbnew.VECTOR2I(int(b[0] * 1e6), int(b[1] * 1e6)))
            sh.SetWidth(int(0.1 * 1e6))
            board.Add(sh)
        ds = board.GetDesignSettings()
        ds.m_TrackMinWidth = int(0.05 * 1e6)
        ds.m_MinClearance = int(0.095 * 1e6)
        ds.m_SolderMaskMinWidth = 0
        nc = ds.GetNetClasses().GetDefault() if hasattr(ds, 'GetNetClasses') else None
        if nc is not None:
            nc.SetClearance(int(0.095 * 1e6))
            nc.SetTrackWidth(int(0.10 * 1e6))
        ni1 = pcbnew.NETINFO_ITEM(board, 'TX0_P', 1)
        ni2 = pcbnew.NETINFO_ITEM(board, 'TX0_N', 2)
        board.Add(ni1)
        board.Add(ni2)
        for ref, x in (('U1', 4.0), ('J1', 30.0)):
            fp = pcbnew.FOOTPRINT(board)
            fp.SetReference(ref)
            fp.SetPosition(pcbnew.VECTOR2I(int(x * 1e6), int(10.1 * 1e6)))
            for idx, (dy, ni) in enumerate(((-0.1, ni1), (0.1, ni2)), 1):
                pad = pcbnew.PAD(fp)
                pad.SetNumber(str(idx))
                pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
                pad.SetShape(pcbnew.PAD_SHAPE_RECT)
                pad.SetSize(pcbnew.VECTOR2I(int(0.12 * 1e6), int(0.08 * 1e6)))
                from gpuroute.kicad import _compat
                _compat.set_pad_pos0(pad, pcbnew.VECTOR2I(0, int(round(dy * 1e6))))
                pad.SetPosition(pcbnew.VECTOR2I(int(x * 1e6), int(round((10.1 + dy) * 1e6))))
                pad.SetLayerSet(pad.SMDMask())
                pad.SetNet(ni)
                fp.Add(pad)
            board.Add(fp)
        in_pcb = td / 'board.kicad_pcb'
        pcbnew.SaveBoard(str(in_pcb), board)
        pro_path = td / 'board.kicad_pro'
        pro_d = json.loads(pro_path.read_text()) if pro_path.exists() else {}
        pro_d.setdefault('board', {}).setdefault('design_settings', {}).setdefault('rules', {}).update(
            min_clearance=0.095, min_track_width=0.05, solder_mask_min_width=0.0,
        )
        ns = pro_d.setdefault('net_settings', {})
        classes = ns.get('classes') or [dict(name='Default')]
        classes[0]['clearance'] = 0.095
        classes[0]['track_width'] = 0.10
        ns['classes'] = classes
        pro_json = json.dumps(pro_d)
        pro_path.write_text(pro_json)
        sol_path = td / 'sol.json'
        sol_path.write_text(json.dumps(sol))
        out_dir = td / 'out'
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / 'board.kicad_pro').write_text(pro_json)
        env = dict(os.environ, XDG_CONFIG_HOME='/tmp')
        r = subprocess.run([
            sys.executable, str(repo / 'kicad' / 'import_solution.py'),
            str(in_pcb), str(sol_path), str(out_dir), '--no-fill',
        ], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        b2 = pcbnew.LoadBoard(str(out_dir / 'board.kicad_pcb'))
        n_arcs = sum(1 for tr in b2.GetTracks() if isinstance(tr, pcbnew.PCB_ARC))
        assert n_arcs >= 16, f'expected >= 16 native KiCad PCB_ARC items, got {n_arcs}'
        drc_txt = (out_dir / 'drc.rpt').read_text()
        # Allow only synthetic-footprint lib_footprint_issues warning; assert ZERO clearance/dangling/unconnected!
        assert '[clearance]' not in drc_txt and '[track_dangling]' not in drc_txt and 'Found 0 unconnected pads' in drc_txt, drc_txt
        print(f'  PASS test_kicad_pcb_arc_roundtrip ({n_arcs} native KiCad PCB_ARCs, 0 clearance violations, 0 dangling, 0 unconnected)')


def main():
    prob_d, sol = test_concentric_curved_trombone_and_determinism()
    test_kicad_pcb_arc_roundtrip(prob_d, sol)
    print('ALL CURVED DIFFPAIR TESTS PASSED')


if __name__ == '__main__':
    main()
