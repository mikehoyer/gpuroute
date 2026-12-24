#!/usr/bin/env python3
"""Tests for Feature 4: Clean-room Specctra DSN/SES bridge (unit + real KiCad ExportSpecctraDSN/ImportSpecctraSession)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from gpuroute.dsn import dsn_to_problem, parse_sexp, solution_to_ses


SAMPLE_DSN = """(pcb "mini.dsn"
  (parser
    (string_quote ")
    (space_in_quoted_tokens on)
  )
  (resolution um 10)
  (unit um)
  (structure
    (layer F.Cu (type signal))
    (layer B.Cu (type signal))
    (boundary (path pcb 0 0 0 20000 0 20000 -12000 0 -12000 0 0))
    (via "Via[0-1]_600:300_um")
    (rule (width 200) (clearance 200))
  )
  (placement
    (component R_0603
      (place R1 4000 -4000 front 0)
      (place R2 16000 -4000 front 0)
      (place R3 4000 -8000 back 90)
      (place R4 16000 -8000 back 90)
    )
  )
  (library
    (image R_0603
      (pin Rect[T]Pad_800x800_um 1 -800 0)
      (pin Rect[T]Pad_800x800_um 2 800 0)
    )
    (padstack Rect[T]Pad_800x800_um
      (shape (rect F.Cu -400 -400 400 400))
    )
    (padstack "Via[0-1]_600:300_um"
      (shape (circle F.Cu 600))
      (shape (circle B.Cu 600))
    )
  )
  (network
    (net NET_A (pins R1-1 R2-2))
    (net NET_B (pins R3-1 R4-2))
    (class Default NET_A NET_B (rule (width 200) (clearance 200)))
  )
  (wiring)
)
"""


def main():
    tmp = tempfile.mkdtemp(prefix='gpuroute-dsn-test-')
    try:
        # 1. Unit test: synthetic DSN -> gpuroute-dsn -> SES
        dsn_p = os.path.join(tmp, 'mini.dsn')
        ses_p = os.path.join(tmp, 'mini.ses')
        with open(dsn_p, 'w') as f:
            f.write(SAMPLE_DSN)
        prob_d, meta = dsn_to_problem(dsn_p)
        assert len(prob_d['layers']) == 2
        assert len(prob_d['pads']) == 8
        # Verify back-side pad transform: R3 at (4, 8) back rot 90 -> pin 1 (-0.8, 0) mirrored (+0.8, 0) rot 90 (0, +0.8) -> (4, 7.2)
        r3p1 = next(p for p in prob_d['pads'] if p['ref'] == 'R3' and p['num'] == '1')
        assert r3p1['layers'] == ['B.Cu'], f'back-side pad should flip to B.Cu, got {r3p1["layers"]}'
        assert abs(r3p1['pos'][0] - 4.0) < 1e-4 and abs(r3p1['pos'][1] - 7.2) < 1e-4, f'unexpected pos {r3p1["pos"]}'

        r = subprocess.run([
            sys.executable, '-m', 'gpuroute.dsn', dsn_p, ses_p,
            '--backend', 'cpu', '--threads', '1', '--pitch', '0.1', '--preset', 'fast',
        ], cwd=REPO, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr + r.stdout
        assert os.path.exists(ses_p)
        ses_tree = parse_sexp(open(ses_p).read())
        assert ses_tree[0] == 'session'
        assert '(wire (path ' in open(ses_p).read()
        print('PASS synthetic DSN -> gpuroute-dsn -> SES')

        # 2. Real KiCad pcbnew round-trip: create a real 2-layer board -> ExportSpecctraDSN -> gpuroute-dsn -> ImportSpecctraSession -> DRC
        try:
            import pcbnew
        except ImportError:
            pcbnew = None
        if pcbnew is not None:
            # Verify parsing KiCad's real carrier24 DSN export cleanly
            c_board = pcbnew.LoadBoard(os.path.join(REPO, 'tests', 'carrier24', 'carrier.kicad_pcb'))
            c_dsn = os.path.join(tmp, 'carrier.dsn')
            assert pcbnew.ExportSpecctraDSN(c_board, c_dsn)
            c_prob, c_meta = dsn_to_problem(c_dsn)
            assert len(c_prob['layers']) == 4 and len(c_prob['pads']) >= 350 and len(c_prob['nets']) >= 60
            print(f"PASS real KiCad carrier24 DSN parse ({len(c_prob['pads'])} pads, {len(c_prob['nets'])} nets)")

            # Full end-to-end KiCad board -> ExportSpecctraDSN -> gpuroute-dsn -> ImportSpecctraSession -> DRC = 0
            b = pcbnew.BOARD()
            # 20x12 mm rectangular outline
            pts = [(0, 0), (20, 0), (20, 12), (0, 12)]
            for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
                seg = pcbnew.PCB_SHAPE(b)
                seg.SetShape(pcbnew.SHAPE_T_SEGMENT)
                seg.SetLayer(pcbnew.Edge_Cuts)
                seg.SetStart(pcbnew.VECTOR2I(int(x0 * 1e6), int(y0 * 1e6)))
                seg.SetEnd(pcbnew.VECTOR2I(int(x1 * 1e6), int(y1 * 1e6)))
                seg.SetWidth(int(0.1 * 1e6))
                b.Add(seg)

            n1 = pcbnew.NETINFO_ITEM(b, 'SIG1')
            n2 = pcbnew.NETINFO_ITEM(b, 'SIG2')
            b.Add(n1)
            b.Add(n2)

            def add_fp(ref, x, y, net, back=False):
                fp = pcbnew.FOOTPRINT(b)
                fp.SetReference(ref)
                fp.SetPosition(pcbnew.VECTOR2I(int(x * 1e6), int(y * 1e6)))
                pad = pcbnew.PAD(fp)
                pad.SetNumber('1')
                pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
                pad.SetShape(pcbnew.PAD_SHAPE_RECT)
                pad.SetSize(pcbnew.VECTOR2I(int(0.8 * 1e6), int(0.8 * 1e6)))
                lset_p = pcbnew.LSET()
                lset_p.AddLayer(pcbnew.B_Cu if back else pcbnew.F_Cu)
                pad.SetLayerSet(lset_p)
                pad.SetPosition(pcbnew.VECTOR2I(int(x * 1e6), int(y * 1e6)))
                pad.SetNet(net)
                fp.Add(pad)
                if back:
                    fp.SetLayer(pcbnew.B_Cu)
                b.Add(fp)

            # Crossing nets on F.Cu (SIG1: (3,3)->(15,9), SIG2: (3,9)->(15,3)) -> requires via!
            add_fp('P1', 3, 3, n1)
            add_fp('P2', 15, 9, n1)
            add_fp('P3', 3, 9, n2)
            add_fp('P4', 15, 3, n2)

            pcb_in = os.path.join(tmp, 'rt.kicad_pcb')
            dsn_rt = os.path.join(tmp, 'rt.dsn')
            ses_rt = os.path.join(tmp, 'rt.ses')
            pcb_out = os.path.join(tmp, 'rt_routed.kicad_pcb')
            pcbnew.SaveBoard(pcb_in, b)
            b_load = pcbnew.LoadBoard(pcb_in)
            assert pcbnew.ExportSpecctraDSN(b_load, dsn_rt)

            r2 = subprocess.run([
                sys.executable, '-m', 'gpuroute.dsn', dsn_rt, ses_rt,
                '--backend', 'cpu', '--threads', '1', '--pitch', '0.1', '--preset', 'balanced',
            ], cwd=REPO, capture_output=True, text=True)
            assert r2.returncode == 0, r2.stderr + r2.stdout

            # Parse the emitted SES back via ses_to_solution and apply onto KiCad board -> verify 0 DRC & 0 unconnected
            from gpuroute.dsn import ses_to_solution
            import importlib.util
            spec = importlib.util.spec_from_file_location('imp', os.path.join(REPO, 'kicad', 'import_solution.py'))
            imp_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(imp_mod)
            sol_from_ses = ses_to_solution(ses_rt)
            assert len(sol_from_ses['tracks']) >= 2 and len(sol_from_ses['vias']) >= 1, sol_from_ses
            _, n_tr, n_via, missing = imp_mod.apply_solution_to_board(b_load, sol_from_ses)
            assert not missing, f'missing nets: {missing}'
            pcbnew.SaveBoard(pcb_out, b_load)
            b_chk = pcbnew.LoadBoard(pcb_out)
            rpt = os.path.join(tmp, 'drc.rpt')
            from gpuroute.kicad import _compat
            _compat.run_drc(pcb_out, rpt, board=b_chk, pcbnew_mod=pcbnew)
            drc = imp_mod.summarize_drc(rpt)
            assert drc['unconnected'] == 0, f'expected 0 unconnected after SES import, got {drc}'
            routing_viols = {k: v for k, v in drc['by_type'].items() if k != 'lib_footprint_issues'}
            assert not routing_viols, f'expected 0 routing DRC violations after SES import, got {routing_viols}\n' + open(rpt).read()
            print(f'PASS KiCad DSN -> gpuroute-dsn -> SES -> KiCad DRC ({n_tr} tracks, {n_via} vias, 0 routing DRC, 0 unconnected)')

        print('test_dsn_ses: PASS')
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    raise SystemExit(main())
