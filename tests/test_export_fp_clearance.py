#!/usr/bin/env python3
"""export.py: a pad without its own clearance inherits its footprint's local clearance (KiCad 7 DRC does).
Regression: export read PAD::GetLocalClearance() (the pad field alone), so a footprint-level 0.2 mm exported as 0 and
tracks were routed at the 0.15 mm netclass clearance (hw/carrier U1, CLAMP 0.18 mm from the opto's pad)."""
import json, os, subprocess, sys, tempfile
import pcbnew

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with tempfile.TemporaryDirectory() as d:
    b = pcbnew.BOARD()
    for lc_fp, lc_pad, ref in ((0.2, 0.0, 'U1'), (0.2, 0.3, 'U2'), (0.0, 0.0, 'U3')):
        f = pcbnew.FOOTPRINT(b); f.SetReference(ref); f.SetLocalClearance(pcbnew.FromMM(lc_fp))
        p = pcbnew.PAD(f); p.SetNumber('1'); p.SetAttribute(pcbnew.PAD_ATTRIB_SMD); p.SetShape(pcbnew.PAD_SHAPE_RECT)
        p.SetSize(pcbnew.VECTOR2I(pcbnew.FromMM(1), pcbnew.FromMM(1))); p.SetLayerSet(p.SMDMask())
        p.SetLocalClearance(pcbnew.FromMM(lc_pad)); f.Add(p)
        f.SetPosition(pcbnew.VECTOR2I(pcbnew.FromMM(10 + 5 * len(b.GetFootprints())), pcbnew.FromMM(10)))
        b.Add(f)
    edge = pcbnew.PCB_SHAPE(b); edge.SetShape(pcbnew.SHAPE_T_RECT); edge.SetLayer(pcbnew.Edge_Cuts)
    edge.SetStart(pcbnew.VECTOR2I(0, 0)); edge.SetEnd(pcbnew.VECTOR2I(pcbnew.FromMM(40), pcbnew.FromMM(20))); b.Add(edge)
    pcb, out = os.path.join(d, 't.kicad_pcb'), os.path.join(d, 'p.json')
    pcbnew.SaveBoard(pcb, b)
    r = subprocess.run([sys.executable, os.path.join(HERE, 'kicad', 'export.py'), pcb, out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lc = {p['ref']: p['local_clearance'] for p in json.load(open(out))['pads']}
    assert lc == {'U1': 0.2, 'U2': 0.3, 'U3': 0.0}, lc
print('test_export_fp_clearance: PASS')
