#!/usr/bin/env python3
"""Freerouting baseline on a KiCad board: DSN export -> freerouting CLI -> SES import -> zone fill -> DRC.

    python3 tools/freerouting_baseline.py board.kicad_pcb out/freerouting [-mp 100] [--freerouting /path/to/fr]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

import pcbnew

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kicad'))
from import_solution import summarize_drc  # noqa: E402


def FM(v):
    return int(round(v * 1e6))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pcb', help='input .kicad_pcb')
    ap.add_argument('outdir', help='output directory')
    ap.add_argument('-mp', '--max-passes', default='100', help='Freerouting max passes (default: 100)')
    ap.add_argument('--freerouting', default=os.environ.get('FREEROUTING_BIN', 'freerouting'),
                    help='path to Freerouting executable (default: $FREEROUTING_BIN or freerouting)')
    a = ap.parse_args()
    pcb, od, mp, fr_bin = a.pcb, a.outdir, str(a.max_passes), a.freerouting
    os.makedirs(od, exist_ok=True)
    base = os.path.splitext(pcb)[0]
    name = os.path.basename(base)
    out = os.path.join(od, name + '.kicad_pcb')
    for ext in ('.kicad_pro', '.kicad_dru', '.kicad_prl'):
        if os.path.exists(base + ext):
            shutil.copy(base + ext, os.path.join(od, name + ext))
    shutil.copy(pcb, out)
    board = pcbnew.LoadBoard(out)
    dsn, ses = os.path.join(od, name + '.dsn'), os.path.join(od, name + '.ses')
    if not pcbnew.ExportSpecctraDSN(board, dsn):
        raise RuntimeError('DSN export failed')
    if os.path.exists(ses):
        os.remove(ses)
    t0 = time.time()
    r = subprocess.run([fr_bin, '-de', dsn, '-do', ses, '-mp', mp], capture_output=True, text=True, timeout=7200)
    wall = time.time() - t0
    with open(os.path.join(od, 'freerouting.log'), 'w') as f:
        f.write(r.stdout + r.stderr)
    if not os.path.exists(ses):
        raise RuntimeError('Freerouting wrote no session')
    with open(ses) as f:
        txt = f.read()
    res = re.search(r'\(resolution\s+(\w+)\s+(\d+)\)', txt)
    unit = {'um': 1e-3, 'mm': 1.0, 'mil': 0.0254, 'inch': 25.4}[res.group(1)] / float(res.group(2))
    lib_vias = {}
    for m in re.finditer(r'\(padstack\s+"?([^"\s)]+)"?\s+((?:\(shape\s+\(circle\s+(\S+)\s+(\d+)[^)]*\)\s*\)\s*)+)',
                         txt):
        lib_vias[m.group(1)] = float(m.group(4)) * unit
    nt = nv = 0
    for nm in re.finditer(r'\(net\s+("[^"]+"|\S+)\s*((?:\((?:wire|via)[^()]*(?:\([^()]*\)[^()]*)*\)\s*)*)\)',
                          txt[txt.find('network_out'):]):
        n = board.FindNet(nm.group(1).strip('"'))
        if not n:
            continue
        body = nm.group(2)
        for w in re.finditer(r'\(wire\s+\(path\s+(\S+)\s+(\d+)\s+([-\d\s]+)\)([^()]*(?:\([^()]*\))*[^()]*)\)', body):
            if 'protect' in w.group(4):
                continue
            layer = board.GetLayerID(w.group(1))
            width = float(w.group(2)) * unit
            xy = [float(t) * unit for t in w.group(3).split()]
            pts = list(zip(xy[0::2], xy[1::2]))
            for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
                t = pcbnew.PCB_TRACK(board)
                t.SetStart(pcbnew.VECTOR2I(FM(x1), FM(-y1)))
                t.SetEnd(pcbnew.VECTOR2I(FM(x2), FM(-y2)))
                t.SetWidth(FM(width))
                t.SetLayer(layer)
                t.SetNet(n)
                board.Add(t)
                nt += 1
        for v in re.finditer(r'\(via\s+"?([^"\s]+)"?\s+(-?\d+)\s+(-?\d+)([^()]*(?:\([^()]*\))*[^()]*)\)', body):
            if 'protect' in v.group(4):
                continue
            d = lib_vias.get(v.group(1), 0.5)
            mm_ = re.search(r'_(\d+):(\d+)_um', v.group(1))
            drill = float(mm_.group(2)) / 1000 if mm_ else 0.2
            x = pcbnew.PCB_VIA(board)
            x.SetPosition(pcbnew.VECTOR2I(FM(float(v.group(2)) * unit), FM(-float(v.group(3)) * unit)))
            x.SetWidth(FM(d))
            x.SetDrill(FM(drill))
            x.SetNet(n)
            x.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu)
            board.Add(x)
            nv += 1
    pcbnew.SaveBoard(out, board)
    b2 = pcbnew.LoadBoard(out)
    pcbnew.ZONE_FILLER(b2).Fill(b2.Zones())
    pcbnew.SaveBoard(out, b2)
    b3 = pcbnew.LoadBoard(out)
    rpt = os.path.join(od, 'drc.rpt')
    pcbnew.WriteDRCReport(b3, rpt, pcbnew.EDA_UNITS_MILLIMETRES, True)
    s = summarize_drc(rpt)
    m = re.search(r'completed in ([\d.]+) seconds', r.stdout + r.stderr)
    s.update(tracks=nt, vias=nv, wall_s=wall, fr_route_s=float(m.group(1)) if m else None)
    json.dump(s, open(os.path.join(od, 'summary.json'), 'w'), indent=1)
    print(json.dumps(s))


if __name__ == '__main__':
    main()
