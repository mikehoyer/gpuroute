#!/usr/bin/env python3
"""Import gpuroute solution.json into a KiCad 7 board, fill zones, run DRC.

    python3 kicad/import_solution.py board.kicad_pcb solution.json out_dir/ [--no-fill] [--no-drc] [--also more.json]

Writes out_dir/<board>.kicad_pcb with the board's .kicad_pro / .kicad_dru copied next to it first (pcbnew's
SaveBoard rewrites the project file from the loaded board, so they must be present when the board is loaded).
Nets are matched by name. Zone fill runs on a saved and reloaded board (filling a freshly edited board can
segfault in KiCad 7). DRC report: out_dir/drc.rpt; a summary is printed and written to out_dir/drc.json.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys

import pcbnew

def FM(v):
    return int(round(v * 1e6))     # pcbnew.FromMM truncates (128.0715 -> 128071499 nm)


def summarize_drc(rpt):
    txt = open(rpt).read()
    out = {}
    m = re.search(r'\*\* Found (\d+) DRC violations \*\*', txt)
    out['violations'] = int(m.group(1)) if m else None
    m = re.search(r'\*\* Found (\d+) unconnected pads \*\*', txt)
    out['unconnected'] = int(m.group(1)) if m else None
    m = re.search(r'\*\* Found (\d+) Footprint errors \*\*', txt)
    out['footprint_errors'] = int(m.group(1)) if m else None
    types = {}
    for t in re.findall(r'^\[(\w+)\]', txt, re.M):
        types[t] = types.get(t, 0) + 1
    out['by_type'] = types
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pcb')
    ap.add_argument('solution')
    ap.add_argument('outdir')
    ap.add_argument('--no-fill', action='store_true')
    ap.add_argument('--no-drc', action='store_true')
    ap.add_argument('--also', action='append', default=[],
                    help='more solutions to put on the board (e.g. gpuroute.fanout --solution: the fanout copper that '
                         'the router treated as fixed)')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    base = os.path.splitext(a.pcb)[0]
    name = os.path.basename(base)
    out = os.path.join(a.outdir, name + '.kicad_pcb')
    for ext in ('.kicad_pro', '.kicad_dru', '.kicad_prl'):
        if os.path.exists(base + ext):
            shutil.copy(base + ext, os.path.join(a.outdir, name + ext))
    shutil.copy(a.pcb, out)

    sol = json.load(open(a.solution))
    assert sol.get('format') == 'gpuroute-solution'
    for extra in a.also:
        e = json.load(open(extra))
        assert e.get('format') == 'gpuroute-solution'
        sol = dict(sol, tracks=sol['tracks'] + e['tracks'], vias=sol['vias'] + e['vias'])
    board = pcbnew.LoadBoard(out)
    # deterministic UUIDs for the added tracks / vias (KiCad draws them from a random generator, and saves items in
    # UUID order): seeded from the input board and the routed copper (not the solution's timing stats), so the same
    # inputs give a byte-identical board
    h = hashlib.sha256(open(a.pcb, 'rb').read() + json.dumps([sol['tracks'], sol['vias']]).encode()).digest()
    pcbnew.KIID.SeedGenerator(int.from_bytes(h[:4], 'little'))
    lid = {board.GetLayerName(l): l for l in board.GetEnabledLayers().CuStack()}
    nets = {}
    missing = set()

    def net(nm):
        if nm not in nets:
            nets[nm] = board.FindNet(nm)
            if nets[nm] is None:
                missing.add(nm)
        return nets[nm]

    nt = nv = 0
    for t in sol['tracks']:
        n = net(t['net_name'])
        if n is None:
            continue
        tr = pcbnew.PCB_TRACK(board)
        tr.SetStart(pcbnew.VECTOR2I(FM(t['a'][0]), FM(t['a'][1])))
        tr.SetEnd(pcbnew.VECTOR2I(FM(t['b'][0]), FM(t['b'][1])))
        tr.SetWidth(FM(t['width']))
        tr.SetLayer(lid[t['layer']])
        tr.SetNet(n)
        board.Add(tr)
        nt += 1
    for v in sol['vias']:
        n = net(v['net_name'])
        if n is None:
            continue
        x = pcbnew.PCB_VIA(board)
        x.SetPosition(pcbnew.VECTOR2I(FM(v['pos'][0]), FM(v['pos'][1])))
        x.SetWidth(FM(v['diameter']))
        x.SetDrill(FM(v['drill']))
        span = v.get('span') or [board.GetLayerName(pcbnew.F_Cu), board.GetLayerName(pcbnew.B_Cu)]
        x.SetLayerPair(lid[span[0]], lid[span[-1]])
        x.SetViaType(pcbnew.VIATYPE_THROUGH if (span[0], span[-1]) == ('F.Cu', 'B.Cu') else pcbnew.VIATYPE_BLIND_BURIED)
        x.SetNet(n)
        board.Add(x)
        nv += 1
    if missing:
        print('warning: nets not on board:', sorted(missing), file=sys.stderr)
    pcbnew.SaveBoard(out, board)
    print(f'{out}: +{nt} tracks, +{nv} vias')
    if not a.no_fill:
        b2 = pcbnew.LoadBoard(out)
        pcbnew.ZONE_FILLER(b2).Fill(b2.Zones())
        pcbnew.SaveBoard(out, b2)
        print('zones filled')
    if not a.no_drc:
        b3 = pcbnew.LoadBoard(out)
        rpt = os.path.join(a.outdir, 'drc.rpt')
        pcbnew.WriteDRCReport(b3, rpt, pcbnew.EDA_UNITS_MILLIMETRES, True)
        s = summarize_drc(rpt)
        json.dump(s, open(os.path.join(a.outdir, 'drc.json'), 'w'), indent=1)
        print('DRC:', json.dumps(s))


if __name__ == '__main__':
    main()
