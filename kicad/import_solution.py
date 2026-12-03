#!/usr/bin/env python3
"""Import gpuroute solution.json into a KiCad 7/8/9 board, fill zones, and run DRC.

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
    with open(rpt) as f:
        txt = f.read()
    out = {}
    m = re.search(r'\*\* Found (\d+) DRC violations \*\*', txt, re.IGNORECASE)
    out['violations'] = int(m.group(1)) if m else None
    m = re.search(r'\*\* Found (\d+) unconnected (?:pads|items) \*\*', txt, re.IGNORECASE)
    out['unconnected'] = int(m.group(1)) if m else None
    m = re.search(r'\*\* Found (\d+) Footprint errors \*\*', txt, re.IGNORECASE)
    out['footprint_errors'] = int(m.group(1)) if m else None
    types = {}
    for t in re.findall(r'^\[(\w+)\]', txt, re.M):
        types[t] = types.get(t, 0) + 1
    out['by_type'] = types
    return out


def _copy_if_diff(src, dst):
    if os.path.exists(dst) and os.path.samefile(src, dst):
        return
    shutil.copy(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pcb', help='input .kicad_pcb file')
    ap.add_argument('solution', help='input gpuroute solution.json')
    ap.add_argument('outdir', help='output directory')
    ap.add_argument('--no-fill', action='store_true')
    ap.add_argument('--no-drc', action='store_true')
    ap.add_argument('--empty', action='store_true',
                    help='ignore solution file and write baseline (0 added tracks/vias) for DRC diffing')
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
            _copy_if_diff(base + ext, os.path.join(a.outdir, name + ext))
    _copy_if_diff(a.pcb, out)

    if a.empty:
        sol = dict(format='gpuroute-solution', version=1, tracks=[], vias=[])
    else:
        with open(a.solution) as f:
            sol = json.load(f)
        if sol.get('format') != 'gpuroute-solution':
            raise ValueError(f'{a.solution}: not a gpuroute-solution file')
    for extra in a.also:
        with open(extra) as f:
            e = json.load(f)
        if e.get('format') != 'gpuroute-solution':
            raise ValueError(f'{extra}: not a gpuroute-solution file')
        sol = dict(sol, tracks=sol['tracks'] + e['tracks'], vias=sol['vias'] + e['vias'])
    board = pcbnew.LoadBoard(out)
    # Deterministic UUIDs for added tracks/vias so identical inputs yield byte-identical boards.
    with open(a.pcb, 'rb') as f:
        pcb_bytes = f.read()
    h = hashlib.sha256(pcb_bytes + json.dumps([sol['tracks'], sol['vias']]).encode()).digest()
    if hasattr(pcbnew, 'KIID') and hasattr(pcbnew.KIID, 'SeedGenerator'):
        pcbnew.KIID.SeedGenerator(int.from_bytes(h[:4], 'little'))
    lid = {board.GetLayerName(l): l for l in board.GetEnabledLayers().CuStack()}
    f_name, b_name = board.GetLayerName(pcbnew.F_Cu), board.GetLayerName(pcbnew.B_Cu)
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
        span = v.get('span') or [f_name, b_name]
        vt_micro = getattr(pcbnew, 'VIATYPE_MICROVIA', 1)
        vt_blind = getattr(pcbnew, 'VIATYPE_BLIND_BURIED', 2)
        vt_through = getattr(pcbnew, 'VIATYPE_THROUGH', 3)
        vkind = v.get('via_type')
        # SetViaType MUST precede SetLayerPair in pcbnew: through-vias ignore SetLayerPair / reset to F.Cu-B.Cu.
        if vkind == 'microvia':
            x.SetViaType(vt_micro)
        elif (span[0], span[-1]) == (f_name, b_name) and vkind in (None, 'through'):
            x.SetViaType(vt_through)
        else:
            x.SetViaType(vt_blind)
        x.SetLayerPair(lid[span[0]], lid[span[-1]])
        try:
            x.SetWidth(FM(v['diameter']))
        except TypeError:
            x.SetWidth(pcbnew.F_Cu, FM(v['diameter']))
        x.SetDrill(FM(v['drill']))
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
        units_mm = getattr(pcbnew, 'EDA_UNITS_MILLIMETRES', getattr(pcbnew, 'EDA_UNITS_MM', 1))
        pcbnew.WriteDRCReport(b3, rpt, units_mm, True)
        s = summarize_drc(rpt)
        with open(os.path.join(a.outdir, 'drc.json'), 'w') as f:
            json.dump(s, f, indent=1)
        print('DRC:', json.dumps(s))


if __name__ == '__main__':
    main()
