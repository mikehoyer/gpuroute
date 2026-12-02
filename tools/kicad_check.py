#!/usr/bin/env python3
"""KiCad check of a solution: import + fill + DRC, then SMD pads reported as starved thermals are connected solid,
refill, and run DRC again.

    python3 tools/kicad_check.py board.kicad_pcb solution.json out_dir baseline_drc.rpt
Prints the drc_diff summary of the raw import and after solid-connecting starved SMD thermals.
"""
import argparse
import os
import re
import subprocess
import sys

import pcbnew

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pcb', help='input .kicad_pcb')
    ap.add_argument('solution', help='solution.json')
    ap.add_argument('out', help='output directory')
    ap.add_argument('base', help='baseline drc.rpt')
    a = ap.parse_args()
    pcb, sol, out, base = a.pcb, a.solution, a.out, a.base
    subprocess.run([sys.executable, os.path.join(HERE, 'kicad', 'import_solution.py'), pcb, sol, out], check=True,
                   capture_output=True)
    rpt = os.path.join(out, 'drc.rpt')
    diff = lambda r: subprocess.run([sys.executable, os.path.join(HERE, 'kicad', 'drc_diff.py'), base, r],
                                    capture_output=True, text=True).stdout
    print('raw import:', ' '.join(l.strip() for l in diff(rpt).splitlines()[1:6]))
    brd = os.path.join(out, os.path.basename(pcb))
    b = pcbnew.LoadBoard(brd)
    with open(rpt) as f:
        rpt_txt = f.read()
    starved = set(re.findall(r'\[starved_thermal\].*?\n.*?\n.*?\n    @\([^)]*\): (?:SMD )?Pad (\S+) \[[^]]*\] of (\S+)',
                             rpt_txt))
    fixed = []
    for num, ref in starved:
        f_ = b.FindFootprintByReference(ref)
        for q in (f_.Pads() if f_ else []):
            if q.GetNumber() == num and q.GetAttribute() == pcbnew.PAD_ATTRIB_SMD:
                q.SetZoneConnection(pcbnew.ZONE_CONNECTION_FULL)
                fixed.append(f'{ref}.{num}')
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())
    pcbnew.SaveBoard(brd, b)
    b = pcbnew.LoadBoard(brd)
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())
    rpt2 = os.path.join(out, 'drc_solid.rpt')
    pcbnew.WriteDRCReport(b, rpt2, pcbnew.EDA_UNITS_MILLIMETRES, True)
    print('solid (starved SMD):', ' '.join(sorted(fixed)) or '-')
    print(diff(rpt2))


if __name__ == '__main__':
    main()
