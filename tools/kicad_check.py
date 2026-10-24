#!/usr/bin/env python3
"""KiCad check of a solution the way hw/carrier/tools/route_pcb.py finishes a board: import + fill + DRC, then SMD
pads reported as starved thermals are connected solid (route_pcb.py's rule), refill, DRC again.

    python3 tools/kicad_check.py board.kicad_pcb solution.json out_dir baseline_drc.rpt
Prints the drc_diff summary of the raw import and of the route_pcb-equivalent board.
"""
import os
import re
import subprocess
import sys

import pcbnew

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pcb, sol, out, base = sys.argv[1:5]
subprocess.run([sys.executable, os.path.join(HERE, 'kicad', 'import_solution.py'), pcb, sol, out], check=True,
               capture_output=True)
rpt = os.path.join(out, 'drc.rpt')
diff = lambda r: subprocess.run([sys.executable, os.path.join(HERE, 'kicad', 'drc_diff.py'), base, r],
                                capture_output=True, text=True).stdout
print('raw import:', ' '.join(l.strip() for l in diff(rpt).splitlines()[1:6]))
brd = os.path.join(out, os.path.basename(pcb))
b = pcbnew.LoadBoard(brd)
starved = set(re.findall(r'\[starved_thermal\].*?\n.*?\n.*?\n    @\([^)]*\): (?:SMD )?Pad (\S+) \[[^]]*\] of (\S+)',
                         open(rpt).read()))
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
rpt2 = os.path.join(out, 'drc_routepcb.rpt')
pcbnew.WriteDRCReport(b, rpt2, pcbnew.EDA_UNITS_MILLIMETRES, True)
print('solid (starved SMD, as route_pcb.py):', ' '.join(sorted(fixed)) or '-')
print(diff(rpt2))
