#!/usr/bin/env python3
"""Fixture helper: re-apply the netclasses of adsb-receiver/hw/carrier/tools/route_pcb.py (23 Oct 2026) to
carrier.kicad_pro. route_pcb.py writes them before gen_pcb.py runs, and gen_pcb.py's SaveBoard rewrites the project
file with only 'Default', so the generated board loses them (reported to the main session)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PRO = os.path.join(HERE, 'carrier.kicad_pro')
IMP = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else json.load(open(os.path.join(HERE, 'impedance.json')))
pro = json.load(open(PRO))
base = dict(pro['net_settings']['classes'][0])
def nc(name, track, clear, via_d, via_drill, **kw):
    d = dict(base); d.update(name=name, track_width=track, clearance=clear, via_diameter=via_d, via_drill=via_drill, **kw); return d
W100, S100 = IMP['pair100']['w'], IMP['pair100']['s']
W90, S90 = IMP['pair90']['w'], IMP['pair90']['s']
W50, G50 = IMP['gcpw50']['w'], IMP['gcpw50']['gap']
pro['net_settings']['classes'] = [
    nc('Default', 0.15, 0.15, 0.5, 0.2), nc('Power', 0.4, 0.2, 0.6, 0.3), nc('PoE', 0.5, 0.3, 0.6, 0.3),
    nc('Diff100', W100, 0.15, 0.5, 0.2, diff_pair_width=W100, diff_pair_gap=S100),
    nc('Line100', W100, 0.15, 0.6, 0.3, diff_pair_width=W100, diff_pair_gap=S100),
    nc('Diff90', W90, 0.15, 0.5, 0.2, diff_pair_width=W90, diff_pair_gap=S90), nc('RF50', W50, G50, 0.5, 0.2)]
pats = [dict(netclass='Power', pattern=p) for p in ['/+5V', '/+5V_PD', '/+3V3', '/+3V3_GPS', '/VBUS_RTL', '/BENCH_5V']]
pats += [dict(netclass='PoE', pattern=p) for p in ['/POE*', '/VIN*', '/CT_*', '/BS*', '/AT_LED', '/AT_DET']]
pats += [dict(netclass='Diff100', pattern=p) for p in ['/ETH*_P', '/ETH*_N']]
pats.append(dict(netclass='Line100', pattern='/LINE_*'))
pats += [dict(netclass='Diff90', pattern=p) for p in ['/USB_P', '/USB_N']]
pats.append(dict(netclass='RF50', pattern='/GPS_RF'))
pro['net_settings']['netclass_patterns'] = pats
json.dump(pro, open(PRO, 'w'), indent=2)
print('netclasses applied:', [c['name'] for c in pro['net_settings']['classes']])
