#!/usr/bin/env python3
"""Placement checker on a SYNTHETIC board (tests/synth_boards.py, hand-built footprints): each check made to fire,
and to pass after the fix; the sign-off integration; the carrier24 fixture runs (findings listed, not asserted).

    python3 tests/test_placecheck.py [--route]      (--route is accepted for tools/run_tests.sh and ignored)
"""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tests'))
import synth_boards as S  # noqa: E402
from gpuroute import placecheck, signoff  # noqa: E402

FAILS = []


def ok(cond, msg):
    print(('OK   ' if cond else 'FAIL ') + msg)
    if not cond:
        FAILS.append(msg)


def rows(d, side=None):
    R = signoff.Report()
    placecheck.check_placement(d, R, side, log=lambda s: None)
    return {r['check']: r for r in R.rows}


def base(variant):
    """60 x 40 mm board; an IC U1 (SOIC-8 lands) with a +3V3 pin and its cap C1; resistors; 3 fiducials per side;
    plus whatever the variant adds."""
    B = S.Board(60, 40)
    v = set(variant)
    # IC: 8 pads, pin 8 = +3V3, pin 4 = GND
    for k in range(4):
        B.pad('U1', k + 1, '/GND' if k == 3 else f'/S{k}', 27.0 + 1.27 * k, 22.7, 0.6, 1.5)
        B.pad('U1', 8 - k, '/+3V3' if k == 0 else f'/T{k}', 27.0 + 1.27 * k, 17.3, 0.6, 1.5)
    S.footprint(B, 'U1', 'Package_SO:SOIC-8_3.9x4.9mm_P1.27mm', 28.9, 20.0, 6.0, 6.8, value='LDO')
    cx = 34.0 if 'decap_far' in v else 27.0
    cy = 13.0 if 'decap_far' in v else 15.4
    S.chip(B, 'C1', '0402', cx, cy, '/+3V3', '/GND', value='100n')
    if 'decap_order' in v:
        S.chip(B, 'C2', '0603', 27.0, 14.0, '/+3V3', '/GND', value='10u')
        B.pads = [p for p in B.pads if p['ref'] != 'C1']
        B.footprints = [f for f in B.footprints if f['ref'] != 'C1']
        S.chip(B, 'C1', '0402', 30.0, 14.6, '/+3V3', '/GND', value='100n')
    # signal resistors near U1
    S.chip(B, 'R1', '0402', 23.0, 23.0, '/S0', '/X1', value='1k')
    S.chip(B, 'R2', '0402', 23.0 if 'overlap' not in v else 23.6, 25.0 if 'overlap' not in v else 23.4, '/S1', '/X2',
           value='1k')
    if 'chip_close' in v:
        S.chip(B, 'R3', '0402', 23.0 + 1.0 + 0.5 + 0.2, 23.0, '/S2', '/X3', value='1k')   # pads 0.2 mm apart
    # fiducials
    fids = [(3.0, 3.0), (57.0, 3.0), (3.0, 37.0)] if 'fid_colinear' not in v else [(5.0, 5.0), (30.0, 5.0), (55.0, 5.0)]
    if 'fid_two' in v:
        fids = fids[:2]
    for n, (x, y) in enumerate(fids):
        S.footprint(B, f'FID{n + 1}', 'Fiducial:Fiducial_1mm_Mask3mm', x + 2, y + 2, 3.0, 3.0)
        B.pad(f'FID{n + 1}', '', 0, x + 2, y + 2, 1.0, 1.0, shape='circle')
    # a THT connector
    side = 'B' if 'conn_bottom' in v else 'F'
    for k in range(4):
        B.pads.append(dict(ref='J1', num=str(k + 1), net=B.net(f'/J{k}'), pos=[8.0 + 2.54 * k, 32.0],
                           layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'], shape=dict(pts=[[8.0 + 2.54 * k, 32.0]], r=0.85),
                           shapes=None, hole=dict(pts=[[8.0 + 2.54 * k, 32.0]], r=0.5), plated=True, zone_conn=-1,
                           spoke_angle=0.0, kind='pth', local_clearance=0.0, mask_margin=0.05, fp_value=''))
    S.footprint(B, 'J1', 'Connector_PinHeader_2.54mm:PinHeader_1x04_P2.54mm_Vertical', 11.81, 32.0, 10.6, 2.6,
                side=side, rot=90.0, tht=True, n_pth=4)
    if 'heavy_bottom' in v:
        B.pad('L9', 1, '/X1', 45.0, 20.0, 1.0, 1.0, layer='B.Cu')
        B.pad('L9', 2, '/X2', 49.0, 20.0, 1.0, 1.0, layer='B.Cu')
        S.footprint(B, 'L9', 'Inductor_SMD:L_Bourns_SRR1260', 47.0, 20.0, 13.0, 13.0, side='B', value='10u')
    if 'bga_mirror' in v:
        for s_, ref in (('F', 'U5'), ('B', 'U6')):
            for k in range(4):
                B.pad(ref, f'A{k + 1}', f'/{ref}{k}', 45.0 + 0.8 * k, 10.0, 0.4, 0.4, shape='circle',
                      layer='F.Cu' if s_ == 'F' else 'B.Cu')
            S.footprint(B, ref, 'Package_BGA:BGA-16_4x4', 46.2, 10.0, 6.0, 6.0, side=s_)
    if 'under_bga' in v:
        for k in range(4):
            B.pad('U5', f'A{k + 1}', f'/U5{k}', 45.0 + 0.8 * k, 10.0, 0.4, 0.4, shape='circle')
        S.footprint(B, 'U5', 'Package_BGA:BGA-16_4x4', 46.2, 10.0, 6.0, 6.0)
        S.chip(B, 'R9', '0805', 46.2, 10.0, '/U50', '/U51', side='B')
    if 'edge' in v:
        S.chip(B, 'R8', '0402', 0.9, 20.0, '/S3', '/X4')
    if 'rot45' in v:
        for n, rot in enumerate((0.0, 90.0, 45.0)):
            S.chip(B, f'R{20 + n}', '0402', 40.0 + 3 * n, 30.0, f'/Q{n}', f'/W{n}', rot=rot)
    if 'hot' in v:
        for n, x in enumerate((40.0, 44.0)):
            B.pad(f'Q{n + 1}', 1, f'/H{n}', x, 30.0, 2.0, 2.0)
            S.footprint(B, f'Q{n + 1}', 'Package_TO_SOT_SMD:TO-252-2', x, 30.0, 3.0, 3.0)
    if 'hot_far' in v:
        for n, x in enumerate((5.0, 55.0)):
            B.pad(f'Q{n + 1}', 1, f'/H{n}', x, 10.0, 2.0, 2.0)
            S.footprint(B, f'Q{n + 1}', 'Package_TO_SOT_SMD:TO-252-2', x, 10.0, 3.0, 3.0)
    return B.problem()


def main():
    side_hot = {'parts': {'Q1': {'power_w': 2.0}, 'Q2': {'power_w': 2.0}}}
    r = rows(base([]))
    bad = [c for c, x in r.items() if x['status'] == 'FAIL']
    ok(not bad, f'clean synthetic board: no FAIL ({bad})')
    cases = [
        ('overlap', 'space: courtyard overlap', 'FAIL'),
        ('chip_close', 'space: chip-to-chip (DFA table)', 'FAIL'),
        ('conn_bottom', 'side: top-only parts on the bottom', 'FAIL'),
        ('heavy_bottom', 'side: mass per pad area, second-reflow side', 'WARN'),
        ('bga_mirror', 'side: mirrored BGA / leadless parts', 'FAIL'),
        ('under_bga', 'side: parts under top BGAs / hot parts', 'FAIL'),
        ('edge', 'edge: part to board edge', 'FAIL'),
        ('fid_two', 'fiducials: global, side F', 'WARN'),
        ('fid_colinear', 'fiducials: global, side F', 'WARN'),
        ('decap_far', 'decap: cap distance to IC power pin', 'FAIL'),
        ('decap_order', 'decap: smallest value nearest', 'WARN'),
        ('rot45', 'orient: rotation steps', 'WARN'),
    ]
    for var, check, status in cases:
        rr = rows(base([var]))
        got = rr.get(check, {}).get('status')
        ok(got == status, f'{var}: "{check}" -> {got} (expect {status}) {rr.get(check, {}).get("detail", [])[:2]}')
        ok(r.get(check, {}).get('status') in ('PASS', 'INFO', None), f'{var}: passes without the defect '
           f'({r.get(check, {}).get("status")})')
    rr = rows(base(['hot']), side_hot)
    ok(rr['therm: mutual heating of hot parts']['status'] == 'WARN', 'two 2 W parts 4 mm apart: mutual heating WARN')
    rr = rows(base(['hot_far']), side_hot)
    ok(rr['therm: mutual heating of hot parts']['status'] == 'PASS', 'two 2 W parts 50 mm apart: PASS')
    zone = {'zones': [{'name': 'under module', 'side': 'F', 'max_h': 0.0,
                       'poly': [[20, 10], [40, 10], [40, 30], [20, 30]]}]}
    rr = rows(base([]), zone)
    ok(rr['keep: parts in keep-out / height zones']['status'] == 'FAIL', 'parts inside a 0 mm height zone: FAIL')
    # rule-based side assignment
    dd = base(['heavy_bottom', 'conn_bottom'])
    PLc = placecheck.Placement(dd)
    sides = {r: PLc.allowed_sides(PLc.parts[r])[0] for r in ('R1', 'J1', 'L9', 'U1')}
    ok(sides['R1'] == ['F', 'B'] and sides['J1'] == ['F'] and sides['L9'] == ['F'] and sides['U1'] == ['F'],
       f'side assignment on a double-sided board: {sides}')
    PLs = placecheck.Placement(base([]))
    ok(PLs.allowed_sides(PLs.parts['R1'])[0] == ['F'], 'single-sided board: everything on top')
    # sign-off integration
    d = base([])
    from gpuroute.physics import merge
    d['physics'] = merge(d)
    B, R, t = signoff.run(d, None, ('placement',), log=lambda s: None)
    ok(any(x['group'] == 'placement' for x in R.rows), 'signoff --only placement produces placement rows')
    md = R.markdown('t', [])
    ok('| placement |' in md, 'placement rows in the sign-off Markdown')
    d2 = copy.deepcopy(d)
    del d2['footprints']
    B, R, t = signoff.run(d2, None, ('placement',), log=lambda s: None)
    ok(R.rows[0]['status'] == 'INFO', 'no footprints section: placement skipped with INFO')
    # carrier24 (needs the footprints export: run it here when pcbnew is available)
    try:
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            pj = os.path.join(tmp, 'c24.json')
            subprocess.run([sys.executable, os.path.join(HERE, 'kicad', 'export.py'),
                            os.path.join(HERE, 'tests', 'carrier24', 'carrier.kicad_pcb'), pj, '--footprints'],
                           check=True, capture_output=True)
            with open(pj) as f:
                dc = json.load(f)
            with open(os.path.join(HERE, 'tests', 'carrier24', 'carrier.placement.json')) as f:
                side = json.load(f)
            rc = rows(dc, side)
            summ = {}
            for x in rc.values():
                summ[x['status']] = summ.get(x['status'], 0) + 1
            ok(len(rc) >= 20, f'carrier24 placement check ran: {summ}')
            for c in ('side: top-only parts on the bottom', 'keep: parts in keep-out / height zones'):
                print(f"     carrier24 {c}: {rc[c]['status']} {rc[c]['detail'][:4]}")
    except (OSError, subprocess.CalledProcessError) as e:
        print(f'skip carrier24 (no KiCad export: {e})')
    print(f'\n{len(FAILS)} failure(s)')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
