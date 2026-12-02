#!/usr/bin/env python3
"""Unit tests for KiCad 7/8/9 DRU parser, DRC diff duplicate-key handling, CLI param parsing, and device detection."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'kicad'))

import dru
from gpuroute import devices, route


def test_dru_kicad789():
    src = '''(version 1)
# top-level comment
(rule "PoE #1 isolation"
  (layer "F.Cu,In1.Cu")
  (constraint clearance (min 2.0mm))
  (condition "A.hasNetclass('PoE') && !B.hasNetclass('PoE')")
)
(rule "Ignored rule"
  (severity ignore)
  (constraint clearance (min 9.9mm))
  (condition "A.NetClass == 'PoE'")
)
(rule "Silkscreen rule"
  (layer "F.SilkS")
  (constraint clearance (min 5.0mm))
  (condition "A.NetClass == 'Default'")
)
(rule "All copper rule"
  (layer "*.Cu")
  (constraint clearance (min 0.25mm))
  (condition "A.NetClass == 'Power' && B.NetClass == 'Default'")
)
'''
    with tempfile.NamedTemporaryFile('w', suffix='.kicad_dru', delete=False) as f:
        f.write(src)
        path = f.name
    try:
        rules = dru.load(path)
        names = {r['name'] for r in rules}
        assert 'PoE #1 isolation' in names, names
        assert 'Ignored rule' not in names, names
        # KiCad 8/9 hasNetclass evaluation
        c_poe_def = dru.matching_min(rules, 'clearance',
                                     {'NetClass': 'PoE', 'NetName': '/VIN'},
                                     {'NetClass': 'Default', 'NetName': '/SDA'})
        assert c_poe_def == 2.0, c_poe_def
        c_poe_poe = dru.matching_min(rules, 'clearance',
                                     {'NetClass': 'PoE', 'NetName': '/VIN'},
                                     {'NetClass': 'PoE', 'NetName': '/RTN'})
        assert c_poe_poe is None, c_poe_poe
        # Silkscreen rule must be ignored for copper clearances
        c_def = dru.matching_min(rules, 'clearance',
                                 {'NetClass': 'Default', 'NetName': '/SDA'},
                                 {'NetClass': 'Default', 'NetName': '/SCL'})
        assert c_def is None, c_def
        # *.Cu wildcard matches copper layers
        c_pwr = dru.matching_min(rules, 'clearance',
                                 {'NetClass': 'Power', 'NetName': '/+5V'},
                                 {'NetClass': 'Default', 'NetName': '/SDA'})
        assert c_pwr == 0.25, c_pwr
        assert dru._is_copper_layer_spec('In1.Cu')
        assert dru._is_copper_layer_spec('*.Cu')
        assert not dru._is_copper_layer_spec('F.SilkS')
    finally:
        os.unlink(path)
    print('dru KiCad 7/8/9 (hasNetclass, quoted #, inner layers, severity ignore): PASS')


def test_drc_diff_duplicates():
    base_rpt = '''** Drc report for board.kicad_pcb **
** Found 1 DRC violations **
[clearance]: Clearance violation
    Local override; Severity: error
    @(10.0000 mm, 20.0000 mm): Track [/A] on F.Cu
    @(10.1000 mm, 20.0000 mm): Track [/B] on F.Cu
** Found 0 unconnected pads **
** End of Report **
'''
    after_rpt = '''** Drc report for board.kicad_pcb **
** Found 2 DRC violations **
[clearance]: Clearance violation
    Local override; Severity: error
    @(10.0000 mm, 20.0000 mm): Track [/A] on F.Cu
    @(10.1000 mm, 20.0000 mm): Track [/B] on F.Cu
[clearance]: Clearance violation
    Local override; Severity: error
    @(10.0000 mm, 20.0000 mm): Track [/A] on F.Cu
    @(10.1000 mm, 20.0000 mm): Track [/B] on F.Cu
** Found 0 unconnected pads **
** End of Report **
'''
    with tempfile.TemporaryDirectory() as d:
        bp, ap, jp = os.path.join(d, 'b.rpt'), os.path.join(d, 'a.rpt'), os.path.join(d, 'diff.json')
        with open(bp, 'w') as f:
            f.write(base_rpt)
        with open(ap, 'w') as f:
            f.write(after_rpt)
        r = subprocess.run([sys.executable, os.path.join(REPO, 'kicad', 'drc_diff.py'), bp, ap, '--json', jp],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        with open(jp) as f:
            s = json.load(f)['summary']
        assert s['new_errors'] == 1 and s['baseline_items_gone'] == 0, s
    print('drc_diff duplicate-key accounting: PASS')


def test_route_bool_param_parsing():
    assert route._parse_param('cleanup=0') == ('cleanup', 0)
    assert route._parse_param('cleanup=false') == ('cleanup', 0)
    assert route._parse_param('cleanup=False') == ('cleanup', 0)
    assert route._parse_param('cleanup=no') == ('cleanup', 0)
    assert route._parse_param('cleanup=1') == ('cleanup', 1)
    assert route._parse_param('cleanup=true') == ('cleanup', 1)
    assert route._parse_param('cleanup=yes') == ('cleanup', 1)
    assert route._parse_param('max_iter=50') == ('max_iter', 50)
    print('route.py bool/int param parsing: PASS')


def test_devices_api():
    be = devices.detect_backend()
    assert be in ('hip', 'cuda', 'cpu'), be
    devs, why = devices.devices()
    assert isinstance(devs, list) and len(devs) >= 1 and isinstance(why, str)
    print(f'devices API (backend={be}, devs={devs}, why={why}): PASS')


if __name__ == '__main__':
    test_dru_kicad789()
    test_drc_diff_duplicates()
    test_route_bool_param_parsing()
    test_devices_api()
    print('test_kicad_parsers: PASS')
