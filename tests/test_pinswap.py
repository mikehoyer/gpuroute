#!/usr/bin/env python3
"""Tests for DDR bit/byte swapping, FPGA pin/diff-pair swapping, and KiCad .kicad_sch/.kicad_pcb back-annotation.

    python3 tests/test_pinswap.py
"""
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'kicad'))

from gpuroute import Model, Params, Problem, Router, pinswap  # noqa: E402
from gpuroute.core import CpuCore  # noqa: E402
import backannotate_swaps as ba  # noqa: E402


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _make_ddr_x16_problem(scramble_bytes=True, scramble_bits=True):
    """Build a 4-layer board with U1 (large SoC, 40 pads) on left and U2 (DDR4 x16, 22 pads) on right."""
    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='In1.Cu', id=1, type='plane', routable=False),
        dict(name='In2.Cu', id=2, type='plane', routable=False),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    nets = [dict(id=0, name='', netclass='Default'), dict(id=1, name='/GND', netclass='Default')]
    netid = {'': 0, '/GND': 1}

    def net(nm):
        if nm not in netid:
            netid[nm] = len(nets)
            nets.append(dict(id=len(nets), name=nm, netclass='Default'))
        return netid[nm]

    pads = []

    def add_pad(ref, num, nm, x, y, pw=0.5, ph=0.5):
        nid = net(nm)
        pads.append(dict(
            ref=ref, num=str(num), net=nid, pos=[round(x, 4), round(y, 4)], layers=['F.Cu'],
            shape=dict(pts=_rect(x - pw / 2, y - ph / 2, x + pw / 2, y + ph / 2), r=0.0),
            shapes=None, hole=None, plated=False, zone_conn=-1, spoke_angle=0.0,
            kind='smd', local_clearance=0.0, mask_margin=0.04, fp_value='',
        ))

    # Byte 0 nets (11 pins) and Byte 1 nets (11 pins) in clean top-to-bottom order on U1 (x=8)
    b0_nets = [f'/DQ{i}' for i in range(8)] + ['/DQS0_P', '/DQS0_N', '/DM0']
    b1_nets = [f'/DQ{i}' for i in range(8, 16)] + ['/DQS1_P', '/DQS1_N', '/DM1']
    u1_order = b0_nets + b1_nets
    for k, nm in enumerate(u1_order):
        add_pad('U1', k + 1, nm, 8.0, 4.0 + k * 1.4)
    # Extra GND pads on U1 so U1 is clearly the larger controller chip
    for k in range(18):
        add_pad('U1', 30 + k, '/GND', 5.0, 4.0 + k * 1.4)

    # On U2 (x=36): scramble byte lanes (put Byte 1 on TOP and Byte 0 on BOTTOM) + scramble bits inside each byte!
    b0_u2 = [f'/DQ{i}' for i in (5, 2, 7, 0, 6, 1, 4, 3)] if scramble_bits else [f'/DQ{i}' for i in range(8)]
    b1_u2 = [f'/DQ{i}' for i in (14, 9, 15, 8, 12, 11, 13, 10)] if scramble_bits else [f'/DQ{i}' for i in range(8, 16)]
    b0_full = b0_u2 + ['/DQS0_P', '/DQS0_N', '/DM0']
    b1_full = b1_u2 + ['/DQS1_P', '/DQS1_N', '/DM1']
    u2_order = (b1_full + b0_full) if scramble_bytes else (b0_full + b1_full)
    for k, nm in enumerate(u2_order):
        add_pad('U2', k + 1, nm, 36.0, 4.0 + k * 1.4)

    nlist = [dict(n, cclass=0, track_width=0.15, via_diameter=0.45, via_drill=0.20, clearance=0.15, matched=False)
             for n in nets]
    return dict(
        format='gpuroute-problem', version=1, source='test_pinswap', units='mm',
        layers=layers, outline=[dict(outer=_rect(0, 0, 44.0, 40.0), holes=[])],
        rules=dict(min_track_width=0.127, edge_clearance=0.3, hole_clearance=0.20,
                   hole_to_hole=0.20, min_clearance=0.15, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.15]], matrix_pad=[[0.15]], note='test'),
        netclasses=dict(Default=dict(name='Default', clearance=0.15, track_width=0.15, via_diameter=0.45, via_drill=0.20)),
        diff_pairs=[
            dict(name='DQS0', p='/DQS0_P', n='/DQS0_N', width=0.15, gap=0.15, max_skew_mm=0.20),
            dict(name='DQS1', p='/DQS1_P', n='/DQS1_N', width=0.15, gap=0.15, max_skew_mm=0.20),
        ],
        length_groups=[
            dict(name='BYTE0', nets=[f'/DQ{i}' for i in range(8)], max_skew_mm=0.40),
            dict(name='BYTE1', nets=[f'/DQ{i}' for i in range(8, 16)], max_skew_mm=0.40),
        ],
        nets=nlist, pads=sorted(pads, key=lambda p: (p['ref'], p['num'], p['pos'])),
        tracks=[], vias=[], zones=[], keepouts=[], graphics=[],
    )


def test_ddr_bit_and_byte_swap_and_constraints():
    """Verify auto DDR bit + byte swapping untangles crossings to 0, honors lock_dq0 & keep_nibble, and is deterministic."""
    d = _make_ddr_x16_problem(scramble_bytes=True, scramble_bits=True)
    d1, m1 = pinswap.optimize_swaps(d, mode='auto', allow_byte_swap=True, log=lambda *a: None)
    d2, m2 = pinswap.optimize_swaps(d, mode='auto', allow_byte_swap=True, log=lambda *a: None)
    assert json.dumps(m1, sort_keys=True) == json.dumps(m2, sort_keys=True), 'pin swap must be byte-identical deterministic'
    assert m1['stats']['swaps_count'] >= 16, m1['stats']
    assert m1['stats']['crossings_before'] > 20 and m1['stats']['crossings_after'] == 0, m1['stats']
    assert m1['stats']['wl_after_mm'] < m1['stats']['wl_before_mm'] - 10.0, m1['stats']

    # Verify byte swap moved DQS0_P/N & DM0 together with Byte 0 onto the top half of U2 (y < 19.5)
    net_by_id = {n['id']: n['name'] for n in d1['nets']}
    u2_y = {net_by_id[p['net']]: p['pos'][1] for p in d1['pads'] if p['ref'] == 'U2'}
    for nm in [f'/DQ{i}' for i in range(8)] + ['/DQS0_P', '/DQS0_N', '/DM0']:
        assert u2_y[nm] < 19.5, f'{nm} stayed on bottom half after byte swap: y={u2_y[nm]}'
    for nm in [f'/DQ{i}' for i in range(8, 16)] + ['/DQS1_P', '/DQS1_N', '/DM1']:
        assert u2_y[nm] > 19.0, f'{nm} moved to wrong half after byte swap: y={u2_y[nm]}'
    # Verify DQ0..DQ7 are strictly monotonic top-to-bottom on U2!
    ys_b0 = [u2_y[f'/DQ{i}'] for i in range(8)]
    assert ys_b0 == sorted(ys_b0), f'Byte 0 bits not untangled monotonically: {ys_b0}'

    # Verify lock_dq0=True keeps DQ0 and DQ8 fixed (when byte swap disabled)
    d_nobyte = _make_ddr_x16_problem(scramble_bytes=False, scramble_bits=True)
    d_lock, m_lock = pinswap.optimize_swaps(d_nobyte, mode='auto', allow_byte_swap=False, lock_dq0=True, log=lambda *a: None)
    swapped_old = {s['old_net'] for s in m_lock['swaps']}
    swapped_new = {s['new_net'] for s in m_lock['swaps']}
    assert '/DQ0' not in swapped_old and '/DQ0' not in swapped_new, m_lock['swaps']
    assert '/DQ8' not in swapped_old and '/DQ8' not in swapped_new, m_lock['swaps']

    # Verify keep_nibble=True never swaps DQ0..3 with DQ4..7
    d_nib, m_nib = pinswap.optimize_swaps(d_nobyte, mode='auto', allow_byte_swap=False, keep_nibble=True, log=lambda *a: None)
    for s in m_nib['swaps']:
        i_old = int(re.search(r'(\d+)$', s['old_net']).group(1))
        i_new = int(re.search(r'(\d+)$', s['new_net']).group(1))
        assert (i_old // 4) == (i_new // 4), f'nibble boundary violated: {s}'

    # Verify apply_swap_manifest reproduces exact pad net mapping
    d_rep = pinswap.apply_swap_manifest(d, m1)
    assert [p['net'] for p in d_rep['pads']] == [p['net'] for p in d1['pads']]
    print(f"DDR4 x16 bit+byte swap (crossings {m1['stats']['crossings_before']} -> {m1['stats']['crossings_after']}, "
          f"wl {m1['stats']['wl_before_mm']:.1f} -> {m1['stats']['wl_after_mm']:.1f} mm, {m1['stats']['swaps_count']} pins): PASS")


def test_fpga_diffpair_and_bank_swap():
    """Verify explicit FPGA diff-pair bundle swapping and optional polarity inversion."""
    layers = [dict(name='F.Cu', id=0, type='signal', routable=True),
              dict(name='B.Cu', id=31, type='signal', routable=True)]
    nets = [dict(id=0, name='', netclass='Default')]
    pads = []
    # 2 crossed diff pairs between J1 (left) and U1 (right), PLUS intra-pair polarity inversion on pair 0
    pair_nets = [('/SER0_P', '/SER0_N'), ('/SER1_P', '/SER1_N')]
    nid_map = {}
    for pnm, nnm in pair_nets:
        for nm in (pnm, nnm):
            nid_map[nm] = len(nets)
            nets.append(dict(id=len(nets), name=nm, netclass='Default'))

    def pad(ref, num, nm, x, y):
        pads.append(dict(
            ref=ref, num=str(num), net=nid_map[nm], pos=[x, y], layers=['F.Cu'],
            shape=dict(pts=_rect(x - 0.25, y - 0.25, x + 0.25, y + 0.25), r=0.0),
            shapes=None, hole=None, plated=False, zone_conn=-1, spoke_angle=0.0,
            kind='smd', local_clearance=0.0, mask_margin=0.04, fp_value='',
        ))

    # J1 on left: SER0_P(y=4), SER0_N(y=5), SER1_P(y=10), SER1_N(y=11)
    pad('J1', 1, '/SER0_P', 4.0, 4.0)
    pad('J1', 2, '/SER0_N', 4.0, 5.0)
    pad('J1', 3, '/SER1_P', 4.0, 10.0)
    pad('J1', 4, '/SER1_N', 4.0, 11.0)
    # U1 on right: pair 1 on TOP (pins 1,2), pair 0 on BOTTOM with inverted polarity (N at y=10, P at y=11)!
    pad('U1', 1, '/SER1_P', 24.0, 4.0)
    pad('U1', 2, '/SER1_N', 24.0, 5.0)
    pad('U1', 3, '/SER0_N', 24.0, 10.0)
    pad('U1', 4, '/SER0_P', 24.0, 11.0)

    nlist = [dict(n, cclass=0, track_width=0.15, via_diameter=0.45, via_drill=0.20, clearance=0.15, matched=False)
             for n in nets]
    d = dict(
        format='gpuroute-problem', version=1, source='test_fpga_dp_swap', units='mm',
        layers=layers, outline=[dict(outer=_rect(0, 0, 28.0, 16.0), holes=[])],
        rules=dict(min_track_width=0.127, edge_clearance=0.3, hole_clearance=0.20,
                   hole_to_hole=0.20, min_clearance=0.15, max_error=0.005, dru=None),
        clearance=dict(signatures=[['Default', '']], matrix=[[0.15]], matrix_pad=[[0.15]], note='test'),
        netclasses=dict(Default=dict(name='Default', clearance=0.15, track_width=0.15, via_diameter=0.45, via_drill=0.20)),
        swap_groups=[dict(name='BANK0_SERDES', kind='diff_pairs', ref='U1',
                          pairs=[['1', '2'], ['3', '4']], allow_polarity_invert=True)],
        nets=nlist, pads=pads, tracks=[], vias=[], zones=[], keepouts=[], graphics=[],
    )
    d_opt, man = pinswap.optimize_swaps(d, mode='explicit', log=lambda *a: None)
    nm_by_id = {n['id']: n['name'] for n in d_opt['nets']}
    u1_pin_net = {p['num']: nm_by_id[p['net']] for p in d_opt['pads'] if p['ref'] == 'U1'}
    assert u1_pin_net == {'1': '/SER0_P', '2': '/SER0_N', '3': '/SER1_P', '4': '/SER1_N'}, u1_pin_net
    print(f"FPGA diff-pair + polarity swap ({man['stats']['swaps_count']} pins untangled): PASS")


def test_routing_ab_improvement():
    """Route a scrambled 8-bit DDR lane WITHOUT vs WITH pin-swapping and verify dramatic via & wirelength reduction."""
    d_raw = _make_ddr_x16_problem(scramble_bytes=False, scramble_bits=True)
    # Keep only Byte 0 (8 DQ nets) for a super-fast 2-second A/B route test
    keep_names = {f'/DQ{i}' for i in range(8)}
    skip = {n['name'] for n in d_raw['nets'] if n['name'] and n['name'] not in keep_names}

    def route_prob(pd):
        M = Model(Problem(copy.deepcopy(pd)), 0.1, skip_nets=skip, log=lambda *a: None)
        R = Router(M, CpuCore(4), Params(max_iter=60, polish=1, clean=1, length_tune=0), log=lambda *a: None)
        ok = R.run()
        sol = R.solution()
        assert ok and not sol['unrouted'] and not sol['conflicts'], sol
        wl = sum(math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1]) for t in sol['tracks'])
        return len(sol['vias']), wl

    v_raw, wl_raw = route_prob(d_raw)
    d_sw, man = pinswap.optimize_swaps(d_raw, mode='auto', allow_byte_swap=False, log=lambda *a: None)
    v_sw, wl_sw = route_prob(d_sw)
    assert v_sw == 0 and v_sw < v_raw, f'expected 0 vias after bit swap (raw={v_raw}, swapped={v_sw})'
    assert wl_sw < wl_raw - 5.0, f'expected shorter wirelength after swap (raw={wl_raw:.1f}, swapped={wl_sw:.1f})'
    print(f"Routing A/B on scrambled DDR byte: vias {v_raw} -> {v_sw}, wirelength {wl_raw:.1f} -> {wl_sw:.1f} mm: PASS")


def test_kicad_sch_backannotation():
    """Verify lossless .kicad_sch label back-annotation (incl. rotated/mirrored symbol + direct wire manual ECO)
    and validate against `kicad-cli sch export netlist` when available."""
    # Construct a valid KiCad 7/8/9 .kicad_sch with:
    # - U1 (controller) at (40, 40), pins 1..5 at x=45.08 (lib pin x=5.08), stub wires to local/global labels
    # - U2 (DRAM) at (120, 40) with (mirror y) so lib pin at (+5.08, py) maps to sheet x = 120 - 5.08 = 114.92!
    #   * Pins 1..4: stub wires to labels DQ2, DQ0, DQ3, DQ1 (scrambled!)
    #   * Pin 5: directly wired point-to-point to U1.5 (NO label -> must be skipped & flagged as direct_wired!)
    sch = """(kicad_sch
  (version 20230121)
  (generator eeschema)
  (uuid 00000000-0000-0000-0000-000000000001)
  (paper "A4")
  (lib_symbols
    (symbol "Mem:IC5"
      (in_bom yes)
      (on_board yes)
      (property "Reference" "U" (at 0 0 0) (effects (font (size 1.27 1.27))))
      (property "Value" "IC5" (at 0 0 0) (effects (font (size 1.27 1.27))))
      (property "Footprint" "" (at 0 0 0) (effects (font (size 1.27 1.27)) hide))
      (property "Datasheet" "" (at 0 0 0) (effects (font (size 1.27 1.27)) hide))
      (symbol "IC5_1_1"
        (pin bidirectional line (at 5.08 5.08 180) (length 2.54) (name "P1" (effects (font (size 1.27 1.27)))) (number "1" (effects (font (size 1.27 1.27)))))
        (pin bidirectional line (at 5.08 2.54 180) (length 2.54) (name "P2" (effects (font (size 1.27 1.27)))) (number "2" (effects (font (size 1.27 1.27)))))
        (pin bidirectional line (at 5.08 0 180) (length 2.54) (name "P3" (effects (font (size 1.27 1.27)))) (number "3" (effects (font (size 1.27 1.27)))))
        (pin bidirectional line (at 5.08 -2.54 180) (length 2.54) (name "P4" (effects (font (size 1.27 1.27)))) (number "4" (effects (font (size 1.27 1.27)))))
        (pin bidirectional line (at 5.08 -5.08 180) (length 2.54) (name "P5" (effects (font (size 1.27 1.27)))) (number "5" (effects (font (size 1.27 1.27)))))
      )
    )
  )
  (symbol (lib_id "Mem:IC5") (at 40 40 0) (unit 1) (in_bom yes) (on_board yes)
    (uuid 00000000-0000-0000-0000-000000000010)
    (property "Reference" "U1" (at 38 30 0) (effects (font (size 1.27 1.27))))
    (property "Value" "SoC" (at 38 32 0) (effects (font (size 1.27 1.27))))
    (property "Footprint" "" (at 38 34 0) (effects (font (size 1.27 1.27)) hide))
    (property "Datasheet" "" (at 38 34 0) (effects (font (size 1.27 1.27)) hide))
    (pin "1" (uuid 00000000-0000-0000-0000-000000000101))
    (pin "2" (uuid 00000000-0000-0000-0000-000000000102))
    (pin "3" (uuid 00000000-0000-0000-0000-000000000103))
    (pin "4" (uuid 00000000-0000-0000-0000-000000000104))
    (pin "5" (uuid 00000000-0000-0000-0000-000000000105))
    (instances (project "test" (path "/00000000-0000-0000-0000-000000000001" (reference "U1") (unit 1))))
  )
  (symbol (lib_id "Mem:IC5") (at 120 40 0) (mirror y) (unit 1) (in_bom yes) (on_board yes)
    (uuid 00000000-0000-0000-0000-000000000020)
    (property "Reference" "U2" (at 122 30 0) (effects (font (size 1.27 1.27))))
    (property "Value" "DDR" (at 122 32 0) (effects (font (size 1.27 1.27))))
    (property "Footprint" "" (at 122 34 0) (effects (font (size 1.27 1.27)) hide))
    (property "Datasheet" "" (at 122 34 0) (effects (font (size 1.27 1.27)) hide))
    (pin "1" (uuid 00000000-0000-0000-0000-000000000201))
    (pin "2" (uuid 00000000-0000-0000-0000-000000000202))
    (pin "3" (uuid 00000000-0000-0000-0000-000000000203))
    (pin "4" (uuid 00000000-0000-0000-0000-000000000204))
    (pin "5" (uuid 00000000-0000-0000-0000-000000000205))
    (instances (project "test" (path "/00000000-0000-0000-0000-000000000001" (reference "U2") (unit 1))))
  )
  (wire (pts (xy 45.08 34.92) (xy 55.24 34.92)) (stroke (width 0) (type default)) (uuid 00000000-0000-0000-0000-000000000301))
  (wire (pts (xy 45.08 37.46) (xy 55.24 37.46)) (stroke (width 0) (type default)) (uuid 00000000-0000-0000-0000-000000000302))
  (wire (pts (xy 45.08 40) (xy 55.24 40)) (stroke (width 0) (type default)) (uuid 00000000-0000-0000-0000-000000000303))
  (wire (pts (xy 45.08 42.54) (xy 55.24 42.54)) (stroke (width 0) (type default)) (uuid 00000000-0000-0000-0000-000000000304))
  (label "DQ0" (at 55.24 34.92 0) (effects (font (size 1.27 1.27))) (uuid 00000000-0000-0000-0000-000000000401))
  (label "DQ1" (at 55.24 37.46 0) (effects (font (size 1.27 1.27))) (uuid 00000000-0000-0000-0000-000000000402))
  (global_label "DQ2" (shape bidirectional) (at 55.24 40 0) (effects (font (size 1.27 1.27))) (uuid 00000000-0000-0000-0000-000000000403))
  (label "DQ3" (at 55.24 42.54 0) (effects (font (size 1.27 1.27))) (uuid 00000000-0000-0000-0000-000000000404))
  (wire (pts (xy 114.92 34.92) (xy 104.76 34.92)) (stroke (width 0) (type default)) (uuid 00000000-0000-0000-0000-000000000501))
  (wire (pts (xy 114.92 37.46) (xy 104.76 37.46)) (stroke (width 0) (type default)) (uuid 00000000-0000-0000-0000-000000000502))
  (wire (pts (xy 114.92 40) (xy 104.76 40)) (stroke (width 0) (type default)) (uuid 00000000-0000-0000-0000-000000000503))
  (wire (pts (xy 114.92 42.54) (xy 104.76 42.54)) (stroke (width 0) (type default)) (uuid 00000000-0000-0000-0000-000000000504))
  (global_label "DQ2" (shape bidirectional) (at 104.76 34.92 180) (effects (font (size 1.27 1.27))) (uuid 00000000-0000-0000-0000-000000000601))
  (label "DQ0" (at 104.76 37.46 180) (effects (font (size 1.27 1.27))) (uuid 00000000-0000-0000-0000-000000000602))
  (label "DQ3" (at 104.76 40 180) (effects (font (size 1.27 1.27))) (uuid 00000000-0000-0000-0000-000000000603))
  (label "DQ1" (at 104.76 42.54 180) (effects (font (size 1.27 1.27))) (uuid 00000000-0000-0000-0000-000000000604))
  (wire (pts (xy 45.08 45.08) (xy 114.92 45.08)) (stroke (width 0) (type default)) (uuid 00000000-0000-0000-0000-000000000701))
  (sheet_instances (path "/" (page "1")))
)
"""
    swaps = [
        dict(ref='U2', pin='1', old_net='/DQ2', new_net='/DQ0', group='G', kind='bits'),
        dict(ref='U2', pin='2', old_net='/DQ0', new_net='/DQ1', group='G', kind='bits'),
        dict(ref='U2', pin='3', old_net='/DQ3', new_net='/DQ2', group='G', kind='bits'),
        dict(ref='U2', pin='4', old_net='/DQ1', new_net='/DQ3', group='G', kind='bits'),
        dict(ref='U2', pin='5', old_net='/DIRECT', new_net='/OTHER', group='G', kind='bits'),
    ]
    with tempfile.TemporaryDirectory(prefix='gpuroute_sch_ba_') as tmp:
        sch_path = os.path.join(tmp, 'ddr.kicad_sch')
        with open(sch_path, 'w', encoding='utf-8') as f:
            f.write(sch)
        rep = ba.backannotate_files(swaps, [sch_path], in_place=True, backup=True, dry_run=False)
        assert rep['applied_count'] == 4, rep
        assert rep['manual_eco_count'] == 1 and rep['manual_eco'][0]['reason'] == 'direct_wired', rep
        assert os.path.exists(sch_path + '.bak')

        # Re-parse updated sheet and verify U2's 4 labels now match DQ0, DQ1, DQ2, DQ3 in order!
        with open(sch_path, encoding='utf-8') as f:
            updated = f.read()
        pin_locs, all_pin_pts, wire_adj, labels_at = ba._parse_sheet(updated)
        for pin_num, expected_lbl in (('1', 'DQ0'), ('2', 'DQ1'), ('3', 'DQ2'), ('4', 'DQ3')):
            _, atom, status = ba._find_pin_stub_label(pin_locs[('U2', pin_num)][0], 'U2', pin_num,
                                                      all_pin_pts, wire_adj, labels_at)
            assert status == 'ok' and atom.val == expected_lbl, (pin_num, status, atom.val if atom else None)

        # If kicad-cli is present, verify KiCad's own netlist exporter parses the edited sheet cleanly!
        if shutil.which('kicad-cli'):
            net_path = os.path.join(tmp, 'ddr.net')
            env = dict(os.environ, XDG_CONFIG_HOME=tmp)
            r = subprocess.run(['kicad-cli', 'sch', 'export', 'netlist', '--output', net_path, sch_path],
                               capture_output=True, text=True, env=env)
            assert r.returncode == 0, f'stdout={r.stdout}\nstderr={r.stderr}'
            net_txt = open(net_path, encoding='utf-8').read()
            net_flat = ' '.join(net_txt.split())
            # Every net DQ0..DQ3 must connect U1.k directly to U2.k!
            for idx, nm in enumerate(('DQ0', 'DQ1', 'DQ2', 'DQ3'), start=1):
                m = re.search(rf'\(net \(code "\d+"\) \(name "/?{nm}"\).*?\)\s*\)\s*(?=\(net |\)\s*\))', net_flat, re.S)
                assert m is not None, f'net {nm} missing from kicad-cli netlist:\n{net_txt}'
                blk = m.group(0)
                assert f'(ref "U1") (pin "{idx}")' in blk and f'(ref "U2") (pin "{idx}")' in blk, (nm, blk)
            print('KiCad .kicad_sch back-annotation + kicad-cli sch export netlist verification: PASS')
        else:
            print('KiCad .kicad_sch back-annotation (rotated/mirrored + manual ECO): PASS')


def test_kicad_pcb_roundtrip_with_pinswap():
    """End-to-end KiCad .kicad_pcb export -> route --pin-swap auto -> import_solution -> 0 DRC errors/unconnected."""
    try:
        import pcbnew
    except ImportError:
        print('SKIP test_kicad_pcb_roundtrip_with_pinswap (pcbnew not installed)')
        return
    FM = lambda v: int(round(v * 1e6))  # noqa: E731
    with tempfile.TemporaryDirectory(prefix='gpuroute_pcb_ps_') as tmp:
        pcb_path = os.path.join(tmp, 'ddr_swap.kicad_pcb')
        prob_path = os.path.join(tmp, 'problem.json')
        sol_path = os.path.join(tmp, 'solution.json')
        swaps_path = os.path.join(tmp, 'swaps.json')
        board = pcbnew.BOARD()
        board.SetCopperLayerCount(2)
        for a, b in (((0, 0), (36, 0)), ((36, 0), (36, 20)), ((36, 20), (0, 20)), ((0, 20), (0, 0))):
            seg = pcbnew.PCB_SHAPE(board)
            seg.SetShape(pcbnew.SHAPE_T_SEGMENT)
            seg.SetLayer(pcbnew.Edge_Cuts)
            seg.SetStart(pcbnew.VECTOR2I(FM(a[0]), FM(a[1])))
            seg.SetEnd(pcbnew.VECTOR2I(FM(b[0]), FM(b[1])))
            board.Add(seg)
        net_objs = {}
        for idx, nm in enumerate(('/DQ0', '/DQ1', '/DQ2', '/DQ3', '/GND'), start=1):
            ni = pcbnew.NETINFO_ITEM(board, nm, idx)
            board.Add(ni)
            net_objs[nm] = ni

        def add_ic(ref, x, pin_nets, extra_gnd=0):
            fp = pcbnew.FOOTPRINT(board)
            fp.SetReference(ref)
            fp.SetPosition(pcbnew.VECTOR2I(FM(x), FM(10.0)))
            for k, nm in enumerate(pin_nets):
                pad = pcbnew.PAD(fp)
                pad.SetNumber(str(k + 1))
                pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
                pad.SetShape(pcbnew.PAD_SHAPE_RECT)
                pad.SetSize(pcbnew.VECTOR2I(FM(0.6), FM(0.6)))
                py = 4.0 + k * 3.0
                from gpuroute.kicad import _compat
                _compat.set_pad_pos0(pad, pcbnew.VECTOR2I(0, FM(py - 10.0)))
                pad.SetPosition(pcbnew.VECTOR2I(FM(x), FM(py)))
                lset = pcbnew.LSET()
                lset.AddLayer(pcbnew.F_Cu)
                pad.SetLayerSet(lset)
                pad.SetNet(net_objs[nm])
                fp.Add(pad)
            for k in range(extra_gnd):
                pad = pcbnew.PAD(fp)
                pad.SetNumber(str(20 + k))
                pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
                pad.SetShape(pcbnew.PAD_SHAPE_RECT)
                pad.SetSize(pcbnew.VECTOR2I(FM(0.5), FM(0.5)))
                py = 4.0 + k * 2.5
                _compat.set_pad_pos0(pad, pcbnew.VECTOR2I(FM(-2.0), FM(py - 10.0)))
                pad.SetPosition(pcbnew.VECTOR2I(FM(x - 2.0), FM(py)))
                lset = pcbnew.LSET()
                lset.AddLayer(pcbnew.F_Cu)
                pad.SetLayerSet(lset)
                pad.SetNet(net_objs['/GND'])
                fp.Add(pad)
            board.Add(fp)

        add_ic('U1', 6.0, ['/DQ0', '/DQ1', '/DQ2', '/DQ3'], extra_gnd=4)
        add_ic('U2', 30.0, ['/DQ3', '/DQ1', '/DQ2', '/DQ0'], extra_gnd=0)
        pcbnew.SaveBoard(pcb_path, board)

        subprocess.run([sys.executable, os.path.join(REPO, 'kicad', 'export.py'), pcb_path, prob_path], check=True)
        subprocess.run([sys.executable, os.path.join(REPO, 'kicad', 'import_solution.py'),
                        pcb_path, '/dev/null', os.path.join(tmp, 'base'), '--empty'], check=True)
        subprocess.run([sys.executable, '-m', 'gpuroute.route', prob_path, sol_path,
                        '--backend', 'cpu', '--threads', '4', '--pitch', '0.1',
                        '--pin-swap', 'auto', '--swaps-out', swaps_path,
                        '--param', 'max_iter=40', '--param', 'polish=1', '--param', 'clean=1'], check=True)
        with open(swaps_path) as f:
            sw = json.load(f)
        assert sw['stats']['swaps_count'] >= 2 and sw['stats']['crossings_after'] == 0, sw
        with open(sol_path) as f:
            sol = json.load(f)
        assert len(sol['vias']) == 0, f'expected 0 vias on untangled single-layer DDR bus, got {len(sol["vias"])}'

        subprocess.run([sys.executable, os.path.join(REPO, 'kicad', 'import_solution.py'),
                        pcb_path, sol_path, os.path.join(tmp, 'routed')], check=True)
        diff_json = os.path.join(tmp, 'drc_diff.json')
        subprocess.run([sys.executable, os.path.join(REPO, 'kicad', 'drc_diff.py'),
                        os.path.join(tmp, 'base', 'drc.rpt'), os.path.join(tmp, 'routed', 'drc.rpt'),
                        '--json', diff_json], check=True)
        with open(diff_json) as f:
            dd = json.load(f)
        sm = dd['summary']
        assert sm['new_errors'] == 0 and sm['new_warnings'] == 0, dd
        assert sm['unconnected'] == 0, f'expected 0 unconnected after pad-net swap import: {dd}'
        print(f"KiCad .kicad_pcb pin-swap round-trip ({sw['stats']['swaps_count']} swaps, 0 vias, 0 DRC errors, 0 unconnected): PASS")


def test_vippo_concentric_via_sync():
    """Verify pre-placed VIPPO microvias inside swapped pads track their host pad's new net."""
    d = _make_ddr_x16_problem(scramble_bytes=False, scramble_bits=True)
    net_by_id = {n['id']: n['name'] for n in d['nets']}
    # Place a concentric VIPPO microvia inside every U2 DQ0..DQ7 pad, plus one nearby non-concentric GND via
    vias = []
    for p in d['pads']:
        if p['ref'] == 'U2' and net_by_id[p['net']].startswith('/DQ') and net_by_id[p['net']][3:].isdigit() and int(net_by_id[p['net']][3:]) < 8:
            vias.append(dict(
                net=p['net'], net_name=net_by_id[p['net']], pos=list(p['pos']),
                diameter=0.20, drill=0.10, span=['F.Cu', 'B.Cu'], locked=True,
            ))
    gnd_id = next(n['id'] for n in d['nets'] if n['name'] == '/GND')
    vias.append(dict(net=gnd_id, net_name='/GND', pos=[36.30, 4.0], diameter=0.20, drill=0.10, span=['F.Cu', 'B.Cu'], locked=True))
    d['vias'] = vias

    d_opt, man = pinswap.optimize_swaps(d, mode='auto', allow_byte_swap=False, log=lambda *a: None)
    assert man['stats']['swaps_count'] >= 4, man['stats']
    # Every concentric VIPPO via on U2 must now match the swapped pad at that exact coordinate!
    pad_net_at = {tuple(p['pos']): p['net'] for p in d_opt['pads'] if p['ref'] == 'U2'}
    for v in d_opt['vias'][:-1]:
        pt = tuple(v['pos'])
        assert v['net'] == pad_net_at[pt], f'VIPPO via at {pt} stayed on net {v["net"]} != pad net {pad_net_at[pt]}'
        assert v['net_name'] == net_by_id[pad_net_at[pt]]
    assert d_opt['vias'][-1]['net'] == gnd_id, 'unrelated GND via must remain untouched'

    # apply_swap_manifest must reproduce identical VIPPO via net assignments
    d_rep = pinswap.apply_swap_manifest(d, man)
    assert [v['net'] for v in d_rep['vias']] == [v['net'] for v in d_opt['vias']]
    print(f"VIPPO concentric via net-sync ({len(vias) - 1} microvias tracked through swap): PASS")


if __name__ == '__main__':
    test_ddr_bit_and_byte_swap_and_constraints()
    test_fpga_diffpair_and_bank_swap()
    test_vippo_concentric_via_sync()
    test_routing_ab_improvement()
    test_kicad_sch_backannotation()
    test_kicad_pcb_roundtrip_with_pinswap()
    print('test_pinswap: ALL PASS')
