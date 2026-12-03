#!/usr/bin/env python3
"""Regression tests for bugs uncovered during multi-board PCB stress testing:
  1. fanout.row_tiers staggers adjacent via-pins when a surface-escape pin sits between them
  2. placer.legalise lets high-frequency decoupling caps travel > max_move to their IC power pin
  3. physroute.expand_via_arrays produces 0 acute junctions, and signoff.check_current accepts via-array tie-bars
  4. render.render draws interior outline cutouts (holes) and renders 6+ layer inner copper (In3.Cu+)
  5. PolishCore multi-threaded CPU batch matches single-threaded output identically
"""
import copy
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, 'tools'))

import synth_boards as S
from gpuroute import fanout, physics, physroute, placecheck, placer, render, rules, signoff
from gpuroute.problem import Problem


def test_fanout_row_stagger_for_surface_pin():
    B = S.Board(30, 24)
    # 0.5 mm pitch QFN bottom row with pins 10 (/Q10) and 12 (/GND) needing vias and pin 11 (/Q11) staying on surface
    sigs = S.qfn(B, 'U2', 15, 12, 8, 0.5, 0.25, 0.8, 5.4, 3.6, gnd_pins=(4, 12, 20, 28), prefix='Q')
    # Place receivers so U2.10 crosses while U2.11 stays on F.Cu
    for k, nm in enumerate(sigs):
        B.pad('RX', k + 1, nm, 26.0, 2.0 + k * 0.72, 0.5, 0.5)
    d = B.problem()
    fo = fanout.Fanout(copy.deepcopy(d), rules.load('fanout'), 'jlc_std', log=lambda s: None)
    fo.run(['U2'])
    # Check that no two vias on the bottom row sit at the exact same y if they straddle a surface-only pin within 1.05 mm
    bot_vias = sorted([v for v in fo.vias if v['pos'][1] > 14.7], key=lambda v: v['pos'][0])
    for va, vb in zip(bot_vias, bot_vias[1:]):
        dx = abs(vb['pos'][0] - va['pos'][0])
        dy = abs(vb['pos'][1] - va['pos'][1])
        if 0.65 < dx < 1.05:
            assert dy >= 0.4, f'adjacent row vias {va["pos"]} and {vb["pos"]} failed to stagger (dy={dy:.3f})'
    print('fanout row_tiers stagger for surface-escape pin: PASS')


def test_placer_decap_beyond_max_move():
    B = S.Board(46, 30)
    S.qfn(B, 'U1', 14, 15, 4, 0.65, 0.30, 0.80, 4.4, 2.0, gnd_pins=(4, 8, 12, 16), prefix='P')
    for p in B.pads:
        if p['ref'] == 'U1' and p['num'] == '1':
            p['net'] = B.net('/+3V3')
    S.footprint(B, 'U1', 'Package_DFN_QFN:QFN-16-1EP_4x4mm', 14, 15, 5.4, 5.4, 'F')
    B.footprints[-1]['locked'] = True
    # Place 100nF decap C1 > 20 mm away (exceeding default max_move = 12 mm!)
    S.chip(B, 'C1', '0402', 39.0, 15.0, '/+3V3', '/GND', side='F', value='100nF')
    d = B.problem()
    pl = placer.Placer(copy.deepcopy(d), {'board': {'double_sided': False, 'rails': True}},
                       backend='cpu', log=lambda s: None)
    pl.run()
    R = signoff.Report()
    placecheck.check_placement(pl.d, R, {'board': {'double_sided': False, 'rails': True}}, log=lambda s: None)
    decap_rows = [r for r in R.rows if 'decap: cap distance' in r['check']]
    assert decap_rows and decap_rows[0]['status'] != 'FAIL', decap_rows
    print(f'placer high-frequency decap beyond max_move ({decap_rows[0]["status"]}): PASS')


def test_physroute_via_array_orthogonal_and_signoff():
    import sol_stats
    B = S.Board(24, 16)
    B.pad('J1', 1, '/PWR', 4.0, 8.0, 2.0, 2.0, layer='F.Cu')
    B.pad('J2', 1, '/PWR', 20.0, 8.0, 2.0, 2.0, layer='B.Cu')
    d = B.problem()
    d['physics'] = physics.merge(d, {'nets': {'/PWR': {'kind': 'power', 'current_a': 3.0, 'voltage_v': 5.0}}})
    physics.prepare(d)
    sol = {
        'format': 'gpuroute-solution', 'version': 1,
        'tracks': [
            {'net_name': '/PWR', 'layer': 'F.Cu', 'a': [4.0, 8.0], 'b': [12.0, 8.0], 'width': 1.8},
            {'net_name': '/PWR', 'layer': 'B.Cu', 'a': [12.0, 8.0], 'b': [20.0, 8.0], 'width': 1.8},
        ],
        'vias': [{'net_name': '/PWR', 'pos': [12.0, 8.0], 'diameter': 1.2, 'drill': 0.3, 'span': ['F.Cu', 'B.Cu']}],
        'unrouted': [], 'conflicts': {}, 'stats': {},
    }
    res = physroute.expand_via_arrays(d, sol, log=lambda s: None)
    assert res['expanded'] == 1 and len(sol['vias']) == 4, res
    st = sol_stats.stats(sol)
    assert st['acute_junctions'] == 0, f'expected 0 acute junctions, got {st["acute_junctions"]}'
    # Strip physics tags (simulating KiCad round-trip) and verify signoff does not fail trace width on array tie-bars
    sol_notags = copy.deepcopy(sol)
    for t in sol_notags['tracks']:
        t.pop('physics', None)
    _, rep, _ = signoff.run(d, sol_notags, ('current',), backend='cpu', log=lambda s: None)
    w_rows = [r for r in rep.rows if r['check'].startswith('trace width vs current') and r['scope'] == '/PWR']
    assert w_rows and w_rows[0]['status'] == 'PASS', w_rows
    print('physroute expand_via_arrays (0 acute junctions + signoff tie-bar PASS): PASS')


def test_render_cutouts_and_6layer():
    B = S.Board(24, 24)
    B.pad('J1', 1, '/S1', 4.0, 12.0, 1.0, 1.0)
    B.pad('J2', 1, '/S1', 20.0, 12.0, 1.0, 1.0)
    d = B.problem()
    d['outline'][0]['holes'] = [S.rect(9.0, 9.0, 15.0, 15.0)]
    d['layers'] = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='In1.Cu', id=1, type='plane', routable=False),
        dict(name='In2.Cu', id=2, type='signal', routable=True),
        dict(name='In3.Cu', id=3, type='signal', routable=True),
        dict(name='In4.Cu', id=4, type='plane', routable=False),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    d['zones'] = []
    sol = {
        'tracks': [{'net_name': '/S1', 'layer': 'In3.Cu', 'a': [4.0, 5.0], 'b': [20.0, 5.0], 'width': 0.4}],
        'vias': [],
    }
    img, grid = render.render(Problem(d), sol, ppm=10)
    # Interior cutout edge at (9.0, 12.0) must be yellow (230, 230, 0)
    i, j = grid.ij(9.0, 12.0)
    assert tuple(img[j, i].tolist()) == (230, 230, 0), f'cutout hole edge not drawn: {img[j, i]}'
    # In3.Cu track at (12.0, 5.0) must NOT be background (20, 20, 20)
    ti, tj = grid.ij(12.0, 5.0)
    assert tuple(img[tj, ti].tolist()) != (20, 20, 20), f'In3.Cu track was not rendered: {img[tj, ti]}'
    print('render interior cutout holes + 6-layer In3.Cu: PASS')


def test_export_copper_text_and_empty_power_layer():
    """Regression: KiCad 7 PCB_TEXT on copper layers must export without TypeError, and an LT_POWER layer
    with zero copper zones must stay routable=True instead of being silently disabled."""
    try:
        import pcbnew
    except ImportError:
        print('SKIP export copper text + empty power layer (pcbnew not installed)')
        return
    import json, shutil, subprocess, tempfile
    tmp = tempfile.mkdtemp(prefix='gpuroute_exp_reg_')
    try:
        FM = lambda v: int(round(v * 1e6))
        board = pcbnew.BOARD()
        board.SetCopperLayerCount(2)
        # Mark B.Cu as LT_POWER with ZERO zones (as seen in legacy KiCad 5 PCBench boards)
        board.SetLayerType(pcbnew.B_Cu, pcbnew.LT_POWER)
        pts = [(0, 0), (20, 0), (20, 15), (0, 15)]
        for a, b in zip(pts, pts[1:] + pts[:1]):
            seg = pcbnew.PCB_SHAPE(board)
            seg.SetShape(pcbnew.SHAPE_T_SEGMENT)
            seg.SetLayer(pcbnew.Edge_Cuts)
            seg.SetStart(pcbnew.VECTOR2I(FM(a[0]), FM(a[1])))
            seg.SetEnd(pcbnew.VECTOR2I(FM(b[0]), FM(b[1])))
            seg.SetWidth(FM(0.1))
            board.Add(seg)
        # Visible copper PCB_TEXT on F.Cu
        txt = pcbnew.PCB_TEXT(board)
        txt.SetLayer(pcbnew.F_Cu)
        txt.SetText('REV1')
        txt.SetPosition(pcbnew.VECTOR2I(FM(10.0), FM(7.5)))
        board.Add(txt)
        pcb_p = os.path.join(tmp, 't.kicad_pcb')
        prob_p = os.path.join(tmp, 'problem.json')
        pcbnew.SaveBoard(pcb_p, board)
        subprocess.run([sys.executable, os.path.join(os.path.dirname(HERE), 'kicad', 'export.py'), pcb_p, prob_p], check=True)
        d = json.load(open(prob_p))
        by_name = {L['name']: L for L in d['layers']}
        assert by_name['B.Cu']['routable'] is True, f"empty LT_POWER B.Cu should be routable: {d['layers']}"
        assert any(g['layer'] == 'F.Cu' for g in d['graphics']), f"copper PCB_TEXT missing from graphics: {d['graphics']}"
        print('export copper PCB_TEXT + empty LT_POWER layer routable: PASS')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_neck_down_avoidance_pth_center_and_even_bus_spacing():
    """Regression for routing aesthetics:
    1) Wide trace beside an obstacle with open space on the opposite side avoids gratuitous neck-down (0 necked_mm).
    2) Off-grid (2.54 mm imperial pitch) round & oval PTH pads snap cleanly to pad center (off_center_pth == 0).
    3) Parallel pad-terminated traces spread evenly across the shared corridor with bus_space=1 default."""
    import tools.sol_stats as ss
    from gpuroute import Model, Params, Router
    from gpuroute.core import CpuCore

    B = S.Board(36, 26)

    def add_pth(ref, num, net, x, y, w, h, drill=0.8, shape='circle'):
        B.pad(ref, num, net, x, y, w, h, shape=shape, layer='F.Cu', kind='pth')
        p = B.pads[-1]
        p['layers'] = ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu']
        p['plated'] = True
        p['hole'] = dict(pts=[[round(x, 6), round(y, 6)]], r=round(drill / 2.0, 6))

    # 1. Wide power net (/PWR, width=0.8 mm, min_track=0.2 mm) with an obstacle pad grazing its straight line
    #    and plenty of open space below it -> must detour cleanly at full 0.8 mm width (0 necked_mm).
    add_pth('J1', 1, '/PWR', 4.0, 5.08, 1.6, 1.6, drill=0.9, shape='circle')
    add_pth('J2', 1, '/PWR', 32.0, 5.08, 1.6, 1.6, drill=0.9, shape='circle')
    # Obstacle pad sitting just above y=5.08 at x=18 (forces either neck-down or clean full-width detour below)
    add_pth('OBS', 1, '/OBS', 18.0, 3.6, 1.6, 1.6, drill=0.9, shape='circle')
    B.pad('OBS', 2, '/OBS', 18.0, 1.6, 1.0, 1.0, kind='smd')

    # 2. Four parallel signal nets connecting off-grid 2.54 mm imperial oval PTH headers vertically
    #    (unevenly spaced pairs within corridor gap <= 3.0 mm to exercise end-piece even spacing + PTH center snap).
    xs = (8.0, 9.0, 11.6, 12.6)
    for k, x in enumerate(xs):
        nm = f'/BUS{k}'
        add_pth('H_TOP', k + 1, nm, x, 10.16, 1.0, 1.6, drill=0.6, shape='roundrect')
        add_pth('H_BOT', k + 1, nm, x, 22.86, 1.0, 1.6, drill=0.6, shape='roundrect')

    d = B.problem()
    d['rules']['min_track_width'] = 0.2
    for n in d['nets']:
        if n['name'] == '/PWR':
            n['track_width'] = 0.8
    P = Problem(d)
    M = Model(P, pitch=0.05)
    R = Router(M, CpuCore(4), Params(max_iter=80, polish=1, polish_passes=2, clean=1, pref='h,v'))
    assert R.run(), 'routing failed'
    sol = R.solution()
    assert not sol['unrouted'] and not sol['conflicts']
    st = ss.stats(sol, pads=ss.PadIndex(P), prob=P)
    assert st['necked_mm'] == 0.0, f'unexpected gratuitous neck-down: {st}'
    assert st['off_center_pth'] == 0, f'expected all PTH pads centered: {st}'
    assert st['pth_connected'] >= 10, f'expected >=10 connected PTH pads: {st}'
    assert sol['stats'].get('bus_spaced', 0) >= 1, f'expected pad-terminated bus spaced: {sol["stats"]}'
    print(f'neck-down avoidance + PTH center snap + default bus_space '
          f'(necked_mm={st["necked_mm"]}, off_center_pth={st["off_center_pth"]}/{st["pth_connected"]}, '
          f'bus_spaced={sol["stats"].get("bus_spaced")}): PASS')


def test_pth_as_via_full_width_first_and_smd_jumper_centering():
    """Regression for Round-2 aesthetics:
    1) Same-net PTH pad barrel acts as a 0-cost layer-transition portal (pth_as_via=1 -> 0 extra vias).
    2) no_neck_first=1 routes a wide trace full-width around a tight 2-pin gap instead of necking down (0 necked_mm).
    3) center_smd_jumpers centers a short direct jumper between two adjacent oblong SMD pads onto their midpoint row."""
    import tools.sol_stats as ss
    from gpuroute import Model, Params, Router
    from gpuroute.core import CpuCore

    assert Params.via_head == 1 and Params.pth_as_via == 1 and Params.no_neck_first == 1
    assert Params.neck_down == 0 and Params.bexit < Params.b45

    B = S.Board(40, 30)

    def add_pth(ref, num, net, x, y, w=1.6, h=1.6, drill=0.9):
        B.pad(ref, num, net, x, y, w, h, shape='circle', layer='F.Cu', kind='pth')
        p = B.pads[-1]
        p['layers'] = ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu']
        p['plated'] = True
        p['hole'] = dict(pts=[[round(x, 6), round(y, 6)]], r=round(drill / 2.0, 6))

    # 1. PTH-as-via portal: /PORT has 3 PTH pads; an F.Cu blocker crosses between P1 and P2, and a B.Cu blocker
    #    crosses between P2 and P3. Using P2's PTH barrel as the layer transition yields 0 vias!
    add_pth('P1', 1, '/PORT', 4.0, 6.0)
    add_pth('P2', 1, '/PORT', 14.0, 6.0)
    add_pth('P3', 1, '/PORT', 24.0, 6.0)
    B.pad('BF', 1, '/BLK_F', 9.0, 3.0, 1.0, 1.0, layer='F.Cu', kind='smd')
    B.pad('BF', 2, '/BLK_F', 9.0, 9.0, 1.0, 1.0, layer='F.Cu', kind='smd')
    B.pad('BB', 1, '/BLK_B', 19.0, 3.0, 1.0, 1.0, layer='B.Cu', kind='smd')
    B.pad('BB', 2, '/BLK_B', 19.0, 9.0, 1.0, 1.0, layer='B.Cu', kind='smd')

    # 2. Full-width-first: /WIDE (0.8 mm track, 0.2 mm neck) connects x=4..32 at y=16.0 across a vertical 4-pin
    #    column (pitch 2.54 mm, 1.6 mm pads -> 0.94 mm gap fits 0.2 mm neck but NOT 0.8 mm + 2*0.2 mm clearance).
    #    no_neck_first=1 must route cleanly around the column at full 0.8 mm width (0 necked_mm).
    add_pth('W1', 1, '/WIDE', 4.0, 16.0)
    add_pth('W2', 1, '/WIDE', 32.0, 16.0)
    for k in range(4):
        yk = 12.19 + k * 2.54
        add_pth('COL', k + 1, f'/COL{k}', 18.0, yk, w=1.6, h=1.6, drill=0.9)
        B.pad('COLB', k + 1, f'/COL{k}', 21.0, yk, 0.8, 0.8, layer='F.Cu', kind='smd')

    # 3. Adjacent oblong vertical SMD pads on /JMP -> horizontal jumper must be centered near y=25.0 (within 0.1 mm).
    B.pad('J', 1, '/JMP', 8.0, 25.0, 1.0, 3.2, layer='F.Cu', kind='smd')
    B.pad('J', 2, '/JMP', 10.2, 25.0, 1.0, 3.2, layer='F.Cu', kind='smd')
    B.pad('J', 3, '/JMP', 14.0, 23.8, 0.8, 0.8, layer='F.Cu', kind='smd')

    d = B.problem()
    d['rules']['min_track_width'] = 0.2
    for n in d['nets']:
        if n['name'] == '/WIDE':
            n['track_width'] = 0.8
    P = Problem(d)
    M = Model(P, pitch=0.05)
    R = Router(M, CpuCore(4), Params(max_iter=80, polish=1, polish_passes=2, clean=1, pref='h,v', wrong_way=1.25))
    assert R.run(), 'routing failed'
    sol = R.solution()
    assert not sol['unrouted'] and not sol['conflicts']
    port_vias = [v for v in sol['vias'] if v['net_name'] == '/PORT']
    assert len(port_vias) == 0, f'expected /PORT to switch layers through PTH barrel with 0 vias, got {port_vias}'
    st = ss.stats(sol, pads=ss.PadIndex(P), prob=P)
    assert st['necked_mm'] == 0.0, f'expected 0 necked_mm with no_neck_first=1, got {st}'
    jmp_segs = [t for t in sol['tracks'] if t['net_name'] == '/JMP' and abs(t['a'][1] - t['b'][1]) < 1e-4
                and min(t['a'][0], t['b'][0]) <= 8.6 and max(t['a'][0], t['b'][0]) >= 9.6]
    assert jmp_segs, f'missing /JMP horizontal jumper: {[t for t in sol["tracks"] if t["net_name"] == "/JMP"]}'
    assert all(abs(t['a'][1] - 25.0) <= 0.11 for t in jmp_segs), f'expected /JMP jumper centered at y=25.0, got {jmp_segs}'
    print(f'PTH-as-via (port_vias=0) + no_neck_first (necked_mm=0.0) + SMD jumper centering (y={jmp_segs[0]["a"][1]:.2f}): PASS')


if __name__ == '__main__':
    test_fanout_row_stagger_for_surface_pin()
    test_placer_decap_beyond_max_move()
    test_physroute_via_array_orthogonal_and_signoff()
    test_render_cutouts_and_6layer()
    test_export_copper_text_and_empty_power_layer()
    test_neck_down_avoidance_pth_center_and_even_bus_spacing()
    test_pth_as_via_full_width_first_and_smd_jumper_centering()
    print('test_pcb_regressions: PASS')
