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


def test_no_unnecessary_staircases_and_vippo_conflict_symmetry():
    """Regression for unnecessary staircases, isolated via-in-pad conflict false positives, and track-vs-via
    hole_clearance stamping symmetry:
    1) A 0.70 mm net landing a 0.35/0.20 mm VIPPO via directly on a B.Cu pad beside a 0.22 mm neighbor trace
       must NOT trigger a phantom single-cell track conflict in Router.conflicts() (which previously skipped polish/clean).
    2) With hole_clearance = 0.25 mm (> via_diam/2 - drill/2 + clearance), polish must have 0 conflict rejections
       (gr_stamp_hdi stamps via->track and track->via with identical hole_clearance).
    3) Two long parallel traces crossing wide-open F.Cu space with a lateral offset must NOT form unnecessary
       multi-jog staircases (every open-space trace <= 3 segments, 0 alternating >=4-piece staircases), both in
       polished mode (polish=1, clean=1) and draft mode (polish=0, clean=1)."""
    import math
    from collections import defaultdict
    from gpuroute import Model, Params, Router
    from gpuroute.core import CpuCore

    def count_stair_chains(sol, layer):
        by_n = defaultdict(list)
        for t in sol['tracks']:
            if t['layer'] == layer:
                by_n[t['net_name']].append(t)
        total = 0
        for nn, segs in by_n.items():
            adj = defaultdict(list)
            for idx, s in enumerate(segs):
                a = (round(s['a'][0], 4), round(s['a'][1], 4))
                b = (round(s['b'][0], 4), round(s['b'][1], 4))
                adj[a].append((idx, b))
                adj[b].append((idx, a))
            used = set()
            for p in [q for q, nb in adj.items() if len(nb) != 2] + list(adj.keys()):
                for idx, nxt in adj[p]:
                    if idx in used:
                        continue
                    used.add(idx)
                    pts = [p, nxt]
                    w = segs[idx]['width']
                    cur = nxt
                    while len(adj[cur]) == 2:
                        adv = False
                        for nidx, nn_pt in adj[cur]:
                            if nidx not in used and abs(segs[nidx]['width'] - w) < 1e-4:
                                used.add(nidx)
                                pts.append(nn_pt)
                                cur = nn_pt
                                adv = True
                                break
                        if not adv:
                            break
                    angs = [round(math.degrees(math.atan2(pts[i + 1][1] - pts[i][1],
                                                          pts[i + 1][0] - pts[i][0])) % 180.0, 1)
                            for i in range(len(pts) - 1)]
                    for q in range(len(angs) - 3):
                        if angs[q] != angs[q + 1] and angs[q] == angs[q + 2] and angs[q + 1] == angs[q + 3]:
                            total += 1
                            break
        return total

    B = S.Board(30, 36)
    # Two long vertical open-space traces on F.Cu with a small horizontal offset (prime staircase bait)
    B.pad('T1', 1, '/SIG_A', 10.0, 4.0, 0.5, 0.8, layer='F.Cu', kind='smd')
    B.pad('T1', 2, '/SIG_A', 11.4, 30.0, 0.5, 0.8, layer='F.Cu', kind='smd')
    B.pad('T2', 1, '/SIG_B', 11.0, 4.0, 0.5, 0.8, layer='F.Cu', kind='smd')
    B.pad('T2', 2, '/SIG_B', 12.4, 30.0, 0.5, 0.8, layer='F.Cu', kind='smd')

    # Wide 0.70 mm net with a small B.Cu pad needing VIPPO via from F.Cu right beside a 0.22 mm B.Cu neighbor trace
    B.pad('PWR', 1, '/WIDE_VIP', 22.0, 8.0, 1.5, 1.5, layer='F.Cu', kind='smd')
    B.pad('PWR', 2, '/WIDE_VIP', 22.0, 18.0, 0.45, 0.85, layer='B.Cu', kind='smd')
    B.pad('NB', 1, '/NB_B', 22.75, 14.0, 0.5, 0.5, layer='B.Cu', kind='smd')
    B.pad('NB', 2, '/NB_B', 22.75, 22.0, 0.5, 0.5, layer='B.Cu', kind='smd')
    # A trace crossing near a via on F.Cu/B.Cu to exercise hole_clearance stamping symmetry
    B.pad('CR', 1, '/CROSS', 18.0, 18.0, 0.6, 0.6, layer='F.Cu', kind='smd')
    B.pad('CR', 2, '/CROSS', 26.0, 18.0, 0.6, 0.6, layer='B.Cu', kind='smd')

    d = B.problem()
    d['rules']['clearance'] = 0.13
    d['rules']['min_track_width'] = 0.13
    d['rules']['hole_clearance'] = 0.25
    d['rules']['hole_to_hole'] = 0.25
    d['rules']['via_pad_gap'] = 0.0
    d['via_types'] = [
        {'name': 'through', 'kind': 'through', 'span': ['F.Cu', 'B.Cu'],
         'diameter': None, 'drill': None, 'cost': 1.0, 'allow_in_pad': True, 'allow_stacked': False},
    ]
    for n in d['nets']:
        n['via_diameter'] = 0.35
        n['via_drill'] = 0.20
        if n['name'] == '/WIDE_VIP':
            n['track_width'] = 0.70
        elif n['name'] in ('/NB_B', '/CROSS'):
            n['track_width'] = 0.22
        else:
            n['track_width'] = 0.15

    # (a) Full polished route (polish=1, clean=1)
    P = Problem(d)
    M = Model(P, pitch=0.05)
    R = Router(M, CpuCore(4), Params(
        max_iter=60, pref='h,v', wrong_way=1.3, diag_cost=1.6, via_cost=0.6,
        b45=0.8, b90=2.0, bexit=0.8, polish=1, polish_passes=2, clean=1, bus_space=1,
    ))
    assert R.run(), f'VIPPO + staircase regression routing failed: {R.final_conflicts}'
    sol = R.solution()
    assert not sol['unrouted'] and not sol['conflicts'], f'unexpected conflicts/unrouted: {sol["conflicts"]}'
    pol_rej = sol['stats'].get('polish_reject_conflict', 0)
    assert pol_rej == 0, f'expected 0 polish_reject_conflict with symmetric hole_clearance, got {pol_rej}'
    f_stairs = count_stair_chains(sol, 'F.Cu')
    b_stairs = count_stair_chains(sol, 'B.Cu')
    assert f_stairs == 0 and b_stairs == 0, f'unexpected staircases in polished route: F.Cu={f_stairs}, B.Cu={b_stairs}'

    # (b) Draft mode (polish=0, clean=1) must still invoke clean() with stair_mm enabled by default
    p_draft = Params(
        max_iter=60, pref='h,v', wrong_way=1.3, diag_cost=1.6, via_cost=0.6,
        polish=0, clean=1,
    )
    assert p_draft.stair_mm > 0, f'expected Params.stair_mm > 0 by default, got {p_draft.stair_mm}'
    M2 = Model(P, pitch=0.05)
    R2 = Router(M2, CpuCore(4), p_draft)
    assert R2.run(), f'draft mode routing failed: {R2.final_conflicts}'
    sol2 = R2.solution()
    assert not sol2['unrouted'] and not sol2['conflicts']
    f_stairs2 = count_stair_chains(sol2, 'F.Cu')
    assert f_stairs2 == 0, f'unexpected staircases on F.Cu in polish=0,clean=1 mode: {f_stairs2}'

    # (c) Inject a real 9-piece open-space staircase on /SIG_A and confirm default Params(polish=0, clean=1)
    #     actually fires destair() (ns_ > 0) and collapses it to <= 2 segments with 0 conflicts.
    from gpuroute.optimize import clean as _opt_clean
    sig_a = next(nid for nid, n in P.nets.items() if n['name'] == '/SIG_A')
    old_p = R2.routes[sig_a][0]
    s0 = int(old_p[0] // R2.N)
    c0, c1 = int(old_p[0] % R2.N), int(old_p[-1] % R2.N)
    nx = M2.grid.nx
    x0, y0, x1, y1 = c0 % nx, c0 // nx, c1 % nx, c1 // nx
    dx, dy = x1 - x0, y1 - y0
    sx = 1 if dx > 0 else -1
    sy = 1 if dy > 0 else -1
    adx, ady = abs(dx), abs(dy)
    assert adx >= 4 and ady > adx
    # Build 9-piece staircase: 5 vertical legs interleaved with 4 diagonal jogs summing to adx
    jogs = [adx // 4] * 3 + [adx - 3 * (adx // 4)]
    rem_y = ady - adx
    vlegs = [rem_y // 5] * 4 + [rem_y - 4 * (rem_y // 5)]
    cx, cy = x0, y0
    stair_path = [s0 * R2.N + cy * nx + cx]
    for k in range(4):
        for _ in range(vlegs[k]):
            cy += sy
            stair_path.append(s0 * R2.N + cy * nx + cx)
        for _ in range(jogs[k]):
            cx += sx
            cy += sy
            stair_path.append(s0 * R2.N + cy * nx + cx)
    for _ in range(vlegs[4]):
        cy += sy
        stair_path.append(s0 * R2.N + cy * nx + cx)
    assert (cx, cy) == (x1, y1)
    R2.stamp(sig_a, -1)
    R2.routes[sig_a] = [np.array(stair_path, np.int64)]
    R2.stamp(sig_a, +1)
    assert count_stair_chains(R2.solution(), 'F.Cu') >= 1
    _, _, ns_ = _opt_clean(R2, M2.route_nets, p_draft.jog_mm, p_draft.chamfer_mm, p_draft.stair_mm)
    sol3 = R2.solution()
    assert ns_ > 0, f'expected destair() to fire with default stair_mm={p_draft.stair_mm}, got ns_={ns_}'
    assert not sol3['conflicts'], f'unexpected conflicts after destair: {sol3["conflicts"]}'
    assert count_stair_chains(sol3, 'F.Cu') == 0, 'injected 9-piece staircase was not collapsed'
    sig_a_segs = [t for t in sol3['tracks'] if t['net_name'] == '/SIG_A']
    assert len(sig_a_segs) <= 2, f'expected <= 2 segments on open-space /SIG_A after destair, got {len(sig_a_segs)}'
    print(f'no-staircases + VIPPO conflict & hole_clearance symmetry '
          f'(polish_rej={pol_rej}, stairs_pol={f_stairs}/{b_stairs}, stairs_draft={f_stairs2}, destair={ns_}): PASS')


if __name__ == '__main__':
    test_fanout_row_stagger_for_surface_pin()
    test_placer_decap_beyond_max_move()
    test_physroute_via_array_orthogonal_and_signoff()
    test_render_cutouts_and_6layer()
    test_export_copper_text_and_empty_power_layer()
    test_neck_down_avoidance_pth_center_and_even_bus_spacing()
    test_pth_as_via_full_width_first_and_smd_jumper_centering()
    test_no_unnecessary_staircases_and_vippo_conflict_symmetry()
    print('test_pcb_regressions: PASS')
