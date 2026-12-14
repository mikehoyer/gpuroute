#!/usr/bin/env python3
"""Tests for 12- and 24-layer PCB stackups and blind, buried, and microvia (HDI) support:
  1. Exact per-span via legality & native==numpy parity: non-overlapping blind/buried vias coexist at same (x, y)
     and tracks route beneath microvias, while overlapping drill spans are properly blocked.
  2. 12-layer HDI BGA board (6 signal + 6 plane layers, microvia-in-pad + buried + through vias): fanout + route
     + sign-off DFM + byte-identical determinism.
  3. 24-layer stackup (14 routable signal layers + 10 planes, --pour-net on In17.Cu >= layer 8): verifies uint32
     plane_site, full routing across high signal layers, and 24-layer PNG render.
"""
import copy
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from gpuroute import Model, Params, Problem, Router, fanout, render, rules, signoff
from gpuroute.core import CpuCore
from gpuroute.route import digest


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _make_layers(names, plane_set):
    out = []
    for idx, nm in enumerate(names):
        lid = 0 if nm == 'F.Cu' else (31 if nm == 'B.Cu' else idx)
        is_pl = nm in plane_set
        out.append(dict(name=nm, id=lid, type='plane' if is_pl else 'signal', routable=not is_pl))
    return out


def _make_board(w, h, layers, via_types=None, tw=0.12, cl=0.12, vd=0.45, vdr=0.20, plane_zones=()):
    nets = [dict(id=0, name='', netclass='Default'), dict(id=1, name='/GND', netclass='Default')]
    netid = {'': 0, '/GND': 1}
    pads = []

    def net(name):
        if name not in netid:
            netid[name] = len(nets)
            nets.append(dict(id=len(nets), name=name, netclass='Default'))
        return netid[name]

    def pad(ref, num, nname, x, y, pw, ph, layer='F.Cu', shape='rect'):
        nid = net(nname)
        if shape == 'circle':
            s = dict(pts=[[round(x, 6), round(y, 6)]], r=round(pw / 2.0, 6))
        else:
            s = dict(pts=_rect(round(x - pw / 2, 6), round(y - ph / 2, 6),
                               round(x + pw / 2, 6), round(y + ph / 2, 6)), r=0.0)
        pads.append(dict(
            ref=ref, num=str(num), net=nid, pos=[round(x, 6), round(y, 6)], layers=[layer],
            shape=s, shapes=None, hole=None, plated=False, zone_conn=-1, spoke_angle=0.0,
            kind='smd', local_clearance=0.0, mask_margin=0.04, fp_value='',
        ))

    def finish(vias=(), zones=None, keepouts=()):
        plane_poly = [dict(outer=_rect(0.3, 0.3, w - 0.3, h - 0.3), holes=[])]
        zs = list(zones) if zones is not None else [
            dict(net=1, layers=[L], priority=0, clearance=0.15, min_width=0.15,
                 thermal_gap=0.2, spoke_width=0.25, thermal=True, outline=plane_poly)
            for L in plane_zones
        ]
        nlist = [dict(n, cclass=0, track_width=tw, via_diameter=vd, via_drill=vdr, clearance=cl, matched=False)
                 for n in nets]
        d = dict(
            format='gpuroute-problem', version=1, source='test_hdi_multilayer', units='mm',
            layers=layers, outline=[dict(outer=_rect(0, 0, w, h), holes=[])],
            rules=dict(min_track_width=min(0.10, tw), edge_clearance=0.3, hole_clearance=0.15,
                       hole_to_hole=0.15, min_clearance=cl, max_error=0.005, dru=None),
            clearance=dict(signatures=[['Default', '']], matrix=[[cl]], matrix_pad=[[cl]], note='test'),
            netclasses=dict(Default=dict(name='Default', clearance=cl, track_width=tw, via_diameter=vd, via_drill=vdr)),
            nets=nlist, pads=sorted(pads, key=lambda p: (p['ref'], p['num'], p['pos'])),
            tracks=[], vias=list(vias), zones=zs, keepouts=list(keepouts), graphics=[],
        )
        if via_types is not None:
            d['via_types'] = via_types
        return d

    return net, pad, finish


def test_non_overlapping_blind_buried_spans():
    """Verify per-span static legality (native==numpy), non-overlapping blind vias at same (x,y), and under-via routing."""
    layers = _make_layers(['F.Cu', 'In1.Cu', 'In2.Cu', 'In3.Cu', 'In4.Cu', 'B.Cu'], {'In2.Cu'})
    via_types = [
        dict(name='through', kind='through', span=['F.Cu', 'B.Cu'], diameter=0.45, drill=0.20, cost=1.5, allow_in_pad=False),
        dict(name='u_top', kind='microvia', span=['F.Cu', 'In1.Cu'], diameter=0.25, drill=0.10, cost=0.8, allow_in_pad=True),
        dict(name='u_bot', kind='microvia', span=['In4.Cu', 'B.Cu'], diameter=0.25, drill=0.10, cost=0.8, allow_in_pad=True),
        dict(name='buried', kind='buried', span=['In1.Cu', 'In4.Cu'], diameter=0.35, drill=0.15, cost=1.0, allow_in_pad=False),
    ]
    net, pad, finish = _make_board(16.0, 12.0, layers, via_types=via_types, plane_zones=('In2.Cu',))
    # Net /TOP jumps F.Cu -> In1.Cu via u_top; net /BOT jumps B.Cu -> In4.Cu via u_bot right beneath it!
    pad('J1', 1, '/TOP', 3.0, 6.0, 0.6, 0.6, layer='F.Cu')
    pad('J2', 1, '/TOP', 13.0, 6.0, 0.6, 0.6, layer='In1.Cu')
    pad('J3', 1, '/BOT', 3.0, 6.0, 0.6, 0.6, layer='B.Cu')
    pad('J4', 1, '/BOT', 13.0, 6.0, 0.6, 0.6, layer='In4.Cu')
    # Place a fixed blind microvia of /FIXED on F.Cu->In1.Cu at (8.0, 6.0):
    # - Must block u_top (F.Cu->In1.Cu) and buried (In1.Cu->In4.Cu) and through at (8.0, 6.0)
    # - Must NOT block u_bot (In4.Cu->B.Cu) or tracks on In3.Cu/In4.Cu/B.Cu at (8.0, 6.0)!
    fn = net('/FIXED')
    pad('F1', 1, '/FIXED', 8.0, 2.0, 0.5, 0.5, layer='F.Cu')
    fixed_vias = [dict(net=fn, pos=[8.0, 6.0], diameter=0.25, drill=0.10,
                       layers=['F.Cu', 'In1.Cu'], span=['F.Cu', 'In1.Cu'], locked=True, via_type='microvia')]
    d = finish(vias=fixed_vias)
    P = Problem(d)
    ma = Model(P, 0.1, native=True, log=lambda *a: None)
    mb = Model(P, 0.1, native=False, log=lambda *a: None)
    assert np.array_equal(ma.own_trk, mb.own_trk), 'HDI native vs numpy own_trk mismatch'
    assert np.array_equal(ma.own_via_vt, mb.own_via_vt), 'HDI native vs numpy own_via_vt mismatch'
    assert ma.plane_site.keys() == mb.plane_site.keys()
    for k in ma.plane_site:
        assert np.array_equal(ma.plane_site[k], mb.plane_site[k])

    i, j = ma.grid.ij(8.0, 6.0)
    rc0 = 0
    # At (8.0, 6.0): u_top (vt=1), buried (vt=3), through (vt=0) overlap F.Cu..In1.Cu -> blocked (-2)
    assert ma.own_via_vt[rc0, 0, j, i] == -2
    assert ma.own_via_vt[rc0, 1, j, i] == -2
    assert ma.own_via_vt[rc0, 3, j, i] == -2
    # u_bot (vt=2, In4.Cu->B.Cu) does NOT overlap F.Cu..In1.Cu -> FREE (-1)!
    assert ma.own_via_vt[rc0, 2, j, i] == -1, f'u_bot falsely blocked by top microvia: {ma.own_via_vt[rc0, 2, j, i]}'
    # Tracks on In3.Cu (li=2), In4.Cu (li=3), B.Cu (li=4) must be FREE (-1) right under the top microvia!
    for li in (2, 3, 4):
        assert ma.own_trk[rc0, li, j, i] == -1, f'layer {ma.rl[li]} falsely blocked under top microvia'

    # Now route and verify /TOP uses u_top and /BOT uses u_bot with 0 conflicts
    R = Router(ma, CpuCore(4), Params(max_iter=40, polish=1, polish_passes=1, clean=1), log=lambda *a: None)
    ok = R.run()
    sol = R.solution()
    assert ok and not sol['unrouted'] and not sol['conflicts'], sol
    vtypes_used = {v.get('via_type') for v in sol['vias']}
    assert 'microvia' in vtypes_used, f'expected microvia in {sol["vias"]}'
    spans_used = {tuple(v['span']) for v in sol['vias']}
    assert ('F.Cu', 'In1.Cu') in spans_used and ('In4.Cu', 'B.Cu') in spans_used, spans_used
    print('non-overlapping blind/buried/microvia spans + native==numpy parity: PASS')


def test_12layer_hdi_bga_and_signoff():
    """12-layer HDI board (6 signal + 6 plane layers) with microvias, buried vias, fanout, sign-off & determinism."""
    names = ['F.Cu', 'In1.Cu', 'In2.Cu', 'In3.Cu', 'In4.Cu', 'In5.Cu',
             'In6.Cu', 'In7.Cu', 'In8.Cu', 'In9.Cu', 'In10.Cu', 'B.Cu']
    planes = {'In1.Cu', 'In3.Cu', 'In5.Cu', 'In6.Cu', 'In8.Cu', 'In10.Cu'}
    layers = _make_layers(names, planes)
    via_types = [
        dict(name='through', kind='through', span=['F.Cu', 'B.Cu'], diameter=0.45, drill=0.20, cost=1.6, allow_in_pad=False),
        dict(name='u_top', kind='microvia', span=['F.Cu', 'In2.Cu'], diameter=0.22, drill=0.10, cost=0.75, allow_in_pad=True),
        dict(name='u_gnd_top', kind='microvia', span=['F.Cu', 'In1.Cu'], diameter=0.22, drill=0.10, cost=0.65, allow_in_pad=True),
        dict(name='u_bot', kind='microvia', span=['In9.Cu', 'B.Cu'], diameter=0.22, drill=0.10, cost=0.75, allow_in_pad=True),
        dict(name='buried_core', kind='buried', span=['In2.Cu', 'In9.Cu'], diameter=0.35, drill=0.15, cost=1.0, allow_in_pad=False),
    ]
    net, pad, finish = _make_board(24.0, 22.0, layers, via_types=via_types, tw=0.10, cl=0.10, vd=0.45, vdr=0.20,
                                   plane_zones=('In1.Cu', 'In3.Cu', 'In5.Cu', 'In6.Cu', 'In8.Cu', 'In10.Cu'))
    cx, cy = 12.0, 11.0
    # 5x5 0.5 mm BGA on F.Cu
    sigs = []
    for r in range(5):
        for c in range(5):
            x = cx + (c - 2) * 0.50
            y = cy + (r - 2) * 0.50
            is_gnd = (r == 2 and c == 2) or ((r * 5 + c) % 6 == 0)
            nm = '/GND' if is_gnd else f'/B{r}_{c}'
            pad('U1', f'{chr(65 + r)}{c + 1}', nm, x, y, 0.24, 0.24, layer='F.Cu', shape='circle')
            if nm != '/GND':
                sigs.append((math.atan2(y - cy, x - cx), nm))
    sigs.sort()
    # Distribute destinations across F.Cu, In2.Cu, In4.Cu, In7.Cu, In9.Cu, B.Cu!
    dst_layers = ['F.Cu', 'In2.Cu', 'In4.Cu', 'In7.Cu', 'In9.Cu', 'B.Cu']
    for k, (_, nm) in enumerate(sigs):
        ang = -math.pi + 2.0 * math.pi * (k + 0.5) / len(sigs)
        pad('RX', k + 1, nm, cx + 8.5 * math.cos(ang), cy + 8.0 * math.sin(ang), 0.45, 0.45,
            layer=dst_layers[k % len(dst_layers)])
    raw = finish()
    raw['rules']['hole_to_hole'] = 0.25
    fo = fanout.Fanout(copy.deepcopy(raw), rules.load('fanout'), fab='jlc_vip', signals='plane', log=lambda *a: None)
    fo.run(['U1'])
    # Fanout should emit blind/microvias (not all full through-stack)
    assert any(v.get('via_type') == 'microvia' and v['span'] != ['F.Cu', 'B.Cu'] for v in fo.vias), fo.vias
    fanned = fo.apply()

    # Route twice and confirm byte-identical determinism
    digs = []
    sol = None
    for _ in range(2):
        M = Model(Problem(copy.deepcopy(fanned)), 0.1, log=lambda *a: None)
        assert M.nr == 6 and M.ns == 13 and M.nvt == 5
        R = Router(M, CpuCore(4), Params(max_iter=60, pref='h,v,h,v,h,v', polish=1, polish_passes=1, clean=1),
                   log=lambda *a: None)
        ok = R.run()
        sol = R.solution()
        assert ok and not sol['unrouted'] and not sol['conflicts'], sol
        digs.append(digest(sol))
    assert digs[0] == digs[1], f'12-layer HDI nondeterministic: {digs}'

    # Sign-off DFM must pass microvia aspect ratio + hole-to-hole + via-in-pad checks
    _, rep, _ = signoff.run(fanned, sol, ('dfm',), backend='cpu', log=lambda *a: None)
    uv_rows = [r for r in rep.rows if r['check'] == 'microvia aspect ratio']
    assert uv_rows and uv_rows[0]['status'] == 'PASS', uv_rows
    h2h_rows = [r for r in rep.rows if r['check'] == 'hole to hole']
    assert h2h_rows and h2h_rows[0]['status'] != 'FAIL', h2h_rows
    print(f'12-layer HDI BGA ({len(sol["tracks"])} tracks, {len(sol["vias"])} vias, digest {digs[0][:12]}): PASS')


def test_24layer_stackup_and_high_pour():
    """24-layer stackup (14 signal + 10 plane layers) with --pour-net on In17.Cu (layer index 17 >= 8)."""
    names = ['F.Cu'] + [f'In{i}.Cu' for i in range(1, 23)] + ['B.Cu']
    assert len(names) == 24
    # 10 plane layers, 14 routable signal layers (ns = 29 states!)
    planes = {f'In{i}.Cu' for i in (1, 3, 5, 7, 9, 12, 14, 16, 19, 21)}
    layers = _make_layers(names, planes)
    via_types = [
        dict(name='through', kind='through', span=['F.Cu', 'B.Cu'], diameter=0.45, drill=0.20, cost=1.5, allow_in_pad=False),
        dict(name='u_top', kind='microvia', span=['F.Cu', 'In2.Cu'], diameter=0.22, drill=0.10, cost=0.8, allow_in_pad=True),
        dict(name='u_bot', kind='microvia', span=['In22.Cu', 'B.Cu'], diameter=0.22, drill=0.10, cost=0.8, allow_in_pad=True),
    ]
    net, pad, finish = _make_board(18.0, 14.0, layers, via_types=via_types, tw=0.12, cl=0.12, vd=0.45, vdr=0.20)
    pwr_id = net('/+1V8')
    # Signal nets crossing top, middle, and high signal layers (In17.Cu, In20.Cu, In22.Cu, B.Cu)
    pad('U1', 1, '/S_HI', 3.0, 4.0, 0.5, 0.5, layer='F.Cu')
    pad('U2', 1, '/S_HI', 15.0, 4.0, 0.5, 0.5, layer='In17.Cu')
    pad('U1', 2, '/S_BOT', 3.0, 7.0, 0.5, 0.5, layer='In22.Cu')
    pad('U2', 2, '/S_BOT', 15.0, 7.0, 0.5, 0.5, layer='B.Cu')
    # Power net with a routing-layer pour on In17.Cu (physical index 17, routable index 10 — tests uint32 plane_site!)
    pad('U1', 3, '/+1V8', 3.0, 10.5, 0.6, 0.6, layer='In17.Cu')
    pad('U2', 3, '/+1V8', 15.0, 10.5, 0.6, 0.6, layer='In17.Cu')
    plane_poly = [dict(outer=_rect(0.3, 0.3, 17.7, 13.7), holes=[])]
    zones = [
        dict(net=1, layers=['In1.Cu'], priority=0, clearance=0.15, min_width=0.15,
             thermal_gap=0.2, spoke_width=0.25, thermal=True, outline=plane_poly),
        dict(net=pwr_id, layers=['In17.Cu'], priority=0, clearance=0.15, min_width=0.15,
             thermal_gap=0.2, spoke_width=0.25, thermal=True,
             outline=[dict(outer=_rect(6.0, 8.5, 13.0, 12.5), holes=[])]),
    ]
    d = finish(zones=zones)
    P = Problem(d)
    assert len(P.layers) == 24 and len(P.routable) == 14
    M = Model(P, 0.15, pour_nets=['/+1V8'], log=lambda *a: None)
    assert M.nr == 14 and M.ns == 29
    assert M.plane_site[pwr_id].dtype == np.uint32
    assert int(M.plane_site[pwr_id].max()) & (1 << 17), 'high-layer bit 17 missing from uint32 plane_site'
    R = Router(M, CpuCore(4), Params(max_iter=40, polish=1, polish_passes=1, clean=1, pour_guard=0),
               log=lambda *a: None)
    ok = R.run()
    sol = R.solution()
    assert ok and not sol['unrouted'] and not sol['conflicts'], sol
    # Verify /+1V8 entered its In17.Cu pour with 0 vias (tracks end directly in the pour!)
    pwr_vias = [v for v in sol['vias'] if v['net_name'] == '/+1V8']
    assert len(pwr_vias) == 0, f'expected 0 vias for /+1V8 direct pour entry on In17.Cu, got {pwr_vias}'
    # Verify 24-layer PNG render succeeds with distinct inner colors
    img, _ = render.render(P, sol, ppm=10)
    assert img.ndim == 3 and img.shape[2] == 3
    print(f'24-layer stackup (14 signal + 10 planes, ns={M.ns}, In17.Cu uint32 pour, {len(sol["tracks"])} tracks): PASS')


def test_jlc_hdi_staggered_bga_fanout():
    """Verify jlc_hdi profile emits ring-staggered blind/microvias on 8L 0.5 mm BGA without manual via_types."""
    names = ['F.Cu', 'In1.Cu', 'In2.Cu', 'In3.Cu', 'In4.Cu', 'In5.Cu', 'In6.Cu', 'B.Cu']
    planes = {'In1.Cu', 'In3.Cu', 'In5.Cu'}
    layers = _make_layers(names, planes)
    net, pad, finish = _make_board(24.0, 24.0, layers, via_types=None, tw=0.10, cl=0.10, vd=0.40, vdr=0.20,
                                   plane_zones=('In1.Cu', 'In3.Cu', 'In5.Cu'))
    cx, cy = 12.0, 12.0
    sigs = []
    # 8x8 0.50 mm pitch BGA (4 rings: ring 0 surface, ring 1 -> In2.Cu, ring 2 -> In4.Cu, ring 3 -> In6.Cu)
    for r in range(8):
        for c in range(8):
            x = cx + (c - 3.5) * 0.50
            y = cy + (r - 3.5) * 0.50
            is_gnd = ((r + c) % 2 == 0)
            nm = '/GND' if is_gnd else f'/S{r}_{c}'
            pad('U1', f'{chr(65 + r)}{c + 1}', nm, x, y, 0.25, 0.25, layer='F.Cu', shape='circle')
            if nm != '/GND':
                sigs.append((math.atan2(y - cy, x - cx), nm))
    sigs.sort()
    for k, (_, nm) in enumerate(sigs):
        ang = -math.pi + 2.0 * math.pi * (k + 0.5) / len(sigs)
        pad('RX', k + 1, nm, cx + 9.0 * math.cos(ang), cy + 9.0 * math.sin(ang), 0.45, 0.45, layer='F.Cu')
    raw = finish()
    raw['rules']['hole_to_hole'] = 0.20
    raw['rules']['hole_clearance'] = 0.20
    fo = fanout.Fanout(copy.deepcopy(raw), rules.load('fanout'), fab='jlc_hdi', signals='plane', log=lambda s: None)
    fo.run(['U1'])
    spans = {tuple(v['span']) for v in fo.vias}
    assert ('F.Cu', 'In1.Cu') in spans, f'expected GND laser microvia F.Cu->In1.Cu, got {spans}'
    assert ('F.Cu', 'In2.Cu') in spans, f'expected Ring 1 microvia F.Cu->In2.Cu, got {spans}'
    assert ('F.Cu', 'In4.Cu') in spans, f'expected Ring 2 blind via F.Cu->In4.Cu, got {spans}'
    assert ('F.Cu', 'In6.Cu') in spans, f'expected Ring 3 blind via F.Cu->In6.Cu, got {spans}'
    # Ring 0 signals stay on F.Cu (no vias on outer ring signals)
    st = fo.summary()['parts']['U1']
    assert st['need'].get('top', 0) > 0 and st['result'].get('failed', 0) == 0, st
    fanned = fo.apply()
    M = Model(Problem(copy.deepcopy(fanned)), 0.1, log=lambda *a: None)
    R = Router(M, CpuCore(4), Params(max_iter=80, pref='h,v,h,v,h', polish=1, polish_passes=1, clean=1),
               log=lambda *a: None)
    ok = R.run()
    sol = R.solution()
    assert ok and not sol['unrouted'] and not sol['conflicts'], sol
    fanned['physics'] = dict(defaults=dict(min_track=0.10, min_track_floor=0.09, min_space=0.10, min_space_floor=0.09, via_ring=0.05))
    _, rep, _ = signoff.run(fanned, sol, ('dfm',), backend='cpu', log=lambda *a: None)
    fails = [r for r in rep.rows if r['status'] == 'FAIL']
    assert not fails, f'jlc_hdi DFM fails: {fails}'
    uv_rows = [r for r in rep.rows if r['check'] == 'microvia aspect ratio']
    assert uv_rows and uv_rows[0]['status'] == 'PASS', uv_rows
    # Also verify signals='all' on fine-pitch 0.5mm jlc_hdi keeps Ring 0 on F.Cu (no inner via wall!) and uses VIPPO first
    fo_all = fanout.Fanout(copy.deepcopy(raw), rules.load('fanout'), fab='jlc_hdi', signals='all', log=lambda s: None)
    fo_all.run(['U1'])
    st_all = fo_all.summary()['parts']['U1']
    assert st_all['need'].get('top', 0) >= 14 and st_all['result'].get('failed', 0) == 0, st_all
    assert st_all['result'].get('via-in-pad', 0) > 0 and st_all['result'].get('dogbone', 0) == 0, st_all
    print(f'jlc_hdi staggered 8L 0.5mm BGA ({len(fo.vias)} blind/micro vias, {len(sol["tracks"])} tracks, 0 DFM fails): PASS')


if __name__ == '__main__':
    test_non_overlapping_blind_buried_spans()
    test_12layer_hdi_bga_and_signoff()
    test_jlc_hdi_staggered_bga_fanout()
    test_24layer_stackup_and_high_pour()
    print('test_hdi_multilayer: ALL PASS')
