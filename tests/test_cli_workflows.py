#!/usr/bin/env python3
"""Tests for Feature 1 CLI & engine workflow parity:
  1. --reroute-unlocked (locked copper stays fixed; unlocked tracks/vias rerouted)
  2. --optimize-only (polishes/cleans existing unlocked routes without PathFinder rip-up)
  3. --only-net (glob), --only-netclass, --region x0,y0,x1,y1
  4. --disable-layer and --no-vias (global and per-netclass)
  5. --best-effort (0 conflicts guaranteed on impossible single-layer crossing)
  6. --auto-pour (automatic signal-layer copper zone pour-net detection)
  7. --preset (fast, balanced, quality, single-sided) + --progress-json + stop_check
  8. KiCad pcbnew round-trip: export --reroute-unlocked -> route -> import --replace-unlocked --in-place
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from gpuroute.core import CpuCore
from gpuroute.model import Model
from gpuroute.problem import Problem
from gpuroute.route import PRESETS, detect_pour_nets, prepare_problem_options
from gpuroute.router import Params, Router


def make_2layer_board():
    """Clean 20x12 mm 2-layer synthetic board with 2 netclasses, 4 nets, and optional zone/tracks."""
    outline = [dict(outer=[[0.0, 0.0], [20.0, 0.0], [20.0, 12.0], [0.0, 12.0]], holes=[])]
    layers = [
        dict(name='F.Cu', id=0, type='signal', routable=True),
        dict(name='B.Cu', id=31, type='signal', routable=True),
    ]
    nets = [
        dict(id=0, name='', netclass='Default', cclass=0, track_width=0.2, via_diameter=0.6, via_drill=0.3, clearance=0.2),
        dict(id=1, name='SIG_A', netclass='Default', cclass=0, track_width=0.2, via_diameter=0.6, via_drill=0.3, clearance=0.2),
        dict(id=2, name='SIG_B', netclass='Default', cclass=0, track_width=0.2, via_diameter=0.6, via_drill=0.3, clearance=0.2),
        dict(id=3, name='PWR_5V', netclass='Power', cclass=1, track_width=0.3, via_diameter=0.6, via_drill=0.3, clearance=0.2),
        dict(id=4, name='GND', netclass='Power', cclass=1, track_width=0.25, via_diameter=0.6, via_drill=0.3, clearance=0.2),
    ]

    def pad(ref, num, net, x, y, layer='F.Cu', kind='smd'):
        layers_p = ['F.Cu', 'B.Cu'] if kind == 'pth' else [layer]
        return dict(
            ref=ref, num=str(num), net=net, pos=[x, y], kind=kind, layers=layers_p,
            shape=dict(pts=[[x, y]], r=0.35), shapes={},
            hole=dict(pts=[[x, y]], r=0.2) if kind == 'pth' else None,
            plated=(kind == 'pth'), local_clearance=0.0, zone_conn=1,
        )

    # SIG_A crosses SIG_B diagonally on F.Cu (forces via or detour)
    pads = [
        pad('J1', 1, 1, 3.0, 3.0), pad('J2', 1, 1, 9.0, 9.0),
        pad('J1', 2, 2, 3.0, 9.0), pad('J2', 2, 2, 9.0, 3.0),
        # PWR_5V on the right half (x = 13..17)
        pad('U1', 1, 3, 13.0, 3.0), pad('U2', 1, 3, 17.0, 9.0),
        # GND pads on left & right
        pad('U1', 2, 4, 13.0, 9.0, kind='pth'), pad('U2', 2, 4, 17.0, 3.0, kind='pth'),
    ]
    return dict(
        format='gpuroute-problem', version=1, source='synth_cli_workflows',
        layers=layers, outline=outline, nets=nets, pads=pads,
        tracks=[], vias=[], zones=[], keepouts=[], graphics=[],
        clearance=dict(signatures=[['Default', ''], ['Power', '']],
                       matrix=[[0.2, 0.2], [0.2, 0.2]],
                       matrix_pad=[[0.2, 0.2], [0.2, 0.2]]),
        rules=dict(min_track_width=0.15, min_clearance=0.15, min_via_diameter=0.5, min_via_drill=0.25,
                   edge_clearance=0.3, hole_clearance=0.25, hole_to_hole=0.25, dru=False),
    )


def run_cli(prob_d, extra_args, outdir):
    pp = os.path.join(outdir, 'prob.json')
    sp = os.path.join(outdir, 'sol.json')
    with open(pp, 'w') as f:
        json.dump(prob_d, f)
    cmd = [sys.executable, '-m', 'gpuroute.route', pp, sp, '--backend', 'cpu', '--pitch', '0.1'] + extra_args
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    sol = json.load(open(sp)) if os.path.exists(sp) else None
    return r, sol


def main():
    tmp = tempfile.mkdtemp(prefix='gpuroute-cli-wf-')
    try:
        # 1. --only-net, --only-netclass, --region
        d = make_2layer_board()
        os.makedirs(os.path.join(tmp, 't1'), exist_ok=True)
        r, sol = run_cli(d, ['--only-net', 'SIG_*', '--preset', 'fast'], os.path.join(tmp, 't1'))
        assert r.returncode == 0, r.stderr
        routed_names = {t['net_name'] for t in sol['tracks']}
        assert routed_names == {'SIG_A', 'SIG_B'}, f'expected SIG_A/SIG_B only, got {routed_names}'

        os.makedirs(os.path.join(tmp, 't2'), exist_ok=True)
        r, sol = run_cli(d, ['--only-netclass', 'Power', '--preset', 'fast'], os.path.join(tmp, 't2'))
        assert r.returncode == 0, r.stderr
        routed_names = {t['net_name'] for t in sol['tracks']}
        assert routed_names == {'PWR_5V', 'GND'}, f'expected Power nets only, got {routed_names}'

        os.makedirs(os.path.join(tmp, 't3'), exist_ok=True)
        r, sol = run_cli(d, ['--region', '12,0,20,12', '--preset', 'fast'], os.path.join(tmp, 't3'))
        assert r.returncode == 0, r.stderr
        routed_names = {t['net_name'] for t in sol['tracks']}
        assert routed_names == {'PWR_5V', 'GND'}, f'expected region nets only, got {routed_names}'
        print('PASS selective routing (--only-net, --only-netclass, --region)')

        # 2. --disable-layer and --no-vias (global + per-netclass)
        os.makedirs(os.path.join(tmp, 't4'), exist_ok=True)
        r, sol = run_cli(d, ['--only-net', 'SIG_A', '--disable-layer', 'B.Cu', '--preset', 'fast'], os.path.join(tmp, 't4'))
        assert r.returncode == 0, r.stderr
        assert sol['tracks'] and all(t['layer'] == 'F.Cu' for t in sol['tracks'])
        assert len(sol['vias']) == 0

        os.makedirs(os.path.join(tmp, 't5'), exist_ok=True)
        r, sol = run_cli(d, ['--no-vias', '--only-net', 'SIG_A', '--only-net', 'PWR_5V', '--preset', 'fast'], os.path.join(tmp, 't5'))
        assert r.returncode == 0, r.stderr
        assert len(sol['vias']) == 0, f'expected 0 vias with --no-vias, got {sol["vias"]}'

        # Per-netclass --no-vias: Power forbidden from vias, Default allowed to cross using vias
        os.makedirs(os.path.join(tmp, 't6'), exist_ok=True)
        r, sol = run_cli(d, ['--no-vias', 'Power', '--preset', 'fast'], os.path.join(tmp, 't6'))
        assert r.returncode == 0, r.stderr
        pwr_vias = [v for v in sol['vias'] if v['net_name'] in ('PWR_5V', 'GND')]
        assert not pwr_vias, f'Power netclass should have 0 vias, got {pwr_vias}'
        print('PASS layer & via controls (--disable-layer, --no-vias global & per-netclass)')

        # 3. --best-effort on an impossible 1-layer crossing (4 pads on perimeter -> SIG_A and SIG_B MUST cross on F.Cu)
        d_cross = make_2layer_board()
        # Keepout walls on top & bottom edges so neither net can go around the other
        d_cross['keepouts'] = [
            dict(name='top_wall', layers=['F.Cu', 'B.Cu'], no_tracks=True, no_vias=True, no_pads=False, no_pour=False,
                 outline=[dict(outer=[[0.0, 0.0], [11.5, 0.0], [11.5, 2.2], [0.0, 2.2]], holes=[])]),
            dict(name='bot_wall', layers=['F.Cu', 'B.Cu'], no_tracks=True, no_vias=True, no_pads=False, no_pour=False,
                 outline=[dict(outer=[[0.0, 9.8], [11.5, 9.8], [11.5, 12.0], [0.0, 12.0]], holes=[])]),
            dict(name='left_wall', layers=['F.Cu', 'B.Cu'], no_tracks=True, no_vias=True, no_pads=False, no_pour=False,
                 outline=[dict(outer=[[0.0, 0.0], [2.2, 0.0], [2.2, 12.0], [0.0, 12.0]], holes=[])]),
            dict(name='right_wall', layers=['F.Cu', 'B.Cu'], no_tracks=True, no_vias=True, no_pads=False, no_pour=False,
                 outline=[dict(outer=[[9.8, 0.0], [11.5, 0.0], [11.5, 12.0], [9.8, 12.0]], holes=[])]),
        ]
        os.makedirs(os.path.join(tmp, 't7'), exist_ok=True)
        r, sol = run_cli(d_cross, ['--only-net', 'SIG_*', '--disable-layer', 'B.Cu', '--no-vias',
                                   '--best-effort', '--param', 'max_iter=6', '--param', 'polish=0'],
                         os.path.join(tmp, 't7'))
        assert sol is not None
        assert len(sol['conflicts']) == 0, f'best-effort must have 0 conflicts, got {sol["conflicts"]}'
        assert len(sol.get('dropped_nets', [])) == 1, f'expected 1 dropped net, got {sol.get("dropped_nets")}'
        assert len(sol['tracks']) > 0, 'surviving net must still be routed'
        print('PASS --best-effort conflict-free partial output')

        # 4. --reroute-unlocked and --optimize-only
        d_unl = make_2layer_board()
        # Locked track connects PWR_5V (must remain untouched, so PWR_5V needs 0 new tracks)
        d_unl['tracks'] = [
            dict(net=3, layer='F.Cu', a=[13.0, 3.0], b=[17.0, 3.0], width=0.3, locked=True),
            dict(net=3, layer='F.Cu', a=[17.0, 3.0], b=[17.0, 9.0], width=0.3, locked=True),
            # Unlocked detoured track for SIG_A with an ugly detour (3,3) -> (3,6) -> (6,6) -> (6,9) -> (9,9)
            dict(net=1, layer='F.Cu', a=[3.0, 3.0], b=[3.0, 6.0], width=0.2, locked=False),
            dict(net=1, layer='F.Cu', a=[3.0, 6.0], b=[6.0, 6.0], width=0.2, locked=False),
            dict(net=1, layer='F.Cu', a=[6.0, 6.0], b=[6.0, 9.0], width=0.2, locked=False),
            dict(net=1, layer='F.Cu', a=[6.0, 9.0], b=[9.0, 9.0], width=0.2, locked=False),
        ]
        # With --reroute-unlocked: PWR_5V stays already connected (locked), SIG_A is rerouted fresh
        os.makedirs(os.path.join(tmp, 't8'), exist_ok=True)
        r, sol = run_cli(d_unl, ['--reroute-unlocked', '--only-net', 'SIG_A', '--only-net', 'PWR_5V', '--preset', 'fast'],
                         os.path.join(tmp, 't8'))
        assert r.returncode == 0, r.stderr
        routed_names = {t['net_name'] for t in sol['tracks']}
        assert routed_names == {'SIG_A'}, f'locked PWR_5V should stay connected without rerouting; got {routed_names}'

        # With --optimize-only: loads unlocked SIG_A (length 12 mm) and polishes it shorter without negotiation
        os.makedirs(os.path.join(tmp, 't9'), exist_ok=True)
        r, sol = run_cli(d_unl, ['--optimize-only', '--only-net', 'SIG_A', '--param', 'polish=1', '--param', 'clean=1'],
                         os.path.join(tmp, 't9'))
        assert r.returncode == 0, r.stderr
        import math
        opt_len = sum(math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1]) for t in sol['tracks'])
        assert opt_len < 11.0, f'expected --optimize-only to shorten 12 mm staircase, got {opt_len:.2f} mm'
        assert len(sol['history']) == 0, 'optimize-only should skip PathFinder negotiation iterations'
        print(f'PASS --reroute-unlocked & --optimize-only (shortened 12.0 mm -> {opt_len:.2f} mm)')

        # 5. --auto-pour
        d_pour = make_2layer_board()
        d_pour['zones'] = [
            dict(net=4, layers=['B.Cu'], priority=0, clearance=0.25, min_width=0.2,
                 thermal_gap=0.25, spoke_width=0.25, thermal=True,
                 outline=[dict(outer=[[1.0, 1.0], [19.0, 1.0], [19.0, 11.0], [1.0, 11.0]], holes=[])]),
        ]
        assert detect_pour_nets(d_pour) == ['GND']
        os.makedirs(os.path.join(tmp, 't10'), exist_ok=True)
        r, sol = run_cli(d_pour, ['--auto-pour', '--only-net', 'GND', '--preset', 'fast'], os.path.join(tmp, 't10'))
        assert r.returncode == 0, r.stderr
        # Both GND PTH pads touch B.Cu zone directly -> 0 tracks needed when auto-pour treats GND as pour plane
        assert len(sol['tracks']) == 0 and len(sol['unrouted']) == 0
        print('PASS --auto-pour detection')

        # 6. All presets + --progress-json + stop_check
        for pname in PRESETS:
            os.makedirs(os.path.join(tmp, f'p_{pname}'), exist_ok=True)
            args = ['--preset', pname, '--only-net', 'SIG_A', '--progress-json']
            r, sol = run_cli(d, args, os.path.join(tmp, f'p_{pname}'))
            assert r.returncode == 0, f'preset {pname} failed: {r.stderr}'
            assert any('"gpuroute_progress"' in line for line in r.stdout.splitlines()), f'no progress JSON in {pname}'
            if pname == 'single-sided':
                assert len(sol['vias']) == 0

        # Direct stop_check test
        prob = Problem(copy.deepcopy(d))
        m = Model(prob, 0.1)
        rt = Router(m, CpuCore(1), Params(max_iter=50, best_effort=1, polish=0), log=lambda s: None)
        calls = [0]
        def stop_after_1():
            calls[0] += 1
            return calls[0] > 3
        rt.run(stop_check=stop_after_1)
        assert rt.stopped
        assert len(rt.final_conflicts) == 0
        print('PASS presets, --progress-json, and stop_check')

        # 7. KiCad pcbnew round-trip: export --reroute-unlocked + import --replace-unlocked --in-place
        try:
            import pcbnew
        except ImportError:
            pcbnew = None
        if pcbnew is not None:
            kdir = os.path.join(tmp, 'kicad_rt')
            os.makedirs(kdir, exist_ok=True)
            src_pcb = os.path.join(REPO, 'tests', 'carrier24', 'carrier.kicad_pcb')
            dst_pcb = os.path.join(kdir, 'test.kicad_pcb')
            shutil.copy2(src_pcb, dst_pcb)
            for ext in ('.kicad_pro', '.kicad_dru'):
                sp_ = src_pcb[:-10] + ext
                if os.path.exists(sp_):
                    shutil.copy2(sp_, dst_pcb[:-10] + ext)
            b = pcbnew.LoadBoard(dst_pcb)
            locked_before = sum(1 for t in b.GetTracks() if t.IsLocked())
            # Add one unlocked dummy track on F.Cu
            net1 = b.FindNet('/+5V')
            tr = pcbnew.PCB_TRACK(b)
            tr.SetStart(pcbnew.VECTOR2I(int(100e6), int(100e6)))
            tr.SetEnd(pcbnew.VECTOR2I(int(102e6), int(100e6)))
            tr.SetWidth(int(0.2e6))
            tr.SetLayer(pcbnew.F_Cu)
            tr.SetNet(net1)
            tr.SetLocked(False)
            b.Add(tr)
            pcbnew.SaveBoard(dst_pcb, b)

            prob_p = os.path.join(kdir, 'prob.json')
            subprocess.check_call([sys.executable, os.path.join(REPO, 'kicad', 'export.py'),
                                   dst_pcb, prob_p, '--reroute-unlocked'], cwd=REPO,
                                  stdout=subprocess.DEVNULL)
            pd = json.load(open(prob_p))
            assert all(t.get('locked', False) for t in pd['tracks'])
            assert len(pd.get('unlocked_tracks', [])) >= 1

            # Import empty solution with --replace-unlocked --in-place -> removes unlocked, keeps all locked
            empty_sol = os.path.join(kdir, 'empty_sol.json')
            with open(empty_sol, 'w') as f:
                json.dump(dict(format='gpuroute-solution', version=1, tracks=[], vias=[], unrouted=[], conflicts={}), f)
            subprocess.check_call([sys.executable, os.path.join(REPO, 'kicad', 'import_solution.py'),
                                   dst_pcb, empty_sol, '--replace-unlocked', '--in-place', '--no-fill', '--no-drc'],
                                  cwd=REPO, stdout=subprocess.DEVNULL)
            assert os.path.exists(dst_pcb + '.bak'), 'expected .bak backup with --in-place'
            b2 = pcbnew.LoadBoard(dst_pcb)
            locked_after = sum(1 for t in b2.GetTracks() if t.IsLocked())
            unlocked_after = sum(1 for t in b2.GetTracks() if not t.IsLocked())
            assert locked_after == locked_before, f'locked tracks changed: {locked_before} -> {locked_after}'
            assert unlocked_after == 0, f'expected 0 unlocked tracks after --replace-unlocked, got {unlocked_after}'
            print(f'PASS KiCad --reroute-unlocked / --replace-unlocked / --in-place ({locked_after} locked preserved)')

        print('test_cli_workflows: PASS')
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    raise SystemExit(main())
