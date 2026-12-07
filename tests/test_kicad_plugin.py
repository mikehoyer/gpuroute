#!/usr/bin/env python3
"""Tests for Feature 2: KiCad PCM Action Plugin (headless worker, PCM zip packaging, Stop & Keep Best, pcbnew apply)."""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'kicad_plugin', 'plugins'))
sys.path.insert(0, os.path.join(REPO, 'tools'))

import build_kicad_pcm
import gpuroute_worker as gw
from tests.test_cli_workflows import make_2layer_board


def main():
    tmp = tempfile.mkdtemp(prefix='gpuroute-plugin-test-')
    try:
        # 1. Validate metadata.json & PCM zip packaging
        zip_out = os.path.join(tmp, 'gpuroute-pcm.zip')
        info = build_kicad_pcm.build_pcm_zip(zip_out)
        assert os.path.exists(zip_out) and info['size'] > 1000
        with zipfile.ZipFile(zip_out) as zf:
            names = set(zf.namelist())
            for req in ('metadata.json', 'resources/icon.png', 'plugins/__init__.py',
                        'plugins/gpuroute_worker.py', 'plugins/gpuroute_action.py',
                        'plugins/_kicad_bridge/export.py', 'plugins/_kicad_bridge/import_solution.py',
                        'plugins/_kicad_bridge/dru.py'):
                assert req in names, f'missing {req} in PCM zip'
            meta = json.loads(zf.read('metadata.json'))
            assert meta['license'] == 'MIT'
            assert meta['type'] == 'plugin'
            assert meta['versions'][0]['kicad_version'] == '7.0'
        print(f"PASS PCM zip packaging ({info['size']} bytes, sha256={info['sha256'][:12]})")

        # 2. Verify CLI arg builder and progress JSON parser
        args = gw.build_cli_args('p.json', 's.json', dict(
            preset='balanced', backend='cpu', pitch='0.1', threads=2,
            unlocked_mode='reroute', auto_pour=True, best_effort=True,
            disable_layers=['B.Cu'], only_nets=['SIG_*'], only_netclasses=['Default'], no_vias=True,
        ))
        for tok in ('--progress-json', '--preset', 'balanced', '--reroute-unlocked', '--auto-pour',
                    '--best-effort', '--disable-layer', 'B.Cu', '--only-net', 'SIG_*',
                    '--only-netclass', 'Default', '--no-vias'):
            assert tok in args, f'missing {tok} in {args}'
        ev = gw.parse_progress_line('{"gpuroute_progress": {"stage": "negotiate", "iter": 3}}')
        assert ev == {'stage': 'negotiate', 'iter': 3}
        assert gw.parse_progress_line('plain log line') is None
        print('PASS CLI args builder & NDJSON progress parser')

        # 3. End-to-end RouteRunner subprocess with progress callback
        prob_p = os.path.join(tmp, 'prob.json')
        sol_p = os.path.join(tmp, 'sol.json')
        with open(prob_p, 'w') as f:
            json.dump(make_2layer_board(), f)
        events = []
        done = {}
        done_ev = threading.Event()

        def on_done(rc, sol):
            done['rc'] = rc
            done['sol'] = sol
            done_ev.set()

        runner = gw.RouteRunner(
            prob_p, sol_p,
            dict(preset='fast', backend='cpu', pitch='0.1', threads=1, auto_pour=True, best_effort=True),
            on_progress=events.append, on_done=on_done,
        )
        runner.start()
        assert done_ev.wait(timeout=30), 'RouteRunner timed out'
        assert done['rc'] == 0, f'unexpected rc={done["rc"]}'
        assert done['sol'] is not None and len(done['sol']['tracks']) > 0
        assert len(events) > 0 and events[0]['stage'] == 'negotiate'
        print(f"PASS RouteRunner subprocess ({len(done['sol']['tracks'])} tracks, {len(events)} progress events)")

        # 4. Graceful Stop & Keep Best (SIGTERM mid-run produces conflict-free solution.json)
        sol_stop = os.path.join(tmp, 'sol_stop.json')
        stop_done = {}
        stop_ev = threading.Event()

        def on_prog_stop(ev):
            if ev.get('stage') == 'negotiate' and ev.get('iter', 0) >= 1:
                runner2.request_stop()

        def on_done_stop(rc, sol):
            stop_done['rc'] = rc
            stop_done['sol'] = sol
            stop_ev.set()

        runner2 = gw.RouteRunner(
            prob_p, sol_stop,
            dict(preset='quality', backend='cpu', pitch='0.05', threads=1, best_effort=True),
            on_progress=on_prog_stop, on_done=on_done_stop,
        )
        runner2.start()
        assert stop_ev.wait(timeout=30), 'Stop & Keep Best timed out'
        assert stop_done['sol'] is not None, 'expected conflict-free solution.json on Stop & Keep Best'
        assert len(stop_done['sol']['conflicts']) == 0
        print('PASS Stop & Keep Best graceful cancellation')

        # 5. Headless pcbnew export + in-place apply test (when pcbnew is installed)
        try:
            import pcbnew
        except ImportError:
            pcbnew = None
        if pcbnew is not None:
            kdir = os.path.join(tmp, 'kicad')
            os.makedirs(kdir, exist_ok=True)
            src = os.path.join(REPO, 'tests', 'carrier24', 'carrier.kicad_pcb')
            dst = os.path.join(kdir, 'b.kicad_pcb')
            shutil.copy2(src, dst)
            for ext in ('.kicad_pro', '.kicad_dru'):
                sp = src[:-10] + ext
                if os.path.exists(sp):
                    shutil.copy2(sp, dst[:-10] + ext)
            board = pcbnew.LoadBoard(dst)
            exp_json = os.path.join(kdir, 'exported.json')
            prob_d = gw.export_board_to_problem(board, exp_json, reroute_unlocked=True)
            assert prob_d['format'] == 'gpuroute-problem' and os.path.exists(exp_json)
            mini_sol = dict(format='gpuroute-solution', version=1, tracks=[
                dict(net_name='/+5V', layer='F.Cu', a=[100.0, 100.0], b=[101.0, 100.0], width=0.25)
            ], vias=[])
            res = gw.apply_solution_in_place(board, mini_sol, replace_unlocked=False, refill_zones=False)
            assert res['tracks'] == 1 and res['vias'] == 0 and not res['missing']
            print('PASS headless pcbnew export & in-place apply')

        print('test_kicad_plugin: PASS')
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    raise SystemExit(main())
