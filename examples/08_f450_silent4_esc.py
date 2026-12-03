#!/usr/bin/env python3
"""Example 08: 6-Layer 2 oz Cu 4-in-1 Silent FOC Drone ESC (F450-Silent4 Rev-A).

Real-world dense mixed-signal power + MCU board (65 x 65 mm, 6 layers, 278 components +
8 mounting holes, 217 multi-pin nets, 1,381 pads):
  - L1 (F.Cu,   2 oz): 24x CSD18540Q5B MOSFETs, 8x LVK25 Kelvin shunts, 12x motor pads,
                       4x 330 uF hybrid bus caps, direct-solder 4S battery & DroneCAN wire pads, SMCJ20A TVS
  - L2 (In1.Cu, 2 oz): Solid unbroken GND reference plane
  - L3 (In2.Cu, 2 oz): VBAT_4S power copper pour + orthogonal inner signal routing
  - L4 (In3.Cu, 1 oz): +3V3 power copper pour + orthogonal inner signal routing
  - L5 (In4.Cu, 2 oz): Second solid unbroken GND reference plane
  - L6 (B.Cu,   2 oz): 4x STM32G431CBU6 QFN-48 (0.5 mm pitch) MCUs, 12x UCC27211ADDA
                       gate drivers, 8x INA241A2 CSAs, 4x TJA1051T/3 CAN transceivers,
                       2x 3.9 ohm / 20 W TO-263-2 regenerative brake chopper resistors

Demonstrates:
  1. Multi-layer 6-layer GPU autorouting (4 signal layers + 2 GND planes + VBAT_4S/+3V3
     copper pours with pour_guard) using the native HIP/CUDA/CPU core (NSMAX=49).
  2. Post-route GND return-via insertion (`gpuroute.physroute`).
  3. High-resolution multi-layer + Front/Back assembly PNG rendering (`gpuroute.render`).
  4. Optional full KiCad 7/8/9 round-trip (`--kicad`): `export.py` -> QFN-48 thermal pad
     `fanout` -> GPU autoroute -> `--fill` pour-island bridge pass -> `import_solution.py`
     + zone fill + KiCad DRC + `drc_diff.py` (0 new DRC errors, 0 unconnected items).
  5. Optional physics sign-off (`--signoff`): GPU/CPU IR drop, SI, 3-D thermal, DFM
     (uses the as-built filled KiCad export when `--kicad` is also passed).

Usage:
    # GPU full production route (AMD ROCm HIP or NVIDIA CUDA, no KiCad required):
    python3 examples/08_f450_silent4_esc.py --backend auto

    # Full KiCad 7/8/9 round-trip + DRC verification + physics sign-off:
    python3 examples/08_f450_silent4_esc.py --backend hip --kicad --signoff

    # Quick CPU smoke test (coarse pitch, no polish):
    python3 examples/08_f450_silent4_esc.py --backend cpu --threads 8 --pitch 0.10 --max-iter 15 --no-polish
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gpuroute import Model, Params, Problem, Router, physroute, signoff
from gpuroute.devices import detect_backend
from gpuroute.render import render, side_view, write_png

FIXTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'f450_silent4')


def make_core(backend, threads):
    be = detect_backend() if backend == 'auto' else backend
    if be == 'cpu':
        from gpuroute.core import CpuCore
        return CpuCore(threads), be
    from gpuroute.gpu import GpuCore
    return GpuCore(be), be


def load_fixture_problem():
    gz_path = os.path.join(FIXTURE_DIR, 'problem_fanned.json.gz')
    with gzip.open(gz_path, 'rt', encoding='utf-8') as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description='6-layer 2 oz Cu 4-in-1 Silent FOC Drone ESC (F450-Silent4) example.')
    ap.add_argument('--backend', default='auto', choices=('auto', 'cpu', 'cuda', 'hip'))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default='/tmp/gpuroute-examples/08_f450_silent4_esc')
    ap.add_argument('--pitch', type=float, default=0.05, help='Routing grid pitch in mm (default: 0.05)')
    ap.add_argument('--max-iter', type=int, default=300, help='Maximum PathFinder iterations (default: 300)')
    ap.add_argument('--no-polish', action='store_true', help='Skip 45-degree polish & bus spacing (faster draft)')
    ap.add_argument('--kicad', action='store_true',
                    help='Run full KiCad 7/8/9 round-trip: export -> fanout -> route -> pour-bridge -> DRC diff')
    ap.add_argument('--signoff', action='store_true', help='Run physics sign-off (IR drop, SI, 3-D thermal, DFM)')
    a = ap.parse_args()

    out_dir = os.path.abspath(a.out)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.perf_counter()

    # Ensure child subprocesses (python3 -m gpuroute.fanout, kicad/*.py) find this repo from any cwd
    sub_env = dict(os.environ)
    sub_env['PYTHONPATH'] = REPO + (os.pathsep + sub_env['PYTHONPATH'] if sub_env.get('PYTHONPATH') else '')

    pcb_src = os.path.join(FIXTURE_DIR, 'F450-Silent4.kicad_pcb')
    phys_src = os.path.join(FIXTURE_DIR, 'F450-Silent4.physics.json')
    fanout_sol = os.path.join(FIXTURE_DIR, 'fanout.json')

    if a.kicad:
        import pcbnew  # noqa: F401
        prob_raw = os.path.join(out_dir, 'problem.json')
        prob_fan = os.path.join(out_dir, 'problem_fanned.json')
        fanout_sol = os.path.join(out_dir, 'fanout.json')
        base_dir = os.path.join(out_dir, 'baseline')
        os.makedirs(base_dir, exist_ok=True)

        print('==> 1. Exporting F450-Silent4.kicad_pcb + physics sidecar')
        subprocess.check_call([
            sys.executable, os.path.join(REPO, 'kicad', 'export.py'),
            pcb_src, prob_raw, '--footprints', '--physics', phys_src,
        ], env=sub_env)

        print('==> 2. Capturing baseline KiCad DRC (before routing)')
        subprocess.check_call([
            sys.executable, os.path.join(REPO, 'kicad', 'import_solution.py'),
            pcb_src, os.devnull, base_dir, '--empty',
        ], env=sub_env)

        print('==> 3. Generating QFN-48 thermal pad fanout (U301/U401/U501/U601)')
        subprocess.check_call([
            sys.executable, '-m', 'gpuroute.fanout', prob_raw, prob_fan,
            '--ref', 'U301', '--ref', 'U401', '--ref', 'U501', '--ref', 'U601',
            '--fab', 'jlc_std', '--signals', 'none', '--solution', fanout_sol,
        ], env=sub_env)
        with open(prob_fan) as f:
            prob_d = json.load(f)
    else:
        prob_d = load_fixture_problem()

    prob = Problem(prob_d)
    core, be = make_core(a.backend, a.threads)
    print(f'==> Routing F450-Silent4 Rev-A (6L, 217 nets, {len(prob_d["pads"])} pads, pitch={a.pitch} mm, backend={be})')

    model = Model(prob, pitch=a.pitch, pour_nets={'VBAT_4S', '+3V3'})
    params = Params(
        max_iter=a.max_iter,
        batch='gs',
        pref='h,v,h,v',
        wrong_way=1.3,
        diag_cost=1.6,
        via_cost=2.0,
        hist_inc=1.5,
        ripup=1,
        b45=0.8,
        b90=2.0,
        bexit=0.8,
        polish=0 if a.no_polish else 1,
        polish_passes=2,
        clean=1,
        bus_space=0 if a.no_polish else 1,
        pour_guard=1,
        pour_rounds=12,
    )
    router = Router(model, core, params)
    ok = router.run()
    sol = router.solution()

    # Post-route GND return vias near reference-changing signal transitions
    rv = physroute.add_return_vias(prob_d, sol, log=lambda s: None)
    sol_path = os.path.join(out_dir, 'solution.json')
    with open(sol_path, 'w') as f:
        json.dump(sol, f)

    # Note: prob_d already carries the 20 QFN-48 fanout vias as fixed copper; keep routed_tracks/vias
    # free of fanout duplicates so render() and signoff.run(prob_d, routed_sol) never double-count them.
    routed_tracks = list(sol['tracks'])
    routed_vias = list(sol['vias'])

    drc_diff = None
    final_pcb = None
    if a.kicad:
        pass1_dir = os.path.join(out_dir, 'routed_pass1')
        print('==> 4. Importing pass-1 tracks/vias into KiCad & filling zones')
        subprocess.check_call([
            sys.executable, os.path.join(REPO, 'kicad', 'import_solution.py'),
            pcb_src, sol_path, pass1_dir, '--also', fanout_sol,
        ], env=sub_env)
        pass1_pcb = os.path.join(pass1_dir, 'F450-Silent4.kicad_pcb')

        # Bridge any remaining pinched VBAT_4S / +3V3 pour islands against as-built filled zones
        stitch_prob_path = os.path.join(out_dir, 'problem_stitch.json')
        subprocess.check_call([
            sys.executable, os.path.join(REPO, 'kicad', 'export.py'),
            pass1_pcb, stitch_prob_path, '--fill',
        ], env=sub_env)
        with open(stitch_prob_path) as f:
            sp_d = json.load(f)
        skip = {n['name'] for n in sp_d['nets'] if n['name'] not in ('', 'VBAT_4S', '+3V3')}
        sp = Problem(sp_d)
        sm = Model(sp, pitch=a.pitch, skip_nets=skip)
        if sm.route_nets:
            print(f'==> 5. Bridging pinched power-pour islands: {[sp.nets[n]["name"] for n in sm.route_nets]}')
            sr = Router(sm, core, Params(
                max_iter=40, batch='gs', pref='h,v,h,v', wrong_way=1.3, diag_cost=1.6,
                via_cost=2.0, polish=0, clean=1,
            ))
            sr.run()
            ssol = sr.solution()
            stitch_sol_path = os.path.join(out_dir, 'solution_stitch.json')
            with open(stitch_sol_path, 'w') as f:
                json.dump(ssol, f)
            routed_tracks += ssol['tracks']
            routed_vias += ssol['vias']

            final_dir = os.path.join(out_dir, 'routed')
            subprocess.check_call([
                sys.executable, os.path.join(REPO, 'kicad', 'import_solution.py'),
                pass1_pcb, stitch_sol_path, final_dir,
            ], env=sub_env)
        else:
            final_dir = pass1_dir

        final_pcb = os.path.join(final_dir, 'F450-Silent4.kicad_pcb')
        diff_path = os.path.join(out_dir, 'drc_diff.json')
        subprocess.check_call([
            sys.executable, os.path.join(REPO, 'kicad', 'drc_diff.py'),
            os.path.join(base_dir, 'drc.rpt'),
            os.path.join(final_dir, 'drc.rpt'),
            '--json', diff_path,
        ], env=sub_env)
        with open(diff_path) as f:
            drc_diff = json.load(f)['summary']

    routed_sol = dict(sol, tracks=routed_tracks, vias=routed_vias)
    total_tracks = len(prob_d['tracks']) + len(routed_tracks)
    total_vias = len(prob_d['vias']) + len(routed_vias)

    png_all = os.path.join(out_dir, 'f450_routed.png')
    png_f = os.path.join(out_dir, 'f450_front.png')
    png_b = os.path.join(out_dir, 'f450_back.png')
    write_png(png_all, render(prob, routed_sol, ppm=14)[0])
    write_png(png_f, side_view(prob, routed_sol, ppm=14, side='F')[0])
    write_png(png_b, side_view(prob, routed_sol, ppm=14, side='B')[0])

    if a.signoff:
        print('==> Running physics sign-off (IR drop, SI, 3-D thermal, DFM)')
        if final_pcb is not None:
            asbuilt_path = os.path.join(out_dir, 'problem_asbuilt.json')
            subprocess.check_call([
                sys.executable, os.path.join(REPO, 'kicad', 'export.py'),
                final_pcb, asbuilt_path, '--footprints', '--physics', phys_src, '--fill',
            ], env=sub_env)
            with open(asbuilt_path) as f:
                asbuilt_d = json.load(f)
            _, rep, times = signoff.run(asbuilt_d, None, ('current', 'si', 'thermal', 'dfm'),
                                        backend=be, ir_pitch=0.15, th_pitch=0.50, log=lambda s: None)
        else:
            _, rep, times = signoff.run(prob_d, routed_sol, ('current', 'si', 'thermal', 'dfm'),
                                        backend=be, ir_pitch=0.15, th_pitch=0.50, log=lambda s: None)
        md_path = os.path.join(out_dir, 'signoff_report.md')
        with open(md_path, 'w') as f:
            f.write(rep.markdown('Example 08: F450-Silent4 Rev-A 6-Layer FOC ESC Sign-Off',
                                 [f'Backend: {be}', f'Times (s): {times}']))
        print(f'  signoff summary : {rep.summary()} ({md_path})')

    dt = time.perf_counter() - t0
    print(f'\nExample 08 (F450-Silent4 6L 4-in-1 FOC ESC, backend={be}): {dt:.1f} s')
    print(f'  routed copper   : {total_tracks} tracks, {total_vias} vias '
          f'(GND return vias added={rv["added"]}, unrouted={len(sol["unrouted"])}, conflicts={len(sol["conflicts"])})')
    if drc_diff is not None:
        print(f'  KiCad 7 DRC diff: new_errors={drc_diff["new_errors"]}, new_warnings={drc_diff["new_warnings"]}, '
              f'unconnected={drc_diff["unconnected"]}')
    print(f'  renders         : {png_all}, {png_f}, {png_b}')

    if sol['unrouted'] or sol['conflicts']:
        if a.max_iter >= 250 and a.pitch <= 0.05:
            raise SystemExit(1)
    if drc_diff is not None and (drc_diff['new_errors'] > 0 or drc_diff['unconnected'] > 0):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
