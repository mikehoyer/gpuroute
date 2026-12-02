#!/usr/bin/env python3
"""Multi-GPU determinism check: when >= 2 GPUs are available and idle, routing the same board concurrently on
two devices must produce byte-identical solution.json files.

    python3 tests/test_devices.py [problem.json] [--backend hip|cuda]
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

ARGS = ('--param max_iter=200 --param hist_inc=3.5 --param pref=-,v --param wrong_way=1.3 --param diag_cost=1.6 '
        '--param pour_penalty=3.0 --pour-net /+5V --param via_cost=4.0 --param b45=0.8 --param b90=2.0 '
        '--param bexit=0.8 --param polish=1 --param polish_passes=2 --param polish_via_cost=10 --param clean=1 '
        '--param chamfer_mm=0.5 --param stair_mm=0.15 --param repath=1 --param bus_space=1 --param decap_first=1 '
        '--param via_head=1')


def main():
    from gpuroute.devices import detect_backend, devices
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('problem', nargs='?', default=os.path.join(HERE, 'carrier24', 'problem.json'))
    ap.add_argument('--backend', default=None, choices=('hip', 'cuda'))
    a = ap.parse_args()
    backend = a.backend or detect_backend()
    if backend == 'cpu':
        print('test_devices: SKIP (no GPU backend detected)')
        return 0
    devs, why = devices()
    if len(devs) < 2:
        print(f'test_devices: SKIP (need >= 2 idle GPUs, got {devs}: {why})')
        return 0
    d0, d1 = devs[0], devs[1]
    with tempfile.TemporaryDirectory(prefix='gpuroute-dev-') as out:
        procs, sols = [], []
        for dev in (d0, d1):
            sol = os.path.join(out, f'solution_{dev}.json')
            env = dict(os.environ)
            if backend == 'hip':
                env['HIP_VISIBLE_DEVICES'] = str(dev)
                env.pop('ROCR_VISIBLE_DEVICES', None)
            else:
                env['CUDA_VISIBLE_DEVICES'] = str(dev)
            procs.append(subprocess.Popen([sys.executable, '-m', 'gpuroute.route', a.problem, sol,
                                           '--backend', backend] + ARGS.split(), cwd=REPO, env=env,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
            sols.append(sol)
        logs = [p.communicate()[0] for p in procs]
        pci = [re.search(r'PCI ([0-9a-f:]+)', l).group(1) if re.search(r'PCI ([0-9a-f:]+)', l) else '?' for l in logs]
        same = (all(os.path.exists(s) for s in sols)
                and open(sols[0], 'rb').read() == open(sols[1], 'rb').read())
        print(f'{backend} {d0} -> PCI {pci[0]}, {backend} {d1} -> PCI {pci[1]}; solution.json byte-identical: {same}')
        ok = same and (pci[0] != pci[1] or '?' in pci)
        print('test_devices:', 'PASS' if ok else 'FAIL')
        return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
