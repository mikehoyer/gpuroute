#!/usr/bin/env python3
"""25 Oct 2026 (owner: 'Let GPU route use both GPUs if they're available'): the same route on trogdor's two cards
(HIP_VISIBLE_DEVICES=0 -> PCI 03:00, the desktop / openEMS card; 1 -> PCI 23:00, the routing card; both gfx1100)
gives a byte-identical solution.json, so best-of-N runs can be spread over both without changing the result.

    python3 tests/test_devices.py [problem.json]      (default tests/carrier24; skipped when GPU 0 is busy)

GPU 0 is used only when no openEMS / fe_sim / fea_gpu process runs, its use is < 20 % and >= 6 GiB VRAM is free.
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ARGS = ('--param max_iter=200 --param hist_inc=3.5 --param pref=-,v --param wrong_way=1.3 --param diag_cost=1.6 '
        '--param pour_penalty=3.0 --pour-net /+5V --param via_cost=4.0 --param b45=0.8 --param b90=2.0 '
        '--param bexit=0.8 --param polish=1 --param polish_passes=2 --param polish_via_cost=10 --param clean=1 '
        '--param chamfer_mm=0.5 --param stair_mm=0.15 --param repath=1 --param bus_space=1 --param decap_first=1 '
        '--param via_head=1')


def gpu0_free():
    ps = subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True).stdout.splitlines()
    me = {str(os.getpid()), str(os.getppid())}
    if any(k in l for l in ps if l.split(None, 1)[0] not in me for k in ('openEMS', 'fe_sim', 'fea_gpu')):
        return False, 'an openEMS / fe_sim / fea_gpu process runs'
    q = subprocess.run(['rocm-smi', '--showuse', '--showmeminfo', 'vram'], capture_output=True, text=True).stdout
    u = re.search(r'GPU\[0\]\s*: GPU use \(%\): (\d+)', q)
    t = re.search(r'GPU\[0\]\s*: VRAM Total Memory \(B\): (\d+)', q)
    m = re.search(r'GPU\[0\]\s*: VRAM Total Used Memory \(B\): (\d+)', q)
    if not (u and t and m):
        return False, 'no rocm-smi reading'
    free = (int(t.group(1)) - int(m.group(1))) / 2 ** 30
    return (int(u.group(1)) < 20 and free >= 6.0), f'use {u.group(1)} %, {free:.1f} GiB free'


def main():
    prob = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'carrier24', 'problem.json')
    ok0, why = gpu0_free()
    if not ok0:
        print(f'test_devices: SKIP (GPU 0 busy: {why})')
        return 0
    out = tempfile.mkdtemp(prefix='gpuroute-dev-')
    procs, sols = [], []
    for dev in (1, 0):
        sol = os.path.join(out, f'solution_{dev}.json')
        env = dict(os.environ, HIP_VISIBLE_DEVICES=str(dev))
        env.pop('ROCR_VISIBLE_DEVICES', None)
        procs.append(subprocess.Popen([sys.executable, '-m', 'gpuroute.route', prob, sol, '--backend', 'hip'] +
                                      ARGS.split(), cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True))
        sols.append(sol)
    logs = [p.communicate()[0] for p in procs]
    pci = [re.search(r'PCI ([0-9a-f:]+)', l).group(1) if re.search(r'PCI ([0-9a-f:]+)', l) else '?' for l in logs]
    same = all(os.path.exists(s) for s in sols) and open(sols[0], 'rb').read() == open(sols[1], 'rb').read()
    print(f'HIP 1 -> PCI {pci[0]}, HIP 0 -> PCI {pci[1]}; solution.json byte-identical: {same} ({out})')
    ok = same and pci == ['23:00', '03:00']
    print('test_devices:', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
