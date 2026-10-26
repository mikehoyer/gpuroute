"""GPU selection for parallel gpuroute runs on trogdor (25 Oct 2026, owner: "Let GPU route use both GPUs if they're
available").

HIP_VISIBLE_DEVICES index -> card, checked with gpuroute's HIP device query (GpuCore.device):
  1 -> PCI 23:00 (rocm-smi GPU[1]): the routing card, always used;
  0 -> PCI 03:00 (rocm-smi GPU[0]): drives the desktop and the openEMS sims; used only when no openEMS / fe_sim /
       fea_gpu process runs, its use is < 20 % and >= 6 GiB of its VRAM is free.
A route is byte-identical on either card (tests/test_devices.py). Never ROCR_VISIBLE_DEVICES; clocks untouched.
GPUROUTE_DEVICES = auto (default) | 1 | 0,1 | ... overrides.
"""
import os
import re
import subprocess


def gpu0_status():
    """(usable, reason) for GPU 0 (PCI 03:00)."""
    ps = subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True).stdout.splitlines()
    me = {str(os.getpid()), str(os.getppid())}
    sims = [l for l in ps if l.split(None, 1)[0] not in me and any(k in l for k in ('openEMS', 'fe_sim', 'fea_gpu'))]
    if sims:
        return False, f'{len(sims)} openEMS / fe_sim / fea_gpu process(es)'
    try:
        q = subprocess.run(['rocm-smi', '--showuse', '--showmeminfo', 'vram'], capture_output=True, text=True,
                           timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False, 'rocm-smi failed'
    u = re.search(r'GPU\[0\]\s*: GPU use \(%\): (\d+)', q)
    t = re.search(r'GPU\[0\]\s*: VRAM Total Memory \(B\): (\d+)', q)
    m = re.search(r'GPU\[0\]\s*: VRAM Total Used Memory \(B\): (\d+)', q)
    if not (u and t and m):
        return False, 'no rocm-smi reading'
    use, free = int(u.group(1)), (int(t.group(1)) - int(m.group(1))) / 2 ** 30
    if use >= 20:
        return False, f'use {use} %'
    if free < 6.0:
        return False, f'{free:.1f} GiB VRAM free'
    return True, f'use {use} %, {free:.1f} GiB free, no sims'


def devices():
    """HIP device indexes to use, and why."""
    want = os.environ.get('GPUROUTE_DEVICES', 'auto').strip().lower()
    if want != 'auto':
        return [int(x) for x in want.split(',') if x.strip()], 'GPUROUTE_DEVICES'
    ok, why = gpu0_status()
    return ([1, 0] if ok else [1]), ('GPU 0 also: ' if ok else 'GPU 0 not used: ') + why
