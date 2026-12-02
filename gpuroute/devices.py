"""GPU device discovery and selection for parallel gpuroute runs.

Set ``GPUROUTE_DEVICES`` to a comma-separated list of device indices (e.g. ``0`` or ``0,1``) to pin devices
explicitly, or leave it as ``auto`` (default) to select available GPUs that are mostly idle (< 20 % utilization
and >= 6 GiB free VRAM) via ``rocm-smi`` (HIP) or ``nvidia-smi`` (CUDA).
"""
import os
import re
import subprocess


def _rocm_devices(max_use=20, min_free_gib=6.0):
    try:
        q = subprocess.run(['rocm-smi', '--showuse', '--showmeminfo', 'vram'],
                           capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    uses = {int(m.group(1)): int(m.group(2)) for m in re.finditer(r'GPU\[(\d+)\]\s*: GPU use \(%\): (\d+)', q)}
    tots = {int(m.group(1)): int(m.group(2)) for m in re.finditer(r'GPU\[(\d+)\]\s*: VRAM Total Memory \(B\): (\d+)', q)}
    used = {int(m.group(1)): int(m.group(2)) for m in re.finditer(r'GPU\[(\d+)\]\s*: VRAM Total Used Memory \(B\): (\d+)', q)}
    idxs = sorted(set(uses) | set(tots))
    if not idxs:
        return None
    free_devs, busy = [], []
    for i in idxs:
        u = uses.get(i, 100)
        free_gib = (tots.get(i, 0) - used.get(i, 0)) / (2 ** 30)
        if u < max_use and free_gib >= min_free_gib:
            free_devs.append(i)
        else:
            busy.append(f'GPU {i}: use {u} %, {free_gib:.1f} GiB free')
    return idxs, free_devs, busy


def _cuda_devices(max_use=20, min_free_gib=6.0):
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.free',
                              '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=15).stdout.strip().splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return None
    idxs, free_devs, busy = [], [], []
    for line in out:
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 3:
            continue
        try:
            i, u, free_mib = int(parts[0]), int(parts[1]), float(parts[2])
        except ValueError:
            continue
        idxs.append(i)
        free_gib = free_mib / 1024.0
        if u < max_use and free_gib >= min_free_gib:
            free_devs.append(i)
        else:
            busy.append(f'GPU {i}: use {u} %, {free_gib:.1f} GiB free')
    return (idxs, free_devs, busy) if idxs else None


def detect_backend():
    """Return ('cuda' | 'hip' | 'cpu') based on available hardware AND compiler toolchains."""
    from .gpu import find_hipcc, find_nvcc
    if _cuda_devices() is not None:
        try:
            find_nvcc()
            return 'cuda'
        except (FileNotFoundError, RuntimeError, OSError):
            pass
    if _rocm_devices() is not None:
        try:
            find_hipcc()
            return 'hip'
        except (FileNotFoundError, RuntimeError, OSError):
            pass
    return 'cpu'


def devices(backend='auto'):
    """Return (list_of_device_indices, reason_string) for parallel GPU runs."""
    want = os.environ.get('GPUROUTE_DEVICES', 'auto').strip().lower()
    if want != 'auto':
        return [int(x) for x in want.split(',') if x.strip()], 'GPUROUTE_DEVICES'
    info = None
    if backend in ('auto', 'hip'):
        info = _rocm_devices()
    if info is None and backend in ('auto', 'cuda'):
        info = _cuda_devices()
    if info is None:
        return [0], 'no GPU telemetry tool available (defaulting to device 0)'
    idxs, free_devs, busy = info
    if free_devs:
        why = f'{len(free_devs)} of {len(idxs)} GPU(s) free'
        if busy:
            why += ' (skipped: ' + '; '.join(busy) + ')'
        return free_devs, why
    # All GPUs busy: fall back to the last device (typically non-display on dual-GPU hosts)
    return [idxs[-1]], f'all GPUs busy, falling back to GPU {idxs[-1]} (' + '; '.join(busy) + ')'
