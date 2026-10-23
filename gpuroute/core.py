"""ctypes bindings to the compute cores: libgpuroute_cpu.so (C++ reference) and libgpuroute_cuda.so (CUDA).

Libraries are looked up in $GPUROUTE_BUILD (default: <repo>/build); the CPU one is compiled on first use with g++.
"""
import ctypes as C
import os
import subprocess

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.environ.get('GPUROUTE_BUILD', os.path.join(REPO, 'build'))

i32p, i64p, f32p, f64p, u8p = (C.POINTER(C.c_int32), C.POINTER(C.c_int64), C.POINTER(C.c_float),
                               C.POINTER(C.c_double), C.POINTER(C.c_uint8))


def _ptr(a, t):
    return a.ctypes.data_as(t) if a is not None else None


def build_cpu():
    os.makedirs(BUILD, exist_ok=True)
    src = os.path.join(REPO, 'csrc', 'cpu_core.cpp')
    so = os.path.join(BUILD, 'libgpuroute_cpu.so')
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(['g++', '-O3', '-march=native', '-std=c++17', '-shared', '-fPIC', '-o', so, src], check=True)
    return so


class CpuCore:
    name = 'cpu'

    def __init__(self):
        self.lib = C.CDLL(build_cpu())
        L = self.lib
        L.gr_capsule_cells.restype = C.c_int64
        L.gr_capsule_cells.argtypes = [C.c_int, C.c_int, C.c_double, C.c_double, C.c_double, C.c_int, f64p, i64p,
                                       C.c_int64]
        L.gr_search.restype = C.c_int
        L.gr_search.argtypes = [C.c_int, C.c_int, C.c_int, C.POINTER(i32p), C.POINTER(i32p), C.POINTER(f32p),
                                i32p, f32p, i32p, i32p, f32p, u8p, u8p,
                                C.c_int, C.c_float, C.c_float, C.c_float, C.c_float,
                                C.c_int, C.c_int, C.c_int, C.c_int,
                                C.c_int, i64p, C.c_int, i64p, i64p, C.c_int, f64p]

    def capsule_cells(self, grid, caps):
        caps = np.ascontiguousarray(caps, dtype=np.float64).reshape(-1, 5)
        if len(caps) == 0:
            return np.zeros(0, np.int64)
        cap = 1 << 16
        while True:
            out = np.empty(cap, np.int64)
            n = self.lib.gr_capsule_cells(grid.nx, grid.ny, grid.x0, grid.y0, grid.g, len(caps), _ptr(caps, f64p),
                                          _ptr(out, i64p), cap)
            if n >= 0:
                return out[:n]
            cap = -n

    def search(self, S, net, roi, src, tgt, pres, via_cost, wchange, g, plane_site=None, via_block=None):
        """S: dict of state arrays (see router.SearchState). Returns (path int64[], cost, expanded)."""
        src = np.ascontiguousarray(src, np.int64)
        tgt = np.ascontiguousarray(tgt, np.int64)
        i0, j0, i1, j1 = roi
        cap = max(4096, 8 * ((i1 - i0) + (j1 - j0)))
        out = np.zeros(2, np.float64)
        while True:
            path = np.empty(cap, np.int64)
            n = self.lib.gr_search(S['nx'], S['ny'], S['ns'], S['own_p'], S['cnt_p'], S['hist_p'],
                                   _ptr(S['state_layer'], i32p), _ptr(S['factor'], f32p),
                                   _ptr(S['own_via'], i32p), _ptr(S['cnt_via'], i32p), _ptr(S['hist_via'], f32p),
                                   _ptr(plane_site, u8p), _ptr(via_block, u8p), net, pres, via_cost, wchange, g, i0, j0, i1, j1,
                                   len(src), _ptr(src, i64p), len(tgt), _ptr(tgt, i64p), _ptr(path, i64p), cap,
                                   _ptr(out, f64p))
            if n >= 0:
                return path[:n][::-1].copy(), float(out[0]), int(out[1])
            cap *= 4


def ptr_array(arrs, t):
    """Array of pointers to the given numpy arrays (kept alive by the caller)."""
    P = (t * len(arrs))()
    for k, a in enumerate(arrs):
        P[k] = _ptr(a, t) if a is not None else C.cast(None, t)
    return P
