"""ctypes bindings to the compute cores: libgpuroute_cpu.{so,dylib,dll} (C++ reference) and libgpuroute_cuda/hip.so.

When installed from a binary wheel, a precompiled CPU library under gpuroute/_lib/ is loaded directly without
requiring a C++ compiler. Otherwise, the CPU library is compiled on first use into $GPUROUTE_BUILD (default:
<repo>/build for editable checkouts, else ~/.cache/gpuroute/build).
"""
import ctypes as C
import hashlib
import os
import shutil
import subprocess
import sys

import numpy as np

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(PKG_DIR)


def _lib_ext():
    if sys.platform == 'win32':
        return '.dll'
    if sys.platform == 'darwin':
        return '.dylib'
    return '.so'


def _find_prebuilt_cpu():
    if os.environ.get('GPUROUTE_FORCE_JIT'):
        return None
    p = os.path.join(PKG_DIR, '_lib', f'libgpuroute_cpu{_lib_ext()}')
    return p if os.path.isfile(p) else None


def _find_csrc():
    for d in (os.path.join(REPO, 'csrc'), os.path.join(PKG_DIR, '_csrc')):
        if os.path.isfile(os.path.join(d, 'cpu_core.cpp')):
            return d
    return None


def _default_build_dir():
    if os.environ.get('GPUROUTE_BUILD'):
        return os.environ['GPUROUTE_BUILD']
    repo_csrc = os.path.join(REPO, 'csrc', 'cpu_core.cpp')
    if os.path.isfile(repo_csrc):
        repo_build = os.path.join(REPO, 'build')
        probe = repo_build if os.path.exists(repo_build) else REPO
        if os.access(probe, os.W_OK):
            return repo_build
    cache = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
    return os.path.join(cache, 'gpuroute', 'build')


def _files_hash(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, 'rb') as f:
            h.update(f.read())
    return h.hexdigest()[:16]


CSRC = _find_csrc()
BUILD = _default_build_dir()

i32p, i64p, f32p, f64p, u8p, u32p = (C.POINTER(C.c_int32), C.POINTER(C.c_int64), C.POINTER(C.c_float),
                                     C.POINTER(C.c_double), C.POINTER(C.c_uint8), C.POINTER(C.c_uint32))


def _ptr(a, t):
    return a.ctypes.data_as(t) if a is not None else None


def _default_cxx():
    if os.environ.get('CXX'):
        return os.environ['CXX']
    if sys.platform == 'darwin':
        return shutil.which('clang++') or shutil.which('g++') or 'clang++'
    if sys.platform == 'win32':
        return shutil.which('cl') or shutil.which('g++') or shutil.which('clang++') or 'g++'
    return shutil.which('g++') or shutil.which('clang++') or 'g++'


def build_cpu():
    prebuilt = _find_prebuilt_cpu()
    if prebuilt is not None:
        return prebuilt
    if CSRC is None:
        raise FileNotFoundError(f'native sources (csrc/) and prebuilt library (_lib/) not found beside {PKG_DIR}')
    os.makedirs(BUILD, exist_ok=True)
    src = os.path.join(CSRC, 'cpu_core.cpp')
    ext = _lib_ext()
    so = os.path.join(BUILD, f'libgpuroute_cpu{ext}')
    meta_path = so + '.meta'
    cxx = _default_cxx()
    meta = f'{cxx}|{_files_hash([src])}'
    if os.path.exists(so):
        try:
            with open(meta_path) as f:
                if f.read().strip() == meta:
                    return so
        except OSError:
            if os.path.getmtime(so) >= os.path.getmtime(src):
                return so
    # no FMA contraction: the static-map geometry must match numpy's float64 bit for bit
    tmp = f'{so}.tmp.{os.getpid()}{ext}'
    try:
        if sys.platform == 'win32' and os.path.basename(cxx).lower().startswith('cl'):
            cmd = [cxx, '/nologo', '/O2', '/MT', '/fp:precise', '/std:c++17', '/EHsc', '/LD',
                   '/D_CRT_SECURE_NO_WARNINGS', src, f'/Fe:{tmp}']
        elif sys.platform == 'darwin':
            cmd = [cxx, '-O3', '-ffp-contract=off', '-std=c++17', '-dynamiclib', '-fPIC', '-o', tmp, src]
        elif sys.platform == 'win32':
            cmd = [cxx, '-O3', '-ffp-contract=off', '-std=c++17', '-shared', '-static',
                   '-static-libgcc', '-static-libstdc++', '-o', tmp, src]
        else:
            cmd = [cxx, '-O3', '-march=native', '-ffp-contract=off', '-std=c++17', '-shared', '-fPIC',
                   '-o', tmp, src]
        subprocess.run(cmd, check=True)
        os.replace(tmp, so)
        with open(meta_path, 'w') as f:
            f.write(meta + '\n')
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
    return so


_LIB = None


def cpu_lib():
    """The CPU core library with the model-building entry points declared (shared by Model and CpuCore)."""
    global _LIB
    if _LIB is None:
        L = C.CDLL(build_cpu())
        L.gr_static_copper.restype = None
        L.gr_static_copper.argtypes = [C.c_int, C.c_int, C.c_double, C.c_double, C.c_double, C.c_int, C.c_int, f64p,
                                       f64p, f64p, i32p, C.c_int, f64p, f64p, C.c_double, C.c_double, C.c_double,
                                       C.c_int, i32p, i32p, i32p, u8p, f64p, f64p, i32p, f64p, i32p, i32p]
        L.gr_static_holes.restype = None
        L.gr_static_holes.argtypes = [C.c_int, C.c_int, C.c_double, C.c_double, C.c_double, C.c_int, C.c_int, f64p,
                                      f64p, f64p, C.c_double, C.c_double, C.c_double, C.c_double, C.c_int, u8p, f64p,
                                      f64p, i32p, f64p, i32p, i32p]
        L.gr_static_copper_hdi.restype = None
        L.gr_static_copper_hdi.argtypes = [
            C.c_int, C.c_int, C.c_double, C.c_double, C.c_double, C.c_int, C.c_int, C.c_int,
            f64p, f64p, f64p, u32p, u8p, i32p, C.c_int, f64p, f64p, C.c_double, C.c_double, C.c_double,
            C.c_int, i32p, i32p, i32p, i32p, u8p, f64p, f64p, i32p, f64p, i32p, i32p,
        ]
        L.gr_static_holes_hdi.restype = None
        L.gr_static_holes_hdi.argtypes = [
            C.c_int, C.c_int, C.c_double, C.c_double, C.c_double, C.c_int, C.c_int, C.c_int,
            f64p, f64p, f64p, u32p, i32p, i32p, u8p, u8p,
            C.c_double, C.c_double, C.c_double, C.c_double, C.c_int,
            u8p, u32p, i32p, i32p, u8p, i32p, f64p, f64p, i32p, f64p, i32p, i32p,
        ]
        L.gr_label.restype = C.c_int32
        L.gr_label.argtypes = [C.c_int, C.c_int, u8p, i32p]
        L.gr_region_dist.restype = None
        L.gr_region_dist.argtypes = [C.c_double, C.c_double, C.c_double, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
                                     i32p, f64p, f64p, u8p, f64p]
        _LIB = L
    return _LIB


def label4(mask):
    """4-connected component labels of a 2-D bool mask (C++): (labels int32, count)."""
    m = np.ascontiguousarray(mask, np.uint8)
    lab = np.empty(m.shape, np.int32)
    n = cpu_lib().gr_label(m.shape[1], m.shape[0], _ptr(m, u8p), _ptr(lab, i32p))
    return lab, int(n)


def region_dist(grid, win, region):
    """geom.poly_region_dist over grid window (i0, j0, i1, j1), in C++: (dist, inside, boundary dist) [h, w]."""
    i0, j0, i1, j1 = win
    loops = [np.asarray(region['outer'], np.float64)] + [np.asarray(h, np.float64) for h in region.get('holes', [])]
    npts = np.array([len(l) for l in loops], np.int32)
    pts = np.ascontiguousarray(np.concatenate(loops).reshape(-1))
    sh = (max(0, j1 - j0), max(0, i1 - i0))
    d, ins, db = np.empty(sh), np.empty(sh, np.uint8), np.empty(sh)
    if sh[0] and sh[1]:
        cpu_lib().gr_region_dist(grid.x0, grid.y0, grid.g, i0, j0, i1, j1, len(loops), _ptr(npts, i32p),
                                 _ptr(pts, f64p), _ptr(d, f64p), _ptr(ins, u8p), _ptr(db, f64p))
    return d, ins.astype(bool), db


class CpuCore:
    name = 'cpu'

    def __init__(self, threads=1):
        self.threads = threads
        self.pool = None
        if threads > 1:
            from concurrent.futures import ThreadPoolExecutor
            self.pool = ThreadPoolExecutor(threads)      # ctypes releases the GIL during gr_search
        self.lib = cpu_lib()
        L = self.lib
        L.gr_capsule_cells.restype = C.c_int64
        L.gr_capsule_cells.argtypes = [C.c_int, C.c_int, C.c_double, C.c_double, C.c_double, C.c_int, f64p, i64p,
                                       C.c_int64]
        L.gr_capsule_spans.restype = C.c_int64
        L.gr_capsule_spans.argtypes = [C.c_int, C.c_int, C.c_double, C.c_double, C.c_double, C.c_int, f64p, i32p,
                                       C.c_int64]
        L.gr_capsule_hit.restype = None
        L.gr_capsule_hit.argtypes = [C.c_int, C.c_int, C.c_double, C.c_double, C.c_double, C.c_int, f64p, C.c_int64,
                                     i64p, u8p]
        L.gr_spans_mask.restype = None
        L.gr_spans_mask.argtypes = [i32p, C.c_int64, C.c_int, C.c_int, C.c_int, C.c_int, u8p]
        L.gr_span_add.restype = None
        L.gr_span_add.argtypes = [i32p, C.c_int, i32p, C.c_int64, C.c_int32]
        L.gr_stamp.restype = C.c_int64
        L.gr_stamp.argtypes = [C.c_int, C.c_int, C.c_double, C.c_double, C.c_double, C.c_int, f64p, C.c_int, f64p,
                               C.c_int, f64p, C.c_int, C.c_double, C.c_double, C.c_double, C.c_double, C.c_double,
                               i32p, i32p, C.c_int32, i32p, C.c_int64]
        L.gr_stamp_hdi.restype = C.c_int64
        L.gr_stamp_hdi.argtypes = [
            C.c_int, C.c_int, C.c_double, C.c_double, C.c_double, C.c_int, f64p, C.c_int, f64p,
            C.c_int, C.c_int, C.c_int, i32p, u32p, f64p, f64p,
            C.c_double, C.c_double, C.c_double, i32p, i32p, C.c_int32, i32p, C.c_int64,
        ]
        L.gr_apply_spans.restype = None
        L.gr_apply_spans.argtypes = [C.c_int, C.c_int, C.c_int, C.c_int, i32p, i32p, i32p, C.c_int64, C.c_int32]
        L.gr_apply_spans_hdi.restype = None
        L.gr_apply_spans_hdi.argtypes = [C.c_int, C.c_int, C.c_int, C.c_int, i32p, i32p, i32p, C.c_int64, C.c_int32]
        L.gr_smooth_run.restype = C.c_int64
        L.gr_smooth_run.argtypes = [C.c_int, i32p, i32p, C.c_int, C.c_int, i32p, u8p, i32p, C.c_int64]
        L.gr_search.restype = C.c_int
        L.gr_search.argtypes = [
            C.c_int, C.c_int, C.c_int, C.c_int,
            C.POINTER(i32p), C.POINTER(i32p), C.POINTER(f32p),
            i32p, i32p, f32p, f32p,
            C.POINTER(i32p), C.POINTER(i32p), C.POINTER(f32p),
            u32p, u32p, f32p, u32p, u8p, C.c_int, u8p,
            C.c_int, C.c_float, C.c_float, C.c_float,
            C.c_int, C.c_int, C.c_int, C.c_int, i32p, C.c_int,
            C.c_int, i64p, C.c_int, i64p, i64p, C.c_int, f64p,
        ]
        L.gr_search_dir.restype = C.c_int
        L.gr_search_dir.argtypes = [
            C.c_int, C.c_int, C.c_int, C.c_int,
            C.POINTER(i32p), C.POINTER(i32p), C.POINTER(f32p),
            i32p, i32p, f32p, f32p,
            C.POINTER(i32p), C.POINTER(i32p),
            u32p, u32p, f32p, u32p, u8p, C.c_int,
            C.c_int, C.c_float, C.c_float, C.c_float, C.c_float, C.c_float, C.c_int, C.c_float,
            C.c_int, C.c_int, C.c_int, C.c_int, i32p, C.c_int,
            C.c_int, i64p, u8p, C.c_int, i64p, u8p, i64p, C.c_int, f64p,
        ]

    def search_dir(self, S, net, roi, src, tgt, via_cost, wchange, g, b45, b90, bexit, plane_site=None,
                   via_block=None, tbox=None, smask=None, tmask=None, pres=0.0, via_head=0, vt_cost=None):
        """Direction-aware search (polish pass, hard occupancy). Returns (path int64[], cost, expanded)."""
        src = np.ascontiguousarray(src, np.int64)
        tgt = np.ascontiguousarray(tgt, np.int64)
        smask = np.ascontiguousarray(smask, np.uint8) if smask is not None else None
        tmask = np.ascontiguousarray(tmask, np.uint8) if tmask is not None else None
        ps = np.ascontiguousarray(plane_site, np.uint32) if plane_site is not None else None
        vb = np.ascontiguousarray(via_block, np.uint8) if via_block is not None else None
        vb_nvt = 0 if vb is None else (vb.shape[0] if vb.ndim == 3 else 1)
        vtc = np.ascontiguousarray(vt_cost if vt_cost is not None else S['vt_cost_mult'] * float(via_cost), np.float32)
        i0, j0, i1, j1 = roi
        cap = max(4096, 8 * ((i1 - i0) + (j1 - j0)))
        out = np.zeros(2, np.float64)
        while True:
            path = np.empty(cap, np.int64)
            n = self.lib.gr_search_dir(
                S['nx'], S['ny'], S['ns'], S['nvt'],
                S['own_p'], S['cnt_p'], S['hist_p'],
                _ptr(S['state_layer'], i32p), _ptr(S['state_phys'], i32p),
                _ptr(S['factor'], f32p), _ptr(S['dirf'], f32p),
                S['own_via_p'], S['cnt_via_p'],
                _ptr(S['vt_rl_mask'], u32p), _ptr(S['vt_plane_mask'], u32p), _ptr(vtc, f32p),
                _ptr(ps, u32p), _ptr(vb, u8p), vb_nvt,
                net, wchange, g, b45, b90, bexit, int(via_head), pres,
                i0, j0, i1, j1, _ptr(tbox, i32p), _nbox(tbox),
                len(src), _ptr(src, i64p), _ptr(smask, u8p),
                len(tgt), _ptr(tgt, i64p), _ptr(tmask, u8p), _ptr(path, i64p), cap, _ptr(out, f64p),
            )
            if n >= 0:
                return path[:n][::-1].copy(), float(out[0]), int(out[1])
            cap *= 4

    def stamp(self, grid, segs, vias, rcp, nr, vrB, vdB, hc, h2h, margin, cnt_trk, cnt_via, delta):
        """Legacy single-via-type stamp (kept for tests/test_stamp.py)."""
        segs = np.ascontiguousarray(segs, np.float64).reshape(-1, 6)
        vias = np.ascontiguousarray(vias, np.float64).reshape(-1, 2)
        rcp = np.ascontiguousarray(rcp, np.float64)
        cap = 1 << 15
        while True:
            out = np.empty((cap, 4), np.int32)
            n = self.lib.gr_stamp(grid.nx, grid.ny, grid.x0, grid.y0, grid.g, len(segs), _ptr(segs, f64p), len(vias),
                                  _ptr(vias, f64p), len(rcp), _ptr(rcp, f64p), nr, vrB, vdB, hc, h2h, margin,
                                  _ptr(cnt_trk, i32p), _ptr(cnt_via, i32p), delta, _ptr(out, i32p), cap)
            if n >= 0:
                return out[:n].copy()
            cap = -n

    def stamp_hdi(self, grid, segs, vias, nrc, nr, nvt, rl_phys, vt_pmask, rcp_trk, rcp_via,
                  hc, h2h, margin, cnt_trk, cnt_via_vt, delta):
        """HDI multi-via-type stamp: segs [n, 6], vias [m, 6] (x, y, vr, dr, phys_mask, flags)."""
        segs = np.ascontiguousarray(segs, np.float64).reshape(-1, 6)
        vias = np.ascontiguousarray(vias, np.float64).reshape(-1, 6)
        rl_phys = np.ascontiguousarray(rl_phys, np.int32)
        vt_pmask = np.ascontiguousarray(vt_pmask, np.uint32)
        rcp_trk = np.ascontiguousarray(rcp_trk, np.float64).reshape(nrc, 2)
        rcp_via = np.ascontiguousarray(rcp_via, np.float64).reshape(nrc * nvt, 3)
        cap = 1 << 15
        while True:
            out = np.empty((cap, 4), np.int32)
            n = self.lib.gr_stamp_hdi(
                grid.nx, grid.ny, grid.x0, grid.y0, grid.g,
                len(segs), _ptr(segs, f64p), len(vias), _ptr(vias, f64p),
                nrc, nr, nvt, _ptr(rl_phys, i32p), _ptr(vt_pmask, u32p),
                _ptr(rcp_trk, f64p), _ptr(rcp_via, f64p),
                hc, h2h, margin, _ptr(cnt_trk, i32p), _ptr(cnt_via_vt, i32p), delta, _ptr(out, i32p), cap,
            )
            if n >= 0:
                return out[:n].copy()
            cap = -n

    def apply_spans(self, grid, nrc, nr, cnt_trk, cnt_via, spans, delta, nvt=1):
        sp = np.ascontiguousarray(spans, np.int32)
        self.lib.gr_apply_spans_hdi(grid.nx, grid.ny, nrc * nr, nrc * nvt, _ptr(cnt_trk, i32p),
                                    _ptr(cnt_via, i32p), _ptr(sp, i32p), len(sp), delta)

    def smooth_run(self, nx, own2d, cnt2d, net, run, fixed):
        """C++ smoothing of one run (see gr_smooth_run): run int32 [n, 2] (i, j), fixed uint8 [n] -> int32 [m, 2]."""
        run = np.ascontiguousarray(run, np.int32)
        fixed = np.ascontiguousarray(fixed, np.uint8)
        cap = 4 * len(run) + 64
        while True:
            out = np.empty((cap, 2), np.int32)
            n = self.lib.gr_smooth_run(nx, _ptr(own2d, i32p), _ptr(cnt2d, i32p), net, len(run), _ptr(run, i32p),
                                       _ptr(fixed, u8p), _ptr(out, i32p), cap)
            if n >= 0:
                return out[:n]
            cap *= 4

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

    def capsule_spans(self, grid, caps):
        """Union of capsules as int32 row spans [(j, i0, i1)] (inclusive), merged per row."""
        caps = np.ascontiguousarray(caps, dtype=np.float64).reshape(-1, 5)
        if len(caps) == 0:
            return np.zeros((0, 3), np.int32)
        cap = 1 << 14
        while True:
            out = np.empty((cap, 3), np.int32)
            n = self.lib.gr_capsule_spans(grid.nx, grid.ny, grid.x0, grid.y0, grid.g, len(caps), _ptr(caps, f64p),
                                          _ptr(out, i32p), cap)
            if n >= 0:
                return out[:n]
            cap = -n

    def capsule_hit(self, grid, caps, cells):
        """Bool mask [len(cells)] for which sorted flat cell indices lie inside any capsule."""
        caps = np.ascontiguousarray(caps, dtype=np.float64).reshape(-1, 5)
        cells = np.ascontiguousarray(cells, dtype=np.int64)
        out = np.zeros(len(cells), dtype=np.uint8)
        if len(caps) and len(cells):
            self.lib.gr_capsule_hit(grid.nx, grid.ny, grid.x0, grid.y0, grid.g, len(caps), _ptr(caps, f64p),
                                    len(cells), _ptr(cells, i64p), _ptr(out, u8p))
        return out.astype(bool)

    def span_add(self, arr2d, spans, delta):
        assert arr2d.dtype == np.int32 and arr2d.flags['C_CONTIGUOUS']
        self.lib.gr_span_add(_ptr(arr2d, i32p), arr2d.shape[1], _ptr(np.ascontiguousarray(spans), i32p),
                             len(spans), delta)

    def spans_mask(self, spans, roi, out2d):
        i0, j0, i1, j1 = roi
        self.lib.gr_spans_mask(_ptr(np.ascontiguousarray(spans), i32p), len(spans), i0, j0, i1, j1, _ptr(out2d, u8p))

    def search(self, S, net, roi, src, tgt, pres, via_cost, wchange, g, plane_site=None, via_block=None,
               tbox=None, own_sub=None, vt_cost=None):
        """S: dict of state arrays (see router.S). Returns (path int64[], cost, expanded)."""
        src = np.ascontiguousarray(src, np.int64)
        tgt = np.ascontiguousarray(tgt, np.int64)
        ps = np.ascontiguousarray(plane_site, np.uint32) if plane_site is not None else None
        vb = np.ascontiguousarray(via_block, np.uint8) if via_block is not None else None
        vb_nvt = 0 if vb is None else (vb.shape[0] if vb.ndim == 3 else 1)
        vtc = np.ascontiguousarray(vt_cost if vt_cost is not None else S['vt_cost_mult'] * float(via_cost), np.float32)
        i0, j0, i1, j1 = roi
        cap = max(4096, 8 * ((i1 - i0) + (j1 - j0)))
        out = np.zeros(2, np.float64)
        while True:
            path = np.empty(cap, np.int64)
            n = self.lib.gr_search(
                S['nx'], S['ny'], S['ns'], S['nvt'],
                S['own_p'], S['cnt_p'], S['hist_p'],
                _ptr(S['state_layer'], i32p), _ptr(S['state_phys'], i32p),
                _ptr(S['factor'], f32p), _ptr(S['dirf'], f32p),
                S['own_via_p'], S['cnt_via_p'], S['hist_via_p'],
                _ptr(S['vt_rl_mask'], u32p), _ptr(S['vt_plane_mask'], u32p), _ptr(vtc, f32p),
                _ptr(ps, u32p), _ptr(vb, u8p), vb_nvt, _ptr(own_sub, u8p),
                net, pres, wchange, g,
                i0, j0, i1, j1, _ptr(tbox, i32p), _nbox(tbox),
                len(src), _ptr(src, i64p), len(tgt), _ptr(tgt, i64p), _ptr(path, i64p), cap, _ptr(out, f64p),
            )
            if n >= 0:
                return path[:n][::-1].copy(), float(out[0]), int(out[1])
            cap *= 4

    def run_jobs(self, router, jobs):
        p = router.p

        def one(j):
            vc = router.job_via_cost(j.net)
            vtc = router.vt_costs(vc)
            ps = router.m.plane_site.get(j.net) if j.plane else None
            vb = np.ascontiguousarray(j.vblock) if j.vblock is not None else None
            j.path, j.cost, exp = self.search(router.S(j.net), j.net, j.roi, j.src, j.tgt, j.pres, vc,
                                              p.wchange, router.m.grid.g, ps, vb, target_box(router, j), j.osub,
                                              vt_cost=vtc)
            return exp
        if self.pool and len(jobs) > 1:
            exp = sum(self.pool.map(one, jobs))
        else:
            exp = sum(one(j) for j in jobs)
        router.stats['expanded'] += exp


def _nbox(tbox):
    return 0 if tbox is None else len(tbox) // 4


def target_box(router, j, multi=True):
    """A* bound: target boxes int32 [n * 4] of (i0, j0, i1, j1), one per target island when the job lists them
    (j.tboxes), else the bounding box of all targets; None (no heuristic) when the plane is a target or the
    heuristic is switched off. multi=False: the single bounding box (GPU)."""
    if j.plane or not router.p.astar or len(j.tgt) == 0:
        return None
    if getattr(j, 'tboxes', None) is not None and multi:
        return np.ascontiguousarray(j.tboxes, np.int32).reshape(-1)
    c = j.tgt % router.N
    nx = router.m.grid.nx
    jj, ii = c // nx, c % nx
    return np.array([ii.min(), jj.min(), ii.max(), jj.max()], np.int32)


def ptr_array(arrs, t):
    """Array of pointers to the given numpy arrays (kept alive by the caller)."""
    P = (t * len(arrs))()
    for k, a in enumerate(arrs):
        P[k] = _ptr(a, t) if a is not None else C.cast(None, t)
    return P
