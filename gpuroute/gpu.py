"""ctypes binding to the GPU core (csrc/gpu_core.cu): libgpuroute_cuda.so (nvcc) or libgpuroute_hip.so (hipcc,
ROCm). One source for both through csrc/gpu_runtime.h. Same job interface as core.CpuCore.

The static maps are uploaded once (attach); count-map stamps are mirrored as span adds (on_stamp), history once
per PathFinder iteration (on_hist). Every batch of jobs runs in one call (one set of sweeps over all jobs' tiles).

Device: the runtime's visible devices (CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES), then
$GPUROUTE_DEVICE (index among the visible ones, default 0). Toolchains: $NVCC (default nvcc on PATH or
/usr/local/cuda/bin/nvcc), $GPUROUTE_CUDA_ARCH (auto-detected or native); $HIPCC (default $ROCM_PATH/bin/hipcc,
/opt/rocm/bin/hipcc, or hipcc on PATH), $GPUROUTE_HIP_ARCH (auto-detected via amdgpu-arch/rocminfo). The HIP
library gets an rpath to its ROCm lib directory so non-default ROCm installs resolve cleanly.
"""
import ctypes as C
import os
import re
import shutil
import subprocess

import numpy as np

from .core import BUILD, REPO, CpuCore, _ptr, i32p, i64p, f32p, u8p, target_box

NSMAX = 8
TILE = 16
SRC = [os.path.join(REPO, 'csrc', f) for f in ('gpu_core.cu', 'gpu_runtime.h')]


def _stale(so):
    return not os.path.exists(so) or os.path.getmtime(so) < max(os.path.getmtime(f) for f in SRC)


def find_nvcc():
    if os.environ.get('NVCC'):
        return os.environ['NVCC']
    found = shutil.which('nvcc')
    if found:
        return found
    default = '/usr/local/cuda/bin/nvcc'
    if os.path.exists(default):
        return default
    raise FileNotFoundError('nvcc not found (set $NVCC or add CUDA to PATH)')


def find_hipcc():
    if os.environ.get('HIPCC'):
        return os.environ['HIPCC']
    candidates = []
    if os.environ.get('ROCM_PATH'):
        candidates.append(os.path.join(os.environ['ROCM_PATH'], 'bin', 'hipcc'))
    candidates.append('/opt/rocm/bin/hipcc')
    found = shutil.which('hipcc')
    if found:
        candidates.append(found)
    candidates.append('/usr/bin/hipcc')
    for h in candidates:
        if os.path.exists(h):
            return h
    raise FileNotFoundError('hipcc not found (set $HIPCC or $ROCM_PATH)')


def detect_cuda_arch():
    if os.environ.get('GPUROUTE_CUDA_ARCH'):
        return os.environ['GPUROUTE_CUDA_ARCH']
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        if out and re.fullmatch(r'\d+\.\d+', out[0].strip()):
            return 'sm_' + out[0].strip().replace('.', '')
    except (OSError, subprocess.TimeoutExpired):
        pass
    return 'native'


def detect_hip_arch():
    if os.environ.get('GPUROUTE_HIP_ARCH'):
        return os.environ['GPUROUTE_HIP_ARCH']
    for cmd in (['amdgpu-arch'], ['rocminfo']):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        m = re.search(r'\bgfx[0-9a-f]+\b', out)
        if m:
            return m.group(0)
    return 'native'


def build_gpu(backend='cuda', arch=None):
    return build_lib(backend, 'gpu_core.cu', 'gpuroute', arch)


def build_lib(backend, src_name, lib_name, arch=None):
    """Compile csrc/<src_name> (+ gpu_runtime.h) into <BUILD>/lib<lib_name>_<backend>.so when stale."""
    os.makedirs(BUILD, exist_ok=True)
    so = os.path.join(BUILD, f'lib{lib_name}_{backend}.so')
    meta_path = so + '.meta'
    src = [os.path.join(REPO, 'csrc', src_name), SRC[1]]
    if backend == 'cuda':
        compiler = find_nvcc()
        arch = arch or detect_cuda_arch()
        cmd = [compiler, '-O3', f'-arch={arch}', '-std=c++17', '-shared', '-Xcompiler', '-fPIC', '-o', None, src[0]]
    elif backend == 'hip':
        compiler = find_hipcc()
        root = os.path.dirname(os.path.dirname(os.path.realpath(compiler)))
        arch = arch or detect_hip_arch()
        cmd = [compiler, '-O3', f'--offload-arch={arch}', '-std=c++17', '-shared', '-fPIC', '-o', None, src[0]]
        if root != '/usr':
            # clang searches /usr/include before the ROCm headers: a distribution HIP there would shadow this one
            lib = os.path.join(root, 'lib')
            cmd[1:1] = [f'--rocm-path={root}', '-isystem', os.path.join(root, 'include'), f'-L{lib}',
                        f'-Wl,-rpath,{lib}']
    else:
        raise ValueError(f'unknown GPU backend: {backend!r}')
    meta = f'{os.path.realpath(compiler)}|{arch}'
    if os.path.exists(so) and os.path.getmtime(so) >= max(os.path.getmtime(f) for f in src):
        try:
            with open(meta_path) as f:
                if f.read().strip() == meta:
                    return so
        except OSError:
            pass
    tmp = f'{so}.tmp.{os.getpid()}'
    cmd[cmd.index(None)] = tmp
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp, so)
        tmp_meta = f'{meta_path}.tmp.{os.getpid()}'
        with open(tmp_meta, 'w') as f:
            f.write(meta + '\n')
        os.replace(tmp_meta, meta_path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
    return so


def build_cuda(arch=None):
    return build_gpu('cuda', arch)


class JobC(C.Structure):
    _fields_ = [('i0', C.c_int32), ('j0', C.c_int32), ('w', C.c_int32), ('h', C.c_int32),
                ('net', C.c_int32), ('ns', C.c_int32), ('tiles_x', C.c_int32), ('tiles_y', C.c_int32),
                ('own_off', C.c_int64 * NSMAX), ('cnt_off', C.c_int64 * NSMAX), ('hist_off', C.c_int64 * NSMAX),
                ('state_layer', C.c_int32 * NSMAX), ('factor', C.c_float * NSMAX),
                ('dirf', (C.c_float * 3) * NSMAX),
                ('own_via_off', C.c_int64), ('cnt_via_off', C.c_int64), ('plane_off', C.c_int64),
                ('vblock_off', C.c_int64), ('st_off', C.c_int64), ('tgt_off', C.c_int64), ('tile_off', C.c_int64),
                ('pres', C.c_float), ('via_cost', C.c_float), ('wchange', C.c_float), ('g', C.c_float),
                ('tbox', C.c_int32 * 4), ('osub_off', C.c_int64)]


class GpuCore:
    name = 'gpu'

    def __init__(self, backend='cuda', device=None):
        self.name = backend
        self.cpu = CpuCore()                    # capsule rasterisation for stamps stays on the host
        self.lib = C.CDLL(build_gpu(backend))
        L = self.lib
        L.grc_backend.restype = C.c_char_p
        L.grc_set_device.argtypes = [C.c_int]
        dev = int(os.environ.get('GPUROUTE_DEVICE', '0')) if device is None else device
        if L.grc_device_count() <= dev:
            raise RuntimeError(f'{backend}: no GPU device {dev} ({L.grc_device_count()} visible)')
        if L.grc_set_device(dev):
            raise RuntimeError(f'{backend}: cannot select device {dev}')
        L.grc_init.argtypes = [C.c_int, C.c_int, i32p, C.c_size_t, i32p, C.c_size_t, C.c_size_t, u8p, C.c_size_t]
        L.grc_span_add.argtypes = [C.c_int, C.c_int64, C.c_int, i32p, C.c_int64, C.c_int32]
        L.grc_upload_hist.argtypes = [f32p, f32p]
        L.grc_span_add4.argtypes = [C.c_int, i32p, C.c_int64, C.c_int32]
        L.grc_upload_counts.argtypes = [i32p, i32p]
        L.grc_download_counts.argtypes = [i32p, i32p]
        L.grc_search_batch.argtypes = [C.c_int, C.POINTER(JobC), C.c_int64, C.c_int64, C.c_int64, i64p, i32p,
                                       C.c_int64,
                                       i64p, C.c_int64, u8p, C.c_int64, u8p, i64p, C.c_int64, C.c_int, i64p, i32p,
                                       f32p, i64p, C.c_float]
        L.grc_search_dir_batch.argtypes = [C.c_int, C.POINTER(JobC), C.c_int64, C.c_int64, C.c_int64,
                                           C.c_int64, i64p, i64p, u8p, i32p, C.c_int64, i64p, u8p,
                                           C.c_int64, u8p, i64p, C.c_int64, C.c_int, i64p, i32p, f32p, i64p,
                                           C.c_float, C.c_float, C.c_float, C.c_float, C.c_int]
        L.grc_device_info.argtypes = [C.c_char_p, C.c_int]
        buf = C.create_string_buffer(256)
        L.grc_device_info(buf, 256)
        self.device = buf.value.decode()
        self.router = None

    def capsule_cells(self, grid, caps):
        return self.cpu.capsule_cells(grid, caps)

    def capsule_spans(self, grid, caps):
        return self.cpu.capsule_spans(grid, caps)

    def capsule_hit(self, grid, caps, cells):
        return self.cpu.capsule_hit(grid, caps, cells)

    def smooth_run(self, *a):
        return self.cpu.smooth_run(*a)

    def stamp(self, *a):
        return self.cpu.stamp(*a)

    def apply_spans(self, *a):
        self.cpu.apply_spans(*a)

    def on_stamp4(self, spans, delta):
        sp = np.ascontiguousarray(spans, np.int32)
        r = self.lib.grc_span_add4(len(self.router.m.rcs) * self.router.m.nr, _ptr(sp, i32p), len(sp), delta)
        if r:
            raise RuntimeError(f'grc_span_add4 failed ({r})')

    def spans_mask(self, spans, roi, out2d):
        self.cpu.spans_mask(spans, roi, out2d)

    def span_add(self, arr2d, spans, delta):
        self.cpu.span_add(arr2d, spans, delta)

    def attach(self, router):
        M = router.m
        self.router = router
        self.N = M.grid.nx * M.grid.ny
        self.plane_idx = {}
        planes = []
        for net, m in M.plane_site.items():
            self.plane_idx[net] = len(planes)
            planes.append(m)
        pl = np.ascontiguousarray(np.stack(planes) if planes else np.zeros(1, np.uint8))
        self._keep = (np.ascontiguousarray(M.own_trk), np.ascontiguousarray(M.own_via), pl)
        r = self.lib.grc_init(M.grid.nx, M.grid.ny, _ptr(self._keep[0], i32p), M.own_trk.size,
                              _ptr(self._keep[1], i32p), M.own_via.size, router._hist_buf.size,
                              _ptr(pl, u8p), pl.size if planes else 0)
        if r:
            raise RuntimeError(f'grc_init failed ({r})')
        self.lib.grc_upload_counts(_ptr(router.cnt_trk, i32p), _ptr(router.cnt_via, i32p))
        self.on_hist()

    def on_stamp(self, kind, rc, li, spans, delta):
        M = self.router.m
        if kind == 't':
            off, which = (rc * M.nr + li) * self.N, 0
        else:
            off, which = rc * self.N, 1
        sp = np.ascontiguousarray(spans, np.int32)
        r = self.lib.grc_span_add(which, off, M.grid.nx, _ptr(sp, i32p), len(sp), delta)
        if r:
            raise RuntimeError(f'grc_span_add failed ({r})')

    def on_hist(self):
        R = self.router
        self.lib.grc_upload_hist(_ptr(R._hist_buf, f32p), _ptr(R.hist_via, f32p))

    def check_counts(self):
        """Debug: device count maps equal the host's."""
        R = self.router
        a, b = np.empty_like(R.cnt_trk), np.empty_like(R.cnt_via)
        self.lib.grc_download_counts(_ptr(a, i32p), _ptr(b, i32p))
        return bool((a == R.cnt_trk).all() and (b == R.cnt_via).all())

    def run_jobs(self, router, jobs):
        M, p = router.m, router.p
        N, nx = self.N, M.grid.nx
        gpu = jobs
        import time as _t
        _t0 = _t.perf_counter()
        ns = M.ns
        factor = router.factor()
        dirf = router.dirf()
        arr = (JobC * len(gpu))()
        srcs, sjob, tgts, inits, vbs, oss = [], [], [], [], [], []
        st_off = tile_off = vb_off = os_off = 0
        maxwh = 0
        dec = {}

        def decomp(a):
            # fan-out jobs of one round share the tree array: split it into (s, j, i) once per batch
            key = id(a)
            if key not in dec:
                s_, c_ = np.divmod(a, N)
                jj_, ii_ = np.divmod(c_, nx)
                dec[key] = (s_, jj_, ii_, a)
            return dec[key][:3]

        for k, j in enumerate(gpu):
            i0, j0, i1, j1 = j.roi
            w, h = i1 - i0, j1 - j0
            maxwh = max(maxwh, w + h)
            J = arr[k]
            J.i0, J.j0, J.w, J.h, J.net, J.ns = i0, j0, w, h, j.net, ns
            J.tiles_x, J.tiles_y = (w + TILE - 1) // TILE, (h + TILE - 1) // TILE
            rcs = M.net_rcs[j.net]
            for s in range(ns):
                if s < M.nr * M.NV:
                    li, v = s // M.NV, s % M.NV
                    J.own_off[s] = J.cnt_off[s] = (rcs[v] * M.nr + li) * N
                    J.hist_off[s] = (router.prof(j.net, v) * M.nr + li) * N
                    J.state_layer[s] = li
                else:
                    J.own_off[s] = J.cnt_off[s] = J.hist_off[s] = -1
                    J.state_layer[s] = -1
                J.factor[s] = factor[s]
                for c_ in range(3):
                    J.dirf[s][c_] = dirf[s, c_]
            J.own_via_off = J.cnt_via_off = rcs[0] * N
            J.plane_off = self.plane_idx[j.net] * N if (j.plane and j.net in self.plane_idx) else -1
            if j.vblock is not None:
                J.vblock_off = vb_off
                vbs.append(np.ascontiguousarray(j.vblock, np.uint8).reshape(-1))
                vb_off += w * h
            else:
                J.vblock_off = -1
            if j.osub is not None:
                J.osub_off = os_off
                oss.append(np.ascontiguousarray(j.osub, np.uint8).reshape(-1))
                os_off += ns * w * h
            else:
                J.osub_off = -1
            J.st_off = J.tgt_off = st_off
            J.tile_off = tile_off
            J.pres, J.via_cost, J.wchange, J.g = j.pres, p.via_cost, p.wchange, M.grid.g
            tb = target_box(router, j, multi=False)
            J.tbox[:] = list(tb) if tb is not None else [1, 0, 0, 0]

            def local(gs):
                s, jj, ii = decomp(gs)
                ok = (ii >= i0) & (ii < i1) & (jj >= j0) & (jj < j1)
                return s[ok], jj[ok] - j0, ii[ok] - i0

            s, y, x = local(j.src)
            srcs.append(st_off + s * (w * h) + y * w + x)
            sjob.append(np.full(len(s), k, np.int32))
            # a source is written straight into the state array, it never 'changes' in a relaxation: activate
            # every tile whose halo contains it, not just its own
            ts = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)
                    ts.append((yy // TILE) * J.tiles_x + xx // TILE)
            inits.append(np.unique(tile_off + np.concatenate(ts)))
            s, y, x = local(j.tgt)
            tgts.append(st_off + s * (w * h) + y * w + x)
            st_off += ns * w * h
            tile_off += J.tiles_x * J.tiles_y
        src = np.ascontiguousarray(np.concatenate(srcs), np.int64)
        srcj = np.ascontiguousarray(np.concatenate(sjob), np.int32)
        tgt = np.ascontiguousarray(np.concatenate(tgts), np.int64)
        init = np.ascontiguousarray(np.concatenate(inits), np.int64)
        vb = np.ascontiguousarray(np.concatenate(vbs) if vbs else np.zeros(1, np.uint8))
        osb = np.ascontiguousarray(np.concatenate(oss) if oss else np.zeros(1, np.uint8))
        cap = 8 * maxwh + 4096
        router.stats['gpu_host_prep_s'] += _t.perf_counter() - _t0
        while True:
            path = np.empty(len(gpu) * cap, np.int64)
            plen = np.empty(len(gpu), np.int32)
            best = np.empty(len(gpu), np.float32)
            stats = np.zeros(8, np.int64)
            r = self.lib.grc_search_batch(len(gpu), arr, st_off, tile_off, len(src), _ptr(src, i64p),
                                          _ptr(srcj, i32p), len(tgt),
                                          _ptr(tgt, i64p), vb_off, _ptr(vb, u8p), os_off, _ptr(osb, u8p),
                                          _ptr(init, i64p), len(init), cap,
                                          _ptr(path, i64p), _ptr(plen, i32p), _ptr(best, f32p), _ptr(stats, i64p),
                                          p.delta)
            if r:
                raise RuntimeError(f'grc_search_batch failed ({r})')
            if (plen >= 0).all():
                break
            cap *= 4
        router.stats['gpu_sweeps'] += int(stats[0])
        router.stats['gpu_tiles'] += int(stats[1])
        router.stats['gpu_setup_s'] += stats[2] * 1e-6
        router.stats['gpu_sweep_s'] += stats[3] * 1e-6
        router.stats['gpu_paths_s'] += stats[4] * 1e-6
        for k, j in enumerate(gpu):
            n = int(plen[k])
            j.path = path[k * cap:k * cap + n][::-1].copy()
            j.cost = float(best[k]) if n else float('inf')


class CudaCore(GpuCore):
    def __init__(self, device=None):
        super().__init__('cuda', device)


class HipCore(GpuCore):
    def __init__(self, device=None):
        super().__init__('hip', device)


def make_core(backend, device=None):
    return GpuCore(backend, device)


TDIR = 8          # tile size of the direction-aware search (csrc/gpu_core.cu TD)
NSDIR = 5


def run_jobs_dir(core, router, jobs):
    """Direction-aware searches (polish) on the GPU: same contract as CpuCore.search_dir per job (j.smask / j.tmask
    aligned with j.src / j.tgt). Sets j.path, j.cost."""
    M, p = router.m, router.p
    N, nx = core.N, M.grid.nx
    ns = M.ns
    factor, dirf = router.factor(), router.dirf()
    arr = (JobC * len(jobs))()
    srcs, srcm, srcmask, sjob, tgtm, tgtmask, inits, vbs = [], [], [], [], [], [], [], []
    st_off = m_off = tile_off = vb_off = 0
    maxwh = 0
    for k, j in enumerate(jobs):
        i0, j0, i1, j1 = j.roi
        w, h = i1 - i0, j1 - j0
        maxwh = max(maxwh, w + h)
        J = arr[k]
        J.i0, J.j0, J.w, J.h, J.net, J.ns = i0, j0, w, h, j.net, ns
        J.tiles_x, J.tiles_y = (w + TDIR - 1) // TDIR, (h + TDIR - 1) // TDIR
        rcs = M.net_rcs[j.net]
        for s in range(ns):
            if s < M.nr * M.NV:
                li, v = s // M.NV, s % M.NV
                J.own_off[s] = J.cnt_off[s] = (rcs[v] * M.nr + li) * N
                J.hist_off[s] = (router.prof(j.net, v) * M.nr + li) * N
                J.state_layer[s] = li
            else:
                J.own_off[s] = J.cnt_off[s] = J.hist_off[s] = -1
                J.state_layer[s] = -1
            J.factor[s] = factor[s]
            for c_ in range(3):
                J.dirf[s][c_] = dirf[s, c_]
        J.own_via_off = J.cnt_via_off = rcs[0] * N
        J.plane_off = core.plane_idx[j.net] * N if (j.plane and j.net in core.plane_idx) else -1
        if j.vblock is not None:
            J.vblock_off = vb_off
            vbs.append(np.ascontiguousarray(j.vblock, np.uint8).reshape(-1))
            vb_off += w * h
        else:
            J.vblock_off = -1
        J.osub_off = -1
        J.st_off, J.tgt_off, J.tile_off = st_off, m_off, tile_off
        J.pres, J.via_cost, J.wchange, J.g = float(j.pres), router.pol_via_cost(), router.pol_wchange(), M.grid.g
        tb = target_box(router, j, multi=False)
        J.tbox[:] = list(tb) if tb is not None else [1, 0, 0, 0]

        def local(gs, mask):
            s_, c_ = np.divmod(np.asarray(gs, np.int64), N)
            jj, ii = np.divmod(c_, nx)
            ok = (ii >= i0) & (ii < i1) & (jj >= j0) & (jj < j1) & (s_ < ns)
            mk = np.full(len(gs), 0xFF, np.uint8) if mask is None else np.asarray(mask, np.uint8)
            return s_[ok], jj[ok] - j0, ii[ok] - i0, mk[ok]

        s_, y, x, mk = local(j.src, j.smask)
        l = s_ * (w * h) + y * w + x
        srcs.append(st_off + l * 9 + 8)
        srcm.append(m_off + l)
        srcmask.append(mk)
        sjob.append(np.full(len(l), k, np.int32))
        ts = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)
                ts.append((yy // TDIR) * J.tiles_x + xx // TDIR)
        inits.append(np.unique(tile_off + np.concatenate(ts)) if ts else np.zeros(0, np.int64))
        s_, y, x, mk = local(j.tgt, j.tmask)
        tgtm.append(m_off + s_ * (w * h) + y * w + x)
        tgtmask.append(mk)
        st_off += ns * 9 * w * h
        m_off += ns * w * h
        tile_off += J.tiles_x * J.tiles_y

    def cat(lst, dt):
        return np.ascontiguousarray(np.concatenate(lst) if lst else np.zeros(0, dt), dt)
    src, sm_, smk, sj = cat(srcs, np.int64), cat(srcm, np.int64), cat(srcmask, np.uint8), cat(sjob, np.int32)
    tm_, tmk, init = cat(tgtm, np.int64), cat(tgtmask, np.uint8), cat(inits, np.int64)
    vb = np.ascontiguousarray(np.concatenate(vbs) if vbs else np.zeros(1, np.uint8))
    one = np.zeros(1, np.int64)
    cap = 8 * maxwh + 4096
    while True:
        path = np.empty(len(jobs) * cap, np.int64)
        plen = np.empty(len(jobs), np.int32)
        best = np.empty(len(jobs), np.float32)
        stats = np.zeros(8, np.int64)
        r = core.lib.grc_search_dir_batch(len(jobs), arr, st_off, m_off, tile_off, len(src),
                                          _ptr(src if len(src) else one, i64p), _ptr(sm_ if len(sm_) else one, i64p),
                                          _ptr(smk if len(smk) else np.zeros(1, np.uint8), u8p),
                                          _ptr(sj if len(sj) else np.zeros(1, np.int32), i32p), len(tm_),
                                          _ptr(tm_ if len(tm_) else one, i64p),
                                          _ptr(tmk if len(tmk) else np.zeros(1, np.uint8), u8p), vb_off, _ptr(vb, u8p),
                                          _ptr(init if len(init) else one, i64p), len(init), cap, _ptr(path, i64p),
                                          _ptr(plen, i32p), _ptr(best, f32p), _ptr(stats, i64p), p.delta, p.b45,
                                          p.b90, p.bexit, int(p.via_head))
        if r:
            raise RuntimeError(f'grc_search_dir_batch failed ({r})')
        if (plen >= 0).all():
            break
        cap *= 4
    router.stats['gpu_dir_sweeps'] += int(stats[0])
    router.stats['gpu_dir_tiles'] += int(stats[1])
    router.stats['gpu_dir_sweep_s'] += stats[3] * 1e-6
    for k, j in enumerate(jobs):
        n = int(plen[k])
        j.path = path[k * cap:k * cap + n][::-1].copy()
        j.cost = float(best[k]) if n else float('inf')
