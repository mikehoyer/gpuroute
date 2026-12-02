"""Sheet-network solver for the physics sign-off: IR drop / current density (copper sheets + via barrels) and
steady-state temperature (copper + FR-4 + vias + convection) share one linear system on a multilayer grid.

Unknown x[l, j, i]. Conductances (S or W/K): gx[l, j, i] between (i, j) and (i+1, j); gy between (i, j) and
(i, j+1); gz[l] between layers l and l+1; gd to the reference (x = 0). `active` cells are solved; inactive cells are
held at x = 0 (a Dirichlet node when a conductance links it to an active cell, else simply outside the network).
Row of A at an active cell c: (sum of all conductances at c + gd_c) x_c - sum over active neighbours g x_n = b_c.

Backends: 'numpy' (vectorised PCG, the reference), 'hip' / 'cuda' (csrc/gpu_sheet.cu, the same PCG), 'direct'
(scipy sparse LU, for tests). 'auto' = the GPU when $GPUROUTE_SHEET_BACKEND / a GPU library is available, else numpy.
"""
import ctypes as C
import os

import numpy as np

f64p, u8p = C.POINTER(C.c_double), C.POINTER(C.c_uint8)


def _p(a, t):
    return a.ctypes.data_as(t)


class Network:
    def __init__(self, L, ny, nx):
        self.shape = (L, ny, nx)
        z = lambda: np.zeros(self.shape, np.float64)   # noqa: E731
        self.gx, self.gy, self.gz, self.gd, self.b = z(), z(), z(), z(), z()
        self.active = np.zeros(self.shape, bool)

    def diag(self):
        d = self.gd + self.gx + self.gy + self.gz
        d[:, :, 1:] += self.gx[:, :, :-1]
        d[:, 1:, :] += self.gy[:, :-1, :]
        d[1:] += self.gz[:-1]
        return d

    def apply(self, x, diag=None):
        """A x (x must be 0 on inactive cells)."""
        gx, gy, gz = self.gx, self.gy, self.gz
        y = (self.diag() if diag is None else diag) * x
        y[:, :, :-1] -= gx[:, :, :-1] * x[:, :, 1:]
        y[:, :, 1:] -= gx[:, :, :-1] * x[:, :, :-1]
        y[:, :-1, :] -= gy[:, :-1, :] * x[:, 1:, :]
        y[:, 1:, :] -= gy[:, :-1, :] * x[:, :-1, :]
        y[:-1] -= gz[:-1] * x[1:]
        y[1:] -= gz[:-1] * x[:-1]
        return np.where(self.active, y, 0.0)

    def trim(self):
        """Deactivate active components with no path to a Dirichlet node or a gd > 0 (singular otherwise).
        Returns the number of cells dropped (floating copper)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        L, ny, nx = self.shape
        n = L * ny * nx
        idx = np.arange(n).reshape(self.shape)
        act = self.active
        rows, cols = [], []
        for g, a, b in ((self.gx[:, :, :-1], idx[:, :, :-1], idx[:, :, 1:]),
                        (self.gy[:, :-1, :], idx[:, :-1, :], idx[:, 1:, :]),
                        (self.gz[:-1], idx[:-1], idx[1:])):
            m = g > 0
            rows.append(a[m])
            cols.append(b[m])
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        G = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
        ncomp, lab = connected_components(G, directed=False)
        lab = lab.reshape(self.shape)
        # a component is anchored if it contains gd > 0 or a linked inactive cell (Dirichlet)
        anchored = np.zeros(ncomp, bool)
        anchored[np.unique(lab[(self.gd > 0) & act])] = True
        anchored[np.unique(lab[(~act) & (self.diag() > 0)])] = True
        drop = act & ~anchored[lab]
        self.active = act & ~drop
        return int(drop.sum())


def solve(net, tol=1e-10, maxit=20000, backend='auto', x0=None):
    """-> (x, info dict(iters, rel_res, backend))."""
    net.gx[:, :, -1] = 0.0
    net.gy[:, -1, :] = 0.0
    net.gz[-1] = 0.0
    if backend == 'auto':
        backend = os.environ.get('GPUROUTE_SHEET_BACKEND', '')
        if not backend:
            backend = 'hip' if _gpu_ok('hip') else ('cuda' if _gpu_ok('cuda') else 'numpy')
    x = np.zeros(net.shape) if x0 is None else np.where(net.active, x0, 0.0)
    d = net.diag()
    invd = np.where(net.active & (d > 0), 1.0 / np.where(d > 0, d, 1.0), 0.0)
    if backend == 'direct':
        return _direct(net), dict(iters=0, rel_res=0.0, backend='direct')
    if backend in ('hip', 'cuda'):
        lib = _gpu_lib(backend)
        info = np.zeros(2)
        a = [np.ascontiguousarray(v, np.float64) for v in (net.gx, net.gy, net.gz, net.gd, net.b)]
        act = np.ascontiguousarray(net.active, np.uint8)
        x = np.ascontiguousarray(x, np.float64)
        invd = np.ascontiguousarray(invd)
        L, ny, nx = net.shape
        r = lib.gsh_solve(L, ny, nx, *[_p(v, f64p) for v in a], _p(act, u8p), _p(invd, f64p), _p(x, f64p),
                          tol, maxit, _p(info, f64p))
        if r:
            raise RuntimeError(f'gsh_solve failed ({r})')
        return x, dict(iters=int(info[0]), rel_res=float(info[1]), backend=backend)
    # numpy PCG (same algorithm as the GPU)
    b = np.where(net.active, net.b, 0.0)
    r = b - net.apply(x, d)
    z = r * invd
    p = z.copy()
    rz = float((r * z).sum())
    bn = float(np.sqrt((b * b).sum())) or 1.0
    rel = float(np.sqrt((r * r).sum())) / bn
    it = 0
    while it < maxit and rel > tol:
        q = net.apply(p, d)
        pq = float((p * q).sum())
        if not pq > 0 or rz == 0.0:
            break
        alpha = rz / pq
        x += alpha * p
        r -= alpha * q
        z = r * invd
        rz2 = float((r * z).sum())
        rel = float(np.sqrt((r * r).sum())) / bn
        p = z + (rz2 / rz) * p
        p[~net.active] = 0.0
        rz = rz2
        it += 1
    return x, dict(iters=it, rel_res=rel, backend='numpy')


def _direct(net):
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    L, ny, nx = net.shape
    n = L * ny * nx
    act = net.active.reshape(-1)
    nact = int(act.sum())
    if nact == 0:
        return np.zeros(net.shape)
    idx = np.full(n, -1, np.int64)
    idx[act] = np.arange(nact)
    full = np.arange(n).reshape(net.shape)
    d = net.diag().reshape(-1)
    rows, cols, vals = [idx[act]], [idx[act]], [d[act]]
    for g, a, b in ((net.gx[:, :, :-1], full[:, :, :-1], full[:, :, 1:]),
                    (net.gy[:, :-1, :], full[:, :-1, :], full[:, 1:, :]),
                    (net.gz[:-1], full[:-1], full[1:])):
        g, a, b = g.reshape(-1), a.reshape(-1), b.reshape(-1)
        m = (g > 0) & act[a] & act[b]
        rows += [idx[a[m]], idx[b[m]]]
        cols += [idx[b[m]], idx[a[m]]]
        vals += [-g[m], -g[m]]
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(nact, nact)).tocsc()
    x = np.zeros(n)
    x[act] = spsolve(A, net.b.reshape(-1)[act])
    return x.reshape(net.shape)


_LIBS = {}


def _gpu_lib(backend):
    if backend not in _LIBS:
        from .gpu import build_lib
        L = C.CDLL(build_lib(backend, 'gpu_sheet.cu', 'gpuroute_sheet'))
        L.gsh_device_count.restype = C.c_int
        L.gsh_set_device.argtypes = [C.c_int]
        L.gsh_set_device.restype = C.c_int
        L.gsh_solve.restype = C.c_int
        L.gsh_solve.argtypes = [C.c_int, C.c_int, C.c_int] + [f64p] * 5 + [u8p, f64p, f64p, C.c_double, C.c_int,
                                                                           f64p]
        _LIBS[backend] = L
    L = _LIBS[backend]
    dev = int(os.environ.get('GPUROUTE_DEVICE', '0'))
    if L.gsh_device_count() <= dev or L.gsh_set_device(dev):
        raise RuntimeError(f'{backend}: no GPU device {dev}')
    return L


def _gpu_ok(backend):
    try:
        _gpu_lib(backend)
        return True
    except Exception:
        return False


def edge_flux(net, x):
    """Per-cell magnitude of the in-plane flux (A or W) through the cell: 0.5 * (|f_left| + |f_right|) along x and the
    same along y, combined as sqrt(fx^2 + fy^2)."""
    fx = np.abs(net.gx[:, :, :-1] * (x[:, :, :-1] - x[:, :, 1:]))
    fy = np.abs(net.gy[:, :-1, :] * (x[:, :-1, :] - x[:, 1:, :]))
    Fx = np.zeros(net.shape)
    Fy = np.zeros(net.shape)
    Fx[:, :, :-1] += 0.5 * fx
    Fx[:, :, 1:] += 0.5 * fx
    Fy[:, :-1, :] += 0.5 * fy
    Fy[:, 1:, :] += 0.5 * fy
    return np.hypot(Fx, Fy)
