"""Quasi-static 2-D field solver for PCB transmission lines (impedance from a 2-D field solve on the
real stackup, with solder mask and copper thickness).

Cross-section (y up): ground plane at y = 0, substrate 0..H (er), conductors of thickness t on top (signal line(s)
and, for GCPW, coplanar ground pours), a conformal solder mask of thickness tm (er_m) over the substrate and around
the conductors, air above; box walls at 0 V. Finite volumes on a rectilinear node grid whose lines fall on every
interface (substrate top, copper top, mask surfaces, conductor edges, mask side walls), graded from ``hmin`` at
those lines to ``hmax`` far away; permittivity per cell, edge conductance from the two cells beside the edge.
Capacitance from the field energy C = eps0 * sum_edges G dV^2 (V = 1 on the line), with and without dielectric:
Z0 = 1 / (c sqrt(C C_air)). Pairs: odd mode (+1 / -1) -> Zdiff = 2 Z_odd; even (+1 / +1) -> Zcommon = Z_even / 2.
Requires scipy.
"""
import math
from functools import lru_cache

import numpy as np

EPS0 = 8.8541878128e-12
C0 = 299792458.0


def _lines(fixed, lo, hi, hmin, hmax, grow=1.25):
    """Grid lines in [lo, hi] containing every `fixed` coordinate, spacing hmin at them, growing by `grow` up to
    hmax between them."""
    pts = sorted({round(min(max(f, lo), hi), 7) for f in list(fixed) + [lo, hi]})
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        L = b - a
        if L <= 1e-7:
            continue
        # symmetric graded fill of [a, b]
        steps = []
        h = hmin
        total = 0.0
        while total + 2 * h < L and h < hmax:
            steps.append(h)
            total += 2 * h
            h = min(h * grow, hmax)
        rest = L - total
        if steps and rest < hmin:
            seq = [q * L / total for q in steps + steps[::-1]]
        else:
            n_mid = max(1, int(math.ceil(rest / hmax - 1e-9)))
            seq = steps + [rest / n_mid] * n_mid + steps[::-1]
        x = a
        for s in seq[:-1]:
            x += s
            out.append(x)
        out.append(b)
    return np.array(out)


def _solve_many(xs, ys, eps, fixed, vfix_list):
    """Assemble and factorize the finite-volume system once, then solve for each boundary-voltage vector."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    nx, ny = len(xs), len(ys)
    dx, dy = np.diff(xs), np.diff(ys)
    ep = np.pad(eps, ((0, 0), (1, 1)))               # eps[i, j] for cell i in x, j in y; zero outside
    dyp = np.pad(dy, 1)
    Gh = (ep[:, :-1] * dyp[None, :-1] / 2 + ep[:, 1:] * dyp[None, 1:] / 2) / dx[:, None]     # (nx-1, ny)
    ep2 = np.pad(eps, ((1, 1), (0, 0)))
    dxp = np.pad(dx, 1)
    Gv = (ep2[:-1, :] * dxp[:-1, None] / 2 + ep2[1:, :] * dxp[1:, None] / 2) / dy[None, :]   # (nx, ny-1)
    n = nx * ny
    idx = np.arange(n).reshape(nx, ny)
    free = ~fixed.reshape(-1)
    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    edges = []
    for G, a, b in ((Gh, idx[:-1, :], idx[1:, :]), (Gv, idx[:, :-1], idx[:, 1:])):
        Gf, af, bf = G.reshape(-1), a.reshape(-1), b.reshape(-1)
        np.add.at(diag, af, Gf)
        np.add.at(diag, bf, Gf)
        ff = free[af] & free[bf]
        rows += [af[ff], bf[ff]]
        cols += [bf[ff], af[ff]]
        vals += [-Gf[ff], -Gf[ff]]
        fa = free[af] & ~free[bf]
        fb = free[bf] & ~free[af]
        edges.append((Gf[fa], af[fa], bf[fa], Gf[fb], bf[fb], af[fb]))
    fi = np.nonzero(free)[0]
    pos = np.full(n, -1, np.int64)
    pos[fi] = np.arange(len(fi))
    r, c = np.concatenate(rows), np.concatenate(cols)
    A = coo_matrix((np.concatenate(vals + [diag[fi]]), (np.concatenate([pos[r], pos[fi]]),
                                                        np.concatenate([pos[c], pos[fi]]))),
                   shape=(len(fi), len(fi))).tocsc()
    lu = splu(A)
    energies = []
    for vfix in vfix_list:
        v = np.where(fixed, vfix, 0.0).reshape(-1)
        rhs = np.zeros(n)
        for Gfa, afa, bfa, Gfb, bfb, afb in edges:
            np.add.at(rhs, afa, Gfa * v[bfa])
            np.add.at(rhs, bfb, Gfb * v[afb])
        v[fi] = lu.solve(rhs[fi])
        V = v.reshape(nx, ny)
        energies.append(float((Gh * (V[:-1, :] - V[1:, :]) ** 2).sum() + (Gv * (V[:, :-1] - V[:, 1:]) ** 2).sum()))
    return energies


def _solve(xs, ys, eps, fixed, vfix):
    return _solve_many(xs, ys, eps, fixed, [vfix])[0]


@lru_cache(maxsize=1024)
def _impedance_cached(H, t, w, er, tm, er_m, s, g, hmin, hmax, side, top, gnd_w):
    pair = s is not None
    span = (2 * w + s) if pair else w
    side = side if side is not None else max(8 * H, 4.0)
    top = top if top is not None else max(10 * H, 4.0)
    lines = [(-span / 2, -span / 2 + w)] + ([(span / 2 - w, span / 2)] if pair else [])
    grounds = []
    if g is not None:
        grounds = [(-span / 2 - g - gnd_w, -span / 2 - g), (span / 2 + g, span / 2 + g + gnd_w)]
    half = span / 2 + (g + gnd_w if g is not None else 0.0) + side
    xf = [e for ab in lines + grounds for e in ab]
    xf += [e - tm for e in xf] + [e + tm for e in xf] if tm > 0 else []
    xs = _lines(xf + [0.0], -half, half, hmin, hmax)
    yf = [H, H + t] + ([H + tm, H + t + tm] if tm > 0 else [])
    ys = _lines(yf + [0.0], 0.0, H + t + top, hmin, hmax)
    nx, ny = len(xs), len(ys)
    XC = 0.5 * (xs[:-1] + xs[1:])[:, None]
    YC = 0.5 * (ys[:-1] + ys[1:])[None, :]
    eps = np.ones((nx - 1, ny - 1))
    eps[:, :] = np.where(YC < H, er, 1.0)
    copper_c = np.zeros_like(eps, bool)
    for a, b in lines + grounds:
        copper_c |= (XC > a) & (XC < b) & (YC > H) & (YC < H + t)
    if tm > 0:
        coat = np.broadcast_to((YC > H) & (YC < H + tm), eps.shape).copy()
        for a, b in lines + grounds:
            coat |= (XC > a - tm) & (XC < b + tm) & (YC > H) & (YC < H + t + tm)
        eps[coat & ~copper_c] = er_m
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    tol = min(1e-6, 0.1 * hmin)
    band = (Y >= H - tol) & (Y <= H + t + tol)
    cond = np.zeros((nx, ny), np.int8)
    for k, (a, b) in enumerate(lines):
        cond[band & (X >= a - tol) & (X <= b + tol)] = k + 1
    for a, b in grounds:
        cond[band & (X >= a - tol) & (X <= b + tol)] = -1
    wall = np.zeros((nx, ny), bool)
    wall[0, :] = wall[-1, :] = True
    wall[:, 0] = wall[:, -1] = True
    fixed = (cond != 0) | wall
    modes = [('single', {1: 1.0})] if not pair else [('odd', {1: 1.0, 2: -1.0}), ('even', {1: 1.0, 2: 1.0})]
    vfixes = []
    for _, pots in modes:
        vf = np.zeros((nx, ny))
        for k, vv in pots.items():
            vf[cond == k] = vv
        vfixes.append(vf)
    ed = _solve_many(xs, ys, eps, fixed, vfixes)
    ea = _solve_many(xs, ys, np.ones_like(eps), fixed, vfixes)
    div = 2 if pair else 1
    out = {}
    for (name, _), d_e, a_e in zip(modes, ed, ea):
        Cd, Ca = EPS0 * d_e / div, EPS0 * a_e / div
        out[name] = (1.0 / (C0 * math.sqrt(Cd * Ca)), Cd / Ca)
    if not pair:
        return (('z0', out['single'][0]), ('eps_eff', out['single'][1]))
    return (('zdiff', 2 * out['odd'][0]), ('zcommon', out['even'][0] / 2),
            ('eps_eff_odd', out['odd'][1]), ('eps_eff_even', out['even'][1]))


def impedance(H, t, w, er, tm=0.015, er_m=3.8, s=None, g=None, hmin=0.0025, hmax=0.05, side=None, top=None,
              gnd_w=1.0):
    """Z of a microstrip (s, g None), GCPW (g = gap to the coplanar ground), edge-coupled pair (s = gap) or a pair
    with coplanar ground (s and g). Returns dict(z0, eps_eff) or dict(zdiff, zcommon, eps_eff_odd, eps_eff_even)."""
    return dict(_impedance_cached(H, t, w, er, tm, er_m, s, g, hmin, hmax, side, top, gnd_w))


def width_for(z_target, H, t, er, tm=0.015, er_m=3.8, s=None, g=None, diff=False, lo=0.05, hi=2.0, tol=0.0025,
              pitch=None):
    """Width (mm, within ``tol``) giving z_target (z0, or zdiff when diff): bisection, Z falls with width.

    When ``pitch`` is provided with ``diff=True``, holds center-to-center pitch constant (``s = pitch - w``)
    while solving for ``w`` (useful when tuning widths on an already-routed differential pitch).
    """
    key = 'zdiff' if diff else 'z0'

    def _eval(w_val):
        s_eff = (pitch - w_val) if (diff and pitch is not None) else s
        return impedance(H, t, w_val, er, tm, er_m, s_eff, g)[key]

    hi_eff = min(hi, pitch - 0.02) if (diff and pitch is not None) else hi
    z_lo = _eval(lo)
    z_hi = _eval(hi_eff)
    if not (z_hi <= z_target <= z_lo):
        raise ValueError(f'target {key}={z_target} ohm outside bracket [{z_hi:.2f}, {z_lo:.2f}] for width [{lo}, {hi_eff}] mm')
    a, b = lo, hi_eff
    while b - a > tol:
        m = round(0.5 * (a + b), 5)
        if _eval(m) > z_target:
            a = m
        else:
            b = m
    return round(0.5 * (a + b), 4)


@lru_cache(maxsize=1024)
def _stripline_impedance_cached(H1, H2, t, w, er, s, hmin, hmax, side):
    """2-D finite-volume field solve for a symmetric or asymmetric stripline between two reference planes."""
    pair = s is not None
    span = (2 * w + s) if pair else w
    side = side if side is not None else max(8 * (H1 + H2), 1.0)
    lines = [(-span / 2, -span / 2 + w)] + ([(span / 2 - w, span / 2)] if pair else [])
    half = span / 2 + side
    xf = [e for ab in lines for e in ab]
    xs = _lines(xf + [0.0], -half, half, hmin, hmax)
    ys = _lines([0.0, H1, H1 + t, H1 + t + H2], 0.0, H1 + t + H2, hmin, hmax)
    nx, ny = len(xs), len(ys)
    eps = np.full((nx - 1, ny - 1), float(er))
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    tol = min(1e-6, 0.1 * hmin)
    band = (Y >= H1 - tol) & (Y <= H1 + t + tol)
    cond = np.zeros((nx, ny), np.int8)
    for k, (a, b) in enumerate(lines):
        cond[band & (X >= a - tol) & (X <= b + tol)] = k + 1
    wall = np.zeros((nx, ny), bool)
    wall[0, :] = wall[-1, :] = True
    wall[:, 0] = wall[:, -1] = True
    fixed = (cond != 0) | wall
    modes = [('single', {1: 1.0})] if not pair else [('odd', {1: 1.0, 2: -1.0}), ('even', {1: 1.0, 2: 1.0})]
    vfixes = []
    for _, pots in modes:
        vf = np.zeros((nx, ny))
        for k, vv in pots.items():
            vf[cond == k] = vv
        vfixes.append(vf)
    ed = _solve_many(xs, ys, eps, fixed, vfixes)
    ea = _solve_many(xs, ys, np.ones_like(eps), fixed, vfixes)
    div = 2 if pair else 1
    out = {}
    for (name, _), d_e, a_e in zip(modes, ed, ea):
        Cd, Ca = EPS0 * d_e / div, EPS0 * a_e / div
        out[name] = (1.0 / (C0 * math.sqrt(Cd * Ca)), Cd / Ca)
    if not pair:
        return (('z0', out['single'][0]), ('eps_eff', out['single'][1]))
    return (('zdiff', 2 * out['odd'][0]), ('zcommon', out['even'][0] / 2),
            ('eps_eff_odd', out['odd'][1]), ('eps_eff_even', out['even'][1]))


def stripline_impedance(H1, H2, t, w, er, s=None, hmin=0.0025, hmax=0.05, side=None):
    """Z of a single-ended (s=None) or edge-coupled differential (s=gap) stripline between two reference planes
    at distances H1 (below) and H2 (above). Returns dict(z0, eps_eff) or dict(zdiff, zcommon, eps_eff_odd, eps_eff_even)."""
    return dict(_stripline_impedance_cached(H1, H2, t, w, er, s, hmin, hmax, side))


def stripline_width_for(z_target, H1, H2, t, er, s=None, diff=False, lo=0.03, hi=2.0, tol=0.0025, pitch=None):
    """Width (mm, within ``tol``) giving z_target for a stripline (z0, or zdiff when diff): bisection.

    When ``pitch`` is provided with ``diff=True``, holds center-to-center pitch constant (``s = pitch - w``).
    """
    key = 'zdiff' if diff else 'z0'

    def _eval(w_val):
        s_eff = (pitch - w_val) if (diff and pitch is not None) else s
        return stripline_impedance(H1, H2, t, w_val, er, s_eff)[key]

    hi_eff = min(hi, pitch - 0.02) if (diff and pitch is not None) else hi
    z_lo = _eval(lo)
    z_hi = _eval(hi_eff)
    if not (z_hi <= z_target <= z_lo):
        raise ValueError(f'target {key}={z_target} ohm outside bracket [{z_hi:.2f}, {z_lo:.2f}] for width [{lo}, {hi_eff}] mm')
    a, b = lo, hi_eff
    while b - a > tol:
        m = round(0.5 * (a + b), 5)
        if _eval(m) > z_target:
            a = m
        else:
            b = m
    return round(0.5 * (a + b), 4)


def prop_delay_ps_per_mm(eps_eff):
    """Propagation delay in ps/mm for effective relative permittivity ``eps_eff``."""
    return math.sqrt(float(eps_eff)) / C0 * 1e9


@lru_cache(maxsize=512)
def _multiconductor_cached(H1, H2, t, widths, gaps, er, microstrip, tm, er_m, hmin, hmax):
    """2-D quasi-TEM finite-volume solver returning exact N x N Maxwell C (F/m), L (H/m), and C0 (F/m)."""
    n_cond = len(widths)
    assert n_cond >= 2 and len(gaps) == n_cond - 1
    total_span = sum(widths) + sum(gaps)
    x_cur = -0.5 * total_span
    lines = []
    for k in range(n_cond):
        lines.append((x_cur, x_cur + widths[k]))
        x_cur += widths[k] + (gaps[k] if k < n_cond - 1 else 0.0)
    side = max(8.0 * (H1 if microstrip else (H1 + H2)), 1.5)
    half = 0.5 * total_span + side
    xf = [e for ab in lines for e in ab]
    if microstrip and tm > 0.0:
        xf += [e - tm for e in xf] + [e + tm for e in xf]
    xs = _lines(xf + [0.0], -half, half, hmin, hmax)
    if microstrip:
        top = max(10.0 * H1, 2.0)
        yf = [H1, H1 + t] + ([H1 + tm, H1 + t + tm] if tm > 0.0 else [])
        ys = _lines(yf + [0.0], 0.0, H1 + t + top, hmin, hmax)
    else:
        ys = _lines([0.0, H1, H1 + t, H1 + t + H2], 0.0, H1 + t + H2, hmin, hmax)

    nx, ny = len(xs), len(ys)
    XC = 0.5 * (xs[:-1] + xs[1:])[:, None]
    YC = 0.5 * (ys[:-1] + ys[1:])[None, :]
    if microstrip:
        eps = np.ones((nx - 1, ny - 1))
        eps[:, :] = np.where(YC < H1, float(er), 1.0)
        copper_c = np.zeros_like(eps, bool)
        for a, b in lines:
            copper_c |= (XC > a) & (XC < b) & (YC > H1) & (YC < H1 + t)
        if tm > 0.0:
            coat = np.broadcast_to((YC > H1) & (YC < H1 + tm), eps.shape).copy()
            for a, b in lines:
                coat |= (XC > a - tm) & (XC < b + tm) & (YC > H1) & (YC < H1 + t + tm)
            eps[coat & ~copper_c] = float(er_m)
    else:
        eps = np.full((nx - 1, ny - 1), float(er))

    X, Y = np.meshgrid(xs, ys, indexing='ij')
    tol = min(1e-6, 0.1 * hmin)
    band = (Y >= H1 - tol) & (Y <= H1 + t + tol)
    cond = np.zeros((nx, ny), np.int16)
    for k, (a, b) in enumerate(lines):
        cond[band & (X >= a - tol) & (X <= b + tol)] = k + 1
    wall = np.zeros((nx, ny), bool)
    wall[0, :] = wall[-1, :] = True
    wall[:, 0] = wall[:, -1] = True
    fixed = (cond != 0) | wall

    # Build N unit excitations + N*(N-1)/2 pairwise sum excitations for exact Maxwell capacitance matrix
    exc_specs = []
    vfixes = []
    for i in range(n_cond):
        exc_specs.append((i, i))
        vf = np.zeros((nx, ny))
        vf[cond == i + 1] = 1.0
        vfixes.append(vf)
    for i in range(n_cond):
        for j in range(i + 1, n_cond):
            exc_specs.append((i, j))
            vf = np.zeros((nx, ny))
            vf[cond == i + 1] = 1.0
            vf[cond == j + 1] = 1.0
            vfixes.append(vf)

    ed = _solve_many(xs, ys, eps, fixed, vfixes)
    ea = _solve_many(xs, ys, np.ones_like(eps), fixed, vfixes)

    def _assemble_c(energies):
        C = np.zeros((n_cond, n_cond), dtype=np.float64)
        for (i, j), e in zip(exc_specs, energies):
            if i == j:
                C[i, i] = EPS0 * e
        for (i, j), e in zip(exc_specs, energies):
            if i != j:
                cij = 0.5 * (EPS0 * e - C[i, i] - C[j, j])
                C[i, j] = cij
                C[j, i] = cij
        return C

    C = _assemble_c(ed)
    C0_mat = _assemble_c(ea)
    L = np.linalg.inv(C0_mat) / (C0 * C0)
    L = 0.5 * (L + L.T)
    return C.tolist(), L.tolist(), C0_mat.tolist()


def multiconductor_matrix(H1, H2, t, widths, gaps, er, microstrip=False, tm=0.015, er_m=3.5,
                          hmin=0.0025, hmax=0.05, coupled_len_mm=20.0, rise_time_ps=25.0):
    """Solve exact N x N per-unit-length Maxwell C (F/m), L (H/m), and adjacent NEXT/FEXT crosstalk (dB).

    Parameters:
      H1, H2      : dielectric heights below and above conductors (mm; H2 ignored when `microstrip=True`).
      t           : conductor thickness (mm).
      widths      : sequence of N trace widths (mm).
      gaps        : sequence of N-1 edge-to-edge gaps between adjacent traces (mm).
      er          : substrate relative permittivity.
      microstrip  : True for outer microstrip (with conformal mask tm, er_m), False for stripline.
      coupled_len_mm, rise_time_ps : parallel coupling length and signal rise time for FEXT estimate.
    """
    C_l, L_l, C0_l = _multiconductor_cached(
        round(float(H1), 6), round(float(H2), 6), round(float(t), 6),
        tuple(round(float(w), 6) for w in widths),
        tuple(round(float(g), 6) for g in gaps),
        round(float(er), 6), bool(microstrip),
        round(float(tm), 6), round(float(er_m), 6), hmin, hmax,
    )
    C = np.array(C_l, dtype=np.float64)
    L = np.array(L_l, dtype=np.float64)
    C0_m = np.array(C0_l, dtype=np.float64)
    n = len(widths)
    z_diag = [float(math.sqrt(L[i, i] / C[i, i])) for i in range(n)]
    # Adjacent (0 <-> 1) saturated NEXT and FEXT
    kc = float(abs(C[0, 1]) / math.sqrt(C[0, 0] * C[1, 1]))
    kl = float(L[0, 1] / math.sqrt(L[0, 0] * L[1, 1]))
    kb = 0.25 * (kc + kl)
    next_db = 20.0 * math.log10(max(kb, 1e-12))
    # Propagation delay from diagonal LC
    td_s_per_m = math.sqrt(L[0, 0] * C[0, 0])
    td_ps_per_mm = td_s_per_m * 1e9
    kf_mag = abs(0.5 * (kc - kl)) * (td_ps_per_mm * float(coupled_len_mm)) / max(float(rise_time_ps), 1e-3)
    fext_db = 20.0 * math.log10(min(1.0, max(kf_mag, 1e-12)))
    return dict(
        C=C_l, L=L_l, C0=C0_l,
        z_diag_ohm=[round(z, 3) for z in z_diag],
        kc=round(kc, 6), kl=round(kl, 6),
        next_db=round(next_db, 2),
        fext_db=round(fext_db, 2),
        td_ps_per_mm=round(td_ps_per_mm, 4),
    )
