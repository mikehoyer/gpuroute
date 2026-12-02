"""Electrical and thermal PCB design rules as pure Python functions.

All lengths in mm, currents in A, temperatures in C.

IPC-2221 conductor relation: I = k * dT^0.44 * A^0.725, A in mil^2 (cross-section), k = 0.048 external, 0.024
internal. IPC-2152 finds inner ~= outer, so k_outer is used on every layer unless ``inner_worst=True``.
"""
import math

MIL = 0.0254           # mm per mil
K_OUTER, K_INNER = 0.048, 0.024
RHO_CU = 1.72e-8       # ohm m at 20 C (annealed copper; +0.39 %/C)
ALPHA_CU = 0.0039
K_CU, K_FR4 = 390.0, 0.3   # W/mK (copper ~390, FR-4 through-plane 0.3)


def _pos(name, val):
    if val <= 0:
        raise ValueError(f'{name} must be > 0 (got {val})')


def ipc2221_area_mil2(i_a, dt_c, k=K_OUTER):
    """Cross-section (mil^2) that carries i_a at a rise of dt_c."""
    if i_a <= 0:
        return 0.0
    _pos('dt_c', dt_c)
    _pos('k', k)
    return (i_a / (k * dt_c ** 0.44)) ** (1.0 / 0.725)


def width_for_current(i_a, dt_c, t_cu_mm, inner=False, inner_worst=False):
    """Minimum trace width (mm) for current i_a, rise dt_c, finished copper thickness t_cu_mm."""
    _pos('t_cu_mm', t_cu_mm)
    k = K_INNER if (inner and inner_worst) else K_OUTER
    a = ipc2221_area_mil2(i_a, dt_c, k)
    return a / (t_cu_mm / MIL) * MIL


def current_for_width(w_mm, dt_c, t_cu_mm, inner=False, inner_worst=False):
    if w_mm <= 0:
        return 0.0
    _pos('dt_c', dt_c)
    _pos('t_cu_mm', t_cu_mm)
    k = K_INNER if (inner and inner_worst) else K_OUTER
    a = (w_mm / MIL) * (t_cu_mm / MIL)
    return k * dt_c ** 0.44 * a ** 0.725


def via_barrel_area_mm2(drill_mm, plating_um=20.0):
    _pos('drill_mm', drill_mm)
    _pos('plating_um', plating_um)
    t = plating_um * 1e-3
    return math.pi / 4.0 * (drill_mm ** 2 - max(drill_mm - 2 * t, 0.0) ** 2)


def via_current(drill_mm, plating_um=20.0, dt_c=20.0):
    """Ampacity of one plated barrel (internal k = 0.024, exponents 0.44 / 0.725; 0.3 mm / 20 um / dT 20 C -> ~1 A)."""
    _pos('dt_c', dt_c)
    a_mil2 = via_barrel_area_mm2(drill_mm, plating_um) / MIL ** 2
    return K_INNER * dt_c ** 0.44 * a_mil2 ** 0.725


def vias_needed(i_a, drill_mm, plating_um=20.0, dt_c=20.0, min_hc=4, hc_a=1.0):
    """Vias per layer transition: enough barrels for the current, and >= min_hc once current reaches hc_a."""
    if i_a <= 0:
        return 1
    n = math.ceil(i_a / via_current(drill_mm, plating_um, dt_c) - 1e-9)
    if i_a >= hc_a:
        n = max(n, min_hc)
    return max(n, 1)


def sheet_res(t_cu_mm, temp_c=20.0):
    """Sheet resistance (ohm/sq) of copper of thickness t."""
    _pos('t_cu_mm', t_cu_mm)
    return RHO_CU * (1 + ALPHA_CU * (temp_c - 20.0)) / (t_cu_mm * 1e-3)


def via_res(drill_mm, length_mm, plating_um=20.0, temp_c=20.0):
    a = via_barrel_area_mm2(drill_mm, plating_um) * 1e-6
    return RHO_CU * (1 + ALPHA_CU * (temp_c - 20.0)) * length_mm * 1e-3 / a


# IPC-2221B Table 6-1, columns B1 inner, B2 outer bare, B4 outer masked, A6 bare leads.
_IPC2221B = [(15, 0.05, 0.1, 0.05, 0.13), (30, 0.05, 0.1, 0.05, 0.25), (50, 0.1, 0.6, 0.13, 0.4),
             (100, 0.1, 0.6, 0.13, 0.5), (150, 0.2, 0.6, 0.4, 0.8), (300, 0.2, 1.25, 0.4, 0.8),
             (500, 0.25, 2.5, 0.8, 1.5)]
_PER_V = (0.0025, 0.005, 0.00305, 0.00305)
_COL = {'B1': 0, 'B2': 1, 'B4': 2, 'A6': 3}


def ipc2221b_spacing(v_peak, col='B4'):
    c = _COL[col]
    for row in _IPC2221B:
        if v_peak <= row[0]:
            return row[1 + c]
    return _IPC2221B[-1][1 + c] + (v_peak - 500) * _PER_V[c]


def lambda_mm(f_hz, er=4.4):
    _pos('f_hz', f_hz)
    _pos('er', er)
    return 299792458.0 / (f_hz * math.sqrt(er)) * 1e3


def critical_length_mm(rise_ns, er_eff=3.3):
    """Length from which a net needs controlled impedance: lambda / 12 with f_knee = 0.5 / tr."""
    _pos('rise_ns', rise_ns)
    _pos('er_eff', er_eff)
    fm = 0.5 / (rise_ns * 1e-9)
    return 299792458.0 / (fm * math.sqrt(er_eff)) * 1e3 / 12.0
