"""Electrical / thermal design rules as functions (sources: pcb-design-guides skill, keys as there).

All lengths in mm, currents in A, temperatures in C.

IPC-2221 conductor relation (TS p.22-23; HP p.13-14; DFM p.47): I = k * dT^0.44 * A^0.725, A in mil^2 (cross
section), k = 0.048 external, 0.024 internal. HP p.13 labels the inverted result "width"; it is the area (skill
erratum). IPC-2152 (IPC p.42-44) finds inner ~= outer, so k_outer is used on every layer unless `inner_worst=True`.
"""
import math

MIL = 0.0254           # mm per mil
K_OUTER, K_INNER = 0.048, 0.024
RHO_CU = 1.72e-8       # ohm m at 20 C (annealed copper; HP p.8 / p.73: +0.39 %/C)
ALPHA_CU = 0.0039
K_CU, K_FR4 = 390.0, 0.3   # W/mK (HP p.49, p.56: copper ~400, FR-4 0.3-0.4; through-plane 0.3 used)


def ipc2221_area_mil2(i_a, dt_c, k=K_OUTER):
    """Cross-section (mil^2) that carries i_a at a rise of dt_c."""
    if i_a <= 0:
        return 0.0
    return (i_a / (k * dt_c ** 0.44)) ** (1.0 / 0.725)


def width_for_current(i_a, dt_c, t_cu_mm, inner=False, inner_worst=False):
    """Minimum trace width (mm) for current i_a, rise dt_c, finished copper thickness t_cu_mm."""
    k = K_INNER if (inner and inner_worst) else K_OUTER
    a = ipc2221_area_mil2(i_a, dt_c, k)
    return a / (t_cu_mm / MIL) * MIL


def current_for_width(w_mm, dt_c, t_cu_mm, inner=False, inner_worst=False):
    k = K_INNER if (inner and inner_worst) else K_OUTER
    a = (w_mm / MIL) * (t_cu_mm / MIL)
    return k * dt_c ** 0.44 * a ** 0.725


def via_barrel_area_mm2(drill_mm, plating_um=20.0):
    t = plating_um * 1e-3
    return math.pi / 4.0 * (drill_mm ** 2 - max(drill_mm - 2 * t, 0.0) ** 2)


def via_current(drill_mm, plating_um=20.0, dt_c=20.0):
    """Ampacity of one plated barrel: VIA p.40 relation with the internal k (0.024), beta 0.44 / 0.725.
    0.3 mm, 20 um, dT 20 -> 1.0 A, the skill's 1 A per 0.3 mm via [derived]."""
    a_mil2 = via_barrel_area_mm2(drill_mm, plating_um) / MIL ** 2
    return K_INNER * dt_c ** 0.44 * a_mil2 ** 0.725


def vias_needed(i_a, drill_mm, plating_um=20.0, dt_c=20.0, min_hc=4, hc_a=1.0):
    """Vias per layer transition: enough barrels for the current, and >= min_hc (HP p.70: at least 4 per current
    transition, never one, HP p.85) once the current reaches hc_a (what counts as 'high current': [unsourced],
    1 A = one 0.3 mm via's rating)."""
    if i_a <= 0:
        return 1
    n = math.ceil(i_a / via_current(drill_mm, plating_um, dt_c) - 1e-9)
    if i_a >= hc_a:
        n = max(n, min_hc)
    return max(n, 1)


def sheet_res(t_cu_mm, temp_c=20.0):
    """Sheet resistance (ohm/sq) of copper of thickness t."""
    return RHO_CU * (1 + ALPHA_CU * (temp_c - 20.0)) / (t_cu_mm * 1e-3)


def via_res(drill_mm, length_mm, plating_um=20.0, temp_c=20.0):
    a = via_barrel_area_mm2(drill_mm, plating_um) * 1e-6
    return RHO_CU * (1 + ALPHA_CU * (temp_c - 20.0)) * length_mm * 1e-3 / a


# IPC-2221B Table 6-1 (CT p.11; TS p.20-21), columns B1 inner, B2 outer bare, B4 outer masked, A6 bare leads.
# B2 values from CT/TS (IPC p.29-30 prints B2 = B3: erratum).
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
    return 299792458.0 / (f_hz * math.sqrt(er)) * 1e3


def critical_length_mm(rise_ns, er_eff=3.3):
    """Length from which a net needs controlled impedance: lambda_m / 12 with Fm = 0.5 / tr (HS p.11-12)."""
    fm = 0.5 / (rise_ns * 1e-9)
    return 299792458.0 / (fm * math.sqrt(er_eff)) * 1e3 / 12.0
