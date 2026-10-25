#!/usr/bin/env python3
"""2-D field solver vs the owner's carrier solve (adsb-receiver sim/carrier/out/impedance.json: uniform 5 / 2.5 um
FD + Richardson) and Hammerstad-Jensen; plus IPC-2221 widths vs the pcb-design-guides table (section 3.3).

    python3 tests/test_fieldsolve.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuroute import fieldsolve as F, ipc  # noqa: E402

H, T, ER = 0.2104, 0.035, 4.4       # JLC04161H-7628 outer layer over In1


def main():
    fails = 0

    def chk(name, got, ref, tol):
        nonlocal fails
        ok = abs(got - ref) <= tol * abs(ref)
        fails += not ok
        print(f'{name}: {got:.3f} vs {ref} (+-{100 * tol:.1f} %) {"OK" if ok else "FAIL"}')
    chk('GCPW w0.32 g0.25 (owner 50.2)', F.impedance(H, T, 0.32, ER, g=0.25)['z0'], 50.2, 0.02)
    chk('pair w0.22 s0.18 Zdiff (owner 99.4)', F.impedance(H, T, 0.22, ER, s=0.18)['zdiff'], 99.4, 0.02)
    chk('pair w0.26 s0.15 Zdiff (owner 89.2)', F.impedance(H, T, 0.26, ER, s=0.15)['zdiff'], 89.2, 0.02)
    chk('pair w0.22 s0.18 Zcommon (owner 37.8)', F.impedance(H, T, 0.22, ER, s=0.18)['zcommon'], 37.8, 0.05)
    chk('microstrip w0.36 t5um no mask (HJ 53.4)', F.impedance(H, 0.005, 0.36, ER, tm=0)['z0'], 53.4, 0.025)
    chk('eps_eff (HJ 3.30)', F.impedance(H, 0.005, 0.36, ER, tm=0)['eps_eff'], 3.30, 0.02)
    chk('width for 50 ohm GCPW g0.25 (owner 0.32)', F.width_for(50, H, T, ER, g=0.25), 0.32, 0.03)
    for i, w10, w20 in ((0.5, 0.12, 0.08), (1, 0.30, 0.20), (2, 0.78, 0.51), (3, 1.37, 0.90)):
        chk(f'IPC-2221 1 oz outer {i} A dT10', ipc.width_for_current(i, 10, 0.035), w10, 0.05)
        chk(f'IPC-2221 1 oz outer {i} A dT20', ipc.width_for_current(i, 20, 0.035), w20, 0.06)
    chk('via 0.3 mm / 20 um at dT 20 (skill: 1 A)', ipc.via_current(0.3, 20, 20), 1.0, 0.05)
    chk('IPC-2221B B4 at 103 V', ipc.ipc2221b_spacing(103, 'B4'), 0.4, 1e-9)
    print('PASS' if not fails else f'FAIL ({fails})')
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main())
