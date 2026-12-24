"""KiCad 7 / 8 / 9 / 10 / 11 compatibility helpers for gpuroute.kicad.

Handles:
  - KiCad 8/9/10 `PCB_VIA` padstack overloads (`GetWidth(layer)`, `GetDrillValue(layer)`,
    `SetWidth(layer, ...)`, `SetDrill(layer, ...)`) vs. KiCad 7 zero-arg getters/setters.
  - Safe headless DRC execution: prefers `kicad-cli pcb drc` on KiCad 8/9/10/11 (avoiding
    known headless segfaults in `pcbnew.WriteDRCReport()` on KiCad 9/10) and falls back
    cleanly to `pcbnew.WriteDRCReport()` on KiCad 7 (where `kicad-cli pcb drc` is absent).
"""
from functools import lru_cache
import os
import re
import shutil
import subprocess


def kicad_major_version(pcbnew_mod=None, cli_bin='kicad-cli'):
    """Return installed KiCad major version integer (e.g. 7, 8, 9, 10) or None."""
    if pcbnew_mod is not None and hasattr(pcbnew_mod, 'Version'):
        try:
            m = re.match(r'^(\d+)', str(pcbnew_mod.Version()).strip())
            if m:
                return int(m.group(1))
        except Exception:
            pass
    exe = shutil.which(cli_bin)
    if exe:
        try:
            r = subprocess.run([exe, '--version'], capture_output=True, text=True, timeout=5)
            m = re.search(r'(\d+)\.\d+', (r.stdout or '') + (r.stderr or ''))
            if m:
                return int(m.group(1))
        except Exception:
            pass
    return None


@lru_cache(maxsize=4)
def has_kicad_cli_drc(cli_bin='kicad-cli'):
    """True when `kicad-cli pcb drc` is available (KiCad 8/9/10/11; False on KiCad 7)."""
    exe = shutil.which(cli_bin)
    if not exe:
        return False
    try:
        r = subprocess.run([exe, 'pcb', 'drc', '--help'], capture_output=True, text=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def via_width_nm(via, layer_id=None):
    """Return via copper diameter in nanometres across KiCad 7/8/9/10 SWIG signatures."""
    try:
        w = via.GetWidth()
        if w is not None:
            return int(w)
    except TypeError:
        pass
    lid = layer_id
    if lid is None and hasattr(via, 'TopLayer'):
        try:
            lid = via.TopLayer()
        except Exception:
            lid = 0
    if lid is None:
        lid = 0
    return int(via.GetWidth(lid))


def via_diameter_mm(via, layer_id=None):
    return via_width_nm(via, layer_id=layer_id) / 1e6


def via_drill_nm(via, layer_id=None):
    """Return via drill diameter in nanometres across KiCad 7/8/9/10 SWIG signatures."""
    lid = layer_id
    if lid is None and hasattr(via, 'TopLayer'):
        try:
            lid = via.TopLayer()
        except Exception:
            lid = 0
    if hasattr(via, 'GetDrillValue'):
        try:
            return int(via.GetDrillValue())
        except TypeError:
            if lid is not None:
                return int(via.GetDrillValue(lid))
    if hasattr(via, 'GetDrill'):
        try:
            return int(via.GetDrill())
        except TypeError:
            if lid is not None:
                return int(via.GetDrill(lid))
    return 0


def via_drill_mm(via, layer_id=None):
    return via_drill_nm(via, layer_id=layer_id) / 1e6


def set_via_width_nm(via, dia_nm, layer_id=None):
    """Set via copper diameter in nanometres across KiCad 7/8/9/10 SWIG signatures."""
    dia_i = int(dia_nm)
    try:
        via.SetWidth(dia_i)
        return
    except TypeError:
        pass
    lid = layer_id
    if lid is None and hasattr(via, 'TopLayer'):
        try:
            lid = via.TopLayer()
        except Exception:
            lid = 0
    via.SetWidth(0 if lid is None else lid, dia_i)


def set_via_drill_nm(via, drill_nm, layer_id=None):
    """Set via drill diameter in nanometres across KiCad 7/8/9/10 SWIG signatures."""
    dr_i = int(drill_nm)
    try:
        via.SetDrill(dr_i)
        return
    except TypeError:
        pass
    lid = layer_id
    if lid is None and hasattr(via, 'TopLayer'):
        try:
            lid = via.TopLayer()
        except Exception:
            lid = 0
    via.SetDrill(0 if lid is None else lid, dr_i)


def run_drc(pcb_path, out_rpt, board=None, pcbnew_mod=None, cli_bin='kicad-cli', severity_all=False):
    """Run KiCad DRC on `pcb_path` and write a standard text report to `out_rpt`.

    Uses `kicad-cli pcb drc` whenever supported (KiCad 8/9/10/11 — avoids headless
    `pcbnew.WriteDRCReport` crashes in KiCad 9/10), falling back to `pcbnew.WriteDRCReport`
    on KiCad 7. Returns the backend name used ('kicad-cli' or 'pcbnew').
    """
    if has_kicad_cli_drc(cli_bin):
        exe = shutil.which(cli_bin)
        cmd = [exe, 'pcb', 'drc', '--output', str(out_rpt), '--units', 'mm']
        if severity_all:
            cmd.append('--severity-all')
        cmd.append(str(pcb_path))
        env = os.environ.copy()
        env.setdefault('XDG_CONFIG_HOME', '/tmp')
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if os.path.exists(out_rpt) and os.path.getsize(out_rpt) > 0:
            return 'kicad-cli'
        raise RuntimeError(f'kicad-cli pcb drc failed (rc={r.returncode}): {r.stderr or r.stdout}')

    if pcbnew_mod is None:
        import pcbnew as pcbnew_mod  # type: ignore
    b = board if board is not None else pcbnew_mod.LoadBoard(str(pcb_path))
    units_mm = getattr(pcbnew_mod, 'EDA_UNITS_MILLIMETRES', getattr(pcbnew_mod, 'EDA_UNITS_MM', 1))
    pcbnew_mod.WriteDRCReport(b, str(out_rpt), units_mm, True)
    return 'pcbnew'
