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
        env = os.environ.copy()
        env.setdefault('XDG_CONFIG_HOME', '/tmp')
        r = subprocess.run([exe, 'pcb', 'drc', '--help'], env=env, capture_output=True, text=True, timeout=5)
        out = (r.stdout or '') + (r.stderr or '')
        # KiCad 8.0 prints full `Usage: drc ... --output ...` help text while exiting rc=1
        # if INPUT_FILE is omitted; KiCad 9/10 exit rc=0; KiCad 7 prints unknown subcommand.
        return r.returncode == 0 or ('Usage: drc' in out and '--output' in out)
    except Exception:
        return False


def _default_via_layer(via, layer_id=None):
    if layer_id is not None:
        return layer_id
    if hasattr(via, 'TopLayer'):
        try:
            return via.TopLayer()
        except Exception:
            return 0
    return 0


def via_width_nm(via, layer_id=None):
    """Return via copper diameter in nanometres across KiCad 7/8/9/10 SWIG signatures.

    Prefers the layer-indexed overload `GetWidth(layer_id)` first so KiCad 10 does not emit
    its C++ `PCB_VIA::GetWidth called without a layer argument` debug assert, falling back to
    zero-arg `GetWidth()` on KiCad 7/8.
    """
    lid = _default_via_layer(via, layer_id)
    try:
        w = via.GetWidth(lid)
        if w is not None:
            return int(w)
    except TypeError:
        pass
    return int(via.GetWidth())


def via_diameter_mm(via, layer_id=None):
    return via_width_nm(via, layer_id=layer_id) / 1e6


def via_drill_nm(via, layer_id=None):
    """Return via drill diameter in nanometres across KiCad 7/8/9/10 SWIG signatures."""
    lid = _default_via_layer(via, layer_id)
    if hasattr(via, 'GetDrillValue'):
        try:
            return int(via.GetDrillValue(lid))
        except TypeError:
            return int(via.GetDrillValue())
    if hasattr(via, 'GetDrill'):
        try:
            return int(via.GetDrill(lid))
        except TypeError:
            return int(via.GetDrill())
    return 0


def via_drill_mm(via, layer_id=None):
    return via_drill_nm(via, layer_id=layer_id) / 1e6


def set_via_width_nm(via, dia_nm, layer_id=None):
    """Set via copper diameter in nanometres across KiCad 7/8/9/10 SWIG signatures."""
    dia_i = int(dia_nm)
    lid = _default_via_layer(via, layer_id)
    try:
        via.SetWidth(lid, dia_i)
        return
    except TypeError:
        pass
    via.SetWidth(dia_i)


def set_via_drill_nm(via, drill_nm, layer_id=None):
    """Set via drill diameter in nanometres across KiCad 7/8/9/10 SWIG signatures."""
    dr_i = int(drill_nm)
    lid = _default_via_layer(via, layer_id)
    try:
        via.SetDrill(lid, dr_i)
        return
    except TypeError:
        pass
    via.SetDrill(dr_i)


def via_type_codes(pcbnew_mod):
    """Return `(microvia, blind, buried, through)` enum values across KiCad 7-9 and KiCad 10+.

    KiCad 10 split `VIATYPE_BLIND_BURIED` (2) into `VIATYPE_BLIND` (2) and `VIATYPE_BURIED` (3),
    shifting `VIATYPE_THROUGH` from 3 to 4.
    """
    micro = getattr(pcbnew_mod, 'VIATYPE_MICROVIA', 1)
    blind = getattr(pcbnew_mod, 'VIATYPE_BLIND', getattr(pcbnew_mod, 'VIATYPE_BLIND_BURIED', 2))
    buried = getattr(pcbnew_mod, 'VIATYPE_BURIED', blind)
    through = getattr(pcbnew_mod, 'VIATYPE_THROUGH', 3)
    return micro, blind, buried, through


def board_polygon_outlines(board, out_poly_set, infer_if_necessary=False):
    """Call `board.GetBoardPolygonOutlines` across KiCad 7/8/9 (1-arg) and KiCad 10 (2-arg)."""
    try:
        return board.GetBoardPolygonOutlines(out_poly_set)
    except TypeError:
        return board.GetBoardPolygonOutlines(out_poly_set, bool(infer_if_necessary))


def zone_connection(item):
    """Return PAD/FOOTPRINT zone connection enum across KiCad 7/8 (`GetZoneConnection`) and 9/10 (`GetLocalZoneConnection`)."""
    if hasattr(item, 'GetZoneConnection'):
        return item.GetZoneConnection()
    if hasattr(item, 'GetLocalZoneConnection'):
        return item.GetLocalZoneConnection()
    return -1


def set_pad_pos0(pad, vec):
    """Set KiCad 7 pad-relative `Pos0` if supported (removed in KiCad 8/9/10 where `SetPosition` suffices)."""
    if hasattr(pad, 'SetPos0'):
        pad.SetPos0(vec)


def zone_do_not_allow_pour(zone):
    """Return True if rule-area zone blocks copper pour across KiCad 7-9 (`CopperPour`) and 10 (`ZoneFills`)."""
    if hasattr(zone, 'GetDoNotAllowCopperPour'):
        return bool(zone.GetDoNotAllowCopperPour())
    if hasattr(zone, 'GetDoNotAllowZoneFills'):
        return bool(zone.GetDoNotAllowZoneFills())
    return False


def set_zone_do_not_allow_pour(zone, disallow=True):
    """Set rule-area copper-pour keepout flag across KiCad 7-9 (`CopperPour`) and 10 (`ZoneFills`)."""
    if hasattr(zone, 'SetDoNotAllowCopperPour'):
        zone.SetDoNotAllowCopperPour(bool(disallow))
    elif hasattr(zone, 'SetDoNotAllowZoneFills'):
        zone.SetDoNotAllowZoneFills(bool(disallow))


def pad_local_clearance_nm(pad, fp=None):
    """Return effective pad/footprint local clearance override in nm across KiCad 7-10 (`std::optional` -> `None`)."""
    if hasattr(pad, 'GetLocalClearanceOverrides'):
        val = pad.GetLocalClearanceOverrides(None)
        return 0 if val is None else int(val)
    val = None
    if hasattr(pad, 'GetLocalClearance'):
        try:
            val = pad.GetLocalClearance(None)
        except TypeError:
            val = pad.GetLocalClearance()
    if (val is None or int(val) == 0) and fp is not None and hasattr(fp, 'GetLocalClearance'):
        try:
            fval = fp.GetLocalClearance()
        except TypeError:
            fval = None
        if fval is not None and int(fval) > 0:
            val = fval
    return 0 if val is None else int(val)


def pad_local_mask_margin_nm(pad):
    """Return pad local solder-mask margin in nm across KiCad 7-10 (`None` -> `0`)."""
    if hasattr(pad, 'GetLocalSolderMaskMargin'):
        val = pad.GetLocalSolderMaskMargin()
        if val is not None:
            return int(val)
    if hasattr(pad, 'GetSolderMaskExpansion'):
        try:
            val = pad.GetSolderMaskExpansion()
        except TypeError:
            val = pad.GetSolderMaskExpansion(pad.GetLayer())
        if val is not None:
            return int(val)
    return 0


@lru_cache(maxsize=4)
def has_kicad_cli_refill_zones(cli_bin='kicad-cli'):
    """True when `kicad-cli pcb drc` supports `--refill-zones --save-board` (KiCad 10+)."""
    exe = shutil.which(cli_bin)
    if not exe:
        return False
    try:
        env = os.environ.copy()
        env.setdefault('XDG_CONFIG_HOME', '/tmp')
        r = subprocess.run([exe, 'pcb', 'drc', '--help'], env=env, capture_output=True, text=True, timeout=5)
        out = (r.stdout or '') + (r.stderr or '')
        return '--refill-zones' in out and '--save-board' in out
    except Exception:
        return False


def run_drc(pcb_path, out_rpt, board=None, pcbnew_mod=None, cli_bin='kicad-cli',
            severity_all=False, refill_zones=False, save_board=False):
    """Run KiCad DRC on `pcb_path` and write a standard text report to `out_rpt`.

    Uses `kicad-cli pcb drc` whenever supported (KiCad 8/9/10/11 — avoids headless
    `pcbnew.WriteDRCReport` crashes in KiCad 9/10), falling back to `pcbnew.WriteDRCReport`
    on KiCad 7. When `refill_zones=True` (and supported, KiCad 10+), passes `--refill-zones`
    (and `--save-board` when `save_board=True`) for SWIG-free headless zone refill.
    Returns the backend name used ('kicad-cli' or 'pcbnew').
    """
    if has_kicad_cli_drc(cli_bin):
        exe = shutil.which(cli_bin)
        cmd = [exe, 'pcb', 'drc', '--output', str(out_rpt), '--units', 'mm']
        if severity_all:
            cmd.append('--severity-all')
        if refill_zones and has_kicad_cli_refill_zones(cli_bin):
            cmd.append('--refill-zones')
            if save_board:
                cmd.append('--save-board')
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
