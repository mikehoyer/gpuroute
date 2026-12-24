#!/usr/bin/env python3
"""Import gpuroute solution.json into a KiCad 7/8/9/10/11 board, fill zones, and run DRC.

    python3 kicad/import_solution.py board.kicad_pcb solution.json out_dir/ [--no-fill] [--no-drc] [--also more.json] [--backend auto|pcbnew|sexpr]

Writes out_dir/<board>.kicad_pcb with the board's .kicad_pro / .kicad_dru copied next to it first (pcbnew's
SaveBoard rewrites the project file from the loaded board, so they must be present when the board is loaded).
Nets are matched by name. Zone fill runs on a saved and reloaded board (filling a freshly edited board can
segfault in KiCad 7). DRC uses `kicad-cli pcb drc` on KiCad 8/9/10/11 and falls back to `pcbnew.WriteDRCReport`
on KiCad 7. When `pcbnew` is unavailable or `--backend sexpr` is passed, uses the pure-Python S-expression writer.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
import re
import shutil
import sys

try:
    import pcbnew
except ImportError:
    pcbnew = None

try:
    from . import _compat
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _compat  # noqa: E402

def FM(v):
    return int(round(v * 1e6))     # pcbnew.FromMM truncates (128.0715 -> 128071499 nm)


def summarize_drc(rpt):
    with open(rpt) as f:
        txt = f.read()
    out = {}
    m = re.search(r'\*\* Found (\d+) DRC violations \*\*', txt, re.IGNORECASE)
    out['violations'] = int(m.group(1)) if m else None
    m = re.search(r'\*\* Found (\d+) unconnected (?:pads|items) \*\*', txt, re.IGNORECASE)
    out['unconnected'] = int(m.group(1)) if m else None
    m = re.search(r'\*\* Found (\d+) Footprint errors \*\*', txt, re.IGNORECASE)
    out['footprint_errors'] = int(m.group(1)) if m else None
    types = {}
    for t in re.findall(r'^\[(\w+)\]', txt, re.M):
        types[t] = types.get(t, 0) + 1
    out['by_type'] = types
    return out


def _copy_if_diff(src, dst):
    if os.path.exists(dst) and os.path.samefile(src, dst):
        return
    shutil.copy(src, dst)


def apply_solution_to_board(board, sol, replace_unlocked=False, seed_bytes=None):
    """Apply a gpuroute solution dict directly to a loaded pcbnew.BOARD (in-place, reusable by CLI & Action Plugin).
    Returns (n_removed, n_tracks_added, n_vias_added, missing_nets)."""
    if seed_bytes is not None and hasattr(pcbnew, 'KIID') and hasattr(pcbnew.KIID, 'SeedGenerator'):
        h = hashlib.sha256(seed_bytes + json.dumps([sol.get('tracks', []), sol.get('vias', [])]).encode()).digest()
        pcbnew.KIID.SeedGenerator(int.from_bytes(h[:4], 'little'))
    n_removed = 0
    if replace_unlocked:
        to_del = [t for t in board.GetTracks() if not t.IsLocked()]
        for t in to_del:
            board.Remove(t)
        n_removed = len(to_del)
    lid = {board.GetLayerName(l): l for l in board.GetEnabledLayers().CuStack()}
    f_name, b_name = board.GetLayerName(pcbnew.F_Cu), board.GetLayerName(pcbnew.B_Cu)
    nets = {}
    missing = set()

    def net(nm):
        if nm not in nets:
            nets[nm] = board.FindNet(nm)
            if nets[nm] is None:
                missing.add(nm)
        return nets[nm]

    # Apply any pre-route pin/bit/byte swaps to footprint pads (and concentric VIPPO vias) before adding tracks/vias
    ps = sol.get('pin_swaps')
    swaps_list = ps.get('swaps', []) if isinstance(ps, dict) else (ps if isinstance(ps, list) else [])
    if swaps_list:
        by_ref_pin = {(s['ref'], str(s['pin'])): s['new_net'] for s in swaps_list}
        swapped_pad_vias = []
        for fp in board.GetFootprints():
            ref = fp.GetReference()
            for pad in fp.Pads():
                key = (ref, str(pad.GetNumber()))
                if key in by_ref_pin:
                    n = net(by_ref_pin[key])
                    if n is not None:
                        old_nm = pad.GetNetname()
                        pos = pad.GetPosition()
                        swapped_pad_vias.append((pos.x / 1e6, pos.y / 1e6, old_nm, n))
                        pad.SetNet(n)
        if swapped_pad_vias:
            for item in board.GetTracks():
                if not isinstance(item, pcbnew.PCB_VIA):
                    continue
                vp = item.GetPosition()
                vx, vy = vp.x / 1e6, vp.y / 1e6
                vnm = item.GetNetname()
                for px, py, old_nm, new_n in swapped_pad_vias:
                    if vnm == old_nm and (vx - px) ** 2 + (vy - py) ** 2 <= 0.05 ** 2:
                        item.SetNet(new_n)
                        break

    nt = nv = 0
    for t in sol.get('tracks', ()):
        n = net(t['net_name'])
        if n is None:
            continue
        if t.get('arc') and 'mid' in t and hasattr(pcbnew, 'PCB_ARC'):
            tr = pcbnew.PCB_ARC(board)
            tr.SetStart(pcbnew.VECTOR2I(FM(t['a'][0]), FM(t['a'][1])))
            tr.SetMid(pcbnew.VECTOR2I(FM(t['mid'][0]), FM(t['mid'][1])))
            tr.SetEnd(pcbnew.VECTOR2I(FM(t['b'][0]), FM(t['b'][1])))
        else:
            tr = pcbnew.PCB_TRACK(board)
            tr.SetStart(pcbnew.VECTOR2I(FM(t['a'][0]), FM(t['a'][1])))
            tr.SetEnd(pcbnew.VECTOR2I(FM(t['b'][0]), FM(t['b'][1])))
        tr.SetWidth(FM(t['width']))
        tr.SetLayer(lid[t['layer']])
        tr.SetNet(n)
        board.Add(tr)
        nt += 1
    for v in sol.get('vias', ()):
        n = net(v['net_name'])
        if n is None:
            continue
        x = pcbnew.PCB_VIA(board)
        x.SetPosition(pcbnew.VECTOR2I(FM(v['pos'][0]), FM(v['pos'][1])))
        span = v.get('span') or [f_name, b_name]
        vt_micro, vt_blind, vt_buried, vt_through = _compat.via_type_codes(pcbnew)
        vkind = v.get('via_type')
        # SetViaType MUST precede SetLayerPair in pcbnew: through-vias ignore SetLayerPair / reset to F.Cu-B.Cu.
        if vkind == 'microvia':
            x.SetViaType(vt_micro)
        elif (span[0], span[-1]) == (f_name, b_name) and vkind in (None, 'through'):
            x.SetViaType(vt_through)
        elif vkind == 'buried' or (span[0] != f_name and span[-1] != b_name):
            x.SetViaType(vt_buried)
        else:
            x.SetViaType(vt_blind)
        x.SetLayerPair(lid[span[0]], lid[span[-1]])
        _compat.set_via_width_nm(x, FM(v['diameter']), layer_id=lid[span[0]])
        _compat.set_via_drill_nm(x, FM(v['drill']), layer_id=lid[span[0]])
        x.SetNet(n)
        board.Add(x)
        nv += 1
    # Import reference-plane antipad keepout zones (rule areas preventing copper pour only)
    for ap_item in sol.get('antipads', ()):
        lname = ap_item.get('layer')
        pts = ap_item.get('polygon') or ()
        if lname not in lid or len(pts) < 3:
            continue
        z = pcbnew.ZONE(board)
        z.SetLayer(lid[lname])
        z.SetIsRuleArea(True)
        _compat.set_zone_do_not_allow_pour(z, True)
        z.SetDoNotAllowTracks(False)
        z.SetDoNotAllowVias(False)
        z.SetDoNotAllowPads(False)
        if hasattr(z, 'SetDoNotAllowFootprints'):
            z.SetDoNotAllowFootprints(False)
        if hasattr(z, 'SetZoneName') and ap_item.get('name'):
            z.SetZoneName(str(ap_item['name']))
        ol = z.Outline()
        idx_o = ol.NewOutline()
        for q in pts:
            ol.Append(FM(q[0]), FM(q[1]), idx_o)
        board.Add(z)
    # Import synthesized copper power pours (`sol['power_pours']`)
    for pp in sol.get('power_pours', ()):
        n = net(pp.get('net_name', ''))
        lname = pp.get('layer')
        pts = pp.get('polygon') or ()
        if n is None or lname not in lid or len(pts) < 3:
            continue
        z = pcbnew.ZONE(board)
        z.SetLayer(lid[lname])
        z.SetNet(n)
        if hasattr(z, 'SetAssignedPriority'):
            z.SetAssignedPriority(int(pp.get('priority', 2)))
        elif hasattr(z, 'SetPriority'):
            z.SetPriority(int(pp.get('priority', 2)))
        z.SetLocalClearance(FM(float(pp.get('clearance', 0.15))))
        z.SetMinThickness(FM(float(pp.get('min_width', 0.12))))
        if hasattr(z, 'SetPadConnection'):
            solid = bool(pp.get('solid_pads', True))
            z.SetPadConnection(getattr(pcbnew, 'ZONE_CONNECTION_FULL', 2) if solid
                               else getattr(pcbnew, 'ZONE_CONNECTION_THERMAL', 1))
        if hasattr(z, 'SetIslandRemovalMode') and hasattr(pcbnew, 'ISLAND_REMOVAL_MODE_ALWAYS'):
            z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
        ol = z.Outline()
        idx_o = ol.NewOutline()
        for q in pts:
            ol.Append(FM(q[0]), FM(q[1]), idx_o)
        board.Add(z)
    return n_removed, nt, nv, sorted(missing)


def add_native_teardrops(board, max_track_ratio=0.72, length_mult=1.15, min_clearance_mm=0.10):
    """Add native KiCad teardrop zones (`SetTeardropAreaType(1)`) at fine-pitch via/pad entries
    where a track width is narrower than `max_track_ratio * landing_diameter`.

    Verifies clearance to non-same-net tracks and vias before placing each teardrop polygon so
    DRC stays 0 violations. Returns number of teardrops added.
    """
    import math
    # Build lookup of vias & round pads by (net_code, layer_id)
    landings = {}
    other_items = {}
    for tr in board.GetTracks():
        nc = tr.GetNetCode()
        if isinstance(tr, pcbnew.PCB_VIA):
            p = tr.GetPosition()
            vx, vy = p.x / 1e6, p.y / 1e6
            vd = _compat.via_diameter_mm(tr)
            for lid_v in (tr.TopLayer(), tr.BottomLayer()):
                landings.setdefault((nc, lid_v), []).append((vx, vy, vd))
                other_items.setdefault(lid_v, []).append((nc, vx, vy, 0.5 * vd))
        else:
            lid_t = tr.GetLayer()
            a, b = tr.GetStart(), tr.GetEnd()
            other_items.setdefault(lid_t, []).append((nc, 0.5 * (a.x + b.x) / 1e6, 0.5 * (a.y + b.y) / 1e6,
                                                      0.5 * math.hypot(b.x - a.x, b.y - a.y) / 1e6 + 0.5 * tr.GetWidth() / 1e6))

    added = 0
    seen = set()
    tracks_snap = [tr for tr in board.GetTracks() if not isinstance(tr, pcbnew.PCB_VIA) and not isinstance(tr, pcbnew.PCB_ARC)]
    for tr in tracks_snap:
        nc = tr.GetNetCode()
        if nc <= 0:
            continue
        lid_t = tr.GetLayer()
        w = tr.GetWidth() / 1e6
        a, b = tr.GetStart(), tr.GetEnd()
        ax, ay, bx, by = a.x / 1e6, a.y / 1e6, b.x / 1e6, b.y / 1e6
        L = math.hypot(bx - ax, by - ay)
        if L < 0.25:
            continue
        ux, uy = (bx - ax) / L, (by - ay) / L
        nx_, ny_ = -uy, ux
        cands = landings.get((nc, lid_t), ())
        for is_start, (ex, ey, dx, dy) in ((True, (ax, ay, ux, uy)), (False, (bx, by, -ux, -uy))):
            for (vx, vy, vd) in cands:
                if math.hypot(vx - ex, vy - ey) > 0.03:
                    continue
                if w >= max_track_ratio * vd:
                    continue
                key = (nc, lid_t, round(vx, 3), round(vy, 3), round(dx, 2), round(dy, 2))
                if key in seen:
                    continue
                td_len = min(0.45 * L, max(0.18, length_mult * vd))
                if td_len < 0.14:
                    continue
                r_land = 0.42 * vd
                r_tr = 0.50 * w
                # Build tapered teardrop wedge from via center (width 2*r_land) to track at td_len (width 2*r_tr)
                p_tip_l = (vx + td_len * dx + r_tr * nx_, vy + td_len * dy + r_tr * ny_)
                p_tip_r = (vx + td_len * dx - r_tr * nx_, vy + td_len * dy - r_tr * ny_)
                p_base_l = (vx + r_land * nx_, vy + r_land * ny_)
                p_base_r = (vx - r_land * nx_, vy - r_land * ny_)
                # Quick non-same-net clearance check around teardrop midpoint
                mx, my = vx + 0.45 * td_len * dx, vy + 0.45 * td_len * dy
                rad_chk = max(r_land, 0.55 * td_len) + min_clearance_mm
                clear = True
                for (onc, ox, oy, orad) in other_items.get(lid_t, ()):
                    if onc == nc:
                        continue
                    if math.hypot(mx - ox, my - oy) < rad_chk + orad:
                        clear = False
                        break
                if not clear:
                    continue
                z = pcbnew.ZONE(board)
                z.SetLayer(lid_t)
                z.SetNet(tr.GetNet())
                if hasattr(z, 'SetZoneName'):
                    z.SetZoneName('gpuroute_teardrop')
                if hasattr(z, 'SetAssignedPriority'):
                    z.SetAssignedPriority(5)
                td_enum = getattr(pcbnew, 'TEARDROP_TYPE_TD_VIAPAD', None)
                if td_enum is not None and hasattr(z, 'SetTeardropAreaType'):
                    z.SetTeardropAreaType(td_enum)
                z.SetLocalClearance(FM(min_clearance_mm))
                z.SetMinThickness(FM(0.05))
                if hasattr(z, 'SetPadConnection'):
                    z.SetPadConnection(getattr(pcbnew, 'ZONE_CONNECTION_FULL', 2))
                ol = z.Outline()
                idx_o = ol.NewOutline()
                for qx, qy in (p_base_l, p_tip_l, p_tip_r, p_base_r):
                    ol.Append(FM(qx), FM(qy), idx_o)
                board.Add(z)
                seen.add(key)
                added += 1
    return added


def _pt_seg_dist_mm(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def prune_dangling_vias_and_stubs(board):
    """Remove unused pre-placed signal vias (< 2 distinct connected copper layers) and orphaned
    outer-layer fanout stubs left unconnected after routing, skipping all power/GND plane nets.

    Returns `(pruned_vias, pruned_stubs)`.
    """
    # Collect ordered copper layer IDs on this board (top -> bottom)
    cu_ids = []
    for lid in range(pcbnew.PCB_LAYER_ID_COUNT):
        if board.IsLayerEnabled(lid) and pcbnew.IsCopperLayer(lid):
            cu_ids.append(lid)
    if not cu_ids:
        return 0, 0
    id2idx = {lid: i for i, lid in enumerate(cu_ids)}

    # Protect all GND and zone-owning power nets
    pwr_nets = {'', 'GND', 'DGND', 'AGND', 'PGND', 'VSS', 'GND_CHASSIS'}
    for z in board.Zones():
        if not z.GetIsRuleArea():
            zn = z.GetNetname()
            if zn:
                pwr_nets.add(zn)

    def _is_pwr(nm):
        u = nm.upper().lstrip('/')
        return nm in pwr_nets or u.startswith(('GND', 'PGND', 'AGND', 'DGND', 'VSS'))

    # Index tracks/arcs by (net_name, layer_id) and pads by (net_name, layer_id)
    trk_segs = defaultdict(list)
    for item in board.GetTracks():
        if isinstance(item, pcbnew.PCB_VIA):
            continue
        nm = item.GetNetname()
        lid = item.GetLayer()
        a, b = item.GetStart(), item.GetEnd()
        hw = 0.5 * item.GetWidth() / 1e6
        trk_segs[(nm, lid)].append((a.x / 1e6, a.y / 1e6, b.x / 1e6, b.y / 1e6, hw))

    pad_pts = defaultdict(list)
    for fp in board.GetFootprints():
        for p in fp.Pads():
            nm = p.GetNetname()
            pos, sz = p.GetPosition(), p.GetSize()
            px, py = pos.x / 1e6, pos.y / 1e6
            pr = 0.5 * max(sz.x, sz.y) / 1e6
            lset = p.GetLayerSet()
            for lid in cu_ids:
                if lset.Contains(lid):
                    pad_pts[(nm, lid)].append((px, py, pr))

    pruned_vias = 0
    for item in list(board.GetTracks()):
        if not isinstance(item, pcbnew.PCB_VIA):
            continue
        nm = item.GetNetname()
        if _is_pwr(nm):
            continue
        tl, bl = item.TopLayer(), item.BottomLayer()
        if tl not in id2idx or bl not in id2idx:
            continue
        lo, hi = min(id2idx[tl], id2idx[bl]), max(id2idx[tl], id2idx[bl])
        vp = item.GetPosition()
        vx, vy = vp.x / 1e6, vp.y / 1e6
        vr = 0.5 * _compat.via_diameter_mm(item)
        used = []
        for li in range(lo, hi + 1):
            lid = cu_ids[li]
            has_t = any(_pt_seg_dist_mm(vx, vy, ax, ay, bx, by) <= vr + hw + 0.03
                        for ax, ay, bx, by, hw in trk_segs[(nm, lid)])
            has_p = any(math.hypot(px - vx, py - vy) <= vr + pr + 0.03
                        for px, py, pr in pad_pts[(nm, lid)])
            if has_t or has_p:
                used.append(li)
        if len(used) < 2:
            board.Delete(item)
            pruned_vias += 1
        elif min(used) > lo or max(used) < hi:
            item.SetLayerPair(cu_ids[min(used)], cu_ids[max(used)])

    # Prune orphaned outer-layer fanout stubs whose endpoint lost its via and has no other connection
    via_pts = defaultdict(list)
    for item in board.GetTracks():
        if not isinstance(item, pcbnew.PCB_VIA):
            continue
        nm = item.GetNetname()
        tl, bl = item.TopLayer(), item.BottomLayer()
        if tl not in id2idx or bl not in id2idx:
            continue
        vp = item.GetPosition()
        vx, vy, vr = vp.x / 1e6, vp.y / 1e6, 0.5 * _compat.via_diameter_mm(item)
        for li in range(min(id2idx[tl], id2idx[bl]), max(id2idx[tl], id2idx[bl]) + 1):
            via_pts[(nm, cu_ids[li])].append((vx, vy, vr))

    pruned_stubs = 0
    for outer_lid in (pcbnew.F_Cu, pcbnew.B_Cu):
        outer_trks = [t for t in board.GetTracks()
                      if not isinstance(t, pcbnew.PCB_VIA) and t.GetLayer() == outer_lid]
        changed = True
        while changed:
            changed = False
            for tr in list(outer_trks):
                nm = tr.GetNetname()
                if _is_pwr(nm):
                    continue
                ax, ay = tr.GetStart().x / 1e6, tr.GetStart().y / 1e6
                bx, by = tr.GetEnd().x / 1e6, tr.GetEnd().y / 1e6
                hw = 0.5 * tr.GetWidth() / 1e6

                def _pt_ok(px, py):
                    if any(math.hypot(px - vx, py - vy) <= vr + hw + 0.03 for vx, vy, vr in via_pts[(nm, outer_lid)]):
                        return True
                    if any(math.hypot(px - qx, py - qy) <= pr + hw + 0.03 for qx, qy, pr in pad_pts[(nm, outer_lid)]):
                        return True
                    for ot in outer_trks:
                        if ot is tr or ot.GetNetname() != nm:
                            continue
                        ox1, oy1 = ot.GetStart().x / 1e6, ot.GetStart().y / 1e6
                        ox2, oy2 = ot.GetEnd().x / 1e6, ot.GetEnd().y / 1e6
                        if _pt_seg_dist_mm(px, py, ox1, oy1, ox2, oy2) <= hw + 0.5 * ot.GetWidth() / 1e6 + 0.02:
                            return True
                    return False

                if not _pt_ok(ax, ay) or not _pt_ok(bx, by):
                    board.Delete(tr)
                    outer_trks.remove(tr)
                    pruned_stubs += 1
                    changed = True

    return pruned_vias, pruned_stubs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pcb', help='input .kicad_pcb file')
    ap.add_argument('solution', help='input gpuroute solution.json')
    ap.add_argument('outdir', nargs='?', default=None,
                    help='output directory OR output .kicad_pcb file path (optional with --in-place)')
    ap.add_argument('--no-fill', action='store_true')
    ap.add_argument('--no-drc', action='store_true')
    ap.add_argument('--empty', action='store_true',
                    help='ignore solution file and write baseline (0 added tracks/vias) for DRC diffing')
    ap.add_argument('--also', action='append', default=[],
                    help='more solutions to put on the board (e.g. gpuroute.fanout --solution: the fanout copper that '
                         'the router treated as fixed)')
    ap.add_argument('--replace-unlocked', action='store_true',
                    help='remove existing unlocked tracks/arcs/vias before importing the new solution (preserves locked)')
    ap.add_argument('--in-place', action='store_true',
                    help='update the input .kicad_pcb atomically in place (writes a .bak backup unless --no-backup)')
    ap.add_argument('--no-backup', action='store_true', help='with --in-place, do not write a .kicad_pcb.bak backup')
    ap.add_argument('--teardrops', action='store_true',
                    help='add native KiCad teardrop zones at fine-pitch via/pad entries before zone fill')
    ap.add_argument('--prune-dangling', action='store_true',
                    help='prune unused pre-placed signal vias (< 2 connected layers) and orphaned outer-layer fanout stubs')
    ap.add_argument('--backend', choices=('auto', 'pcbnew', 'sexpr'), default='auto',
                    help='KiCad board I/O backend: auto (pcbnew if installed, else pure-Python sexpr), pcbnew, or sexpr')
    a = ap.parse_args()
    if not a.in_place and not a.outdir:
        ap.error('outdir is required unless --in-place is passed')
    backend = ('pcbnew' if pcbnew is not None else 'sexpr') if a.backend == 'auto' else a.backend
    if backend == 'pcbnew' and pcbnew is None:
        raise RuntimeError('pcbnew Python module is not installed; pass --backend sexpr for pure-Python I/O')
    base = os.path.splitext(a.pcb)[0]
    name = os.path.basename(base)
    if a.in_place:
        outdir = a.outdir or os.path.dirname(os.path.abspath(a.pcb))
        os.makedirs(outdir, exist_ok=True)
        if not a.no_backup:
            shutil.copy2(a.pcb, a.pcb + '.bak')
        out = os.path.abspath(a.pcb)
        work_out = out + '.gpuroute_tmp.kicad_pcb'
        shutil.copy2(a.pcb, work_out)
    else:
        if a.outdir.lower().endswith('.kicad_pcb') and not os.path.isdir(a.outdir):
            out = os.path.abspath(a.outdir)
            outdir = os.path.dirname(out) or '.'
            out_stem = os.path.splitext(os.path.basename(out))[0]
        else:
            outdir = a.outdir
            out_stem = name
            out = os.path.join(outdir, out_stem + '.kicad_pcb')
        os.makedirs(outdir, exist_ok=True)
        for ext in ('.kicad_pro', '.kicad_dru', '.kicad_prl'):
            if os.path.exists(base + ext):
                _copy_if_diff(base + ext, os.path.join(outdir, out_stem + ext))
        _copy_if_diff(a.pcb, out)
        work_out = out

    if a.empty:
        sol = dict(format='gpuroute-solution', version=1, tracks=[], vias=[])
    else:
        with open(a.solution) as f:
            sol = json.load(f)
        if sol.get('format') != 'gpuroute-solution':
            raise ValueError(f'{a.solution}: not a gpuroute-solution file')
    for extra in a.also:
        with open(extra) as f:
            e = json.load(f)
        if e.get('format') != 'gpuroute-solution':
            raise ValueError(f'{extra}: not a gpuroute-solution file')
        sol = dict(sol, tracks=sol['tracks'] + e['tracks'], vias=sol['vias'] + e['vias'])
    with open(a.pcb, 'rb') as f:
        pcb_bytes = f.read()

    if backend == 'sexpr':
        try:
            from . import sexpr_pcb
        except ImportError:
            import sexpr_pcb  # noqa: E402
        n_rem, nt, nv, missing = sexpr_pcb.import_solution_sexpr(
            work_out, sol, work_out, replace_unlocked=a.replace_unlocked, seed_bytes=pcb_bytes,
        )
        if missing:
            print('warning: nets not on board:', missing, file=sys.stderr)
        if a.in_place:
            os.replace(work_out, out)
        rem_s = f'-{n_rem} unlocked, ' if a.replace_unlocked else ''
        print(f'{out}: {rem_s}+{nt} tracks, +{nv} vias (sexpr)')
        drc_done = False
        if not a.no_fill:
            if _compat.has_kicad_cli_refill_zones():
                # KiCad 10+: SWIG-free headless zone fill + optional DRC in a single kicad-cli invocation
                rpt = os.path.join(outdir, 'drc.rpt') if not a.no_drc else (out + '.gpuroute_fill_drc.rpt')
                _compat.run_drc(out, rpt, refill_zones=True, save_board=True)
                print('zones filled (kicad-cli)')
                if not a.no_drc:
                    s = summarize_drc(rpt)
                    with open(os.path.join(outdir, 'drc.json'), 'w') as f:
                        json.dump(s, f, indent=1)
                    print('DRC:', json.dumps(s))
                    drc_done = True
                elif os.path.exists(rpt):
                    try:
                        os.remove(rpt)
                    except OSError:
                        pass
            elif pcbnew is not None and a.backend == 'auto':
                b2 = pcbnew.LoadBoard(out)
                pcbnew.ZONE_FILLER(b2).Fill(b2.Zones())
                pcbnew.SaveBoard(out, b2)
                print('zones filled')
            else:
                print('note: zone fill skipped in pure-Python sexpr mode (requires KiCad 10+ kicad-cli --refill-zones or pcbnew)',
                      file=sys.stderr)
        if not a.no_drc and not drc_done:
            rpt = os.path.join(outdir, 'drc.rpt')
            if _compat.has_kicad_cli_drc():
                _compat.run_drc(out, rpt)
                s = summarize_drc(rpt)
                with open(os.path.join(outdir, 'drc.json'), 'w') as f:
                    json.dump(s, f, indent=1)
                print('DRC:', json.dumps(s))
            else:
                print('note: kicad-cli pcb drc not available; skipping DRC in sexpr mode', file=sys.stderr)
        return

    board = pcbnew.LoadBoard(work_out)
    n_rem, nt, nv, missing = apply_solution_to_board(
        board, sol, replace_unlocked=a.replace_unlocked, seed_bytes=pcb_bytes,
    )
    if missing:
        print('warning: nets not on board:', missing, file=sys.stderr)
    if a.prune_dangling:
        pv, ps = prune_dangling_vias_and_stubs(board)
        print(f'pruned {pv} dangling signal vias and {ps} orphaned fanout stubs')
    if a.teardrops:
        n_td = add_native_teardrops(board)
        print(f'added {n_td} native teardrop zones')
    pcbnew.SaveBoard(work_out, board)
    if a.in_place:
        os.replace(work_out, out)
    rem_s = f'-{n_rem} unlocked, ' if a.replace_unlocked else ''
    print(f'{out}: {rem_s}+{nt} tracks, +{nv} vias')
    if not a.no_fill:
        b2 = pcbnew.LoadBoard(out)
        pcbnew.ZONE_FILLER(b2).Fill(b2.Zones())
        pcbnew.SaveBoard(out, b2)
        print('zones filled')
    if not a.no_drc:
        rpt = os.path.join(outdir, 'drc.rpt')
        _compat.run_drc(out, rpt, pcbnew_mod=pcbnew)
        s = summarize_drc(rpt)
        with open(os.path.join(outdir, 'drc.json'), 'w') as f:
            json.dump(s, f, indent=1)
        print('DRC:', json.dumps(s))


if __name__ == '__main__':
    main()
