#!/usr/bin/env python3
"""Export a KiCad 7/8/9/10/11 board to gpuroute problem.json.

    python3 kicad/export.py board.kicad_pcb problem.json [--pro board.kicad_pro] [--dru board.kicad_dru] [--backend auto|pcbnew|sexpr]

Coordinates: millimetres in the KiCad frame (x right, y down). Every existing track and via is exported as fixed
copper (locked or not). Pads are exported exactly as (polygon, radius) = Minkowski sum of a convex polygon with a
disk: rect -> 4 corners r 0; roundrect -> inset rect r = corner radius; oval -> segment r = half the minor axis;
circle -> point r. Other shapes fall back to KiCad's polygon (ERROR_INSIDE, so the exporter adds max_error to r).
Supports both KiCad's `pcbnew` Python API and the pure-Python S-expression backend (`--backend sexpr` or automatic
fallback when `pcbnew` is not installed).
"""
import argparse
import fnmatch
import json
import math
import os
import sys

try:
    import pcbnew
except ImportError:
    pcbnew = None

try:
    from . import _compat, dru
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _compat  # noqa: E402
    import dru  # noqa: E402

NM = 1e-6


def mm(v):
    return round(v * NM, 6)


def xy(p):
    return [round(mm(p.x), 6), round(mm(p.y), 6)]


def rot(x, y, deg):
    """KiCad RotatePoint (y down): x' = x cos + y sin, y' = y cos - x sin."""
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return x * c + y * s, y * c - x * s


def canon_ring(pts):
    """A closed ring in canonical form: counter-clockwise in the KiCad frame (positive shoelace area with y down),
    starting at its lexicographically smallest point. The ring is the same region (every consumer uses even-odd
    tests), but its bytes no longer depend on where KiCad started chaining it: the board outline is assembled from
    Edge.Cuts items in board order, which follows the items' random UUIDs (KiCad saves sorted by UUID)."""
    if len(pts) < 3:
        return pts
    a = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1]))
    if a < 0:
        pts = pts[::-1]
    k = min(range(len(pts)), key=lambda i: pts[i])
    return pts[k:] + pts[:k]


def poly_set(ps):
    """SHAPE_POLY_SET -> list of {outer: [[x,y]..], holes: [[[x,y]..]..]}, canonical (canon_ring, sorted)."""
    out = []
    for i in range(ps.OutlineCount()):
        o = ps.Outline(i)
        outer = canon_ring([xy(o.CPoint(k)) for k in range(o.PointCount())])
        holes = []
        for h in range(ps.HoleCount(i)):
            hh = ps.Hole(i, h)
            holes.append(canon_ring([xy(hh.CPoint(k)) for k in range(hh.PointCount())]))
        out.append(dict(outer=outer, holes=sorted(holes)))
    return sorted(out, key=lambda r: (r['outer'], r['holes']))


def jkey(d):
    """Total order on exported records (tie-break for the explicit sort keys below)."""
    return json.dumps(d, sort_keys=True)


def pad_shape(pad, layer, max_err):
    """Exact (pts, r) of the pad copper on `layer` in board coordinates."""
    sh = pad.GetShape()
    pos, off = pad.GetPosition(), pad.GetOffset()
    sx, sy = mm(pad.GetSize().x), mm(pad.GetSize().y)
    ang = pad.GetOrientationDegrees()
    ox, oy = mm(off.x), mm(off.y)

    def place(local):
        pts = []
        for (x, y) in local:
            rx, ry = rot(x + ox, y + oy, ang)
            pts.append([round(mm(pos.x) + rx, 6), round(mm(pos.y) + ry, 6)])
        return pts

    if sh == pcbnew.PAD_SHAPE_CIRCLE:
        return place([(0, 0)]), sx / 2
    if sh == pcbnew.PAD_SHAPE_OVAL:
        if abs(sx - sy) < 1e-9:
            return place([(0, 0)]), sx / 2
        if sx > sy:
            h = (sx - sy) / 2
            return place([(-h, 0), (h, 0)]), sy / 2
        h = (sy - sx) / 2
        return place([(0, -h), (0, h)]), sx / 2
    if sh == pcbnew.PAD_SHAPE_RECT:
        return place([(-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)]), 0.0
    if sh == pcbnew.PAD_SHAPE_ROUNDRECT:
        r = mm(pad.GetRoundRectCornerRadius())
        a, b = sx / 2 - r, sy / 2 - r
        return place([(-a, -b), (a, -b), (a, b), (-a, b)]), r
    # trapezoid / chamfered / custom: KiCad polygon (may be concave: emitted as polygon with r = max_err)
    buf = pcbnew.SHAPE_POLY_SET()
    try:
        pad.TransformShapeToPolygon(buf, layer, 0, int(max_err / NM),
                                    pcbnew.ERROR_INSIDE if hasattr(pcbnew, 'ERROR_INSIDE') else 0)
    except TypeError:
        pad.TransformShapeToPolygon(buf, layer, 0, int(max_err / NM))
    ps = poly_set(buf)
    if not ps:
        return [xy(pad.GetPosition())], 0.0
    return ps[0]['outer'], max_err


def hole_shape(pad):
    ds = pad.GetDrillSize()
    dx, dy = mm(ds.x), mm(ds.y)
    if dx <= 0 or dy <= 0:
        return None
    pos = pad.GetPosition()
    ang = pad.GetOrientationDegrees()
    if pad.GetDrillShape() != pcbnew.PAD_DRILL_SHAPE_OBLONG or abs(dx - dy) < 1e-9:
        return dict(pts=[xy(pos)], r=min(dx, dy) / 2)
    if dx > dy:
        h = (dx - dy) / 2
        loc = [(-h, 0), (h, 0)]
    else:
        h = (dy - dx) / 2
        loc = [(0, -h), (0, h)]
    pts = []
    for (x, y) in loc:
        rx, ry = rot(x, y, ang)
        pts.append([round(mm(pos.x) + rx, 6), round(mm(pos.y) + ry, 6)])
    return dict(pts=pts, r=min(dx, dy) / 2)


def netclass_for(name, classes, patterns, assignments):
    if assignments and name in assignments:
        v = assignments[name]
        return v[0] if isinstance(v, list) and v else (v or 'Default')
    for p in patterns:
        if fnmatch.fnmatchcase(name, p['pattern']):
            return p['netclass']
    return 'Default'


def _flash_layer(item, l):
    if hasattr(item, 'FlashLayer'):
        return bool(item.FlashLayer(l))
    return True


def _pad_local_clearance(p, fp=None):
    return _compat.pad_local_clearance_nm(p, fp=fp)


def _pad_mask_margin(p):
    if hasattr(p, 'GetSolderMaskExpansion'):
        try:
            v = p.GetSolderMaskExpansion()
        except TypeError:
            v = p.GetSolderMaskExpansion(p.GetLayer())
        return 0 if v is None else int(v)
    return 0


def _via_width(t, cu):
    return _compat.via_width_nm(t, layer_id=cu[0] if cu else None)


def _via_drill(t):
    return _compat.via_drill_nm(t)


def _nc_val(classes, name, field, fallback=0.0):
    c = classes.get(name) or {}
    v = c.get(field)
    if v is not None:
        return v
    v = (classes.get('Default') or {}).get(field)
    return fallback if v is None else v


def export_footprints(board):
    """Footprint records for placement (docs/placement-and-fanout.md 3.1): reference, value, library id, position,
    rotation, side, attributes, courtyard polygons (board frame), pad counts, 3D model names. Sorted by reference."""
    out = []
    for fp in board.GetFootprints():
        fp.BuildCourtyardCaches()
        side = 'B' if fp.IsFlipped() else 'F'
        cy = fp.GetCourtyard(pcbnew.B_CrtYd if fp.IsFlipped() else pcbnew.F_CrtYd)
        court = poly_set(cy) if cy.OutlineCount() else []
        bb = fp.GetBoundingBox(False, False)
        at = fp.GetAttributes()
        pads = list(fp.Pads())
        out.append(dict(
            ref=fp.GetReference(), value=fp.GetValue(), lib=fp.GetFPID().GetUniStringLibId(), pos=xy(fp.GetPosition()),
            rot=round(fp.GetOrientationDegrees() % 360.0, 4), side=side, locked=bool(fp.IsLocked()),
            smd=bool(at & pcbnew.FP_SMD), tht=bool(at & pcbnew.FP_THROUGH_HOLE),
            board_only=bool(at & pcbnew.FP_BOARD_ONLY), no_pos=bool(at & pcbnew.FP_EXCLUDE_FROM_POS_FILES),
            no_bom=bool(at & pcbnew.FP_EXCLUDE_FROM_BOM), courtyard=court,
            bbox=[round(mm(bb.GetLeft()), 6), round(mm(bb.GetTop()), 6), round(mm(bb.GetRight()), 6),
                  round(mm(bb.GetBottom()), 6)],
            n_pads=len(pads), n_pth=sum(p.GetAttribute() == pcbnew.PAD_ATTRIB_PTH for p in pads),
            n_npth=sum(p.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH for p in pads),
            models=sorted(os.path.basename(m.m_Filename) for m in fp.Models())))
    out.sort(key=lambda f: (f['ref'], f['pos'], jkey(f)))
    return out


def build_problem(board, pcb_path, pro_path, dru_path, with_fill=False, physics_path=None, footprints=False,
                  reroute_unlocked=False, allow_in_pad=None, via_pad_gap=None, via_diameter=None, via_drill=None):
    """The problem dict of a loaded board. Deterministic: the same board content gives the same dict whatever the
    order of the board's item lists (KiCad keeps them in UUID order, and UUIDs are random on every regeneration)
    and whatever PYTHONHASHSEED is. Every list is sorted by a stable key; nothing iterates a hash-ordered set."""
    ds = board.GetDesignSettings()
    max_err = mm(ds.m_MaxError)

    # ---------------- layers ----------------
    cu = [l for l in board.GetEnabledLayers().CuStack()]
    layers = []
    for l in cu:
        t = board.GetLayerType(l)
        typ = 'plane' if t == pcbnew.LT_POWER else 'signal'
        layers.append(dict(name=board.GetLayerName(l), id=int(l), type=typ, routable=typ == 'signal'))
    lname = {int(l): board.GetLayerName(l) for l in cu}

    # ---------------- outline ----------------
    ol = pcbnew.SHAPE_POLY_SET()
    if not _compat.board_polygon_outlines(board, ol):
        print('warning: board outline is not closed', file=sys.stderr)
    outline = poly_set(ol)

    # ---------------- netclasses and rules ----------------
    import re
    if pro_path and os.path.exists(pro_path):
        with open(pro_path) as f:
            pro = json.load(f)
        ns = pro.get('net_settings', {})
        classes = {c['name']: c for c in ns.get('classes', [])}
        patterns = ns.get('netclass_patterns') or []
        assignments = ns.get('netclass_assignments') or {}
        rules_pro = pro.get('board', {}).get('design_settings', {}).get('rules', {})
    else:
        print(f'note: no project file ({pro_path}), using board design settings defaults', file=sys.stderr)
        pro = None
        classes, patterns, assignments, rules_pro = {}, [], {}, {}
    if 'Default' not in classes:
        classes['Default'] = dict(name='Default', clearance=mm(ds.GetBiggestClearanceValue()),
                                  track_width=mm(ds.GetCurrentTrackWidth()), via_diameter=mm(ds.GetCurrentViaSize()),
                                  via_drill=mm(ds.GetCurrentViaDrill()))
    rules = dru.load(dru_path) if dru_path and os.path.exists(dru_path) else []
    if not rules:
        print(f'note: no custom rules ({dru_path} absent or empty)', file=sys.stderr)

    nets = []
    netinfo = board.GetNetInfo()
    names_in_rules = set()
    for r in rules:
        if r['condition']:
            names_in_rules.update(x.strip("'\"") for x in re.findall(r"NetName\s*[!=]=\s*('[^']*'|\"[^\"]*\")", r['condition']))
    for code, ni in netinfo.NetsByNetcode().items():
        name = ni.GetNetname()
        ncn = netclass_for(name, classes, patterns, assignments) if code else 'Default'
        nets.append(dict(id=int(code), name=name, netclass=ncn))

    def sig(n):
        return (n['netclass'], n['name'] if n['name'] in names_in_rules else '')

    sigs = sorted({sig(n) for n in nets})
    min_clear = max(rules_pro.get('min_clearance', 0.0), 0.0)
    # two matrices: routed copper (track / via) against tracks and vias, and against pads - a rule that excludes pads
    # (e.g. a pair keep-out from other signals' tracks) must not keep the router off the fine-pitch pads next to it
    mat, mat_pad = [], []
    via_smd = 0.0          # via-to-SMD-pad rules -> rules.via_pad_gap (vias kept off SMD pads separately)
    for sa in sigs:
        row, row_p = [], []
        for sb in sigs:
            c0 = max(_nc_val(classes, sa[0], 'clearance', min_clear),
                     _nc_val(classes, sb[0], 'clearance', min_clear), min_clear)
            c, cp = c0, c0
            for ta in ('Track', 'Via'):
                for tb in ('Pad', 'Track', 'Via'):
                    A = dict(NetClass=sa[0], NetName=sa[1] or '<other>', Type=ta)
                    B = dict(NetClass=sb[0], NetName=sb[1] or '<other>', Type=tb)
                    if tb == 'Pad':
                        # pads of either type; a rule only via -> SMD pad is the via_pad_gap
                        m_t = dru.matching_min(rules, 'clearance', A, dict(B, Pad_Type='Through-hole'))
                        m_s = dru.matching_min(rules, 'clearance', A, dict(B, Pad_Type='SMD'))
                        if ta == 'Via' and m_s is not None and (m_t is None or m_s > m_t):
                            via_smd = max(via_smd, m_s)
                            m = m_t
                        else:
                            m = m_s if m_t is None else (m_t if m_s is None else max(m_t, m_s))
                    else:
                        m = dru.matching_min(rules, 'clearance', A, B)
                    if m is not None:
                        if tb == 'Pad':
                            cp = max(cp, m)
                        else:
                            c = max(c, m)
            row.append(round(c, 6))
            row_p.append(round(cp, 6))
        mat.append(row)
        mat_pad.append(row_p)
    sig_index = {s: i for i, s in enumerate(sigs)}

    def glob_min(ctype, default):
        m = dru.matching_min(rules, ctype, dict(Type='Track'), dict(Type='Pad'))
        return max(default, m) if m is not None else default

    edge_cl = glob_min('edge_clearance', max(mm(ds.m_CopperEdgeClearance), rules_pro.get('min_copper_edge_clearance', 0)))
    m_v = dru.matching_min(rules, 'edge_clearance', dict(Type='Via'), dict(Type='Track'))
    via_edge_cl = max(edge_cl, m_v) if m_v is not None else edge_cl
    hole_cl = glob_min('hole_clearance', max(mm(ds.m_HoleClearance), rules_pro.get('min_hole_clearance', 0)))
    h2h = glob_min('hole_to_hole', max(mm(ds.m_HoleToHoleMin), rules_pro.get('min_hole_to_hole', 0)))

    min_track = rules_pro.get('min_track_width', 0.0)
    for r in rules:
        c = r['constraints'].get('track_width')
        if r['condition'] is None and c and 'min' in c:
            min_track = max(min_track, c['min'])

    min_via_d = (float(rules_pro['min_via_diameter']) if 'min_via_diameter' in rules_pro
                 else mm(getattr(ds, 'm_ViasMinSize', 0)))
    min_via_h = (float(rules_pro['min_through_hole_diameter']) if 'min_through_hole_diameter' in rules_pro
                 else mm(getattr(ds, 'm_MinThroughDrill', 0)))
    for n in nets:
        A = dict(NetClass=n['netclass'], NetName=n['name'], Type='Track')
        w = _nc_val(classes, n['netclass'], 'track_width', 0.2)
        tw = dru.matching_opt(rules, 'track_width', A)
        if tw:
            w = tw.get('opt', max(w, tw.get('min', w)))
            if 'max' in tw:
                w = min(w, tw['max'])
        V = dict(NetClass=n['netclass'], NetName=n['name'], Type='Via')
        vd = max(_nc_val(classes, n['netclass'], 'via_diameter', 0.6), min_via_d)
        vh = max(_nc_val(classes, n['netclass'], 'via_drill', 0.3), min_via_h)
        m = dru.matching_opt(rules, 'via_diameter', V)
        if m and 'min' in m:
            vd = max(vd, m['min'])
        m = dru.matching_opt(rules, 'hole_size', V)
        if m and 'min' in m:
            vh = max(vh, m['min'])
        m = dru.matching_opt(rules, 'annular_width', V)
        if m and 'min' in m:
            vd = max(vd, vh + 2 * m['min'])
        # length-matched / coupled nets (skew, length, diff-pair rules; undecidable conditions count): the
        # post-route optimizer must not change their length
        matched = any(r['condition'] is None or dru.evaluate(r['condition'], A, {}) is not False
                      for r in rules if set(r['constraints']) & {'skew', 'length', 'diff_pair_gap',
                                                                 'diff_pair_uncoupled'})
        n.update(cclass=sig_index[sig(n)], track_width=round(w, 6), via_diameter=round(vd, 6),
                 via_drill=round(vh, 6), clearance=_nc_val(classes, n['netclass'], 'clearance', min_clear),
                 matched=bool(matched))

    # ---------------- pads ----------------
    pad_kind_map = {pcbnew.PAD_ATTRIB_PTH: 'pth', pcbnew.PAD_ATTRIB_SMD: 'smd', pcbnew.PAD_ATTRIB_CONN: 'conn',
                    pcbnew.PAD_ATTRIB_NPTH: 'npth'}
    zc_inh = getattr(pcbnew, 'ZONE_CONNECTION_INHERITED', -1)
    pads = []
    for fp in board.GetFootprints():
        for p in fp.Pads():
            lays = [lname[int(l)] for l in cu if p.IsOnLayer(l) and _flash_layer(p, l)]
            shapes = {}
            for l in cu:
                if lname[int(l)] in lays:
                    pts, r = pad_shape(p, l, max_err)
                    shapes[lname[int(l)]] = dict(pts=pts, r=round(r, 6))
            uniq = {json.dumps(s) for s in shapes.values()}
            attr = p.GetAttribute()
            pzc = _compat.zone_connection(p)
            pads.append(dict(
                ref=fp.GetReference(), num=p.GetNumber(), net=int(p.GetNetCode()), pos=xy(p.GetPosition()),
                layers=lays,
                shape=next(iter(shapes.values())) if len(uniq) == 1 else None,
                shapes=None if len(uniq) == 1 else shapes,
                hole=hole_shape(p), plated=attr == pcbnew.PAD_ATTRIB_PTH,
                zone_conn=int(pzc if pzc != zc_inh else _compat.zone_connection(fp)),
                spoke_angle=round((p.GetThermalSpokeAngleDegrees() + p.GetOrientationDegrees()) % 180.0, 3),
                kind=pad_kind_map.get(attr, 'smd'),
                local_clearance=round(mm(_pad_local_clearance(p, fp)), 6),
                mask_margin=round(mm(_pad_mask_margin(p)), 6),
                fp_value=fp.GetValue()))

    # ---------------- tracks / vias ----------------
    vt_micro, vt_blind, vt_buried, vt_through = _compat.via_type_codes(pcbnew)
    tracks, vias = [], []
    for t in board.GetTracks():
        c = t.GetClass()
        if c == 'PCB_VIA':
            lays = [lname[int(l)] for l in cu if t.IsOnLayer(l) and _flash_layer(t, l)]
            span = [lname[int(l)] for l in cu if t.IsOnLayer(l)]
            vt_code = t.GetViaType() if hasattr(t, 'GetViaType') else vt_through
            if vt_code == vt_micro:
                vkind = 'microvia'
            elif vt_code in (vt_blind, vt_buried) or (len(span) >= 2 and (span[0] != layers[0]['name'] or span[-1] != layers[-1]['name'])):
                vkind = 'blind' if (span and (span[0] == layers[0]['name'] or span[-1] == layers[-1]['name'])) else 'buried'
            else:
                vkind = 'through'
            vrec = dict(net=int(t.GetNetCode()), pos=xy(t.GetPosition()), diameter=mm(_via_width(t, cu)),
                        drill=mm(_via_drill(t)), layers=lays, span=span, locked=bool(t.IsLocked()))
            if vkind != 'through':
                vrec['via_type'] = vkind
            vias.append(vrec)
        elif c == 'PCB_TRACK':
            tracks.append(dict(net=int(t.GetNetCode()), layer=lname[int(t.GetLayer())], a=xy(t.GetStart()),
                               b=xy(t.GetEnd()), width=mm(t.GetWidth()), locked=bool(t.IsLocked())))
        elif c == 'PCB_ARC':
            # approximate by chords with sagitta <= max_err (chords lie inside the arc's band: add max_err to width)
            s, m_, e = t.GetStart(), t.GetMid(), t.GetEnd()
            pts = arc_points(xy(s), xy(m_), xy(e), max_err)
            for p0, p1 in zip(pts, pts[1:]):
                tracks.append(dict(net=int(t.GetNetCode()), layer=lname[int(t.GetLayer())], a=p0, b=p1,
                                   width=mm(t.GetWidth()) + 2 * max_err, locked=bool(t.IsLocked()), arc=True))

    # ---------------- zones and rule areas (board + footprints) ----------------
    zones, keepouts = [], []
    allz = list(board.Zones())
    for fp in board.GetFootprints():
        allz += list(fp.Zones())
    for z in allz:
        zl = [lname[int(l)] for l in cu if z.GetLayerSet().Contains(l)]
        if z.GetIsRuleArea():
            keepouts.append(dict(name=z.GetZoneName(), layers=zl, no_tracks=bool(z.GetDoNotAllowTracks()),
                                 no_vias=bool(z.GetDoNotAllowVias()), no_pads=bool(z.GetDoNotAllowPads()),
                                 no_pour=_compat.zone_do_not_allow_pour(z), outline=poly_set(z.Outline())))
        elif zl:
            zones.append(dict(net=int(z.GetNetCode()), layers=zl, priority=int(z.GetAssignedPriority()),
                              clearance=mm(z.GetLocalClearance()), min_width=mm(z.GetMinThickness()),
                              thermal_gap=mm(z.GetThermalReliefGap()),
                              spoke_width=mm(z.GetThermalReliefSpokeWidth()),
                              thermal=z.GetPadConnection() == pcbnew.ZONE_CONNECTION_THERMAL,
                              outline=poly_set(z.Outline())))
            if hasattr(z, 'IsTeardropArea') and z.IsTeardropArea():
                zones[-1]['teardrop'] = True
            if with_fill:
                # as-built copper of the zone (the board's fill as saved / refilled by the caller), per layer
                zones[-1]['fill'] = {lname[int(l)]: poly_set(z.GetFilledPolysList(l)) for l in cu
                                     if z.GetLayerSet().Contains(l) and z.HasFilledPolysForLayer(l)}

    # A copper layer marked LT_POWER with zero copper zones on it cannot act as a plane (common in
    # legacy KiCad 4/5 boards); keep it routable so the router does not silently discard an empty layer.
    zone_layers = {L for z in zones for L in z['layers']}
    for lay in layers:
        if lay['type'] == 'plane' and lay['name'] not in zone_layers:
            lay['type'] = 'signal'
            lay['routable'] = True

    # ---------------- other copper (graphics, text, PCB antenna / net-tie polygons) ----------------
    graphics = []
    items = [(g, None) for g in board.GetDrawings()]
    for fp in board.GetFootprints():
        items += [(g, fp) for g in fp.GraphicalItems()]
    for g, fp in items:
        gcls = g.GetClass()
        # KiCad 7 SWIG returns IsVisible() == False on footprint MGRAPHIC shapes even for real F.Cu antenna polygons
        if gcls != 'MGRAPHIC' and hasattr(g, 'IsVisible') and not g.IsVisible():
            continue
        if gcls not in ('PCB_SHAPE', 'FP_SHAPE', 'MGRAPHIC', 'PCB_TEXT', 'FP_TEXT', 'PCB_TEXTBOX', 'PCB_FIELD'):
            continue
        # Net-tie footprints (e.g. PCB inverted-F antennas, solder jumpers) intentionally bridge pads via copper
        # graphics: tag those graphics with their tied pad nets so the router blocks foreign nets without trapping pads.
        allow_nets = None
        fp_ref = None
        if fp is not None and hasattr(fp, 'IsNetTie') and fp.IsNetTie():
            nt_nets = set()
            for p in fp.Pads():
                nc = int(p.GetNetCode())
                if nc > 0:
                    try:
                        if list(fp.GetNetTiePads(p)):
                            nt_nets.add(nc)
                    except Exception:
                        nt_nets.add(nc)
            if nt_nets:
                allow_nets = sorted(nt_nets)
                fp_ref = fp.GetReference()
        for l in cu:
            if not g.IsOnLayer(l):
                continue
            buf = pcbnew.SHAPE_POLY_SET()
            ok = False
            if hasattr(pcbnew, 'ERROR_INSIDE'):
                try:
                    g.TransformShapeToPolygon(buf, l, 0, int(max_err / NM), pcbnew.ERROR_INSIDE)
                    ok = True
                except TypeError:
                    pass
            if not ok:
                try:
                    g.TransformShapeToPolygon(buf, l, 0, int(max_err / NM))
                    ok = True
                except TypeError:
                    pass
            net = int(g.GetNetCode()) if hasattr(g, 'GetNetCode') else 0
            polys = poly_set(buf) if ok else []
            if not polys and hasattr(g, 'GetPolyShape'):
                # KiCad 7 SWIG omits the ERROR_LOC enum required by PCB_SHAPE.TransformShapeToPolygon; extract the
                # exact polygon vertices from GetPolyShape() and transform footprint-local coordinates to board space.
                ps = g.GetPolyShape()
                if ps and ps.OutlineCount() > 0:
                    if fp is not None:
                        fpos = fp.GetPosition()
                        fang = fp.GetOrientationDegrees()
                        fflip = fp.IsFlipped()
                        fx, fy = mm(fpos.x), mm(fpos.y)
                        def _xf(pt):
                            lx, ly = mm(pt.x), mm(pt.y)
                            if fflip:
                                ly = -ly
                            rx, ry = rot(lx, ly, fang)
                            return [round(fx + rx, 6), round(fy + ry, 6)]
                    else:
                        def _xf(pt):
                            return xy(pt)
                    for i in range(ps.OutlineCount()):
                        o = ps.Outline(i)
                        if o.PointCount() < 3:
                            continue
                        outer = canon_ring([_xf(o.CPoint(k)) for k in range(o.PointCount())])
                        holes = [canon_ring([_xf(ps.Hole(i, h).CPoint(k)) for k in range(ps.Hole(i, h).PointCount())])
                                 for h in range(ps.HoleCount(i))]
                        polys.append(dict(outer=outer, holes=sorted(holes)))
                    polys.sort(key=lambda r: (r['outer'], r['holes']))
            if not polys and hasattr(g, 'GetBoundingBox'):
                # Fallback for copper text or non-polygon primitives when TransformShapeToPolygon is unavailable.
                bb = g.GetBoundingBox()
                x0, y0 = round(mm(bb.GetLeft()), 6), round(mm(bb.GetTop()), 6)
                x1, y1 = round(mm(bb.GetRight()), 6), round(mm(bb.GetBottom()), 6)
                if x1 > x0 and y1 > y0:
                    polys = [dict(outer=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], holes=[])]
            for pz in polys:
                rec = dict(net=net, layer=lname[int(l)], polygon=pz, r=max_err)
                if allow_nets:
                    rec['allow_nets'] = allow_nets
                    rec['ref'] = fp_ref
                graphics.append(rec)

    # canonical order (the board lists follow the items' random UUIDs, so the raw order changes on every board
    # regeneration even when the content does not; the router's net/island/job order follows these lists)
    pads.sort(key=lambda p: (p['ref'], p['num'], p['pos'], jkey(p)))
    tracks.sort(key=lambda t: (t['net'], t['layer'], t['a'], t['b'], jkey(t)))
    vias.sort(key=lambda v: (v['net'], v['pos'], jkey(v)))
    zones.sort(key=lambda z: (z['net'], z['priority'], z['layers'], jkey(z)))
    keepouts.sort(key=lambda k: (k['name'], k['layers'], jkey(k)))
    graphics.sort(key=lambda g: (g['layer'], g['net'], jkey(g)))
    prob = dict(
        format='gpuroute-problem', version=1, source=os.path.basename(pcb_path), units='mm',
        layers=layers, outline=outline,
        rules=dict(min_track_width=round(min_track, 6), edge_clearance=round(edge_cl, 6),
                   via_edge_clearance=round(via_edge_cl, 6), **({'via_pad_gap': round(via_smd, 6)} if via_smd else {}),
                   hole_clearance=round(hole_cl, 6), hole_to_hole=round(h2h, 6),
                   min_clearance=min_clear, max_error=max_err, dru=os.path.basename(dru_path) if rules else None),
        clearance=dict(signatures=[list(s) for s in sigs], matrix=mat, matrix_pad=mat_pad,
                       note='clearance[i][j] (mm) between copper of nets with signature i and j; '
                            'max of netclass clearances, board minimum and every matching custom rule'),
        netclasses=classes, nets=nets, pads=pads, tracks=tracks, vias=vias, zones=zones, keepouts=keepouts,
        graphics=graphics)
    # HDI via_types (blind, buried, microvias) and predefined multi-size through-via fallbacks from .kicad_pro
    ds_obj = pro.get('board', {}).get('design_settings', {}) if pro else {}
    ds_rules = ds_obj.get('rules', {}) if ds_obj else {}
    uv_allowed = (bool(ds_rules.get('microvias_allowed', False))
                  or bool(getattr(ds, 'm_MicroViasAllowed', False))
                  or any(v.get('via_type') == 'microvia' for v in vias))
    bb_allowed = (bool(ds_rules.get('blind_buried_vias_allowed', False))
                  or bool(getattr(ds, 'm_BlindBuriedViaAllowed', False))
                  or any(v.get('via_type') in ('blind', 'buried') for v in vias))
    min_ann = (float(ds_rules['min_via_annular_width']) if 'min_via_annular_width' in ds_rules
               else mm(getattr(ds, 'm_ViasMinAnnularWidth', 0)))
    # Predefined via sizes from .kicad_pro board.design_settings.via_dimensions
    predef_vias = []
    def_vd = _nc_val(classes, 'Default', 'via_diameter', 0.6)
    def_vh = _nc_val(classes, 'Default', 'via_drill', 0.3)
    for vd_ent in (ds_obj.get('via_dimensions') or []):
        d_ = float(vd_ent.get('diameter', 0.0) or 0.0)
        h_ = float(vd_ent.get('drill', 0.0) or 0.0)
        if d_ <= 0.0 or h_ <= 0.0:
            continue
        if d_ + 1e-6 < min_via_d or h_ + 1e-6 < min_via_h:
            continue
        if (d_ - h_) * 0.5 + 1e-6 < min_ann:
            continue
        if abs(d_ - def_vd) < 1e-4 and abs(h_ - def_vh) < 1e-4:
            continue
        predef_vias.append((round(d_, 6), round(h_, 6)))
    predef_vias = sorted(set(predef_vias), key=lambda x: (-x[0], -x[1]))

    if ((uv_allowed or bb_allowed) and len(layers) >= 4) or (predef_vias and len(layers) >= 2):
        lnames = [l['name'] for l in layers]
        vtypes = [dict(name='through', kind='through', span=[lnames[0], lnames[-1]],
                       diameter=None, drill=None, cost=1.0, allow_in_pad=False)]
        seen_spans = {(lnames[0], lnames[-1], 'through', None, None)}
        for ti, (d_, h_) in enumerate(predef_vias):
            if len(vtypes) >= 16:
                break
            key_p = (lnames[0], lnames[-1], 'through', d_, h_)
            if key_p not in seen_spans:
                seen_spans.add(key_p)
                vtypes.append(dict(
                    name=f'through_{int(round(d_ * 1000))}_{int(round(h_ * 1000))}',
                    kind='through', span=[lnames[0], lnames[-1]],
                    diameter=d_, drill=h_, cost=round(1.15 + 0.05 * ti, 3), allow_in_pad=False,
                ))
        if uv_allowed and len(layers) >= 4:
            uv_h = max(float(ds_rules.get('min_microvia_drill', 0.0)),
                       _nc_val(classes, 'Default', 'microvia_drill', 0.10),
                       mm(getattr(ds, 'm_MicroViasMinDrill', 0)))
            uv_d = max(float(ds_rules.get('min_microvia_diameter', 0.0)),
                       _nc_val(classes, 'Default', 'microvia_diameter', 0.25),
                       mm(getattr(ds, 'm_MicroViasMinSize', 0)),
                       uv_h + 2.0 * min_ann)
            for nm_uv, sp_uv in (('u_top', [lnames[0], lnames[1]]), ('u_bot', [lnames[-2], lnames[-1]])):
                key_uv = (sp_uv[0], sp_uv[1], 'microvia', round(uv_d, 6), round(uv_h, 6))
                if key_uv not in seen_spans and len(vtypes) < 16:
                    seen_spans.add(key_uv)
                    vtypes.append(dict(name=nm_uv, kind='microvia', span=sp_uv,
                                       diameter=round(uv_d, 6), drill=round(uv_h, 6), cost=1.0, allow_in_pad=True))
        for v in vias:
            vk = v.get('via_type')
            sp_v = v.get('span') or []
            if vk in ('blind', 'buried', 'microvia') and len(sp_v) >= 2 and len(vtypes) < 16:
                key_v = (sp_v[0], sp_v[-1], vk, round(v['diameter'], 6), round(v['drill'], 6))
                if key_v not in seen_spans:
                    seen_spans.add(key_v)
                    vtypes.append(dict(name=f'{vk}_{sp_v[0]}_{sp_v[-1]}', kind=vk, span=[sp_v[0], sp_v[-1]],
                                       diameter=round(v['diameter'], 6), drill=round(v['drill'], 6),
                                       cost=1.0, allow_in_pad=(vk == 'microvia')))
        prob['via_types'] = vtypes
    # Auto-detect differential pairs & length-matching groups from KiCad naming, netclasses, and .kicad_dru
    diff_pairs = _extract_diff_pairs(nets, classes, rules)
    if diff_pairs:
        prob['diff_pairs'] = diff_pairs
    length_groups = _extract_length_groups(nets, rules)
    if length_groups:
        prob['length_groups'] = length_groups
    if footprints:
        prob['footprints'] = export_footprints(board)
    if physics_path is not None:
        # per-net physics (docs/physics-aware-routing.md 2.1): inferred < sidecar; stack-up from the board file
        from gpuroute import physics as phys
        if physics_path and os.path.exists(physics_path):
            with open(physics_path) as f:
                side = json.load(f)
        else:
            side = None
        st = read_stackup(pcb_path, [l['name'] for l in layers])
        prob['physics'] = phys.merge(prob, side, st)
        prob['physics']['sidecar'] = os.path.basename(physics_path) if side else None
    if reroute_unlocked:
        prob['unlocked_tracks'] = [t for t in prob['tracks'] if not t.get('locked', False)]
        prob['unlocked_vias'] = [v for v in prob['vias'] if not v.get('locked', False)]
        prob['tracks'] = [t for t in prob['tracks'] if t.get('locked', False)]
        prob['vias'] = [v for v in prob['vias'] if v.get('locked', False)]
    _apply_via_and_pofv_rules(prob, allow_in_pad=allow_in_pad, via_pad_gap=via_pad_gap,
                              via_diameter=via_diameter, via_drill=via_drill)
    _warn_keepout_opposite_smd(prob)
    return prob


def _point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if y1 == y2:
            continue
        if min(y1, y2) <= y < max(y1, y2):
            if x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
    return inside


def _apply_via_and_pofv_rules(prob, allow_in_pad=None, via_pad_gap=None, via_diameter=None, via_drill=None):
    """Apply declarative POFV and via-size rules from `.physics.json` and/or CLI overrides (CLI > sidecar > board)."""
    ph = prob.get('physics') or {}
    sources = [ph.get('defaults') or {}, ph.get('vias') or {}, ph.get('rules') or {}]

    def _from_ph(*keys):
        val = None
        for src in sources:
            if not isinstance(src, dict):
                continue
            for k in keys:
                if k in src and src[k] is not None:
                    val = src[k]
        return val

    aip = allow_in_pad if allow_in_pad is not None else _from_ph('allow_in_pad')
    vpg = via_pad_gap if via_pad_gap is not None else _from_ph('via_pad_gap')
    vd = via_diameter if via_diameter is not None else _from_ph('via_diameter', 'via_diameter_mm')
    vh = via_drill if via_drill is not None else _from_ph('via_drill', 'via_drill_mm')

    if vpg is not None:
        prob['rules']['via_pad_gap'] = round(float(vpg), 6)

    if vd is not None or vh is not None:
        nc_def = prob.get('netclasses', {}).get('Default')
        old_vd = float(nc_def['via_diameter']) if (nc_def and 'via_diameter' in nc_def) else None
        old_vh = float(nc_def['via_drill']) if (nc_def and 'via_drill' in nc_def) else None
        if nc_def is not None:
            if vd is not None:
                nc_def['via_diameter'] = round(float(vd), 6)
            if vh is not None:
                nc_def['via_drill'] = round(float(vh), 6)
        for n in prob.get('nets', ()):
            if n.get('id', 0) <= 0:
                continue
            if vd is not None and (n.get('netclass') == 'Default' or (old_vd is not None and abs(n.get('via_diameter', 0.0) - old_vd) < 1e-5)):
                n['via_diameter'] = round(float(vd), 6)
            if vh is not None and (n.get('netclass') == 'Default' or (old_vh is not None and abs(n.get('via_drill', 0.0) - old_vh) < 1e-5)):
                n['via_drill'] = round(float(vh), 6)

    lnames = [l['name'] for l in prob.get('layers', ())]
    if aip is not None and lnames:
        aip_b = bool(aip)
        if not prob.get('via_types'):
            if aip_b:
                prob['via_types'] = [dict(
                    name='through', kind='through', span=[lnames[0], lnames[-1]],
                    diameter=round(float(vd), 6) if vd is not None else None,
                    drill=round(float(vh), 6) if vh is not None else None,
                    cost=1.0, allow_in_pad=True,
                )]
        else:
            for vt in prob['via_types']:
                if vt.get('kind') == 'through':
                    vt['allow_in_pad'] = aip_b
                    if vd is not None and vt.get('diameter') is None:
                        vt['diameter'] = round(float(vd), 6)
                    if vh is not None and vt.get('drill') is None:
                        vt['drill'] = round(float(vh), 6)
    elif (vd is not None or vh is not None) and prob.get('via_types'):
        for vt in prob['via_types']:
            if vt.get('kind') == 'through' and vt.get('name') == 'through':
                if vd is not None:
                    vt['diameter'] = round(float(vd), 6)
                if vh is not None:
                    vt['drill'] = round(float(vh), 6)


def _point_in_regs(x, y, regs):
    for reg in regs:
        outer = reg.get('outer') or ()
        if len(outer) < 3:
            continue
        xs = [pt[0] for pt in outer]
        ys = [pt[1] for pt in outer]
        if x < min(xs) - 1e-6 or x > max(xs) + 1e-6 or y < min(ys) - 1e-6 or y > max(ys) + 1e-6:
            continue
        if _point_in_poly(x, y, outer):
            if not any(len(h) >= 3 and _point_in_poly(x, y, h) for h in (reg.get('holes') or ())):
                return True
    return False


def _pad_bbox_half(pad, lay):
    sh = pad.get('shape') or (pad.get('shapes') or {}).get(lay)
    if sh and sh.get('pts'):
        xs_p = [pt[0] for pt in sh['pts']]
        ys_p = [pt[1] for pt in sh['pts']]
        r_p = float(sh.get('r', 0.0))
        return max(0.15, 0.5 * (max(xs_p) - min(xs_p)) + r_p), max(0.15, 0.5 * (max(ys_p) - min(ys_p)) + r_p)
    return 0.25, 0.25


def _has_planar_escape(pad, pad_layer, ko_regs, board_outline, all_pads, own_trk_kos, margin_mm, max_reach):
    """True if `pad` has an unobstructed cardinal planar escape ray on `pad_layer` exiting `ko_regs`."""
    px, py = float(pad['pos'][0]), float(pad['pos'][1])
    hw, hh = _pad_bbox_half(pad, pad_layer)
    net_id = pad.get('net', 0)
    # Pre-filter nearby different-net pads on the same copper layer
    obs_boxes = []
    for op in all_pads:
        if op is pad or op.get('net', 0) == net_id:
            continue
        if pad_layer not in (op.get('layers') or ()):
            continue
        ox, oy = float(op['pos'][0]), float(op['pos'][1])
        if abs(ox - px) > max_reach + 2.0 or abs(oy - py) > max_reach + 2.0:
            continue
        ohw, ohh = _pad_bbox_half(op, pad_layer)
        obs_boxes.append((ox - ohw - margin_mm, oy - ohh - margin_mm, ox + ohw + margin_mm, oy + ohh + margin_mm))

    step = 0.20
    for dx, dy in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
        r_start = (hw if dx != 0.0 else hh) + 0.08
        dist = r_start
        blocked = False
        escaped = False
        while dist <= max_reach:
            x = px + dx * dist
            y = py + dy * dist
            if board_outline and not _point_in_regs(x, y, board_outline):
                blocked = True
                break
            if any(_point_in_regs(x, y, kr) for kr in own_trk_kos):
                blocked = True
                break
            if any(x0 <= x <= x1 and y0 <= y <= y1 for (x0, y0, x1, y1) in obs_boxes):
                blocked = True
                break
            if not _point_in_regs(x, y, ko_regs):
                escaped = True
                break
            dist += step
        if escaped and not blocked:
            return True
    return False


def _warn_keepout_opposite_smd(prob, warn_fn=None):
    """Warn if a single/partial-layer via keepout blocks opposite-side SMD pads under through-via-only rules.

    When `allow_in_pad=True` (POFV), any opposite-side `no_vias` keepout covering the pad center blocks POFV.
    When `allow_in_pad=False`, through-vias are already forbidden inside SMD pads, so only warn when a
    `no_vias` keepout covers the pad's entire surrounding dog-bone escape ring AND the pad has no open
    planar escape on its own copper layer (avoiding false alarms on fiducial keepouts and galvanic isolation
    transformers straddling an inner/bottom moat).
    """
    layers = prob.get('layers') or ()
    if len(layers) < 2:
        return []
    vtypes = prob.get('via_types') or ()
    if any(vt.get('kind') in ('microvia', 'blind', 'buried') for vt in vtypes):
        return []
    allow_vip = any(vt.get('kind') == 'through' and vt.get('allow_in_pad') for vt in vtypes)
    all_cu = {l['name'] for l in layers}
    all_pads = prob.get('pads') or ()
    smd_pads = [p for p in all_pads if p.get('kind') in ('smd', 'conn') and p.get('net', 0) > 0]
    if not smd_pads:
        return []
    rules = prob.get('rules') or {}
    vpg = float(rules.get('via_pad_gap', 0.25) or 0.0)
    min_tw = float(rules.get('min_track_width', 0.12) or 0.12)
    min_cl = float(rules.get('min_clearance', 0.12) or 0.12)
    escape_margin = 0.5 * min_tw + min_cl
    def_vd = float((prob.get('netclasses') or {}).get('Default', {}).get('via_diameter', 0.5) or 0.5)
    board_outline = prob.get('outline') or ()
    keepouts = prob.get('keepouts') or ()
    # Group no_tracks keepout polygons by copper layer for own-layer planar escape checks
    trk_kos_by_layer = {}
    for ko_t in keepouts:
        if ko_t.get('no_tracks') and ko_t.get('outline'):
            for lnm in (ko_t.get('layers') or ()):
                trk_kos_by_layer.setdefault(lnm, []).append(ko_t['outline'])
    warnings = []
    for ki, ko in enumerate(keepouts):
        if not ko.get('no_vias'):
            continue
        klays = set(ko.get('layers') or ())
        if not klays or len(klays) >= len(all_cu):
            continue
        regs = ko.get('outline') or ()
        if not regs:
            continue
        ko_xs = [pt[0] for reg in regs for pt in (reg.get('outer') or ())]
        ko_ys = [pt[1] for reg in regs for pt in (reg.get('outer') or ())]
        ko_span = (max(max(ko_xs) - min(ko_xs), max(ko_ys) - min(ko_ys)) + 1.0) if (ko_xs and ko_ys) else 20.0
        hit_refs = {}
        hit_layers = set()
        for pad in smd_pads:
            plays = set(pad.get('layers') or ())
            if not plays or (plays & klays):
                continue
            px, py = float(pad['pos'][0]), float(pad['pos'][1])
            if not _point_in_regs(px, py, regs):
                continue
            if not allow_vip:
                pad_lay = next(iter(plays))
                hw, hh = _pad_bbox_half(pad, pad_lay)
                r_esc = max(hw, hh) + vpg + 0.5 * def_vd
                if not all(_point_in_regs(px + dx, py + dy, regs)
                           for dx, dy in ((r_esc, 0.0), (-r_esc, 0.0), (0.0, r_esc), (0.0, -r_esc))):
                    continue
                # If the pad's own copper layer has an unobstructed planar escape outside the keepout
                # (e.g., an isolation transformer straddling a bottom moat), no through-via under it is needed.
                if _has_planar_escape(pad, pad_lay, regs, board_outline, all_pads,
                                      trk_kos_by_layer.get(pad_lay, ()), escape_margin, max(ko_span, 12.0)):
                    continue
            ref = pad.get('ref', '?')
            hit_refs[ref] = hit_refs.get(ref, 0) + 1
            hit_layers |= plays
        if hit_refs:
            kname = ko.get('name') or f'keepout#{ki}'
            total_pads = sum(hit_refs.values())
            refs_s = ', '.join(sorted(hit_refs)[:8]) + (f' +{len(hit_refs) - 8}' if len(hit_refs) > 8 else '')
            scope = 'POFV through-via-in-pad' if allow_vip else 'entire dog-bone escape ring with no planar escape'
            msg = (f"keepout '{kname}' ({','.join(sorted(klays))}) blocks {total_pads} opposite-side SMD pad(s) "
                   f"on {','.join(sorted(hit_layers))} ({refs_s}) ({scope}) — consider blind/microvias or adjusting the keepout")
            warnings.append(msg)
            if warn_fn is not None:
                warn_fn(msg)
            else:
                print('warning:', msg, file=sys.stderr)
    if warnings:
        prob['export_warnings'] = warnings
    return warnings


def read_stackup(pcb_path, cu_names):
    """Parse the board's (stackup ...) block (KiCad 7 single-line or KiCad 8/9 multi-line): copper thicknesses,
    dielectric heights and er, mask; None when the board has no stack-up."""
    try:
        with open(pcb_path) as f:
            txt = f.read()
    except OSError:
        return None
    k = txt.find('(stackup')
    if k < 0:
        return None
    depth, e, q = 0, k, False
    while e < len(txt):
        c = txt[e]
        if q:
            if c == '\\':
                e += 1
            elif c == '"':
                q = False
        elif c == '"':
            q = True
        elif c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
            if depth == 0:
                e += 1
                break
        e += 1
    tree = dru.sexp(txt[k:e])
    if not tree or not isinstance(tree[0], list):
        return None

    def child_num(node, key):
        for sub in node[2:]:
            if isinstance(sub, list) and len(sub) >= 2 and sub[0] == key:
                try:
                    return float(sub[1])
                except ValueError:
                    return None
        return None

    def child_str(node, key):
        for sub in node[2:]:
            if isinstance(sub, list) and len(sub) >= 2 and sub[0] == key:
                return sub[1]
        return None

    layers, diel, mask = [], [], None
    prev_cu, pend = None, []
    for item in tree[0][1:]:
        if not isinstance(item, list) or len(item) < 2 or item[0] != 'layer':
            continue
        name = item[1]
        typ = child_str(item, 'type') or ''
        t_val = child_num(item, 'thickness')
        er_val = child_num(item, 'epsilon_r')
        if typ == 'copper':
            layers.append(dict(name=name, t_cu=0.035 if t_val is None else t_val))
            for d in pend:
                d['below'] = name
            diel += pend
            pend = []
            prev_cu = name
        elif typ in ('prepreg', 'core'):
            pend.append(dict(above=prev_cu, below=None, h=0.2 if t_val is None else t_val,
                             er=4.5 if er_val is None else er_val, kind=typ))
        elif 'Solder Mask' in typ and mask is None:
            mask = dict(t=0.015 if t_val is None else t_val, er=3.8 if er_val is None else er_val)
    if [l['name'] for l in layers] != list(cu_names):
        return None
    # several dielectric sub-layers between two coppers: one equivalent (sum h, h-weighted er)
    merged = []
    for d in diel:
        if merged and merged[-1]['above'] == d['above'] and merged[-1]['below'] == d['below']:
            m = merged[-1]
            m['er'] = (m['er'] * m['h'] + d['er'] * d['h']) / (m['h'] + d['h'])
            m['h'] += d['h']
        else:
            merged.append(dict(above=d['above'], below=d['below'], h=d['h'], er=d['er']))
    bt = sum(l['t_cu'] for l in layers) + sum(d['h'] for d in merged)
    return dict(source='kicad stackup', board_t=round(bt, 4), plating_um=20.0, layers=layers, dielectrics=merged,
                mask=mask or dict(t=0.015, er=3.8))


def write_problem(prob, path):
    with open(path, 'w') as f:
        json.dump(prob, f, indent=None, separators=(',', ':'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pcb', help='input .kicad_pcb file')
    ap.add_argument('out', help='output problem.json path')
    ap.add_argument('--pro', help='override .kicad_pro path')
    ap.add_argument('--dru', help='override .kicad_dru path')
    ap.add_argument('--physics', nargs='?', const='', default=None,
                    help='add the physics section (docs/physics-aware-routing.md); optional sidecar path, default '
                         '<board>.physics.json when it exists')
    ap.add_argument('--fill', action='store_true', help='export the zones\' filled copper (as-built sign-off)')
    ap.add_argument('--refill', action='store_true', help='refill the zones before exporting the fill')
    ap.add_argument('--footprints', action='store_true',
                    help='add the footprints section (placement checker / placer, docs/placement-and-fanout.md)')
    ap.add_argument('--reroute-unlocked', action='store_true',
                    help='exclude unlocked tracks/vias from fixed copper (store them in unlocked_tracks/unlocked_vias)')
    ap.add_argument('--allow-in-pad', action='store_true', default=None,
                    help='enable via-in-pad (POFV) on through-vias in problem.json via_types')
    ap.add_argument('--via-pad-gap', type=float, default=None,
                    help='explicit via-to-SMD-pad clearance in mm (e.g. 0.0 for POFV; overrides board/.physics.json)')
    ap.add_argument('--via-diameter', type=float, default=None,
                    help='override default through-via outer diameter in mm (e.g. 0.40)')
    ap.add_argument('--via-drill', type=float, default=None,
                    help='override default through-via drill diameter in mm (e.g. 0.20)')
    ap.add_argument('--backend', choices=('auto', 'pcbnew', 'sexpr'), default='auto',
                    help='KiCad board reader backend: auto (pcbnew if installed, else pure-Python sexpr), pcbnew, or sexpr')
    a = ap.parse_args()
    backend = ('pcbnew' if pcbnew is not None else 'sexpr') if a.backend == 'auto' else a.backend
    if backend == 'pcbnew' and pcbnew is None:
        raise RuntimeError('pcbnew Python module is not installed; pass --backend sexpr for pure-Python export')
    base = os.path.splitext(a.pcb)[0]
    side = None
    if a.physics is not None:
        side = a.physics or base + '.physics.json'
    dru_path = a.dru or base + '.kicad_dru'
    pro_path = a.pro or base + '.kicad_pro'
    if backend == 'sexpr':
        try:
            from . import sexpr_pcb
        except ImportError:
            import sexpr_pcb  # noqa: E402
        prob = sexpr_pcb.export_problem_sexpr(
            a.pcb, pro_path=pro_path, dru_path=dru_path,
            with_fill=a.fill or a.refill, physics_path=side, footprints=a.footprints,
            reroute_unlocked=a.reroute_unlocked,
            allow_in_pad=a.allow_in_pad, via_pad_gap=a.via_pad_gap,
            via_diameter=a.via_diameter, via_drill=a.via_drill,
        )
    else:
        board = pcbnew.LoadBoard(a.pcb)
        if a.refill:
            pcbnew.ZONE_FILLER(board).Fill(board.Zones())
        prob = build_problem(board, a.pcb, pro_path, dru_path,
                             with_fill=a.fill or a.refill, physics_path=side, footprints=a.footprints,
                             reroute_unlocked=a.reroute_unlocked,
                             allow_in_pad=a.allow_in_pad, via_pad_gap=a.via_pad_gap,
                             via_diameter=a.via_diameter, via_drill=a.via_drill)
    write_problem(prob, a.out)
    c = prob['clearance']['signatures']
    n_rules = len(dru.load(dru_path)) if prob['rules']['dru'] and os.path.exists(dru_path) else 0
    print(f"{a.out}: {len(prob['layers'])} layers, {len(prob['nets'])} nets, {len(prob['pads'])} pads, "
          f"{len(prob['tracks'])} tracks, {len(prob['vias'])} vias, {len(prob['zones'])} zones, "
          f"{len(prob['keepouts'])} rule areas, {len(prob['graphics'])} copper graphics, {len(c)} clearance signatures, "
          f"{n_rules} custom rules")


def _extract_diff_pairs(nets, classes, rules):
    """Detect KiCad differential pairs (+ / -, _P / _N, _DP / _DN) with netclass & .kicad_dru constraints."""
    by_name = {n['name']: n for n in nets if n['id'] > 0 and n['name']}
    suffixes = (('+', '-'), ('_P', '_N'), ('_p', '_n'), ('_DP', '_DN'), ('_dp', '_dn'))
    seen = set()
    out = []
    for nm in sorted(by_name):
        if nm in seen:
            continue
        for sp, sn in suffixes:
            if nm.endswith(sp):
                base = nm[:-len(sp)]
                partner = base + sn
                if partner in by_name and partner not in seen:
                    np_, nn_ = by_name[nm], by_name[partner]
                    nc = np_['netclass']
                    # Require either a diff-pair netclass/name hint or a matching DRU diff_pair/skew rule
                    has_hint = ('diff' in nc.lower() or np_.get('matched') or nn_.get('matched'))
                    if not has_hint:
                        break
                    w = _nc_val(classes, nc, 'diff_pair_width', np_['track_width'])
                    gap = _nc_val(classes, nc, 'diff_pair_gap', np_['clearance'])
                    vgap = _nc_val(classes, nc, 'diff_pair_via_gap', gap)
                    max_skew, max_unc = 0.25, 2.5
                    A = dict(NetClass=nc, NetName=nm, Type='Track')
                    dg = dru.matching_opt(rules, 'diff_pair_gap', A)
                    if dg:
                        gap = dg.get('opt', dg.get('min', gap))
                    du = dru.matching_opt(rules, 'diff_pair_uncoupled', A)
                    if du and 'max' in du:
                        max_unc = float(du['max'])
                    sk = dru.matching_opt(rules, 'skew', A)
                    if sk and 'max' in sk:
                        max_skew = float(sk['max'])
                    seen.add(nm)
                    seen.add(partner)
                    out.append(dict(
                        name=base.lstrip('/') or nm, p=nm, n=partner,
                        width=round(float(w), 6), gap=round(float(gap), 6),
                        via_gap=round(float(vgap), 6), max_skew_mm=round(float(max_skew), 6),
                        max_uncoupled_mm=round(float(max_unc), 6),
                    ))
                    break
    return out


def _extract_length_groups(nets, rules):
    """Extract inter-net length / skew groups declared in .kicad_dru."""
    out = []
    for r in rules:
        cs = r['constraints']
        if not (set(cs) & {'length', 'skew'}):
            continue
        matched = []
        for n in nets:
            if n['id'] <= 0 or not n['name']:
                continue
            A = dict(NetClass=n['netclass'], NetName=n['name'], Type='Track')
            if r['condition'] is None or dru.evaluate(r['condition'], A, {}) is True:
                matched.append(n['name'])
        if not matched:
            continue
        lc = cs.get('length') or {}
        sc = cs.get('skew') or {}
        out.append(dict(
            name=r['name'] or f'len_group_{len(out)}',
            nets=sorted(matched),
            min_mm=float(lc['min']) if 'min' in lc else None,
            max_mm=float(lc['max']) if 'max' in lc else None,
            target_mm=float(lc['opt']) if 'opt' in lc else None,
            max_skew_mm=float(sc['max']) if 'max' in sc else 0.25,
            meander_gap_mult=3.0,
        ))
    return out


def arc_points(s, m, e, err):
    (x1, y1), (x2, y2), (x3, y3) = s, m, e
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-12:
        return [s, e]
    ux = ((x1 * x1 + y1 * y1) * (y2 - y3) + (x2 * x2 + y2 * y2) * (y3 - y1) + (x3 * x3 + y3 * y3) * (y1 - y2)) / d
    uy = ((x1 * x1 + y1 * y1) * (x3 - x2) + (x2 * x2 + y2 * y2) * (x1 - x3) + (x3 * x3 + y3 * y3) * (x2 - x1)) / d
    R = math.hypot(x1 - ux, y1 - uy)
    a1, a2, a3 = (math.atan2(p[1] - uy, p[0] - ux) for p in (s, m, e))

    def norm(a):
        return a % (2 * math.pi)
    sweep = norm(a3 - a1)
    if not (norm(a2 - a1) < sweep):
        sweep -= 2 * math.pi
    err = max(err, 1e-6)
    step = 2 * math.acos(max(-1.0, min(1.0, 1 - err / R))) if R > err else math.pi / 4
    n = max(1, int(math.ceil(abs(sweep) / step)))
    return [[ux + R * math.cos(a1 + sweep * k / n), uy + R * math.sin(a1 + sweep * k / n)] for k in range(n + 1)]


if __name__ == '__main__':
    main()
