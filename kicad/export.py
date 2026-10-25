#!/usr/bin/env python3
"""Export a KiCad 7 board to gpuroute problem.json (runs where pcbnew is available).

    python3 kicad/export.py board.kicad_pcb problem.json [--pro board.kicad_pro] [--dru board.kicad_dru]

Coordinates: millimetres in the KiCad frame (x right, y down). Every existing track and via is exported as fixed
copper (locked or not). Pads are exported exactly as (polygon, radius) = Minkowski sum of a convex polygon with a
disk: rect -> 4 corners r 0; roundrect -> inset rect r = corner radius; oval -> segment r = half the minor axis;
circle -> point r. Other shapes fall back to KiCad's polygon (ERROR_INSIDE, so the exporter adds max_error to r).
"""
import argparse
import fnmatch
import json
import math
import os
import sys

import pcbnew

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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
    pad.TransformShapeToPolygon(buf, layer, 0, int(max_err / NM))
    ps = poly_set(buf)
    return ps[0]['outer'], max_err


def hole_shape(pad):
    ds = pad.GetDrillSize()
    dx, dy = mm(ds.x), mm(ds.y)
    if dx <= 0:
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
        return assignments[name]
    for p in patterns:
        if fnmatch.fnmatchcase(name, p['pattern']):
            return p['netclass']
    return 'Default'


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


def build_problem(board, pcb_path, pro_path, dru_path, with_fill=False, physics_path=None, footprints=False):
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
    if not board.GetBoardPolygonOutlines(ol):
        print('warning: board outline is not closed', file=sys.stderr)
    outline = poly_set(ol)

    # ---------------- netclasses and rules ----------------
    pro = json.load(open(pro_path))
    ns = pro['net_settings']
    classes = {c['name']: c for c in ns['classes']}
    patterns = ns.get('netclass_patterns') or []
    assignments = ns.get('netclass_assignments') or {}
    rules = dru.load(dru_path) if os.path.exists(dru_path) else []
    if not rules:
        print(f'note: no custom rules ({dru_path} absent or empty)', file=sys.stderr)
    rules_pro = pro['board']['design_settings'].get('rules', {})

    nets = []
    netinfo = board.GetNetInfo()
    names_in_rules = set()
    for r in rules:
        if r['condition']:
            names_in_rules.update(x.strip("'\"") for x in __import__('re').findall(r"NetName\s*[!=]=\s*('[^']*'|\"[^\"]*\")", r['condition']))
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
    via_smd = 0.0          # 25 Oct: a via-to-SMD-pad rule (carrier 'fab: via to SMD pad') -> rules.via_pad_gap, not the
                           # matrix (one matrix serves tracks and vias; the router keeps vias off SMD pads separately)
    for sa in sigs:
        row, row_p = [], []
        for sb in sigs:
            c0 = max(classes.get(sa[0], classes['Default'])['clearance'],
                     classes.get(sb[0], classes['Default'])['clearance'], min_clear)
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
    # 25 Oct: a custom rule may hold vias further off the edge (their inner-layer pads; carrier: 'vias to edge' 0.4)
    m_v = dru.matching_min(rules, 'edge_clearance', dict(Type='Via'), dict(Type='Track'))
    via_edge_cl = max(edge_cl, m_v) if m_v is not None else edge_cl
    hole_cl = glob_min('hole_clearance', max(mm(ds.m_HoleClearance), rules_pro.get('min_hole_clearance', 0)))
    h2h = glob_min('hole_to_hole', max(mm(ds.m_HoleToHoleMin), rules_pro.get('min_hole_to_hole', 0)))

    min_track = rules_pro.get('min_track_width', 0.0)
    for r in rules:
        c = r['constraints'].get('track_width')
        if r['condition'] is None and c and 'min' in c:
            min_track = max(min_track, c['min'])

    for n in nets:
        nc = classes.get(n['netclass'], classes['Default'])
        A = dict(NetClass=n['netclass'], NetName=n['name'], Type='Track')
        w = nc['track_width']
        tw = dru.matching_opt(rules, 'track_width', A)
        if tw:
            w = tw.get('opt', max(w, tw.get('min', w)))
            if 'max' in tw:
                w = min(w, tw['max'])
        V = dict(NetClass=n['netclass'], NetName=n['name'], Type='Via')
        vd, vh = nc['via_diameter'], nc['via_drill']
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
                 via_drill=round(vh, 6), clearance=nc['clearance'], matched=bool(matched))

    # ---------------- pads ----------------
    pads = []
    for fp in board.GetFootprints():
        for p in fp.Pads():
            lays = [lname[int(l)] for l in cu if p.IsOnLayer(l) and p.FlashLayer(l)]
            shapes = {}
            for l in cu:
                if lname[int(l)] in lays:
                    pts, r = pad_shape(p, l, max_err)
                    shapes[lname[int(l)]] = dict(pts=pts, r=round(r, 6))
            uniq = {json.dumps(s) for s in shapes.values()}
            attr = p.GetAttribute()
            pads.append(dict(
                ref=fp.GetReference(), num=p.GetNumber(), net=int(p.GetNetCode()), pos=xy(p.GetPosition()),
                layers=lays,
                shape=next(iter(shapes.values())) if len(uniq) == 1 else None,
                shapes=None if len(uniq) == 1 else shapes,
                hole=hole_shape(p), plated=attr == pcbnew.PAD_ATTRIB_PTH,
                # zone connection: the pad's own, else its footprint's, -1 = the zone's (0 none, 1 thermal, 2 full,
                # 3 thermal for THT only); thermal spoke angle in board degrees (pad angle + orientation)
                zone_conn=int(p.GetZoneConnection() if p.GetZoneConnection() >= 0 else fp.GetZoneConnection()),
                spoke_angle=round((p.GetThermalSpokeAngleDegrees() + p.GetOrientationDegrees()) % 180.0, 3),
                kind={pcbnew.PAD_ATTRIB_PTH: 'pth', pcbnew.PAD_ATTRIB_SMD: 'smd', pcbnew.PAD_ATTRIB_CONN: 'conn',
                      pcbnew.PAD_ATTRIB_NPTH: 'npth'}[attr],
                # the pad's own override, else its footprint's (KiCad 7 resolves it this way; GetLocalClearance() is the
                # pad's field alone and returned 0 for a footprint-level clearance, so tracks were routed at netclass)
                local_clearance=round(mm(p.GetLocalClearanceOverrides(None)), 6),
                # resolved solder-mask expansion per side (pad, footprint or board setting; physics sign-off M7)
                mask_margin=round(mm(p.GetSolderMaskExpansion()), 6),
                fp_value=fp.GetValue()))

    # ---------------- tracks / vias ----------------
    tracks, vias = [], []
    for t in board.GetTracks():
        c = t.GetClass()
        if c == 'PCB_VIA':
            lays = [lname[int(l)] for l in cu if t.IsOnLayer(l) and t.FlashLayer(l)]
            span = [lname[int(l)] for l in cu if t.IsOnLayer(l)]
            vias.append(dict(net=int(t.GetNetCode()), pos=xy(t.GetPosition()), diameter=mm(t.GetWidth()),
                             drill=mm(t.GetDrillValue()), layers=lays, span=span, locked=bool(t.IsLocked())))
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
                                 no_pour=bool(z.GetDoNotAllowCopperPour()), outline=poly_set(z.Outline())))
        elif zl:
            zones.append(dict(net=int(z.GetNetCode()), layers=zl, priority=int(z.GetAssignedPriority()),
                              clearance=mm(z.GetLocalClearance()), min_width=mm(z.GetMinThickness()),
                              thermal_gap=mm(z.GetThermalReliefGap()),
                              spoke_width=mm(z.GetThermalReliefSpokeWidth()),
                              thermal=z.GetPadConnection() == pcbnew.ZONE_CONNECTION_THERMAL,
                              outline=poly_set(z.Outline())))
            if z.IsTeardropArea():
                zones[-1]['teardrop'] = True
            if with_fill:
                # as-built copper of the zone (the board's fill as saved / refilled by the caller), per layer
                zones[-1]['fill'] = {lname[int(l)]: poly_set(z.GetFilledPolysList(l)) for l in cu
                                     if z.GetLayerSet().Contains(l) and z.HasFilledPolysForLayer(l)}

    # ---------------- other copper (graphics, text) as fixed netless obstacles ----------------
    graphics = []
    items = list(board.GetDrawings())
    for fp in board.GetFootprints():
        items += [g for g in fp.GraphicalItems()]
    for g in items:
        for l in cu:
            if g.IsOnLayer(l) and g.GetClass() in ('PCB_SHAPE', 'FP_SHAPE', 'PCB_TEXT', 'FP_TEXT', 'PCB_TEXTBOX'):
                buf = pcbnew.SHAPE_POLY_SET()
                try:
                    g.TransformShapeToPolygon(buf, l, 0, int(max_err / NM), pcbnew.ERROR_INSIDE
                                              if hasattr(pcbnew, 'ERROR_INSIDE') else 0)
                except TypeError:
                    g.TransformShapeToPolygon(buf, l, 0, int(max_err / NM))
                net = int(g.GetNetCode()) if hasattr(g, 'GetNetCode') else 0
                for pz in poly_set(buf):
                    graphics.append(dict(net=net, layer=lname[int(l)], polygon=pz, r=max_err))

    # canonical order (the board lists follow the items' random UUIDs, so the raw order changes on every board
    # regeneration even when the content does not; the router's net/island/job order follows these lists)
    pads.sort(key=lambda p: (p['ref'], p['num'], p['pos'], jkey(p)))
    tracks.sort(key=lambda t: (t['net'], t['layer'], t['a'], t['b'], jkey(t)))
    vias.sort(key=lambda v: (v['net'], v['pos'], jkey(v)))
    zones.sort(key=lambda z: (z['net'], z['priority'], z['layers'], jkey(z)))
    keepouts.sort(key=lambda k: (k['name'], k['layers'], jkey(k)))
    graphics.sort(key=lambda g: (g['layer'], g['net'], jkey(g)))
    prob = dict(
        format='gpuroute-problem', version=1, source=os.path.abspath(pcb_path), units='mm',
        layers=layers, outline=outline,
        rules=dict(min_track_width=round(min_track, 6), edge_clearance=round(edge_cl, 6),
                   via_edge_clearance=round(via_edge_cl, 6), **({'via_pad_gap': round(via_smd, 6)} if via_smd else {}),
                   hole_clearance=round(hole_cl, 6), hole_to_hole=round(h2h, 6),
                   min_clearance=min_clear, max_error=max_err, dru=os.path.abspath(dru_path) if rules else None),
        clearance=dict(signatures=[list(s) for s in sigs], matrix=mat, matrix_pad=mat_pad,
                       note='clearance[i][j] (mm) between copper of nets with signature i and j; '
                            'max of netclass clearances, board minimum and every matching custom rule'),
        netclasses=classes, nets=nets, pads=pads, tracks=tracks, vias=vias, zones=zones, keepouts=keepouts,
        graphics=graphics)
    if footprints:
        prob['footprints'] = export_footprints(board)
    if physics_path is not None:
        # per-net physics (docs/physics-aware-routing.md 2.1): inferred < sidecar; stack-up from the board file
        from gpuroute import physics as phys
        side = json.load(open(physics_path)) if physics_path and os.path.exists(physics_path) else None
        st = read_stackup(pcb_path, [l['name'] for l in layers])
        prob['physics'] = phys.merge(prob, side, st)
        prob['physics']['sidecar'] = os.path.abspath(physics_path) if side else None
    return prob


def read_stackup(pcb_path, cu_names):
    """The board's (stackup ...) block (KiCad 7's BOARD_STACKUP is not usable from Python): copper thicknesses,
    dielectric heights and er, mask; None when the board has no stack-up."""
    import re
    try:
        txt = open(pcb_path).read()
    except OSError:
        return None
    k = txt.find('(stackup')
    if k < 0:
        return None
    depth, e = 0, k
    while e < len(txt):
        if txt[e] == '(':
            depth += 1
        elif txt[e] == ')':
            depth -= 1
            if depth == 0:
                break
        e += 1
    blk = txt[k:e]
    rows = re.findall(r'\(layer "([^"]+)" \(type "([^"]+)"\)([^\n]*)', blk)

    def num(rest, key):
        m = re.search(r'\(' + key + r' ([-0-9.eE]+)\)', rest)
        return float(m.group(1)) if m else None
    layers, diel, mask = [], [], None
    prev_cu, pend = None, []
    for name, typ, rest in rows:
        if typ == 'copper':
            layers.append(dict(name=name, t_cu=num(rest, 'thickness') or 0.035))
            for d in pend:
                d['below'] = name
            diel += pend
            pend = []
            prev_cu = name
        elif typ in ('prepreg', 'core'):
            pend.append(dict(above=prev_cu, below=None, h=num(rest, 'thickness') or 0.2, er=num(rest, 'epsilon_r') or 4.5,
                             kind=typ))
        elif 'Solder Mask' in typ and mask is None:
            mask = dict(t=num(rest, 'thickness') or 0.015, er=num(rest, 'epsilon_r') or 3.8)
    if [l['name'] for l in layers] != list(cu_names):
        return None
    # several dielectric sub-layers between two coppers: one equivalent (sum h, h-weighted er; CI p.17)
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
    ap = argparse.ArgumentParser()
    ap.add_argument('pcb')
    ap.add_argument('out')
    ap.add_argument('--pro')
    ap.add_argument('--dru')
    ap.add_argument('--physics', nargs='?', const='', default=None,
                    help='add the physics section (docs/physics-aware-routing.md); optional sidecar path, default '
                         '<board>.physics.json when it exists')
    ap.add_argument('--fill', action='store_true', help='export the zones\' filled copper (as-built sign-off)')
    ap.add_argument('--refill', action='store_true', help='refill the zones before exporting the fill')
    ap.add_argument('--footprints', action='store_true',
                    help='add the footprints section (placement checker / placer, docs/placement-and-fanout.md)')
    a = ap.parse_args()
    base = os.path.splitext(a.pcb)[0]
    board = pcbnew.LoadBoard(a.pcb)
    if a.refill:
        pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    side = None
    if a.physics is not None:
        side = a.physics or base + '.physics.json'
    prob = build_problem(board, a.pcb, a.pro or base + '.kicad_pro', a.dru or base + '.kicad_dru',
                         with_fill=a.fill or a.refill, physics_path=side, footprints=a.footprints)
    write_problem(prob, a.out)
    c = prob['clearance']['signatures']
    print(f"{a.out}: {len(prob['layers'])} layers, {len(prob['nets'])} nets, {len(prob['pads'])} pads, "
          f"{len(prob['tracks'])} tracks, {len(prob['vias'])} vias, {len(prob['zones'])} zones, "
          f"{len(prob['keepouts'])} rule areas, {len(prob['graphics'])} copper graphics, {len(c)} clearance signatures, "
          f"{len(dru.load(prob['rules']['dru'])) if prob['rules']['dru'] else 0} custom rules")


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
    step = 2 * math.acos(max(-1.0, min(1.0, 1 - err / R))) if R > err else math.pi / 4
    n = max(1, int(math.ceil(abs(sweep) / step)))
    return [[ux + R * math.cos(a1 + sweep * k / n), uy + R * math.sin(a1 + sweep * k / n)] for k in range(n + 1)]


if __name__ == '__main__':
    main()
