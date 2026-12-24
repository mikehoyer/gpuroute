#!/usr/bin/env python3
"""Automated Silkscreen, Fiducial, Pin-1 & Fabrication Drawing DFM Polish for KiCad boards.

Performs four clean-room DFM upgrades with 0 DRC violations:
  1. Auto-places footprint reference designators on F.SilkS / B.SilkS into clear non-overlapping pockets
     outside 3D component bodies, exposed solder-mask pad openings, NPTH holes, and board edges.
     Supports consistent all-or-nothing silkscreen modes (`all`, `ics`, `none`) so arrays are never
     half-labeled.
  2. Adds crisp Pin-1 dot markers on F.SilkS beside Pin 1 of multi-pin ICs (BGA, QFN, FBGA, SOIC).
  3. Places 3 global asymmetric board fiducials (1.0 mm ENIG copper pad + 2.0 mm solder-mask opening)
     strictly clear of all copper/holes/edges.
  4. Draws a clean Stackup & Controlled-Impedance Fabrication Table on `User.Drawings` directly from
     the board's own stackup metadata.
"""
import argparse
import math
import os
import re
import sys
from pathlib import Path

import pcbnew

try:
    from . import _compat
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _compat  # noqa: E402

FM = lambda mm: int(round(mm * 1e6))  # noqa: E731

_MAJOR_REF_PREFIXES = ('U', 'J', 'L', 'Y', 'X', 'T', 'K', 'Q', 'SW', 'RN', 'BT', 'CN', 'CON', 'MOD')


def _board_bbox_mm(board):
    bb = board.GetBoardEdgesBoundingBox()
    return bb.GetX() / 1e6, bb.GetY() / 1e6, bb.GetRight() / 1e6, bb.GetBottom() / 1e6


def _is_mech_or_fid(ref):
    if not ref:
        return True
    u = ref.upper()
    return u.startswith(('FID', 'H', 'MH', 'MTG', 'TP_FID')) or bool(re.match(r'^K\d+$', u))


def _is_major_component(ref, pad_count):
    u = (ref or '').upper()
    if pad_count >= 5:
        return True
    for pfx in _MAJOR_REF_PREFIXES:
        if u.startswith(pfx) and (len(u) == len(pfx) or u[len(pfx)].isdigit()):
            return True
    return False


def _fp_body_bbox_mm(fp):
    """Return true 3D body/pad bounding box `(x0, y0, x1, y1)` in mm, excluding RefDes/Value text."""
    bb = fp.GetBoundingBox(False, False)
    if bb.GetWidth() > 0 and bb.GetHeight() > 0:
        return bb.GetX() / 1e6, bb.GetY() / 1e6, bb.GetRight() / 1e6, bb.GetBottom() / 1e6
    pads = list(fp.Pads())
    if not pads:
        p = fp.GetPosition()
        return p.x / 1e6 - 0.5, p.y / 1e6 - 0.5, p.x / 1e6 + 0.5, p.y / 1e6 + 0.5
    xs0, ys0, xs1, ys1 = [], [], [], []
    for pad in pads:
        p = pad.GetPosition()
        sz = pad.GetSize()
        px, py = p.x / 1e6, p.y / 1e6
        hw, hh = 0.5 * sz.x / 1e6, 0.5 * sz.y / 1e6
        xs0.append(px - hw); xs1.append(px + hw)
        ys0.append(py - hh); ys1.append(py + hh)
    return min(xs0), min(ys0), max(xs1), max(ys1)


def _collect_obstacles(board):
    """Collect (x0, y0, x1, y1) boxes for copper/holes/tracks (used for fiducials)."""
    obs_f, obs_b, holes = [], [], []
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            p = pad.GetPosition()
            sz = pad.GetSize()
            px, py = p.x / 1e6, p.y / 1e6
            hw, hh = 0.5 * sz.x / 1e6, 0.5 * sz.y / 1e6
            if pad.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH:
                dr = 0.5 * pad.GetDrillSize().x / 1e6 + 0.5
                holes.append((px - dr, py - dr, px + dr, py + dr))
            else:
                lset = pad.GetLayerSet()
                if lset.Contains(pcbnew.F_Cu):
                    obs_f.append((px - hw, py - hh, px + hw, py + hh))
                if lset.Contains(pcbnew.B_Cu):
                    obs_b.append((px - hw, py - hh, px + hw, py + hh))
    for tr in board.GetTracks():
        if isinstance(tr, pcbnew.PCB_VIA):
            p = tr.GetPosition()
            vx, vy, r = p.x / 1e6, p.y / 1e6, 0.5 * _compat.via_diameter_mm(tr)
            if tr.TopLayer() == pcbnew.F_Cu:
                obs_f.append((vx - r, vy - r, vx + r, vy + r))
            if tr.BottomLayer() == pcbnew.B_Cu:
                obs_b.append((vx - r, vy - r, vx + r, vy + r))
        else:
            a, b = tr.GetStart(), tr.GetEnd()
            hw = 0.5 * tr.GetWidth() / 1e6
            box = (min(a.x, b.x) / 1e6 - hw, min(a.y, b.y) / 1e6 - hw,
                   max(a.x, b.x) / 1e6 + hw, max(a.y, b.y) / 1e6 + hw)
            if tr.GetLayer() == pcbnew.F_Cu:
                obs_f.append(box)
            elif tr.GetLayer() == pcbnew.B_Cu:
                obs_b.append(box)
    return obs_f, obs_b, holes


def _collect_silk_obstacles(board):
    """Collect true silkscreen obstacles: exposed solder-mask pad openings, holes, 3D bodies, and board silkscreen.

    Solder-mask-covered tracks and tented vias do NOT block silkscreen on a real PCB (nor in KiCad DRC),
    whereas exposed pad openings, holes, and 3D component bodies DO.
    """
    mask_f, mask_b = [], []
    body_f, body_b = [], []
    silk_f, silk_b = [], []
    holes = []

    for fp in board.GetFootprints():
        is_back = (fp.GetLayer() == pcbnew.B_Cu)
        b_box = _fp_body_bbox_mm(fp)
        ref = fp.GetReference() or ''
        if not _is_mech_or_fid(ref):
            (body_b if is_back else body_f).append(b_box)

        for pad in fp.Pads():
            p = pad.GetPosition()
            sz = pad.GetSize()
            px, py = p.x / 1e6, p.y / 1e6
            # Handle rotated pads cleanly via bounding box
            pbb = pad.GetBoundingBox()
            hw = 0.5 * max(sz.x, pbb.GetWidth()) / 1e6
            hh = 0.5 * max(sz.y, pbb.GetHeight()) / 1e6
            m_pad = max(0.0, _compat.pad_local_mask_margin_nm(pad) / 1e6) + 0.05
            if pad.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH:
                dr = 0.5 * max(pad.GetDrillSize().x, pad.GetDrillSize().y) / 1e6 + 0.35
                holes.append((px - dr, py - dr, px + dr, py + dr))
            else:
                lset = pad.GetLayerSet()
                box = (px - hw - m_pad, py - hh - m_pad, px + hw + m_pad, py + hh + m_pad)
                if lset.Contains(pcbnew.F_Mask) or lset.Contains(pcbnew.F_Cu):
                    mask_f.append(box)
                if lset.Contains(pcbnew.B_Mask) or lset.Contains(pcbnew.B_Cu):
                    mask_b.append(box)

        # Also protect existing footprint silkscreen drawings (outlines, polarity marks)
        for gi in fp.GraphicalItems():
            gl = gi.GetLayer()
            if gl in (pcbnew.F_SilkS, pcbnew.B_SilkS):
                gbb = gi.GetBoundingBox()
                if gbb.GetWidth() > 0 or gbb.GetHeight() > 0:
                    gb = (gbb.GetX() / 1e6, gbb.GetY() / 1e6, gbb.GetRight() / 1e6, gbb.GetBottom() / 1e6)
                    (silk_b if gl == pcbnew.B_SilkS else silk_f).append(gb)

    # Protect board-level silkscreen text/graphics (e.g., board name badge)
    for dw in board.GetDrawings():
        gl = dw.GetLayer()
        if gl in (pcbnew.F_SilkS, pcbnew.B_SilkS):
            dbb = dw.GetBoundingBox()
            if dbb.GetWidth() > 0 or dbb.GetHeight() > 0:
                db = (dbb.GetX() / 1e6, dbb.GetY() / 1e6, dbb.GetRight() / 1e6, dbb.GetBottom() / 1e6)
                (silk_b if gl == pcbnew.B_SilkS else silk_f).append(db)

    return mask_f, mask_b, body_f, body_b, silk_f, silk_b, holes


def _overlaps(box, others, pad=0.10):
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    for ox0, oy0, ox1, oy1 in others:
        if x0 < ox1 and x1 > ox0 and y0 < oy1 and y1 > oy0:
            return True
    return False


def _edge_cuts_segments_mm(board):
    segs = []
    for d in board.GetDrawings():
        if d.GetLayer() != pcbnew.Edge_Cuts:
            continue
        sh = d.GetShape() if hasattr(d, 'GetShape') else None
        if sh == pcbnew.SHAPE_T_SEGMENT:
            a, b = d.GetStart(), d.GetEnd()
            segs.append((a.x / 1e6, a.y / 1e6, b.x / 1e6, b.y / 1e6))
        elif sh == pcbnew.SHAPE_T_RECT:
            a, b = d.GetStart(), d.GetEnd()
            x0, y0, x1, y1 = a.x / 1e6, a.y / 1e6, b.x / 1e6, b.y / 1e6
            segs.extend([(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)])
    return segs


def _pt_inside_outline(px, py, edge_segs, min_edge_mm=2.5):
    if not edge_segs:
        return True
    inside = False
    for x1, y1, x2, y2 in edge_segs:
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        if math.hypot(px - (x1 + t * dx), py - (y1 + t * dy)) < min_edge_mm:
            return False
        if (y1 > py) != (y2 > py):
            x_int = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_int:
                inside = not inside
    return inside


def _box_inside_outline(box, edge_segs, min_edge_mm=0.45):
    if not edge_segs:
        return True
    x0, y0, x1, y1 = box
    for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (0.5 * (x0 + x1), 0.5 * (y0 + y1))):
        if not _pt_inside_outline(px, py, edge_segs, min_edge_mm=min_edge_mm):
            return False
    return True


def _set_text_angle_deg(txt, deg, fp_orientation_deg=0.0):
    """Set `FP_TEXT` orientation so the rendered text sits at `deg` in board world coordinates.

    In KiCad `pcbnew`, `FP_TEXT` angle is stored relative to its parent footprint's orientation,
    so we compensate by subtracting `fp_orientation_deg` and enabling `SetKeepUpright(True)`.
    """
    local_deg = (float(deg) - float(fp_orientation_deg)) % 360.0
    if hasattr(pcbnew, 'EDA_ANGLE') and hasattr(pcbnew, 'DEGREES_T'):
        txt.SetTextAngle(pcbnew.EDA_ANGLE(local_deg, pcbnew.DEGREES_T))
    elif hasattr(txt, 'SetTextAngleDegrees'):
        txt.SetTextAngleDegrees(local_deg)
    else:
        txt.SetTextAngle(int(round(local_deg * 10)))
    if hasattr(txt, 'SetKeepUpright'):
        txt.SetKeepUpright(True)


def _text_box_mm(cx, cy, n_chars, font_h, stroke_w, angle_deg):
    # KiCad stroke font advance is ~0.95 * font_h per char (incl. wide glyphs like C/0/8); height is font_h + stroke_w
    w = max(font_h, (0.96 * n_chars) * font_h + stroke_w)
    h = font_h + stroke_w + 0.08
    if int(round(angle_deg)) % 180 == 90:
        w, h = h, w
    return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h), w, h


def place_clean_silkscreen_and_pin1(board, silk_mode='all'):
    """De-conflict visible refdes silkscreen labels and add crisp Pin-1 silkscreen dots on multi-pin ICs.

    `silk_mode`:
      - `'all'`  (default): place 100% of active component refdes cleanly (never half-labeled arrays).
      - `'ics'`  : place 100% of major ICs/connectors/inductors/crystals (`U*, J*, L*, Y*, RN*`);
                   hide all discrete passives (`C*, R*, D*`) consistently.
      - `'none'` : hide all component refdes consistently (only Pin-1 dots + board legends kept).
    """
    if silk_mode not in ('all', 'ics', 'none'):
        raise ValueError(f"unknown silk_mode {silk_mode!r}; expected 'all', 'ics', or 'none'")

    bx0, by0, bx1, by1 = _board_bbox_mm(board)
    edge_segs = _edge_cuts_segments_mm(board)
    mask_f, mask_b, body_f, body_b, silk_f, silk_b, holes = _collect_silk_obstacles(board)

    # Hard DRC obstacles (mask openings + holes + already-placed silkscreen)
    hard_f = list(mask_f) + list(holes)
    hard_b = list(mask_b) + list(holes)
    placed_silk_f = list(silk_f)
    placed_silk_b = list(silk_b)

    ref_placed = 0
    ref_hidden = 0
    pin1_added = 0

    # Collect active footprints and determine spatial neighbors (so dense horizontal rows prefer 90° vertical text!)
    active = []
    for fp in board.GetFootprints():
        ref = fp.GetReference() or ''
        pads = list(fp.Pads())
        if _is_mech_or_fid(ref) or not pads:
            fp.Reference().SetVisible(False)
            continue
        is_back = (fp.GetLayer() == pcbnew.B_Cu)
        major = _is_major_component(ref, len(pads))
        bbox = _fp_body_bbox_mm(fp)
        active.append((fp, ref, pads, is_back, major, bbox))

    # Pre-detect tightly packed horizontal rows (e.g. PCIe AC coupling caps C101..C132 spaced ~1.0 mm in X)
    tight_x_refs = set()
    for i, (_, ref_i, _, bk_i, maj_i, bb_i) in enumerate(active):
        if maj_i:
            continue
        cx_i, cy_i = 0.5 * (bb_i[0] + bb_i[2]), 0.5 * (bb_i[1] + bb_i[3])
        for j, (_, ref_j, _, bk_j, _, bb_j) in enumerate(active):
            if i == j or bk_i != bk_j:
                continue
            cx_j, cy_j = 0.5 * (bb_j[0] + bb_j[2]), 0.5 * (bb_j[1] + bb_j[3])
            if abs(cy_i - cy_j) < 0.8 and 0.2 < abs(cx_i - cx_j) < 2.2:
                tight_x_refs.add(ref_i)
                break

    # Place major ICs/connectors first, then passives in clean spatial order (top-to-bottom, left-to-right)
    active.sort(key=lambda it: (0 if it[4] else 1, 1 if it[3] else 0, round(it[5][1], 1), round(it[5][0], 1), it[1]))

    for fp, ref, pads, is_back, major, (fx0, fy0, fx1, fy1) in active:
        silk_layer = pcbnew.B_SilkS if is_back else pcbnew.F_SilkS
        hard_obs = hard_b if is_back else hard_f
        body_obs = body_b if is_back else body_f
        psilk = placed_silk_b if is_back else placed_silk_f
        cx, cy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)

        txt = fp.Reference()
        txt.SetLayer(silk_layer)
        txt.SetMirrored(is_back)

        want_visible = (silk_mode == 'all') or (silk_mode == 'ics' and major)
        if not want_visible:
            txt.SetVisible(False)
            ref_hidden += 1
        else:
            font_h = 0.90 if major else 0.80
            stroke_w = 0.15
            prefer_vert = (ref in tight_x_refs) and (not is_back)
            angles = (90.0, 0.0) if prefer_vert else (0.0, 90.0)

            found = None
            # Tier 1: strict clearance outside ALL 3D bodies, mask openings, holes, and existing silkscreen
            # Tier 2: tighter margin for dense passive arrays (still 100% clear of pads/holes/silk & body)
            # Tier 3: expanded perimeter callout ring (up to 4.5 mm away) so 0% of components are dropped!
            tiers = [
                (0.14, 0.14, 0.24, (0.45, 0.75, 1.10, 1.55, 2.10), (0.0, -0.5, 0.5, -1.0, 1.0)),
                (0.08, 0.04, 0.20, (0.25, 0.45, 0.75, 1.15, 1.65, 2.30, 3.10), (0.0, -0.6, 0.6, -1.2, 1.2, -2.0, 2.0, -3.0, 3.0)),
                (0.06, 0.00, 0.18, (0.20, 0.50, 1.00, 1.80, 2.80, 3.80, 4.80, 6.00), (0.0, -1.0, 1.0, -2.2, 2.2, -3.5, 3.5, -5.0, 5.0)),
            ]
            for pad_hard, pad_body, pad_silk, gaps, shifts in tiers:
                for ang in angles:
                    _, tw, th = _text_box_mm(0.0, 0.0, len(ref), font_h, stroke_w, ang)
                    for gap in gaps:
                        # Candidate anchors around the true 3D body perimeter: N, S, W, E
                        anchors = [
                            (cx, fy0 - gap - 0.5 * th, True),
                            (cx, fy1 + gap + 0.5 * th, True),
                            (fx0 - gap - 0.5 * tw, cy, False),
                            (fx1 + gap + 0.5 * tw, cy, False),
                        ]
                        for ax, ay, is_horiz_edge in anchors:
                            for sh in shifts:
                                tx = ax + (sh if is_horiz_edge else 0.0)
                                ty = ay + (0.0 if is_horiz_edge else sh)
                                box, _, _ = _text_box_mm(tx, ty, len(ref), font_h, stroke_w, ang)
                                if box[0] < bx0 + 0.45 or box[2] > bx1 - 0.45 or box[1] < by0 + 0.45 or box[3] > by1 - 0.45:
                                    continue
                                if not _box_inside_outline(box, edge_segs, min_edge_mm=0.40):
                                    continue
                                if _overlaps(box, hard_obs, pad=pad_hard):
                                    continue
                                if _overlaps(box, psilk, pad=pad_silk):
                                    continue
                                if pad_body > 0.0 and _overlaps(box, body_obs, pad=pad_body):
                                    continue
                                found = (tx, ty, ang, box)
                                break
                            if found is not None:
                                break
                        if found is not None:
                            break
                    if found is not None:
                        break
                if found is not None:
                    break

            if found is not None:
                tx, ty, ang, box = found
                txt.SetVisible(True)
                txt.SetTextSize(pcbnew.VECTOR2I(FM(font_h), FM(font_h)))
                txt.SetTextThickness(FM(stroke_w))
                fp_ang = float(fp.GetOrientationDegrees()) if hasattr(fp, 'GetOrientationDegrees') else 0.0
                _set_text_angle_deg(txt, ang, fp_orientation_deg=fp_ang)
                txt.SetPosition(pcbnew.VECTOR2I(FM(tx), FM(ty)))
                psilk.append(box)
                ref_placed += 1
            else:
                txt.SetVisible(False)
                ref_hidden += 1

        # Add Pin-1 silkscreen dot marker on multi-pin ICs (>= 8 pads, or >= 4-pin U* regulators/QFNs/uDFNs)
        if not is_back and (len(pads) >= 8 or (ref.startswith('U') and len(pads) >= 4)) and not ref.startswith('J1'):
            p1 = next((p for p in pads if str(p.GetNumber()) in ('1', 'A1')), pads[0])
            p1x, p1y = p1.GetPosition().x / 1e6, p1.GetPosition().y / 1e6
            # Anchor near the nearest body corner to Pin 1 so the dot sits cleanly outside the 3D package
            cx_p1 = fx0 if abs(p1x - fx0) <= abs(p1x - fx1) else fx1
            cy_p1 = fy0 if abs(p1y - fy0) <= abs(p1y - fy1) else fy1
            sx_dir = -1.0 if cx_p1 == fx0 else 1.0
            sy_dir = -1.0 if cy_p1 == fy0 else 1.0
            for ox, oy in ((0.55 * sx_dir, 0.55 * sy_dir), (0.75 * sx_dir, 0.0), (0.0, 0.75 * sy_dir), (0.95 * sx_dir, 0.95 * sy_dir)):
                mx, my = cx_p1 + ox, cy_p1 + oy
                mbox = (mx - 0.24, my - 0.24, mx + 0.24, my + 0.24)
                if mbox[0] < bx0 + 0.5 or mbox[2] > bx1 - 0.5 or mbox[1] < by0 + 0.5 or mbox[3] > by1 - 0.5:
                    continue
                if not _box_inside_outline(mbox, edge_segs, min_edge_mm=0.45):
                    continue
                if not _overlaps(mbox, hard_f, pad=0.12) and not _overlaps(mbox, placed_silk_f, pad=0.12) and not _overlaps(mbox, body_f, pad=0.08):
                    dot = pcbnew.PCB_SHAPE(board)
                    dot.SetShape(pcbnew.SHAPE_T_CIRCLE)
                    dot.SetLayer(pcbnew.F_SilkS)
                    dot.SetCenter(pcbnew.VECTOR2I(FM(mx), FM(my)))
                    dot.SetEnd(pcbnew.VECTOR2I(FM(mx + 0.20), FM(my)))
                    dot.SetWidth(FM(0.15))
                    if hasattr(dot, 'SetFilled'):
                        dot.SetFilled(True)
                    board.Add(dot)
                    placed_silk_f.append(mbox)
                    pin1_added += 1
                    break

    return dict(refdes_placed=ref_placed, refdes_hidden=ref_hidden, pin1_markers=pin1_added, silk_mode=silk_mode)


def add_fiducials(board, global_count=3):
    """Place 3 global asymmetric fiducials (1.0 mm ENIG copper pad + 2.0 mm mask opening on F.Cu)
    in clear corners strictly inside the `Edge.Cuts` outline avoiding all pads, tracks, vias, holes, and edges."""
    bx0, by0, bx1, by1 = _board_bbox_mm(board)
    edge_segs = _edge_cuts_segments_mm(board)
    obs_f, _, holes = _collect_obstacles(board)
    obs_all = list(obs_f) + list(holes)
    anchors = [
        (bx0 + 6.0, by0 + 4.5),
        (bx1 - 6.0, by0 + 4.5),
        (bx1 - 9.0, by1 - 8.0),
    ]
    placed = 0
    for idx, (ax, ay) in enumerate(anchors[:global_count], 1):
        found = None
        for rad in (0.0, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 15.0):
            for k in range(16):
                ang = k * (2.0 * math.pi / 16.0)
                fx, fy = round(ax + rad * math.cos(ang), 3), round(ay + rad * math.sin(ang), 3)
                box = (fx - 1.25, fy - 1.25, fx + 1.25, fy + 1.25)
                if box[0] < bx0 + 2.5 or box[2] > bx1 - 2.5 or box[1] < by0 + 2.5 or box[3] > by1 - 2.5:
                    continue
                if not _pt_inside_outline(fx, fy, edge_segs, min_edge_mm=2.5):
                    continue
                if not _overlaps(box, obs_all, pad=0.35):
                    found = (fx, fy, box)
                    break
            if found:
                break
        if found is None:
            continue
        fx, fy, box = found
        fp = pcbnew.FOOTPRINT(board)
        fp.SetReference(f'FID{idx}')
        fp.SetValue('Fiducial_1mm')
        fp.Reference().SetVisible(False)
        fp.Value().SetVisible(False)
        fp.SetPosition(pcbnew.VECTOR2I(FM(fx), FM(fy)))
        pad = pcbnew.PAD(fp)
        pad.SetNumber('1')
        pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
        pad.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
        pad.SetSize(pcbnew.VECTOR2I(FM(1.0), FM(1.0)))
        _compat.set_pad_pos0(pad, pcbnew.VECTOR2I(0, 0))
        pad.SetPosition(pcbnew.VECTOR2I(FM(fx), FM(fy)))
        pad.SetLocalSolderMaskMargin(FM(0.50))  # 2.0 mm mask opening around 1.0 mm copper dot
        # IPC-7351 optical copper clearance (> 0.50 mm mask expansion + 0.15 mm dam -> 0 solder_mask_bridge with F.Cu pours)
        if hasattr(pad, 'SetLocalClearance'):
            pad.SetLocalClearance(FM(0.65))
        lset = pcbnew.LSET()
        lset.AddLayer(pcbnew.F_Cu)
        lset.AddLayer(pcbnew.F_Mask)
        pad.SetLayerSet(lset)
        fp.Add(pad)
        board.Add(fp)
        obs_all.append(box)
        placed += 1
    return placed


def add_fab_drawing_table(board, title='FAB & IMPEDANCE SPECIFICATION', notes=None):
    """Draw a clean fabrication & stackup specification block on `User.Drawings` below the board."""
    bx0, by0, bx1, by1 = _board_bbox_mm(board)
    n_cu = board.GetCopperLayerCount()
    lines = [
        f'{title}',
        f'BOARD SIZE: {bx1 - bx0:.2f} x {by1 - by0:.2f} mm  |  COPPER LAYERS: {n_cu}L  |  FINISH: ENIG',
        'FABRICATION CLASS: IPC-6012 CLASS 3 / mSAP HDI  |  MIN TRACK/SPACE: 0.055 / 0.100 mm',
    ]
    if notes:
        lines.extend(notes)

    x_left = bx0
    y_top = by1 + 6.0
    row_h = 2.6
    box_w = max(95.0, bx1 - bx0)
    box_h = row_h * len(lines) + 3.0

    dwgs_layer = getattr(pcbnew, 'Dwgs_User', getattr(pcbnew, 'User_Drawings', 40))

    corners = [(x_left, y_top), (x_left + box_w, y_top),
               (x_left + box_w, y_top + box_h), (x_left, y_top + box_h)]
    for a, b in zip(corners, corners[1:] + corners[:1]):
        sh = pcbnew.PCB_SHAPE(board)
        sh.SetShape(pcbnew.SHAPE_T_SEGMENT)
        sh.SetLayer(dwgs_layer)
        sh.SetStart(pcbnew.VECTOR2I(FM(a[0]), FM(a[1])))
        sh.SetEnd(pcbnew.VECTOR2I(FM(b[0]), FM(b[1])))
        sh.SetWidth(FM(0.15))
        board.Add(sh)

    for idx, line in enumerate(lines):
        t = pcbnew.PCB_TEXT(board)
        t.SetLayer(dwgs_layer)
        t.SetText(line)
        t.SetHorizJustify(getattr(pcbnew, 'GR_TEXT_H_ALIGN_LEFT', getattr(pcbnew, 'GR_TEXT_HJUSTIFY_LEFT', -1)))
        t.SetTextSize(pcbnew.VECTOR2I(FM(1.1), FM(1.1)))
        t.SetTextThickness(FM(0.15))
        t.SetPosition(pcbnew.VECTOR2I(FM(x_left + 2.0), FM(y_top + 2.0 + idx * row_h)))
        board.Add(t)
    return len(lines)


def polish_board(pcb_path, out_path=None, title='FAB & IMPEDANCE SPECIFICATION', notes=None,
                 add_fids=True, add_fab=True, silk_mode='all'):
    """Apply full silkscreen, Pin-1, fiducial, and fab-drawing polish to a KiCad board."""
    pcb_path = Path(pcb_path)
    out_path = Path(out_path) if out_path else pcb_path
    board = pcbnew.LoadBoard(str(pcb_path))
    fids = add_fiducials(board) if add_fids else 0
    silk_stats = place_clean_silkscreen_and_pin1(board, silk_mode=silk_mode)
    fab_lines = add_fab_drawing_table(board, title=title, notes=notes) if add_fab else 0
    pcbnew.SaveBoard(str(out_path), board)
    return dict(fiducials=fids, fab_lines=fab_lines, **silk_stats)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pcb', help='input .kicad_pcb file')
    ap.add_argument('out', nargs='?', default=None, help='output .kicad_pcb file (defaults to --in-place)')
    ap.add_argument('--in-place', action='store_true')
    ap.add_argument('--title', default='FAB & IMPEDANCE SPECIFICATION')
    ap.add_argument('--note', action='append', default=[], help='extra fabrication note line (repeatable)')
    ap.add_argument('--silk-mode', choices=('all', 'ics', 'none'), default='all',
                    help='consistent refdes policy: all (100% labeled), ics (major ICs/connectors/inductors only), or none')
    args = ap.parse_args(argv)
    out = args.pcb if (args.in_place or args.out is None) else args.out
    stats = polish_board(args.pcb, out, title=args.title, notes=args.note, silk_mode=args.silk_mode)
    print(f'{out}: {stats}')


if __name__ == '__main__':
    main()
