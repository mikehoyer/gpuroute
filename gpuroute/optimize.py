"""Post-route geometry clean-up on the grid paths (M7), after the polish.

Every edit keeps the router's exact legality model: a moved or new cell must be legal for the path's state (own map
in {-1, net}, no other net's copper within reach: cnt == 0 with the net's own stamp removed), and each net is
re-stamped and checked for conflicts afterwards (reverted on any). Nets the router freezes (length-matched /
coupled) are left alone.

- jogs: a short piece between two parallel runs (Z / S jog) is removed by shifting one of the runs sideways by the
  jog's offset, when the run's outer neighbour piece runs along the jog direction (it just grows or shrinks), no
  branch of the net hangs off the shifted run, and every new cell is legal.
- chamfers: a 90-degree corner between two straight pieces becomes a 45-degree chamfer of up to chamfer_mm.
"""
import math
from collections import defaultdict

import numpy as np

from .router import ANG, DI, DJ, REV, STEP_K


def pieces(cells, nx):
    """Straight pieces of a same-state cell run: [(k, i_start, i_end)] with cells[i_start..i_end] along step k."""
    out = []
    n = len(cells)
    i = 0
    while i < n - 1:
        a, b = cells[i], cells[i + 1]
        k = STEP_K[(b % nx - a % nx, b // nx - a // nx)]
        j = i + 1
        while j < n - 1:
            c, d = cells[j], cells[j + 1]
            if STEP_K[(d % nx - c % nx, d // nx - c // nx)] != k:
                break
            j += 1
        out.append((k, i, j))
        i = j
    return out


class Cleaner:
    def __init__(self, router):
        self.R = router
        M = router.m
        self.M, self.N, self.nx, self.ny = M, router.N, M.grid.nx, M.grid.ny
        self.plane = M.nr * M.NV
        from collections import Counter
        self.why = Counter()
        self._flat_cache = {}

    def _flat_maps(self, rc, li):
        key = (rc, li)
        hit = self._flat_cache.get(key)
        if hit is None:
            hit = (self.M.own_trk[rc, li].reshape(-1), self.R.cnt_trk[rc, li].reshape(-1))
            self._flat_cache[key] = hit
        return hit

    def legal(self, net, s, cells):
        M = self.M
        li, v = s // M.NV, s % M.NV
        rc = M.net_rcs[net][v]
        if not cells:
            return True
        c = np.asarray(cells, np.int64)
        if (c < 0).any() or (c >= self.N).any():
            return False
        own_f, cnt_f = self._flat_maps(rc, li)
        o = own_f[c]
        return bool((((o == -1) | (o == net)) & (cnt_f[c] == 0)).all())

    def runs(self, path):
        """[(state, start index, end index)] of same-state runs on routing layers."""
        N = self.N
        s_arr = (np.asarray(path) // N).tolist()
        out, i = [], 0
        while i < len(s_arr):
            j = i
            while j + 1 < len(s_arr) and s_arr[j + 1] == s_arr[i]:
                j += 1
            if s_arr[i] < self.plane:
                out.append((s_arr[i], i, j))
            i = j + 1
        return out

    def pinned(self, net, paths, attach_pin=None):
        """Cells (li, cell) a run must not move away from: path ends, vias / transitions, attach cells of islands
        (pads, locked copper) and cells shared by two paths."""
        M, N = self.M, self.N
        if attach_pin is None:
            out = set()
            for a in M.attach[net]:
                for c in np.asarray(a).tolist():
                    out.add(((c // N) // M.NV, c % N))
        else:
            out = set(attach_pin)
        seen = {}
        nv = M.NV
        plane = self.plane
        for pi, p in enumerate(paths):
            p_arr = np.asarray(p)
            s_arr, c_arr = (p_arr // N).tolist(), (p_arr % N).tolist()
            n = len(s_arr)
            for k, (s, c) in enumerate(zip(s_arr, c_arr)):
                if s >= plane:
                    continue
                key = (s // nv, c)
                if k == 0 or k == n - 1 or s_arr[k - 1] != s or s_arr[k + 1] != s:
                    out.add(key)
                prev_pi = seen.get(key)
                if prev_pi is not None and prev_pi != pi:
                    out.add(key)
                seen[key] = pi
        return out

    # ------------------------------------------------------------------ edits on one run (list of cells)
    def fix_jog(self, net, s, cells, pin, li, jog_cells):
        """Z-jog removals in the run (generator of new cell lists, best first). Pieces A, P1, J (the jog, <= jog_cells),
        P3 with P1 parallel to P3: A (from its start) and P3 (to its end) are extended to meet, which drops P1 and J
        (side 0); or P1 (from its start) and the piece B after P3 (to its end) (side 1)."""
        nx = self.nx
        P = pieces(cells, nx)
        for q in range(1, len(P) - 1):
            k1, a1, b1 = P[q - 1]
            k2, a2, b2 = P[q]
            k3, a3, b3 = P[q + 1]
            if k1 != k3 or k2 in (k1, REV[k1]) or b2 - a2 > jog_cells:
                continue
            # Pre-filter: if the jog interior itself contains a pinned pad/via/branch cell, neither side can remove it
            if any((li, cells[t]) in pin for t in range(a2 + 1, b2)):
                self.why['pinned'] += 1
                continue
            for side in (0, 1):
                if side == 0:
                    if q - 2 < 0:
                        continue
                    kA, aA, _ = P[q - 2]
                    kB, bB = k3, b3
                    drop_lo, drop_hi = a1 + 1, b2
                else:
                    if q + 2 >= len(P):
                        continue
                    kA, aA = k1, a1
                    kB, _, bB = P[q + 2]
                    drop_lo, drop_hi = a2, b3
                # Cheap pin pre-check before meet/line/legal numpy calls (skips pinned pad-exit stubs early)
                if any((li, cells[t]) in pin for t in range(drop_lo, drop_hi)):
                    self.why['pinned'] += 1
                    continue
                X = self.meet(cells[aA], kA, cells[bB], kB)
                if X is None:
                    self.why['no meet'] += 1
                    continue
                sa, eb = cells[aA], cells[bB]
                segA = self.line(sa % nx, sa // nx, X % nx, X // nx)
                segB = self.line(X % nx, X // nx, eb % nx, eb // nx)
                if segA is None or segB is None:
                    continue
                new = cells[:aA + 1] + segA + segB + cells[bB + 1:]
                if not self.contiguous(new):
                    self.why['not contiguous'] += 1
                    continue
                if any((li, c) in pin for c in set(cells[aA + 1:bB]) - set(segA) - set(segB)):
                    self.why['pinned'] += 1
                    continue                                  # a branch, via or island cell would be left behind
                if not self.legal(net, s, segA + segB):
                    self.why['illegal'] += 1
                    continue
                yield new

    def meet(self, a, kA, b, kB):
        """Cell X = a + t * step(kA) = b - u * step(kB) with integers t, u >= 1, else None."""
        nx = self.nx
        ax, ay, bx, by = a % nx, a // nx, b % nx, b // nx
        dax, day, dbx, dby = DI[kA], DJ[kA], DI[kB], DJ[kB]
        det = dax * dby - day * dbx
        if det == 0:
            return None
        ex, ey = bx - ax, by - ay
        tn, un = ex * dby - ey * dbx, dax * ey - day * ex      # t * det, u * det
        if tn % det or un % det:
            return None
        t, u = tn // det, un // det
        if t < 1 or u < 1:
            return None
        x, y = ax + t * dax, ay + t * day
        if not (0 <= x < nx and 0 <= y < self.ny):
            return None
        return y * nx + x

    def line(self, i0, j0, i1, j1):
        """Cells from (i0, j0) exclusive to (i1, j1) inclusive along one grid direction, or None."""
        i0, j0, i1, j1 = int(i0), int(j0), int(i1), int(j1)
        dx, dy = i1 - i0, j1 - j0
        if dx == 0 and dy == 0:
            return []
        if dx and dy and abs(dx) != abs(dy):
            return None
        n = max(abs(dx), abs(dy))
        sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
        return [(j0 + sy * t) * self.nx + i0 + sx * t for t in range(1, n + 1)]

    def contiguous(self, cells):
        if len(cells) <= 1:
            return True
        if len(set(cells)) != len(cells):
            return False
        nx = self.nx
        if not hasattr(self, '_step_deltas'):
            self._step_deltas = frozenset((1, -1, nx, -nx, nx + 1, nx - 1, -nx + 1, -nx - 1))
        deltas = self._step_deltas
        prev = cells[0]
        for cur in cells[1:]:
            d = cur - prev
            if d not in deltas:
                return False
            # guard row wrap when stepping +-1 across column 0 <-> nx-1
            if d in (1, nx + 1, -nx + 1):
                if prev % nx == nx - 1:
                    return False
            elif d in (-1, nx - 1, -nx - 1):
                if prev % nx == 0:
                    return False
            prev = cur
        return True

    def chamfer(self, net, s, cells, pin, li, cmax):
        """One 90-degree corner of the run replaced by a 45-degree chamfer (stepping from cmax down to 1 cell
        so tight fine-pitch areas still fall back to 2 -> 1 grid-cell chamfers when a larger cut conflicts),
        or a corner's existing chamfer shorter than cmax grown larger. Also chamfers 90-degree diagonal-to-diagonal
        corners with a short orthogonal bridge."""
        nx = self.nx
        P = pieces(cells, nx)
        for q in range(len(P) - 1):
            k1, a1, b1 = P[q]
            if k1 >= 4:
                # 90-degree diagonal-to-diagonal corner (e.g. NE -> SE or NW): bridge with orthogonal steps
                k2, a2, b2 = P[q + 1]
                if k2 < 4 or (DI[k1] * DI[k2] + DJ[k1] * DJ[k2]) != 0:
                    continue
                if (li, cells[b1]) in pin:
                    continue
                for c in range(min(max(1, cmax // 2), b1 - a1, b2 - a2), 0, -1):
                    ia, ib = b1 - c, a2 + c
                    if any((li, cells[i]) in pin for i in range(ia + 1, ib)):
                        continue
                    pa, pb = cells[ia], cells[ib]
                    seg = self.line(pa % nx, pa // nx, pb % nx, pb // nx)
                    if seg is None or len(seg) != 2 * c:
                        continue
                    if self.legal(net, s, seg):
                        new = cells[:ia + 1] + seg + cells[ib + 1:]
                        if self.contiguous(new) and not any((li, x) in pin for x in set(cells) - set(new)):
                            yield new
                continue
            # pure corner (orth, orth) or a chamfered one (orth, diag of d cells, orth), the orths perpendicular
            if P[q + 1][0] < 4:
                d, q2 = 0, q + 1
            elif q + 2 < len(P) and P[q + 2][0] < 4:
                kd, ad, bd = P[q + 1]
                d, q2 = bd - ad, q + 2
                if DI[kd] != DI[k1] + DI[P[q2][0]] or DJ[kd] != DJ[k1] + DJ[P[q2][0]]:
                    continue
            else:
                continue
            k2, a2, b2 = P[q2]
            if k2 in (k1, REV[k1]):
                continue                                      # only orthogonal 90-degree corners
            if d >= cmax:
                continue
            if d == 0 and (li, cells[b1]) in pin:
                continue
            # Yield largest to smallest legal chamfer (down to d + 1, i.e., 1 cell for pure 90-deg corners)
            # without breaking early so exact clearance checks in clean_net can fall back to smaller cuts.
            for c in range(min(cmax, b1 - a1 + d, b2 - a2 + d), d, -1):
                ia, ib = b1 - (c - d), a2 + (c - d)            # cut back c - d cells into each straight piece
                if any((li, cells[i]) in pin for i in range(ia + 1, ib)):
                    continue
                pa, pb = cells[ia], cells[ib]
                seg = self.line(pa % nx, pa // nx, pb % nx, pb // nx)
                if seg is None or len(seg) != c:
                    continue
                if self.legal(net, s, seg):
                    new = cells[:ia + 1] + seg + cells[ib + 1:]
                    if self.contiguous(new) and not any((li, x) in pin for x in set(cells) - set(new)):
                        yield new

    @staticmethod
    def _bad_turns(pcs):
        n90 = n_acute = 0
        for (k1, _, _), (k2, _, _) in zip(pcs, pcs[1:]):
            t = abs(ANG[k1] - ANG[k2])
            t = min(t, 8 - t)
            if t >= 3:
                n_acute += 1
            elif t == 2:
                n90 += 1
        return n_acute, n90

    @staticmethod
    def _sample_splits(vals, limit=6):
        if len(vals) <= limit:
            return vals
        step = (len(vals) - 1) / (limit - 1)
        return [vals[int(round(i * step))] for i in range(limit)]

    def destair(self, net, s, cells, pin, li, step_cells):
        """Staircases: >= 4 consecutive pieces alternating between two non-opposite directions (both short micro-stairs
        and long-run straight / diagonal / straight / diagonal staircases) -> fewer-bend octilinear 1/2/3-segment path
        with no length increase and no newly introduced 90-degree or acute corners (generator)."""
        if step_cells <= 0:
            return
        nx = self.nx
        P = pieces(cells, nx)
        if len(P) < 4:
            return
        old_ac, old_90 = self._bad_turns(P)
        # Prefix Euclidean length per piece index so sub-run old_len is O(1)
        pref_len = [0.0]
        for pk, pa_i, pb_i in P:
            pref_len.append(pref_len[-1] + (pb_i - pa_i) * (1.41421356 if pk >= 4 else 1.0))
        q = 0
        while q < len(P):
            k1 = P[q][0]
            if q + 1 >= len(P) or P[q + 1][0] in (k1, REV[k1]):
                q += 1
                continue
            k2 = P[q + 1][0]
            r = q + 1
            while r + 1 < len(P) and P[r + 1][0] == (k1 if (r + 1 - q) % 2 == 0 else k2):
                r += 1
            run_len = r - q + 1
            if run_len >= 4:
                # Try the full alternating run first, then progressively smaller sub-runs (>= 4 pieces) so an obstacle
                # or pin on one end of a staircase never prevents collapsing the rest of it. For very long chains,
                # geometrically thin the intermediate window lengths to avoid O(run_len^4) worst-case stalls.
                if run_len <= 10:
                    wlens = list(range(run_len, 3, -1))
                else:
                    wlens = []
                    w = run_len
                    while w > 8:
                        wlens.append(w)
                        w //= 2
                    wlens.extend((8, 7, 6, 5, 4))
                for wlen in wlens:
                    for a_idx in range(q, r - wlen + 2):
                        b_idx = a_idx + wlen - 1
                        inner = P[a_idx:b_idx + 1]
                        # Existing bend offsets along the straight and diagonal axes so 3-segment candidates also try
                        # placing the combined jog right where an existing bend already sits.
                        extra_st, extra_dg = [], []
                        st_k = inner[0][0] if inner[0][0] < 4 else (inner[1][0] if inner[1][0] < 4 else -1)
                        dg_k = inner[0][0] if inner[0][0] >= 4 else (inner[1][0] if inner[1][0] >= 4 else -1)
                        if st_k >= 0:
                            acc = 0
                            for pk, pa_i, pb_i in inner[:-1]:
                                if pk == st_k:
                                    acc += pb_i - pa_i
                                    extra_st.append(acc)
                        if dg_k >= 0:
                            acc = 0
                            for pk, pa_i, pb_i in inner[:-1]:
                                if pk == dg_k:
                                    acc += pb_i - pa_i
                                    extra_dg.append(acc)
                        extra_st = self._sample_splits(extra_st)
                        extra_dg = self._sample_splits(extra_dg)
                        # Whole stretch first (collapses to 1-2 pieces when clear), then interior stretch (keeps outer
                        # stubs intact when endpoints are near pads or obstacles).
                        end_pairs = (
                            (inner[0][1], inner[-1][2], pref_len[b_idx + 1] - pref_len[a_idx], extra_st, extra_dg),
                            (inner[0][2], inner[-1][1], pref_len[b_idx] - pref_len[a_idx + 1], (), ()),
                        )
                        for ia, ib, old_len, ex_st, ex_dg in end_pairs:
                            if ia >= ib or any((li, cells[t]) in pin for t in range(ia + 1, ib)):
                                continue
                            pa, pb = cells[ia], cells[ib]
                            adx = abs((pb % nx) - (pa % nx))
                            ady = abs((pb // nx) - (pa // nx))
                            m_ = min(adx, ady)
                            r_ = max(adx, ady) - m_
                            if m_ * 1.41421356 + r_ > old_len + 1e-4:
                                continue
                            for seg in self.octi_candidates(pa, pb, extra_st_splits=ex_st, extra_dg_splits=ex_dg):
                                if not self.legal(net, s, seg):
                                    continue
                                new = cells[:ia + 1] + seg + cells[ib + 1:]
                                if not self.contiguous(new):
                                    continue
                                new_P = pieces(new, nx)
                                # Only edits that strictly remove bends (prevents destair / chamfer oscillation)
                                if len(new_P) >= len(P):
                                    continue
                                nac, n90 = self._bad_turns(new_P)
                                if nac > old_ac or n90 > old_90:
                                    continue
                                yield new
            q = max(r, q + 1)

    _SPLIT_FRACS = (0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875,
                    0.0625, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.9375)

    def octi_candidates(self, pa, pb, extra_st_splits=(), extra_dg_splits=()):
        """Cell lists from pa (exclusive) to pb (inclusive): the two 2-segment octilinear paths (or 1-segment straight),
        then 3-segment straight-diagonal-straight and diagonal-straight-diagonal paths (caller-supplied bend anchors +
        fractional positions along the straight/diagonal span)."""
        nx = self.nx
        x0, y0, x1, y1 = pa % nx, pa // nx, pb % nx, pb // nx
        dx, dy = x1 - x0, y1 - y0
        sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
        m = min(abs(dx), abs(dy))
        r = max(abs(dx), abs(dy)) - m
        st = (sx, 0) if abs(dx) > abs(dy) else (0, sy)
        dg = (sx, sy)
        seqs = [[(dg, m), (st, r)], [(st, r), (dg, m)]]
        if r >= 2 and m >= 1:
            splits = []
            for a in extra_st_splits:
                if 0 < a < r and a not in splits:
                    splits.append(a)
            for f in self._SPLIT_FRACS:
                a = int(round(r * f))
                if 0 < a < r and a not in splits:
                    splits.append(a)
            for a in splits:
                seqs.append([(st, a), (dg, m), (st, r - a)])
        if m >= 2 and r >= 1:
            splits = []
            for a in extra_dg_splits:
                if 0 < a < m and a not in splits:
                    splits.append(a)
            for f in self._SPLIT_FRACS:
                a = int(round(m * f))
                if 0 < a < m and a not in splits:
                    splits.append(a)
            for a in splits:
                seqs.append([(dg, a), (st, r), (dg, m - a)])
        seen = set()
        for sq in seqs:
            i, j, c = x0, y0, []
            for (u, v), n in sq:
                for _ in range(n):
                    i += u
                    j += v
                    c.append(j * nx + i)
            if c:
                t = tuple(c)
                if t not in seen:
                    seen.add(t)
                    yield c

    def reduce_bends(self, net, s, cells, pin, li):
        """Simplify any 3-, 4-, or 5-piece sub-run with no interior pins into a 1-, 2-, or 3-piece octilinear
        path with strictly fewer total pieces, no increase in Euclidean length, and no newly introduced 90-degree
        or acute corners (eliminates redundant S-bends, Z-bumps, staircases, and pre/post-pad stub bends)."""
        nx = self.nx
        P = pieces(cells, nx)
        if len(P) < 3:
            return
        old_ac, old_90 = self._bad_turns(P)
        pref_len = [0.0]
        for pk, pa_i, pb_i in P:
            pref_len.append(pref_len[-1] + (pb_i - pa_i) * (1.41421356 if pk >= 4 else 1.0))
        for win in (5, 4, 3):
            for q in range(len(P) - win + 1):
                ia, ib = P[q][1], P[q + win - 1][2]
                if any((li, cells[t]) in pin for t in range(ia + 1, ib)):
                    continue
                pa, pb = cells[ia], cells[ib]
                old_len = pref_len[q + win] - pref_len[q]
                adx = abs((pb % nx) - (pa % nx))
                ady = abs((pb // nx) - (pa // nx))
                m_ = min(adx, ady)
                r_ = max(adx, ady) - m_
                if m_ * 1.41421356 + r_ > old_len + 1e-4:
                    continue
                seen = set()
                straight = self.line(pa % nx, pa // nx, pb % nx, pb // nx)
                def _cands():
                    if straight is not None:
                        t = tuple(straight)
                        seen.add(t)
                        yield straight
                    for seg in self.octi_candidates(pa, pb):
                        t = tuple(seg)
                        if t not in seen:
                            seen.add(t)
                            yield seg
                for seg in _cands():
                    if not self.legal(net, s, seg):
                        continue
                    new = cells[:ia + 1] + seg + cells[ib + 1:]
                    if not self.contiguous(new):
                        continue
                    new_P = pieces(new, nx)
                    if len(new_P) >= len(P):
                        continue
                    nac, n90 = self._bad_turns(new_P)
                    if nac > old_ac or n90 > old_90:
                        continue
                    yield new

    # ------------------------------------------------------------------ per net
    def clean_net(self, net, jog_cells, cmax, stair_cells=3):
        """Edits one at a time; each is stamped and checked (conflicts_near) on its own and dropped if it conflicts
        (24 Oct: before, one conflicting edit reverted every edit of the net); the pour / thermal guard is checked once
        per net (all edits reverted on a failure)."""
        R, N = self.R, self.N
        M = self.M
        old = [np.asarray(p, np.int64) for p in R.routes[net]]
        if not old:
            return 0, 0, 0
        orig_sp = R.stamps.get(net)
        clean_start = not R.conflicts_near(net)
        R._defer_gpu = True
        try:
            R.stamp(net, -1)
            paths = [p.tolist() for p in old]
            attach_pin = frozenset(((c // N) // M.NV, c % N) for a in M.attach[net] for c in np.asarray(a).tolist())
            cnt = {'jog': 0, 'cham': 0, 'stair': 0}
            bad = set()
            exhausted = set()
            pin = self.pinned(net, paths, attach_pin)
            for _ in range(3000):
                accepted = False
                for pi, p in enumerate(paths):
                    for (s, a, b) in self.runs(p):
                        if b - a < 2:
                            continue
                        run_sig = (pi, s, a, b, len(p))
                        if run_sig in exhausted:
                            continue
                        li = s // M.NV
                        cells = [c % N for c in p[a:b + 1]]
                        c0, c1 = cells[0], cells[-1]
                        gens = (('stair', self.destair(net, s, cells, pin, li, stair_cells) if stair_cells else ()),
                                ('jog', self.reduce_bends(net, s, cells, pin, li)),
                                ('jog', self.fix_jog(net, s, cells, pin, li, jog_cells) if jog_cells else ()),
                                ('cham', self.chamfer(net, s, cells, pin, li, cmax) if cmax else ()))
                        for kind, gen in gens:
                            for new in gen:
                                if new[0] != c0 or new[-1] != c1:
                                    continue
                                key = (pi, a, b, tuple(new))
                                if key in bad:
                                    continue
                                run_st = [s * N + c for c in new]
                                np_ = p[:a] + run_st + p[b + 1:]
                                if clean_start:
                                    segs, _ = R.path_geometry(net, np.array(run_st, np.int64))
                                    ok = not R.trial_segs_conflict(net, segs)
                                else:
                                    trial = list(paths)
                                    trial[pi] = np_
                                    R.routes[net] = [np.array(x, np.int64) for x in trial]
                                    R.stamp(net, +1)
                                    ok = not R.conflicts_near(net)
                                    R.stamp(net, -1)
                                if ok:
                                    paths[pi] = np_
                                    cnt[kind] += 1
                                    pin = self.pinned(net, paths, attach_pin)
                                    exhausted.clear()
                                    accepted = True
                                    break
                                else:
                                    bad.add(key)
                                    self.why[f'{kind} conflict'] += 1
                            if accepted:
                                break
                        if accepted:
                            break
                        exhausted.add(run_sig)
                    if accepted:
                        break
                if not accepted:
                    break
            R.routes[net] = [np.array(p, np.int64) for p in paths]
            R.stamp(net, +1)
            reverted = False
            if R.conflicts_near(net) or not R.pour_ok():
                R.stamp(net, -1)
                R.routes[net] = old
                R.stamp(net, +1)
                self.why['net reverted (guard)'] += 1
                reverted = True
        finally:
            R._defer_gpu = False
        if not reverted and any(cnt.values()) and hasattr(R.core, 'on_stamp4'):
            if orig_sp is not None and len(orig_sp):
                R.core.on_stamp4(orig_sp, -1)
            final_sp = R.stamps.get(net)
            if final_sp is not None and len(final_sp):
                R.core.on_stamp4(final_sp, +1)
        if reverted:
            return 0, 0, 0
        return cnt['jog'], cnt['cham'], cnt['stair']


def pitch_of(router, net):
    """Centre-to-centre pitch of the net beside a copy of itself: track width + its own clearance (mm)."""
    P = router.m.prob
    n = P.nets[net]
    return float(n['track_width']) + float(P.cmat[n['cclass'], n['cclass']])


def clean(router, nets, jog_mm=0.5, chamfer_mm=0.25, stair_mm=0.15, passes=3):
    """Multi-pass staircase straightening, jog removal and chamfering over the nets (multiple passes let adjacent
    parallel staircased traces domino-straighten as space opens up); returns (jogs removed, corners chamfered,
    staircases straightened)."""
    C = Cleaner(router)
    g = router.m.grid.g
    tj = tc = ts = 0
    for _ in range(max(1, passes)):
        pj = pc = ps = 0
        for net in nets:
            if router.frozen(net):
                continue
            # Jog, stair, and chamfer limits scale with the net's pitch (track width + clearance): a lateral offset
            # below 2 pitches on a run that could be straight is a wiggle, and wider traces get proportional chamfers.
            pitch = pitch_of(router, net)
            jc = int(round(max(jog_mm, 2 * pitch * (jog_mm > 0)) / g))
            cm = int(round(max(chamfer_mm, min(0.8, 1.0 * pitch)) / g)) if chamfer_mm > 0 else 0
            sc = int(round(max(stair_mm, 2 * pitch * (stair_mm > 0)) / g))
            a, b, c = C.clean_net(net, jc, cm, sc)
            pj += a
            pc += b
            ps += c
        tj += pj
        tc += pc
        ts += ps
        if pj + pc + ps == 0:
            break
    router.log(f'jog removal rejections: {dict(C.why)}')
    return tj, tc, ts


# ---------------------------------------------------------------------------------------------- buses
# Pieces of different nets running side by side in one direction on one layer (overlap >= overlap_mm, edge gap <=
# gap_mm) form a bus; members are shifted sideways (each piece slides along its neighbours' directions so nested
# corners stay nested) towards uniform edge spacing, keeping the best legal, conflict-free variant that keeps pours
# whole.

def _line_meet(A, kA, S, kS, sign):
    """Integer point X = A + sign * t * step(kA) (t >= 1) on the line through S along kS, else None."""
    ax, ay = A
    sx, sy = S
    dax, day = sign * DI[kA], sign * DJ[kA]
    dsx, dsy = DI[kS], DJ[kS]
    det = dax * (-dsy) - day * (-dsx)
    if det == 0:
        return None
    ex, ey = sx - ax, sy - ay
    tn = ex * (-dsy) - ey * (-dsx)
    if tn % det:
        return None
    t = tn // det
    if t < 1:
        return None
    return (ax + t * dax, ay + t * day)


class BusSpacer(Cleaner):
    # offset functional per direction (offset = cx * i + cy * j: constant along the piece, +1 per lateral lattice
    # step of g (orthogonal) or g / sqrt 2 (diagonal)) and the cell step that adds +1 to it
    NORMAL = {0: (0, 1), 1: (0, 1), 2: (1, 0), 3: (1, 0), 4: (1, -1), 7: (1, -1), 5: (1, 1), 6: (1, 1)}
    SHIFTV = {0: (0, 1), 1: (0, 1), 2: (1, 0), 3: (1, 0), 4: (1, 0), 7: (1, 0), 5: (1, 0), 6: (1, 0)}
    DCLASS = {0: 0, 1: 0, 2: 2, 3: 2, 4: 1, 7: 1, 5: 3, 6: 3}

    def shift(self, cells, q, d, pin=None, li=None):
        """Run cells with piece q moved d normal steps sideways. Interior pieces slide along their neighbours'
        directions so nested corners stay nested; orthogonal end pieces (including single-piece pad-to-pad runs)
        introduce a clean 45-degree dog-leg outside any pinned pad cells so endpoints stay fixed. Returns new cells or None."""
        nx, ny = self.nx, self.ny
        P = pieces(cells, nx)
        kq, aq, bq = P[q]
        if d == 0:
            return None
        nxv, nyv = self.SHIFTV[kq]
        ad = abs(d)
        min_trunk = max(4, int(round(0.5 / getattr(self.M.grid, 'g', 0.05))))

        # End-piece support (orthogonal and diagonal trunks): preserve exact pinned endpoints & pad-copper exit stubs
        if q == 0 or q + 1 == len(P):
            if kq not in (0, 1, 2, 3):
                # Diagonal end piece: keep pinned endpoint cells fixed and shift interior with 45-deg orthogonal ramps
                a_free, b_free = aq, bq
                if pin is not None and li is not None:
                    while a_free < b_free and (li, cells[a_free]) in pin:
                        a_free += 1
                    while b_free > a_free and (li, cells[b_free]) in pin:
                        b_free -= 1
                a_free = max(a_free, aq + 1)
                b_free = min(b_free, bq - 1)
                if b_free - a_free >= ad + 2:
                    new = _trapezoid_shift(self, cells, a_free, b_free, kq, d)
                    if new is not None:
                        return new
                self.why['bus shift: end piece'] += 1
                return None
            tx, ty = DI[kq], DJ[kq]
            base_stub = max(2, min(4, (bq - aq) // 8))
            S = (cells[aq] % nx + d * nxv, cells[aq] // nx + d * nyv)

            # Determine start anchor & X1 (clear any contiguous pinned pad cells at start)
            if q == 0:
                a0 = aq
                stub_a = base_stub
                if pin is not None and li is not None:
                    k_p = a0
                    while k_p < bq and (li, cells[k_p]) in pin:
                        k_p += 1
                    stub_a = max(stub_a, (k_p - a0) + 1)
                A0 = (cells[a0] % nx, cells[a0] // nx)
                A_exit = (A0[0] + stub_a * tx, A0[1] + stub_a * ty)
                X1 = (A_exit[0] + ad * tx + d * nxv, A_exit[1] + ad * ty + d * nyv)
                prefix_segs = [(A0, A_exit), (A_exit, X1)]
                head_idx = a0
            else:
                kA, aA, _ = P[q - 1]
                if kA in (kq, REV[kq]):
                    self.why['bus shift: collinear neighbour'] += 1
                    return None
                A = (cells[aA] % nx, cells[aA] // nx)
                X1 = _line_meet(A, kA, S, kq, +1)
                if X1 is not None and 0 <= X1[0] < nx and 0 <= X1[1] < ny:
                    prefix_segs = [(A, X1)]
                    head_idx = aA
                else:
                    # Short/off-grid adjacent 45-degree chamfer: keep neighbor intact, ramp inside piece q
                    A0 = (cells[aq] % nx, cells[aq] // nx)
                    X1 = (A0[0] + ad * tx + d * nxv, A0[1] + ad * ty + d * nyv)
                    prefix_segs = [(A0, X1)]
                    head_idx = aq

            # Determine end anchor & X2 (clear any contiguous pinned pad cells at end)
            if q + 1 == len(P):
                b0 = bq
                stub_b = base_stub
                if pin is not None and li is not None:
                    k_p = b0
                    while k_p > aq and (li, cells[k_p]) in pin:
                        k_p -= 1
                    stub_b = max(stub_b, (b0 - k_p) + 1)
                B0 = (cells[b0] % nx, cells[b0] // nx)
                B_ent = (B0[0] - stub_b * tx, B0[1] - stub_b * ty)
                X2 = (B_ent[0] - ad * tx + d * nxv, B_ent[1] - ad * ty + d * nyv)
                suffix_segs = [(X2, B_ent), (B_ent, B0)]
                tail_idx = b0
            else:
                kB, _, bB = P[q + 1]
                if kB in (kq, REV[kq]):
                    self.why['bus shift: collinear neighbour'] += 1
                    return None
                B = (cells[bB] % nx, cells[bB] // nx)
                X2 = _line_meet(B, kB, S, kq, -1)
                if X2 is not None and 0 <= X2[0] < nx and 0 <= X2[1] < ny:
                    suffix_segs = [(X2, B)]
                    tail_idx = bB
                else:
                    # Short/off-grid adjacent 45-degree chamfer: keep neighbor intact, ramp inside piece q
                    B0 = (cells[bq] % nx, cells[bq] // nx)
                    X2 = (B0[0] - ad * tx + d * nxv, B0[1] - ad * ty + d * nyv)
                    suffix_segs = [(X2, B0)]
                    tail_idx = bq

            pts_chk = [p for seg_ in prefix_segs + [(X1, X2)] + suffix_segs for p in seg_]
            if any(not (0 <= px < nx and 0 <= py < ny) for (px, py) in pts_chk):
                self.why['bus shift: neighbour too short / off grid'] += 1
                return None
            along = (X2[0] - X1[0]) * tx + (X2[1] - X1[1]) * ty
            if along < min_trunk:
                self.why['bus shift: piece vanishes'] += 1
                return None
            seg = []
            for (p0, p1) in prefix_segs + [(X1, X2)] + suffix_segs:
                if p0 == p1:
                    continue
                ln = self.line(p0[0], p0[1], p1[0], p1[1])
                if ln is None:
                    return None
                seg += ln
            new = cells[:head_idx] + [cells[head_idx]] + seg + cells[tail_idx + 1:]
            if not self.contiguous(new):
                return None
            return new

        kA, aA, _ = P[q - 1]
        kB, _, bB = P[q + 1]
        if kA in (kq, REV[kq]) or kB in (kq, REV[kq]):
            self.why['bus shift: collinear neighbour'] += 1
            return None
        S = (cells[aq] % nx + d * nxv, cells[aq] // nx + d * nyv)
        A = (cells[aA] % nx, cells[aA] // nx)
        B = (cells[bB] % nx, cells[bB] // nx)
        X1 = _line_meet(A, kA, S, kq, +1)
        X2 = _line_meet(B, kB, S, kq, -1)
        exact_ok = (
            X1 is not None and X2 is not None
            and 0 <= X1[0] < nx and 0 <= X1[1] < ny
            and 0 <= X2[0] < nx and 0 <= X2[1] < ny
        )
        if exact_ok:
            along = (X2[0] - X1[0]) * DI[kq] + (X2[1] - X1[1]) * DJ[kq]
            if along >= 1:
                seg = []
                for (p0, p1) in ((A, X1), (X1, X2), (X2, B)):
                    ln = self.line(p0[0], p0[1], p1[0], p1[1])
                    if ln is None:
                        seg = None
                        break
                    seg += ln
                if seg is not None:
                    new = cells[:aA] + [cells[aA]] + seg + cells[bB + 1:]
                    if self.contiguous(new) and (pin is None or li is None or not any((li, c) in pin for c in set(cells) - set(new))):
                        return new
        # Fallback for short/off-grid adjacent 45-degree chamfer neighbors (or pad-attach pinned ends):
        # keep neighbors and any leading/trailing pinned pad cells intact and slide the free trunk interior
        # sideways using clean 45-degree trapezoid ramps.
        ad = abs(d)
        a_free, b_free = aq, bq
        if pin is not None and li is not None:
            while a_free < b_free and (li, cells[a_free]) in pin:
                a_free += 1
            while b_free > a_free and (li, cells[b_free]) in pin:
                b_free -= 1
        if kq in (0, 1, 2, 3):
            if b_free - a_free >= 2 * ad + 2:
                new = _trapezoid_shift(self, cells, a_free + ad, b_free - ad, kq, d)
                if new is not None:
                    return new
        else:
            if b_free - a_free >= ad + 2:
                new = _trapezoid_shift(self, cells, a_free, b_free, kq, d)
                if new is not None:
                    return new
        if not exact_ok:
            self.why['bus shift: neighbour too short / off grid'] += 1
        else:
            self.why['bus shift: piece vanishes'] += 1
        return None

    def members(self, nets, min_cells):
        """Bus candidates: [(layer li, dclass, [(net, path idx, run a, piece q, offset, s0, s1, state)])]."""
        M, N, nx = self.M, self.N, self.nx
        by = {}
        for net in nets:
            for pi, p in enumerate(self.R.routes[net]):
                for (s, a, b) in self.runs(p):
                    cells = [c % N for c in p[a:b + 1]]
                    for q, (k, i0, i1) in enumerate(pieces(cells, nx)):
                        if i1 - i0 < min_cells:
                            continue
                        x0, y0 = cells[i0] % nx, cells[i0] // nx
                        x1, y1 = cells[i1] % nx, cells[i1] // nx
                        nxv, nyv = self.NORMAL[k]
                        off = x0 * nxv + y0 * nyv
                        tx, ty = DI[k], DJ[k]
                        s0, s1 = sorted((x0 * tx + y0 * ty, x1 * tx + y1 * ty))
                        if k in (1, 3, 6, 7):        # canonical direction per class (sign of the along axis)
                            s0, s1 = -s1, -s0
                        by.setdefault((s // M.NV, self.DCLASS[k]), []).append((net, pi, a, q, off, s0, s1, s))
        return by


def _trapezoid_shift(C, cells, i0, i1, kq, d):
    """Shift a sub-span cells[i0..i1] along direction `kq` (orthogonal 0..3 or diagonal 4..7) sideways by `d`
    lattice normal units using 45-degree ramps, keeping cells[0] and cells[-1] unchanged.
    Returns new cell list or None."""
    if d == 0:
        return None
    nx, ny = C.nx, C.ny
    ad = abs(d)
    if kq in (0, 1, 2, 3):
        # Require enough room on both ends for the 45-degree ramp (length ad along kq)
        r0 = max(0, i0 - ad)
        r1 = min(len(cells) - 1, i1 + ad)
        if r1 - r0 < 2 * ad + 1:
            return None
        nxv, nyv = BusSpacer.SHIFTV[kq]
        tx, ty = DI[kq], DJ[kq]
        ax, ay = cells[r0] % nx, cells[r0] // nx
        bx, by = cells[r1] % nx, cells[r1] // nx
        p1 = (ax + ad * tx + d * nxv, ay + ad * ty + d * nyv)
        p2 = (bx - ad * tx + d * nxv, by - ad * ty + d * nyv)
        if not (0 <= p1[0] < nx and 0 <= p1[1] < ny and 0 <= p2[0] < nx and 0 <= p2[1] < ny):
            return None
        if (p2[0] - p1[0]) * tx + (p2[1] - p1[1]) * ty < 1:
            return None
    elif kq in (4, 5, 6, 7):
        # Diagonal trunk shifted by `d` lattice units along NORMAL[kq] using two 45-degree-turn orthogonal ramps
        r0 = max(0, i0)
        r1 = min(len(cells) - 1, i1)
        if r1 - r0 < ad + 1:
            return None
        nxv, nyv = BusSpacer.NORMAL[kq]
        ux = (DI[kq], 0)
        uy = (0, DJ[kq])
        sx = ux[0] * nxv
        ramp_in, ramp_out = (ux, uy) if (sx * d > 0) else (uy, ux)
        ax, ay = cells[r0] % nx, cells[r0] // nx
        bx, by = cells[r1] % nx, cells[r1] // nx
        p1 = (ax + ad * ramp_in[0], ay + ad * ramp_in[1])
        p2 = (bx - ad * ramp_out[0], by - ad * ramp_out[1])
        if not (0 <= p1[0] < nx and 0 <= p1[1] < ny and 0 <= p2[0] < nx and 0 <= p2[1] < ny):
            return None
        if (p2[0] - p1[0]) * DI[kq] <= 0 or (p2[1] - p1[1]) * DJ[kq] <= 0:
            return None
        if abs(p2[0] - p1[0]) != abs(p2[1] - p1[1]):
            return None
    else:
        return None
    seg = []
    for (u, v) in (((ax, ay), p1), (p1, p2), (p2, (bx, by))):
        ln = C.line(u[0], u[1], v[0], v[1])
        if ln is None:
            return None
        seg += ln
    new = cells[:r0] + [cells[r0]] + seg + cells[r1 + 1:]
    if not C.contiguous(new):
        return None
    return new


def widen_necks(router, nets, max_nudge_pitches=1.5):
    """Post-polish pass: restore necked-down (v == 1) runs to full nominal width (v == 0) in place or by nudging
    them sideways into open space with 45-degree transitions. Deterministic, conflict- and pour-guard-safe.
    Returns (runs_widened, cells_widened)."""
    R, M, N = router, router.m, router.N
    if M.NV < 2:
        return 0, 0
    C = BusSpacer(R)
    g = M.grid.g
    nx = M.grid.nx
    plane = M.nr * M.NV
    runs_widened = 0
    cells_widened = 0

    for net in nets:
        if R.frozen(net) or not R.routes[net]:
            continue
        # Quick check: does this net have any v == 1 states at all?
        has_neck = False
        for path in R.routes[net]:
            st = path // N
            if ((st < plane) & ((st % M.NV) == 1)).any():
                has_neck = True
                break
        if not has_neck:
            continue

        max_d = max(4, int(round(max_nudge_pitches * pitch_of(R, net) / g)))
        old_routes = [np.array(p, np.int64) for p in R.routes[net]]
        orig_sp = R.stamps.get(net)
        orig_sp = orig_sp.copy() if orig_sp is not None else None
        R._defer_gpu = True
        changed_net = False
        try:
            R.stamp(net, -1)
            new_routes = [p.tolist() for p in old_routes]
            for pi, p in enumerate(new_routes):
                if len(p) < 2:
                    continue
                # Split path into maximal same-layer spans (mixing v=0 and v=1 on the same layer li)
                i = 0
                out_p = []
                while i < len(p):
                    si = p[i] // N
                    if si >= plane:
                        out_p.append(p[i])
                        i += 1
                        continue
                    li = si // M.NV
                    j = i + 1
                    while j < len(p):
                        sj = p[j] // N
                        if sj >= plane or sj // M.NV != li:
                            break
                        j += 1
                    span = p[i:j]
                    n_neck = sum(1 for x in span if (x // N) % M.NV == 1)
                    if n_neck == 0:
                        out_p.extend(span)
                        i = j
                        continue
                    # Collapse duplicate cells at width transitions into a contiguous cell sequence
                    s_nom = li * M.NV
                    cells = [span[0] % N]
                    neck_idx = []
                    for k_idx, x in enumerate(span):
                        c_ = x % N
                        if c_ != cells[-1]:
                            cells.append(c_)
                        if (x // N) % M.NV == 1:
                            neck_idx.append(len(cells) - 1)
                    pin = C.pinned(net, [np.asarray(x, np.int64) for x in new_routes])
                    cand_cells = None
                    # 1. Try in-place full-width promotion
                    if C.legal(net, s_nom, cells):
                        cand_cells = cells
                    else:
                        # 2. Try nudging the necked-down piece(s) sideways into open space at full nominal width
                        pcs = pieces(cells, nx)
                        lo_n, hi_n = min(neck_idx), max(neck_idx)
                        hit_pcs = [q for q, (_, a0, b0) in enumerate(pcs) if b0 >= lo_n and a0 <= hi_n]
                        if len(hit_pcs) == 1:
                            q = hit_pcs[0]
                            kq, aq, bq = pcs[q]
                            # Expand local nudge window slightly around necked cells on piece q
                            w0 = max(aq, lo_n - 2)
                            w1 = min(bq, hi_n + 2)
                            for mag in range(1, max_d + 1):
                                for sg in (+1, -1):
                                    d = sg * mag
                                    trial = None
                                    if 1 <= q < len(pcs) - 1:
                                        trial = C.shift(cells, q, d)
                                    if trial is None and kq in (0, 1, 2, 3):
                                        trial = _trapezoid_shift(C, cells, w0, w1, kq, d)
                                    if trial is None or (trial[0], trial[-1]) != (cells[0], cells[-1]):
                                        continue
                                    if any((li, c) in pin for c in set(cells) - set(trial)):
                                        continue
                                    if C.legal(net, s_nom, trial):
                                        cand_cells = trial
                                        break
                                if cand_cells is not None:
                                    break
                    if cand_cells is not None:
                        cand_span = [s_nom * N + c for c in cand_cells]
                        # Verify conflict-free against other nets
                        trial_routes = [np.array(x, np.int64) for x in new_routes]
                        trial_routes[pi] = np.array(out_p + cand_span + p[j:], np.int64)
                        R.routes[net] = trial_routes
                        R.stamp(net, +1)
                        ok = not R.conflicts_near(net)
                        R.stamp(net, -1)
                        if ok:
                            out_p.extend(cand_span)
                            runs_widened += 1
                            cells_widened += n_neck
                            changed_net = True
                            i = j
                            continue
                    out_p.extend(span)
                    i = j
                new_routes[pi] = out_p
            R.routes[net] = [np.array(x, np.int64) for x in new_routes]
            R.stamp(net, +1)
            if changed_net and (R.conflicts_near(net) or not R.pour_ok()):
                R.stamp(net, -1)
                R.routes[net] = old_routes
                R.stamp(net, +1)
                changed_net = False
        finally:
            R._defer_gpu = False
        if changed_net and hasattr(R.core, 'on_stamp4'):
            if orig_sp is not None and len(orig_sp):
                R.core.on_stamp4(orig_sp, -1)
            final_sp = R.stamps.get(net)
            if final_sp is not None and len(final_sp):
                R.core.on_stamp4(final_sp, +1)
    return runs_widened, cells_widened


def _collect_declared_and_comp_buses(P, movable):
    """Return list of `(bus_name, net_id_set, target_gap_mm_or_None, min_members)` from explicit
    `problem['buses']` / `physics['buses']` plus auto-detected component-pair `(refA, refB)` bus groups."""
    movable_set = set(movable)
    out = []
    seen_sets = set()
    # 1. Explicit declared buses from problem / .physics.json (supports >= 2 members, e.g. I2C pairs & SPI buses)
    for bi, b in enumerate(getattr(P, 'buses', None) or ()):
        if not isinstance(b, dict):
            continue
        ids = set()
        for nm in (b.get('nets') or ()):
            info = P.net_by_name.get(nm)
            if info and info['id'] in movable_set:
                ids.add(info['id'])
        if len(ids) >= 2:
            key = frozenset(ids)
            if key not in seen_sets:
                seen_sets.add(key)
                tg = float(b['gap_mm']) if b.get('gap_mm') is not None else None
                out.append((str(b.get('name') or f'bus_{bi}'), ids, tg, 2))
    # 2. Component-pair auto-grouping: nets connecting the exact same set of >= 2 component refs (e.g. U1 <-> U2)
    net_refs = defaultdict(set)
    for pad in P.d.get('pads', ()):
        nid = pad.get('net', 0)
        ref = pad.get('ref', '')
        if nid in movable_set and ref:
            net_refs[nid].add(ref)
    by_pair = defaultdict(set)
    for nid, refs in net_refs.items():
        if len(refs) >= 2:
            by_pair[tuple(sorted(refs))].add(nid)
    for refs_sig in sorted(by_pair):
        ids = by_pair[refs_sig]
        if len(ids) < 3:
            continue
        key = frozenset(ids)
        if key not in seen_sets:
            seen_sets.add(key)
            out.append(('_'.join(refs_sig), ids, None, 3))
    return out


def space_buses(router, nets, overlap_mm=2.0, gap_mm=3.0, min_piece_mm=1.0, max_buses=400):
    """Even pitch in declared buses, component-pair buses, and parallel corridors; returns (buses spaced, members moved)."""
    import math
    C = BusSpacer(router)
    R, M, N = router, router.m, router.N
    g = M.grid.g
    P = M.prob
    movable = [n for n in nets if not R.frozen(n) and R.routes[n] and n not in M.plane_site]
    known_buses = _collect_declared_and_comp_buses(P, movable)
    done = set()
    spaced = moved = 0

    def _chain_items(items, unit, ov_min, gap_max, min_len):
        groups, cur = [], []
        for it in items:
            if cur:
                prev = cur[-1]
                wa = P.nets[prev[0]]['track_width']
                wb = P.nets[it[0]]['track_width']
                gap = (it[4] - prev[4]) * unit - (wa + wb) / 2
                ov = (min(prev[6], it[6]) - max(prev[5], it[5])) * unit
                if it[0] != prev[0] and gap <= gap_max and ov >= ov_min:
                    cur.append(it)
                    continue
                if len(cur) >= min_len:
                    groups.append(cur)
                cur = []
            cur = [it]
        if len(cur) >= min_len:
            groups.append(cur)
        return groups

    min_cells_base = int(round(min_piece_mm / g))
    min_cells_bus = int(round(min(min_piece_mm, 0.6) / g)) if known_buses else min_cells_base
    for _ in range(max_buses):
        by = C.members(movable, min_cells_bus)
        target = None
        # Pass 1: Explicit declared buses & component-pair buses (tolerant of unrelated nets between bus members)
        if known_buses:
            ov_bus = min(overlap_mm, 1.0)
            gap_bus = max(gap_mm, 4.5)
            for bname, b_ids, tg_mm, min_len in known_buses:
                for (li, dc), items in sorted(by.items()):
                    sub = [it for it in items if it[0] in b_ids]
                    if len(sub) < min_len:
                        continue
                    # Keep the longest piece per net on this (li, dc) so multi-segment nets stay unique
                    best_by_net = {}
                    for it in sub:
                        cur_b = best_by_net.get(it[0])
                        if cur_b is None or (it[6] - it[5]) > (cur_b[6] - cur_b[5]):
                            best_by_net[it[0]] = it
                    sub = sorted(best_by_net.values(), key=lambda it: (it[4], it[0]))
                    if len(sub) < min_len:
                        continue
                    unit = g * (math.sqrt(0.5) if dc in (1, 3) else 1.0)
                    for grp in _chain_items(sub, unit, ov_bus, gap_bus, min_len):
                        key = ('bus', bname, li, dc, tuple(sorted((it[0], it[4]) for it in grp)))
                        if key not in done:
                            target = (li, dc, unit, grp, key, tg_mm)
                            break
                    if target:
                        break
                if target:
                    break
        # Pass 2: General adjacent parallel-corridor scan (any 3+ consecutive overlapping nets)
        if target is None:
            for (li, dc), items in sorted(by.items()):
                unit = g * (math.sqrt(0.5) if dc in (1, 3) else 1.0)     # distance per lattice unit (lateral & along)
                filt = [it for it in items if (it[6] - it[5]) * unit >= min_piece_mm - 1e-6] if min_cells_bus < min_cells_base else list(items)
                filt.sort(key=lambda it: (it[4], it[0]))
                for grp in _chain_items(filt, unit, overlap_mm, gap_mm, 3):
                    key = (li, dc, tuple(sorted((it[0], it[4]) for it in grp)))
                    if key not in done:
                        target = (li, dc, unit, grp, key, None)
                        break
                if target:
                    break
        if target is None:
            break
        li, dc, unit, grp, key, tg_mm = target
        done.add(key)
        C.why['bus groups'] += 1
        nets_g = [it[0] for it in grp]
        if len(set(nets_g)) < len(nets_g):
            continue
        need = []
        for a, b in zip(grp, grp[1:]):
            na, nb = P.nets[a[0]], P.nets[b[0]]
            need.append((na['track_width'] + nb['track_width']) / 2 + float(P.cmat[na['cclass'], nb['cclass']]))
        from .model import MARGIN
        # evenness is judged on the edge gaps (25 Oct, hand routing: tracks of different widths sit at different
        # centre pitches); offsets are in lattice units of `unit` mm
        ws = [P.nets[it[0]]['track_width'] for it in grp]
        half = [(ws[i] + ws[i + 1]) / 2 for i in range(len(grp) - 1)]
        gmin = max(nd - hw for nd, hw in zip(need, half)) + MARGIN          # smallest legal uniform edge gap (mm)
        offs = [it[4] for it in grp]

        def gaps_of(o):
            return [(o[i + 1] - o[i]) * unit - half[i] for i in range(len(o) - 1)]

        def place(o0, gap, start, sign):
            """Offsets from member `start` at o0 outwards (sign +1 up the list, -1 down) at edge gap `gap`."""
            out_ = {start: o0}
            i = start
            while 0 <= i + sign < len(grp):
                j = i + sign
                hw = half[min(i, j)]
                out_[j] = out_[i] + sign * int(round((hw + gap) / unit))
                i = j
            return out_
        g0 = gaps_of(offs)
        gc = math.ceil(gmin / unit - 1e-6) * unit
        is_pair_bus = (len(grp) == 2)
        if is_pair_bus:
            g_want = max(gc, tg_mm if tg_mm is not None else min(0.40, 2.0 * gc))
            spread0 = abs(g0[0] - g_want)
            if spread0 <= 0.051:
                continue
        else:
            g_want = gc
            spread0 = max(g0) - min(g0)
            if spread0 <= 0.051:
                continue
        old = {n: [np.array(p, np.int64) for p in R.routes[n]] for n in nets_g}
        # Precompute per-member run metadata & filter unshiftable pad-exit stubs ONCE per group (instead of per anchor)
        min_trunk_c = max(4, int(round(0.5 / g)))
        mem_meta = []
        any_shiftable = False
        for i in range(len(grp)):
            net, pi, a, q, _, _, _, s = grp[i]
            p_list = old[net][pi].tolist()
            runs_i = C.runs(p_list)
            run = next(((s_, a_, b_) for (s_, a_, b_) in runs_i if a_ == a), None)
            if run is None:
                mem_meta.append(None)
                continue
            _, a_, b_ = run
            cells_i = [c % N for c in p_list[a_:b_ + 1]]
            P_i = pieces(cells_i, C.nx)
            if q >= len(P_i):
                mem_meta.append(None)
                continue
            kq, aq, bq = P_i[q]
            shiftable = True
            if q == 0 or q + 1 == len(P_i):
                if (bq - aq) < min_trunk_c + 4:
                    shiftable = False
            else:
                kA = P_i[q - 1][0]
                kB = P_i[q + 1][0]
                if kA in (kq, REV[kq]) or kB in (kq, REV[kq]):
                    shiftable = False
            pin_i = C.pinned(net, old[net]) if shiftable else None
            if shiftable:
                lo_chk, hi_chk = aq + 1, bq
                while lo_chk < hi_chk and (li, cells_i[lo_chk]) in pin_i:
                    lo_chk += 1
                while hi_chk > lo_chk and (li, cells_i[hi_chk - 1]) in pin_i:
                    hi_chk -= 1
                if hi_chk - lo_chk < 4 or any((li, cells_i[t]) in pin_i for t in range(lo_chk, hi_chk)):
                    shiftable = False
            if shiftable:
                any_shiftable = True
            mem_meta.append((net, pi, a_, b_, p_list, cells_i, pin_i, shiftable, s))
        if not any_shiftable:
            continue
        best = None
        targets = []
        # (a) preferred: outer members stay anchored, inner members spread evenly across the full channel
        if len(grp) >= 3 and any(m is not None and m[7] for m in mem_meta[1:-1]):
            span = (offs[-1] - offs[0]) * unit - sum(half)
            ge = span / (len(grp) - 1)
            if ge >= gmin - 1e-9:
                t_ = [offs[0]]
                acc = offs[0] * unit
                for i in range(len(grp) - 1):
                    acc += half[i] + ge
                    t_.append(int(round(acc / unit)))
                t_[-1] = offs[-1]
                targets.append((0, 0, t_))
        # (b) fallback: compact/set to target gap (`g_want` for 2-wire declared bus, `gc` for 3+ wire bus)
        for anchor in range(len(grp)):
            if not any(m is not None and m[7] for idx_m, m in enumerate(mem_meta) if idx_m != anchor):
                continue
            t_ = place(offs[anchor], g_want, anchor, +1)
            t_.update(place(offs[anchor], g_want, anchor, -1))
            targets.append((1, anchor, [t_[i] for i in range(len(grp))]))
        for mode, anchor, tgt in targets:
            ok_moves = 0
            # members closest to the anchor first when compressing, farthest first when spreading
            order = sorted(range(len(grp)), key=lambda i: (abs(i - anchor) * (1 if abs(tgt[i] - offs[anchor]) <
                                                                            abs(offs[i] - offs[anchor]) else -1), i))
            for i in order:
                d = tgt[i] - offs[i]
                if d == 0 or (mode == 1 and i == anchor) or (mode == 0 and i in (0, len(grp) - 1)):
                    continue
                mm = mem_meta[i]
                if mm is None or not mm[7]:
                    continue
                net, pi, a_, b_, p, cells, pin, _, s = mm
                q = grp[i][3]
                new = None
                sg = 1 if d > 0 else -1
                for dd in (d, d - sg, d + sg):       # diagonal pieces: corners land on the grid for every other step
                    if dd == 0:
                        continue
                    new = C.shift(cells, q, dd, pin=pin, li=li)
                    if new is not None and (new[0], new[-1]) == (cells[0], cells[-1]):
                        d = dd
                        break
                    new = None
                if new is None:
                    C.why['bus shift impossible'] += 1
                    continue
                if any((li, c) in pin for c in set(cells) - set(new)):
                    C.why['bus pinned'] += 1
                    continue
                R.stamp(net, -1)
                if not C.legal(net, s, new):
                    R.stamp(net, +1)
                    C.why['bus illegal'] += 1
                    continue
                trial = list(R.routes[net])
                trial[pi] = np.array(p[:a_] + [s * N + c for c in new] + p[b_ + 1:], np.int64)
                keep = R.routes[net]
                R.routes[net] = trial
                R.stamp(net, +1)
                if R.conflicts_near(net):
                    R.stamp(net, -1)
                    R.routes[net] = keep
                    R.stamp(net, +1)
                    C.why['bus conflict'] += 1
                    continue
                C.why['bus moved'] += 1
                offs_i = offs[i] + d
                ok_moves += 1
                grp = grp[:i] + [(net, pi, a, q, offs_i) + grp[i][5:]] + grp[i + 1:]
            new_offs = [it[4] for it in grp]
            gaps = gaps_of(new_offs)
            spread = abs(gaps[0] - g_want) if is_pair_bus else (max(gaps) - min(gaps))
            if ok_moves and R.pour_ok() and min(gaps) > 0:
                # Prefer evenness first (within 0.05 mm bucket), then wider spacing (-min(gaps)), then spread mode
                score = (round(spread, 2), mode, -round(min(gaps), 3), anchor)
                if best is None or score < best[0]:
                    best = (score, spread, {n: [np.array(x, np.int64) for x in R.routes[n]] for n in nets_g}, ok_moves)
            if ok_moves:
                for n in nets_g:                    # back to the start for the next anchor
                    R.stamp(n, -1)
                    R.routes[n] = [np.array(x, np.int64) for x in old[n]]
                    R.stamp(n, +1)
            grp = target[3]
        if best is not None and best[1] < spread0 - 0.05:
            for n in nets_g:
                R.stamp(n, -1)
                R.routes[n] = best[2][n]
                R.stamp(n, +1)
            if any(R.conflicts_near(n) for n in nets_g) or not R.pour_ok():
                for n in nets_g:
                    R.stamp(n, -1)
                    R.routes[n] = [np.array(x, np.int64) for x in old[n]]
                    R.stamp(n, +1)
                continue
            spaced += 1
            moved += best[3]
    router.log(f'bus spacing: {dict(C.why)}')
    return spaced, moved


def center_smd_jumpers(router, nets):
    """Post-polish pass: center short direct orthogonal jumpers between two adjacent same-net SMD pads onto the
    vertical/horizontal midpoint of the two pads' overlapping span (reverted per edit on any conflict or pour split)."""
    from . import geom
    C = Cleaner(router)
    R, M, G, N, nx = router, router.m, router.m.grid, router.N, router.m.grid.nx
    P = M.prob
    plane = M.nr * M.NV
    centered = 0
    for net in nets:
        if R.frozen(net) or not R.routes[net]:
            continue
        pth_refs = {(pd['ref'] + '.' + pd['num']) for pd in P.d['pads']
                    if pd['net'] == net and (pd.get('plated') or pd.get('kind') == 'pth')}
        pads_by_li = {}
        cell_to_pad = {}
        for isl in M.net_islands[net]:
            for idx in isl['items']:
                it = M.items[idx]
                if it['kind'] != 'pad' or it['layer'] not in M.rl:
                    continue
                if it.get('ref', '') in pth_refs:
                    continue
                li = M.rl.index(it['layer'])
                x0, y0, x1, y1 = geom.bbox(it['pts'], it['r'])
                cx, cy = it['pos'] if it.get('pos') else ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
                ic, jc = G.ij(cx, cy)
                i0, j0, i1, j1 = G.window(x0, y0, x1, y1)
                X, Y = G.coords(i0, j0, i1, j1)
                jj, ii = np.nonzero(geom.prim_dist(X, Y, it['pts'], it['r']) <= 0.0)
                pcells = {int(b + j0) * nx + int(a + i0) for a, b in zip(ii, jj)}
                if not pcells:
                    continue
                rec = dict(id=idx, li=li, bbox=(x0, y0, x1, y1), ic=ic, jc=jc, cells=pcells)
                pads_by_li.setdefault(li, []).append(rec)
                for c in pcells:
                    cell_to_pad[(li, c)] = rec
        if not any(len(v) >= 2 for v in pads_by_li.values()):
            continue
        for pi in range(len(R.routes[net])):
            p = np.asarray(R.routes[net][pi], np.int64).tolist()
            if len(p) < 2:
                continue
            runs = C.runs(p)
            if len(runs) != 1 or runs[0][1] != 0 or runs[0][2] != len(p) - 1:
                continue
            s = runs[0][0]
            if s >= plane:
                continue
            li = s // M.NV
            cells = [c % N for c in p]
            P_pcs = pieces(cells, nx)
            if len(P_pcs) != 1:
                continue
            k, _, _ = P_pcs[0]
            if k not in (0, 1, 2, 3):
                continue
            Pa = cell_to_pad.get((li, cells[0]))
            Pb = cell_to_pad.get((li, cells[-1]))
            if Pa is None or Pb is None or Pa['id'] == Pb['id']:
                continue
            # Ensure no other path branches off an interior non-pad cell of this jumper
            other_cells = set()
            for pj, op in enumerate(R.routes[net]):
                if pj == pi:
                    continue
                oa = np.asarray(op, np.int64)
                os_ = oa // N
                sel = (os_ < plane) & ((os_ // M.NV) == li)
                other_cells.update((oa[sel] % N).tolist())
            shared = set(cells) & other_cells
            if any(c not in Pa['cells'] and c not in Pb['cells'] for c in shared):
                continue
            if k in (0, 1):                                   # horizontal jumper
                y_lo = max(Pa['bbox'][1], Pb['bbox'][1])
                y_hi = min(Pa['bbox'][3], Pb['bbox'][3])
                if y_hi - y_lo < 0.05:
                    continue
                jc_mid = G.ij(0.5 * (Pa['bbox'][0] + Pb['bbox'][2]), 0.5 * (y_lo + y_hi))[1]
                if cells[0] // nx == jc_mid:
                    continue
                a_cols = sorted(c % nx for c in Pa['cells'] if c // nx == jc_mid)
                b_cols = sorted(c % nx for c in Pb['cells'] if c // nx == jc_mid)
                if not a_cols or not b_cols:
                    continue
                ia = Pa['ic'] if Pa['ic'] in a_cols else a_cols[len(a_cols) // 2]
                ib = Pb['ic'] if Pb['ic'] in b_cols else b_cols[len(b_cols) // 2]
                if ia == ib:
                    continue
                step = 1 if ib > ia else -1
                new_cells = [jc_mid * nx + i for i in range(ia, ib + step, step)]
            else:                                             # vertical jumper
                x_lo = max(Pa['bbox'][0], Pb['bbox'][0])
                x_hi = min(Pa['bbox'][2], Pb['bbox'][2])
                if x_hi - x_lo < 0.05:
                    continue
                ic_mid = G.ij(0.5 * (x_lo + x_hi), 0.5 * (Pa['bbox'][1] + Pb['bbox'][3]))[0]
                if cells[0] % nx == ic_mid:
                    continue
                a_rows = sorted(c // nx for c in Pa['cells'] if c % nx == ic_mid)
                b_rows = sorted(c // nx for c in Pb['cells'] if c % nx == ic_mid)
                if not a_rows or not b_rows:
                    continue
                ja = Pa['jc'] if Pa['jc'] in a_rows else a_rows[len(a_rows) // 2]
                jb = Pb['jc'] if Pb['jc'] in b_rows else b_rows[len(b_rows) // 2]
                if ja == jb:
                    continue
                step = 1 if jb > ja else -1
                new_cells = [j * nx + ic_mid for j in range(ja, jb + step, step)]
            # Do not accidentally touch a third same-net pad along the centered segment
            if any((cell_to_pad.get((li, c)) is not None and
                    cell_to_pad[(li, c)]['id'] not in (Pa['id'], Pb['id'])) for c in new_cells):
                continue
            old_routes = list(R.routes[net])
            R.stamp(net, -1)
            if not C.legal(net, s, new_cells):
                R.stamp(net, +1)
                continue
            new_routes = list(old_routes)
            new_routes[pi] = np.array([s * N + c for c in new_cells], np.int64)
            R.routes[net] = new_routes
            R.stamp(net, +1)
            if R.conflicts_near(net) or not R.pour_ok():
                R.stamp(net, -1)
                R.routes[net] = old_routes
                R.stamp(net, +1)
                continue
            centered += 1
    return centered


# ---------------------------------------------------------------------------------------------- via reduction
def _net_vias_and_len(router, net):
    segs, vs = router.net_geometry(net)
    length = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in segs)
    return len(vs), length


def _min_vias_needed(router, net):
    """Lower bound on required vias for a single-ended net (0 if all islands share a routable layer, else 1)."""
    M = router.m
    if net in M.planes:
        return 1
    isl = M.net_islands.get(net, [])
    if len(isl) <= 1:
        return 0
    rl_set = set(M.rl)
    common = set(rl_set)
    for s in isl:
        lays = {M.items[i]['layer'] for i in s['items'] if M.items[i]['layer'] in rl_set}
        if not lays:
            return 1
        common &= lays
    return 0 if common else 1


def reduce_vias(router, nets, max_detour_per_via=3.5, max_partners=3, max_total_detour=10.0,
                max_searches=60, max_islands=4, max_stale_nets=6, max_pair_misses=6):
    """Deterministic post-polish multi-net via-elimination pass.

    For each non-plane, non-frozen signal net (<= `max_islands` islands) with excess vias:
      1. Try an aggressive single-net re-route with elevated via cost and moderate ROI.
      2. If excess vias remain, try pairwise cooperative layer-swap / re-routing with overlapping neighbor nets
         (unstamping both nets and routing the via-bearing net first, then its neighbor).
    Accepts only strictly lower total via count with 0 conflicts, complete connectivity, intact pours, and bounded
    wirelength growth (preventing board-wrapping detours). Uses deterministic search and yield budgets
    (`max_searches`, `max_stale_nets`, `max_pair_misses`) so runtime stays bounded without breaking determinism.
    Returns (vias_removed, pairs_improved).
    """
    from .core import CpuCore
    from .router import PolishCore

    M = router.m
    if M.nr < 2:
        return 0, 0
    if not hasattr(router, '_pcpu'):
        router._pcpu = CpuCore(getattr(router.core, 'threads', 1))

    elig = [n for n in nets if not router.frozen(n) and n not in M.planes and router.routes.get(n)
            and len(M.attach.get(n, ())) <= max_islands]
    if not elig:
        return 0, 0

    base_core = router.core
    old_vc = router.p.polish_via_cost
    old_margin = router.p.polish_margin
    router.core = PolishCore(base_core, router._pcpu)
    router.polishing = True
    router.p.polish_via_cost = max(25.0, 3.0 * router.pol_via_cost())
    router.p.polish_margin = max(old_margin, 2.5)

    vias_removed = 0
    pairs_improved = 0
    stale_nets = 0
    pair_misses = 0
    s0 = router.stats.get('searches', 0)

    def _used():
        return router.stats.get('searches', 0) - s0

    try:
        # Sort candidates deterministically: most excess vias first
        cands = []
        for n in elig:
            vn, _ = _net_vias_and_len(router, n)
            if vn > _min_vias_needed(router, n):
                cands.append((vn, n))
        cands.sort(key=lambda x: (-x[0], x[1]))

        for _, a in cands:
            if getattr(router, 'stopped', False) or _used() >= max_searches:
                break
            if max_stale_nets > 0 and stale_nets >= max_stale_nets:
                break
            va, la = _net_vias_and_len(router, a)
            if va <= _min_vias_needed(router, a):
                continue
            net_improved = False
            # Step 1: Single-net high-via-cost squeeze
            old_ra, old_ua = list(router.routes[a]), router.unrouted.get(a)
            cells_a = [r % router.N for r in old_ra if len(r)]
            router._polish_old[a] = np.concatenate(cells_a) if cells_a else np.zeros(0, np.int64)
            router.route_batch([a], 0.0)
            va1, la1 = _net_vias_and_len(router, a)
            dv1 = va - va1
            detour_cap = min(max_detour_per_via * dv1, max_total_detour, max(6.0, 0.18 * la)) if dv1 > 0 else 0.0
            if (not router.conflicts_near(a) and router.unrouted.get(a) == old_ua and router.pour_ok()
                    and dv1 > 0 and (la1 - la) <= detour_cap):
                vias_removed += (va - va1)
                va, la = va1, la1
                net_improved = True
                stale_nets = 0
                if va <= _min_vias_needed(router, a):
                    continue
            else:
                router.stamp(a, -1)
                router.routes[a] = old_ra
                router._set_unrouted(a, old_ua or [])
                router.stamp(a, +1)

            # Step 2: Pairwise cooperative re-route with overlapping neighbor nets
            if (getattr(router, 'stopped', False) or _used() + 2 > max_searches
                    or (max_pair_misses > 0 and pair_misses >= max_pair_misses)):
                if not net_improved:
                    stale_nets += 1
                continue
            ba = router._stamp_bbox.get(a)
            if ba is None:
                if not net_improved:
                    stale_nets += 1
                continue
            partners = []
            for b in elig:
                if b == a:
                    continue
                bb = router._stamp_bbox.get(b)
                if bb is None:
                    continue
                # Bounding-box overlap test (j0, j1, i0, i1)
                if ba[1] < bb[0] or bb[1] < ba[0] or ba[3] < bb[2] or bb[3] < ba[2]:
                    continue
                oj = min(ba[1], bb[1]) - max(ba[0], bb[0]) + 1
                oi = min(ba[3], bb[3]) - max(ba[2], bb[2]) + 1
                partners.append((oj * oi, b))
            partners.sort(key=lambda x: (-x[0], x[1]))

            for _, b in partners[:max_partners]:
                if (getattr(router, 'stopped', False) or _used() + 2 > max_searches
                        or (max_pair_misses > 0 and pair_misses >= max_pair_misses)):
                    break
                va, la = _net_vias_and_len(router, a)
                if va <= _min_vias_needed(router, a):
                    break
                vb, lb = _net_vias_and_len(router, b)
                old_ra, old_ua = list(router.routes[a]), router.unrouted.get(a)
                old_rb, old_ub = list(router.routes[b]), router.unrouted.get(b)
                ca = [r % router.N for r in old_ra if len(r)]
                cb = [r % router.N for r in old_rb if len(r)]
                router._polish_old[a] = np.concatenate(ca) if ca else np.zeros(0, np.int64)
                router._polish_old[b] = np.concatenate(cb) if cb else np.zeros(0, np.int64)

                # Unstamp both nets, route `a` first with high via cost, then route `b` around `a`
                router.stamp(a, -1)
                router.stamp(b, -1)
                router.routes[a] = []
                router.routes[b] = []
                router.route_batch([a], 0.0)
                va2, la2 = _net_vias_and_len(router, a)
                # Fast-reject before routing partner `b` if `a` itself didn't lose any vias
                if va2 >= va:
                    router.stamp(a, -1)
                    router.routes[a] = old_ra
                    router.routes[b] = old_rb
                    router._set_unrouted(a, old_ua or [])
                    router._set_unrouted(b, old_ub or [])
                    router.stamp(a, +1)
                    router.stamp(b, +1)
                    pair_misses += 1
                    continue
                router.route_batch([b], 0.0)

                vb2, lb2 = _net_vias_and_len(router, b)
                dv = (va + vb) - (va2 + vb2)
                dl = (la2 + lb2) - (la + lb)
                pair_cap = min(max_detour_per_via * dv, max_total_detour, max(6.0, 0.18 * (la + lb))) if dv > 0 else 0.0
                ok = (
                    dv > 0
                    and dl <= pair_cap
                    and router.unrouted.get(a) == old_ua
                    and router.unrouted.get(b) == old_ub
                    and not router.conflicts_near(a)
                    and not router.conflicts_near(b)
                    and router.pour_ok()
                )
                if ok:
                    vias_removed += dv
                    pairs_improved += 1
                    net_improved = True
                    stale_nets = 0
                    pair_misses = 0
                else:
                    router.stamp(a, -1)
                    router.stamp(b, -1)
                    router.routes[a] = old_ra
                    router.routes[b] = old_rb
                    router._set_unrouted(a, old_ua or [])
                    router._set_unrouted(b, old_ub or [])
                    router.stamp(a, +1)
                    router.stamp(b, +1)
                    pair_misses += 1
            if not net_improved:
                stale_nets += 1
    finally:
        router.p.polish_via_cost = old_vc
        router.p.polish_margin = old_margin
        router.polishing = False
        router.core = base_core
    return vias_removed, pairs_improved


# ---------------------------------------------------------------------------------------------- arc corner fillets
def _arc_geometry(P, u1x, u1y, u2x, u2y, interior, r_eff):
    """Return (T1, M_pt, T2, cx, cy, sweep, a1) for a circular fillet of radius `r_eff` at corner `P`."""
    turn = math.pi - interior
    tan_half = math.tan(turn * 0.5)
    pb = r_eff * tan_half
    T1 = [round(P[0] + pb * u1x, 6), round(P[1] + pb * u1y, 6)]
    T2 = [round(P[0] + pb * u2x, 6), round(P[1] + pb * u2y, 6)]
    bx, by = u1x + u2x, u1y + u2y
    bl = math.hypot(bx, by)
    if bl < 1e-9:
        return None
    bx, by = bx / bl, by / bl
    dist_pc = r_eff / math.sin(interior * 0.5)
    cx, cy = P[0] + dist_pc * bx, P[1] + dist_pc * by
    M_pt = [round(cx - r_eff * bx, 6), round(cy - r_eff * by, 6)]
    a1 = math.atan2(T1[1] - cy, T1[0] - cx)
    a2 = math.atan2(T2[1] - cy, T2[0] - cx)
    am = math.atan2(M_pt[1] - cy, M_pt[0] - cx)
    sweep = (a2 - a1) % (2.0 * math.pi)
    if not (((am - a1) % (2.0 * math.pi)) < sweep):
        sweep -= 2.0 * math.pi
    return T1, M_pt, T2, cx, cy, sweep, a1


def _sample_arc(cx, cy, r_eff, a1, sweep, step_mm=0.04):
    nseg = max(4, int(math.ceil(abs(sweep) * r_eff / max(step_mm, 0.015))))
    return [[cx + r_eff * math.cos(a1 + sweep * k / nseg),
             cy + r_eff * math.sin(a1 + sweep * k / nseg)] for k in range(nseg + 1)]


def fillet_diff_pairs_standalone(sol, diff_pairs, fillet_mm, pinned=None, check_fn=None):
    """Replace matched parallel bends on differential pairs in `sol['tracks']` with concentric tangent arcs.

    For every paired corner `(P_in, P_out)` of pitch `S` along a differential pair, chooses concentric radii
    `R_out = R_in + S` sharing the exact same circle center `C` so edge-to-edge pair spacing stays constant
    through every curve. Mutates `sol['tracks']` in place and returns `(pairs_filleted, handled_vertices)`
    where `handled_vertices` is a set of `(net_name, layer, (x, y))` keys already converted to arcs.

    Optional `check_fn(p_name, n_name, layer, p_pts, n_pts, wp, wn, idxs_ignored) -> bool` validates
    exact obstacle clearance before committing each concentric pair of arcs.
    """
    if fillet_mm <= 0.0 or not sol.get('tracks') or not diff_pairs:
        return 0, set()
    pinned = pinned or defaultdict(set)
    tracks = [dict(t) for t in sol['tracks']]
    groups = defaultdict(list)
    for idx, t in enumerate(tracks):
        if not t.get('arc'):
            groups[(t['net_name'], t['layer'])].append(idx)

    # Precompute original segment lengths so adjacent corners on a short segment never overlap
    orig_len = {i: math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1])
                for i, t in enumerate(tracks) if not t.get('arc')}

    def _build_corners(nname, layer):
        idxs = groups.get((nname, layer), ())
        if len(idxs) < 2:
            return []
        pin_set = pinned.get((nname, layer), set())
        adj = defaultdict(list)
        for ti in idxs:
            t = tracks[ti]
            adj[(round(t['a'][0], 6), round(t['a'][1], 6))].append((ti, 0))
            adj[(round(t['b'][0], 6), round(t['b'][1], 6))].append((ti, 1))
        corners = []
        for pt in sorted(adj):
            if pt in pin_set or len(adj[pt]) != 2:
                continue
            (ti1, end1), (ti2, end2) = adj[pt]
            if ti1 == ti2:
                continue
            t1, t2 = tracks[ti1], tracks[ti2]
            if abs(t1['width'] - t2['width']) > 1e-6:
                continue
            A = t1['b'] if end1 == 0 else t1['a']
            B = t2['b'] if end2 == 0 else t2['a']
            v1x, v1y = A[0] - pt[0], A[1] - pt[1]
            v2x, v2y = B[0] - pt[0], B[1] - pt[1]
            L1, L2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if L1 < 0.05 or L2 < 0.05:
                continue
            u1x, u1y = v1x / L1, v1y / L1
            u2x, u2y = v2x / L2, v2y / L2
            dot = max(-1.0, min(1.0, u1x * u2x + u1y * u2y))
            interior = math.acos(dot)
            turn = math.pi - interior
            if turn < math.radians(15.0) or turn > math.radians(165.0):
                continue
            bx, by = u1x + u2x, u1y + u2y
            bl = math.hypot(bx, by)
            if bl < 1e-9:
                continue
            corners.append(dict(
                pt=pt, ti1=ti1, end1=end1, ti2=ti2, end2=end2,
                u1=(u1x, u1y), u2=(u2x, u2y), b=(bx / bl, by / bl),
                interior=interior, turn=turn, w=t1['width'],
            ))
        return corners

    def _find_beveled_90_corners(nname, layer, max_bevel=0.42):
        """Find short 45-deg bevel segments (`L <= max_bevel`) bridging two orthogonal segments (~90 deg turn).

        Returns virtual sharp 90-deg intersection vertices `(V, ti1, end1, ti2, end2, tb, ...)` so a chamfered
        trombone bend can be replaced cleanly by a single smooth 90-deg circular arc!
        """
        idxs = groups.get((nname, layer), ())
        if len(idxs) < 3:
            return []
        pin_set = pinned.get((nname, layer), set())
        adj = defaultdict(list)
        for ti in idxs:
            t = tracks[ti]
            adj[(round(t['a'][0], 6), round(t['a'][1], 6))].append((ti, 0))
            adj[(round(t['b'][0], 6), round(t['b'][1], 6))].append((ti, 1))
        out = []
        for tb in idxs:
            if orig_len.get(tb, 0.0) > max_bevel or orig_len.get(tb, 0.0) < 1e-4:
                continue
            t_b = tracks[tb]
            ka = (round(t_b['a'][0], 6), round(t_b['a'][1], 6))
            kb = (round(t_b['b'][0], 6), round(t_b['b'][1], 6))
            if ka in pin_set or kb in pin_set or len(adj[ka]) != 2 or len(adj[kb]) != 2:
                continue
            nb_a = [x for x in adj[ka] if x[0] != tb]
            nb_b = [x for x in adj[kb] if x[0] != tb]
            if len(nb_a) != 1 or len(nb_b) != 1:
                continue
            (ti1, end1), (ti2, end2) = nb_a[0], nb_b[0]
            if ti1 == ti2 or orig_len.get(ti1, 0.0) <= max_bevel * 0.6 or orig_len.get(ti2, 0.0) <= max_bevel * 0.6:
                continue
            t1, t2 = tracks[ti1], tracks[ti2]
            if abs(t1['width'] - t2['width']) > 1e-6 or abs(t1['width'] - t_b['width']) > 1e-6:
                continue
            # Outgoing unit vectors AWAY from the corner along t1 and t2
            A = t1['b'] if end1 == 0 else t1['a']
            B = t2['b'] if end2 == 0 else t2['a']
            L1 = math.hypot(A[0] - ka[0], A[1] - ka[1])
            L2 = math.hypot(B[0] - kb[0], B[1] - kb[1])
            if L1 < 0.08 or L2 < 0.08:
                continue
            u1x, u1y = (A[0] - ka[0]) / L1, (A[1] - ka[1]) / L1
            u2x, u2y = (B[0] - kb[0]) / L2, (B[1] - kb[1]) / L2
            # Check ~90 deg turn between t1 and t2 (|u1 . u2| < 0.05)
            if abs(u1x * u2x + u1y * u2y) > 0.05:
                continue
            # Intersect line (ka - s1 * u1) with line (kb - s2 * u2): s1*(-u1) + s2*(u2) = kb - ka
            det = (-u1x) * u2y - (-u1y) * u2x
            if abs(det) < 0.5:
                continue
            dx, dy = kb[0] - ka[0], kb[1] - ka[1]
            s1 = (dx * u2y - dy * u2x) / det
            s2 = ((-u1x) * dy - (-u1y) * dx) / det
            if s1 <= 0.0 or s2 <= 0.0 or s1 > max_bevel or s2 > max_bevel:
                continue
            vx, vy = round(ka[0] - s1 * u1x, 6), round(ka[1] - s1 * u1y, 6)
            bx, by = u1x + u2x, u1y + u2y
            bl = math.hypot(bx, by)
            if bl < 1e-9:
                continue
            out.append(dict(
                pt=(vx, vy), ka=ka, kb=kb, tb=tb, ti1=ti1, end1=end1, ti2=ti2, end2=end2,
                s1=s1, s2=s2, u1=(u1x, u1y), u2=(u2x, u2y), b=(bx / bl, by / bl),
                interior=0.5 * math.pi, turn=0.5 * math.pi, w=t1['width'],
            ))
        return out

    new_arcs = []
    handled = set()
    removed_bevels = set()
    pairs_filleted = 0

    for dp in diff_pairs:
        p_name, n_name = dp['p'], dp['n']
        layers = sorted({L for (nm, L) in groups if nm == p_name}
                        & {L for (nm, L) in groups if nm == n_name})
        for layer in layers:
            # Stage A: Merge paired 45-deg-beveled 90-deg bends (e.g. coupled trombones) into smooth 90-deg concentric arcs!
            bp = _find_beveled_90_corners(p_name, layer)
            bn = _find_beveled_90_corners(n_name, layer)
            used_bn = set()
            for a in bp:
                if a['tb'] in removed_bevels:
                    continue
                best_m = None
                for j, b in enumerate(bn):
                    if j in used_bn or b['tb'] in removed_bevels:
                        continue
                    if a['b'][0] * b['b'][0] + a['b'][1] * b['b'][1] < 0.99:
                        continue
                    dx, dy = b['pt'][0] - a['pt'][0], b['pt'][1] - a['pt'][1]
                    dist_ab = math.hypot(dx, dy)
                    if dist_ab < 0.12 or dist_ab > 0.95:
                        continue
                    bx, by = a['b']
                    proj = dx * bx + dy * by
                    perp = abs(dx * (-by) + dy * bx)
                    if perp > 0.025:
                        continue
                    pitch_s = abs(proj) * math.sin(0.25 * math.pi)
                    if not (0.12 <= pitch_s <= 0.60):
                        continue
                    if best_m is None or dist_ab < best_m[0]:
                        best_m = (dist_ab, j, b, proj, pitch_s)
                if best_m is None:
                    continue
                _, j_n, b, proj, pitch_s = best_m
                if proj > 0.0:
                    c_out, c_in = a, b
                    nm_out, nm_in = p_name, n_name
                else:
                    c_out, c_in = b, a
                    nm_out, nm_in = n_name, p_name

                def _avail_from_v(c_, ti, end_i, s_bev):
                    t_ = tracks[ti]
                    far = t_['b'] if end_i == 0 else t_['a']
                    cur_l = math.hypot(far[0] - t_['a'][0] if end_i == 0 else far[0] - t_['b'][0],
                                       far[1] - t_['a'][1] if end_i == 0 else far[1] - t_['b'][1])
                    # Use <= 47% of full segment span from virtual corner V (both ends share the segment!)
                    full_l = orig_len[ti] + s_bev
                    return min(0.47 * full_l, cur_l + s_bev - 0.02)

                max_r_in = min(_avail_from_v(c_in, c_in['ti1'], c_in['end1'], c_in['s1']),
                               _avail_from_v(c_in, c_in['ti2'], c_in['end2'], c_in['s2']))
                max_r_out = min(_avail_from_v(c_out, c_out['ti1'], c_out['end1'], c_out['s1']),
                                _avail_from_v(c_out, c_out['ti2'], c_out['end2'], c_out['s2']))
                # Also require r >= s_bev so the arc smoothly absorbs the bevel (never extends beyond bevel endpoint!)
                min_r_in = max(0.035, c_in['s1'], c_in['s2'], c_out['s1'] - pitch_s, c_out['s2'] - pitch_s)
                r_in_cap = min(fillet_mm, max_r_in, max_r_out - pitch_s)
                if r_in_cap < min_r_in - 1e-4:
                    continue
                for scale in (1.0, 0.80, 0.65):
                    r_in = max(min_r_in, r_in_cap * scale)
                    if r_in > r_in_cap + 1e-5:
                        continue
                    r_out = r_in + pitch_s
                    g_in = _arc_geometry(c_in['pt'], c_in['u1'][0], c_in['u1'][1],
                                         c_in['u2'][0], c_in['u2'][1], 0.5 * math.pi, r_in)
                    g_out = _arc_geometry(c_out['pt'], c_out['u1'][0], c_out['u1'][1],
                                          c_out['u2'][0], c_out['u2'][1], 0.5 * math.pi, r_out)
                    if g_in is None or g_out is None:
                        continue
                    T1_i, M_i, T2_i, cx_i, cy_i, sw_i, a1_i = g_in
                    T1_o, M_o, T2_o, cx_o, cy_o, sw_o, a1_o = g_out
                    if math.hypot(cx_i - cx_o, cy_i - cy_o) > 0.025:
                        continue
                    pts_in = _sample_arc(cx_i, cy_i, r_in, a1_i, sw_i)
                    pts_out = _sample_arc(cx_o, cy_o, r_out, a1_o, sw_o)
                    if check_fn is not None:
                        p_pts = pts_in if nm_in == p_name else pts_out
                        n_pts = pts_out if nm_in == p_name else pts_in
                        wp = c_in['w'] if nm_in == p_name else c_out['w']
                        wn = c_out['w'] if nm_in == p_name else c_in['w']
                        ign = {c_in['ti1'], c_in['ti2'], c_in['tb'], c_out['ti1'], c_out['ti2'], c_out['tb']}
                        if not check_fn(p_name, n_name, layer, p_pts, n_pts, wp, wn, ign):
                            continue
                    # Commit both smooth 90-deg concentric arcs and remove the 2 short bevel segments!
                    for c_, T1_, T2_, M_, nm_ in ((c_in, T1_i, T2_i, M_i, nm_in),
                                                  (c_out, T1_o, T2_o, M_o, nm_out)):
                        t1_, t2_ = tracks[c_['ti1']], tracks[c_['ti2']]
                        if c_['end1'] == 0:
                            t1_['a'] = T1_
                        else:
                            t1_['b'] = T1_
                        if c_['end2'] == 0:
                            t2_['a'] = T2_
                        else:
                            t2_['b'] = T2_
                        removed_bevels.add(c_['tb'])
                        new_arcs.append(dict(net_name=nm_, layer=layer, a=T1_, mid=M_, b=T2_,
                                             width=c_['w'], arc=True))
                        handled.add((nm_, layer, c_['ka']))
                        handled.add((nm_, layer, c_['kb']))
                    used_bn.add(j_n)
                    pairs_filleted += 1
                    break

            # Stage B: Standard paired 45-deg / arbitrary-angle bends on open-field coupled trunks
            cp = _build_corners(p_name, layer)
            cn = _build_corners(n_name, layer)
            if not cp or not cn:
                continue
            used_n = set()
            for a in cp:
                if (p_name, layer, a['pt']) in handled:
                    continue
                # Find matching concentric partner corner on n_name
                best_m = None
                for j, b in enumerate(cn):
                    if j in used_n or (n_name, layer, b['pt']) in handled:
                        continue
                    if abs(a['turn'] - b['turn']) > 0.03:
                        continue
                    # Bisectors must point in the same direction (same bend sense)
                    if a['b'][0] * b['b'][0] + a['b'][1] * b['b'][1] < 0.99:
                        continue
                    # Orient b's (u1, u2) to match a's (u1, u2)
                    d_dir = a['u1'][0] * b['u1'][0] + a['u1'][1] * b['u1'][1]
                    d_swp = a['u1'][0] * b['u2'][0] + a['u1'][1] * b['u2'][1]
                    if max(d_dir, d_swp) < 0.995:
                        continue
                    # Vector from a -> b must lie along +/- bisector b!
                    dx, dy = b['pt'][0] - a['pt'][0], b['pt'][1] - a['pt'][1]
                    dist_ab = math.hypot(dx, dy)
                    if dist_ab < 0.10 or dist_ab > 0.90:
                        continue
                    bx, by = a['b']
                    proj = dx * bx + dy * by
                    perp = abs(dx * (-by) + dy * bx)
                    if perp > 0.020:
                        continue
                    pitch_s = abs(proj) * math.sin(a['interior'] * 0.5)
                    if not (0.12 <= pitch_s <= 0.60):
                        continue
                    if best_m is None or dist_ab < best_m[0]:
                        best_m = (dist_ab, j, b, proj, pitch_s)
                if best_m is None:
                    continue
                _, j_n, b, proj, pitch_s = best_m
                # If proj > 0, b is in +bisector direction from a -> b is INNER corner, a is OUTER corner!
                if proj > 0.0:
                    c_out, c_in = a, b
                    nm_out, nm_in = p_name, n_name
                else:
                    c_out, c_in = b, a
                    nm_out, nm_in = n_name, p_name

                tan_half = math.tan(c_in['turn'] * 0.5)
                # Compute remaining lengths on current trimmed segments
                def _cur_len(ti):
                    t_ = tracks[ti]
                    return math.hypot(t_['b'][0] - t_['a'][0], t_['b'][1] - t_['a'][1])

                max_pb_in = 0.45 * min(orig_len[c_in['ti1']], orig_len[c_in['ti2']],
                                       _cur_len(c_in['ti1']), _cur_len(c_in['ti2']))
                max_pb_out = 0.45 * min(orig_len[c_out['ti1']], orig_len[c_out['ti2']],
                                        _cur_len(c_out['ti1']), _cur_len(c_out['ti2']))
                # Concentric constraint: R_out = R_in + pitch_s
                r_in_max = min(fillet_mm, max_pb_in / tan_half, max_pb_out / tan_half - pitch_s)
                if r_in_max < 0.035:
                    continue

                # Try descending radius ladder so tight corridors can still use a clean smaller concentric radius
                accepted = False
                for scale in (1.0, 0.75, 0.55, 0.38):
                    r_in = r_in_max * scale
                    if r_in < 0.035:
                        continue
                    r_out = r_in + pitch_s
                    g_in = _arc_geometry(c_in['pt'], c_in['u1'][0], c_in['u1'][1],
                                         c_in['u2'][0], c_in['u2'][1], c_in['interior'], r_in)
                    g_out = _arc_geometry(c_out['pt'], c_out['u1'][0], c_out['u1'][1],
                                          c_out['u2'][0], c_out['u2'][1], c_out['interior'], r_out)
                    if g_in is None or g_out is None:
                        continue
                    T1_i, M_i, T2_i, cx_i, cy_i, sw_i, a1_i = g_in
                    T1_o, M_o, T2_o, cx_o, cy_o, sw_o, a1_o = g_out
                    # Verify concentricity (centers within 0.015 mm)
                    if math.hypot(cx_i - cx_o, cy_i - cy_o) > 0.020:
                        continue
                    pts_in = _sample_arc(cx_i, cy_i, r_in, a1_i, sw_i)
                    pts_out = _sample_arc(cx_o, cy_o, r_out, a1_o, sw_o)
                    if check_fn is not None:
                        p_pts = pts_in if nm_in == p_name else pts_out
                        n_pts = pts_out if nm_in == p_name else pts_in
                        wp = c_in['w'] if nm_in == p_name else c_out['w']
                        wn = c_out['w'] if nm_in == p_name else c_in['w']
                        ign = {c_in['ti1'], c_in['ti2'], c_out['ti1'], c_out['ti2']}
                        if not check_fn(p_name, n_name, layer, p_pts, n_pts, wp, wn, ign):
                            continue
                    # Commit both concentric arcs atomically!
                    for c_, T1_, T2_, M_, nm_ in ((c_in, T1_i, T2_i, M_i, nm_in),
                                                  (c_out, T1_o, T2_o, M_o, nm_out)):
                        t1_, t2_ = tracks[c_['ti1']], tracks[c_['ti2']]
                        if c_['end1'] == 0:
                            t1_['a'] = T1_
                        else:
                            t1_['b'] = T1_
                        if c_['end2'] == 0:
                            t2_['a'] = T2_
                        else:
                            t2_['b'] = T2_
                        new_arcs.append(dict(net_name=nm_, layer=layer, a=T1_, mid=M_, b=T2_,
                                             width=c_['w'], arc=True))
                        handled.add((nm_, layer, c_['pt']))
                    used_n.add(j_n)
                    pairs_filleted += 1
                    accepted = True
                    break
                if not accepted:
                    continue

    kept = [t for i, t in enumerate(tracks)
            if i not in removed_bevels
            and (t.get('arc') or math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1]) > 1e-5)]
    sol['tracks'] = kept + new_arcs
    return pairs_filleted, handled


def fillet_solution(router, sol, fillet_mm):
    """Replace eligible degree-2 polyline corners in sol['tracks'] with exact-clearance tangent circular arcs.

    Differential pairs in `problem['diff_pairs']` are filleted first using concentric radii
    (`R_out = R_in + pitch`) so coupled pair spacing stays constant around every curve; remaining
    single-ended corners are filleted individually.
    Mutates sol['tracks'] in place and returns the number of corners filleted.
    """
    if fillet_mm <= 0.0 or not sol.get('tracks'):
        return 0
    M = router.m
    G = M.grid
    rl_idx = {L: i for i, L in enumerate(M.rl)}
    net_by_name = {n['name']: n['id'] for n in M.prob.d['nets']}

    # Protected points per (net_name, layer): vias & pads must never be filleted away
    pinned = defaultdict(set)
    for v in sol.get('vias', ()):
        px, py = round(v['pos'][0], 6), round(v['pos'][1], 6)
        for L in M.rl:
            pinned[(v['net_name'], L)].add((px, py))
    for p in M.prob.d.get('pads', ()):
        if p.get('net', 0) > 0:
            nm = M.prob.nets[p['net']]['name']
            px, py = round(p['pos'][0], 6), round(p['pos'][1], 6)
            for L in p.get('layers', ()):
                pinned[(nm, L)].add((px, py))

    # Pass 0: Concentric tangent-arc filleting on all coupled differential pairs
    filleted = 0
    handled_dp = set()
    if M.prob.diff_pairs:
        def _dp_check(p_name, n_name, layer, p_pts, n_pts, wp, wn, _ign):
            pn = net_by_name.get(p_name)
            nn = net_by_name.get(n_name)
            li = rl_idx.get(layer)
            if pn is None or nn is None or li is None or pn not in M.net_rcs or nn not in M.net_rcs:
                return False
            for net_id, pts_, w_ in ((pn, p_pts, wp), (nn, n_pts, wn)):
                rc = M.net_rcs[net_id][0]
                own_l = M.own_trk[rc, li]
                for qx, qy in pts_:
                    ii, jj = G.ij(qx, qy)
                    if not (0 <= ii < G.nx and 0 <= jj < G.ny) or own_l[jj, ii] not in (-1, net_id):
                        return False
            # Unstamp both legs temporarily so trial_segs_conflict checks strictly against all OTHER nets
            ch_p = [(li, p_pts[k][0], p_pts[k][1], p_pts[k + 1][0], p_pts[k + 1][1], wp) for k in range(len(p_pts) - 1)]
            ch_n = [(li, n_pts[k][0], n_pts[k][1], n_pts[k + 1][0], n_pts[k + 1][1], wn) for k in range(len(n_pts) - 1)]
            router.stamp(pn, -1)
            router.stamp(nn, -1)
            bad = router.trial_segs_conflict(pn, ch_p) or router.trial_segs_conflict(nn, ch_n)
            router.stamp(pn, +1)
            router.stamp(nn, +1)
            return not bad

        n_dp_pairs, handled_dp = fillet_diff_pairs_standalone(
            sol, M.prob.diff_pairs, fillet_mm, pinned=pinned, check_fn=_dp_check
        )
        filleted += 2 * n_dp_pairs

    # Group remaining non-arc track indices by (net_name, layer) — skip diff-pair nets so single-ended
    # filleting never breaks concentric coupling symmetry on differential pairs.
    dp_nets = {dp['p'] for dp in M.prob.diff_pairs} | {dp['n'] for dp in M.prob.diff_pairs}
    groups = defaultdict(list)
    for idx, t in enumerate(sol['tracks']):
        if t.get('arc') or t['net_name'] in dp_nets:
            continue
        groups[(t['net_name'], t['layer'])].append(idx)

    # Track endpoint updates and emitted arcs
    tracks = [dict(t) for t in sol['tracks']]
    new_arcs = []

    for (nname, layer), idxs in sorted(groups.items()):
        net = net_by_name.get(nname)
        li = rl_idx.get(layer)
        if net is None or li is None or net not in M.net_rcs:
            continue
        if router.frozen(net):
            continue
        pin_set = pinned[(nname, layer)]
        # Build vertex adjacency on original endpoints
        adj = defaultdict(list)
        for ti in idxs:
            t = tracks[ti]
            ka = (round(t['a'][0], 6), round(t['a'][1], 6))
            kb = (round(t['b'][0], 6), round(t['b'][1], 6))
            adj[ka].append((ti, 0))
            adj[kb].append((ti, 1))

        # Compute max pullback per endpoint (<= 42% of segment length so adjacent corners never overlap)
        orig_len = {}
        for ti in idxs:
            t = tracks[ti]
            orig_len[ti] = math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1])

        for pt in sorted(adj):
            if pt in pin_set or (nname, layer, pt) in handled_dp or len(adj[pt]) != 2:
                continue
            (ti1, end1), (ti2, end2) = adj[pt]
            if ti1 == ti2:
                continue
            t1, t2 = tracks[ti1], tracks[ti2]
            if abs(t1['width'] - t2['width']) > 1e-6:
                continue
            # Other endpoints A (on t1) and B (on t2)
            A = t1['b'] if end1 == 0 else t1['a']
            B = t2['b'] if end2 == 0 else t2['a']
            P = [pt[0], pt[1]]
            v1x, v1y = A[0] - P[0], A[1] - P[1]
            v2x, v2y = B[0] - P[0], B[1] - P[1]
            L1, L2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if L1 < 0.08 or L2 < 0.08:
                continue
            u1x, u1y = v1x / L1, v1y / L1
            u2x, u2y = v2x / L2, v2y / L2
            dot = max(-1.0, min(1.0, u1x * u2x + u1y * u2y))
            interior = math.acos(dot)              # angle between PA and PB (e.g. 90 deg or 135 deg)
            turn = math.pi - interior              # deflection angle (e.g. 90 deg or 45 deg)
            if turn < math.radians(15.0) or turn > math.radians(165.0):
                continue
            tan_half = math.tan(turn * 0.5)
            max_pb = 0.42 * min(orig_len[ti1], orig_len[ti2], L1, L2)
            pb = min(fillet_mm * tan_half, max_pb)
            r_eff = pb / tan_half
            if r_eff < 0.05 or pb < 0.03:
                continue
            T1 = [round(P[0] + pb * u1x, 6), round(P[1] + pb * u1y, 6)]
            T2 = [round(P[0] + pb * u2x, 6), round(P[1] + pb * u2y, 6)]
            # Interior bisector from P toward arc center C
            bx, by = u1x + u2x, u1y + u2y
            bl = math.hypot(bx, by)
            if bl < 1e-9:
                continue
            bx, by = bx / bl, by / bl
            sin_half_int = math.sin(interior * 0.5)
            dist_pc = r_eff / sin_half_int
            cx, cy = P[0] + dist_pc * bx, P[1] + dist_pc * by
            # Arc midpoint M sits on circle (C, r_eff) facing P (along -b from C)
            M_pt = [round(cx - r_eff * bx, 6), round(cy - r_eff * by, 6)]

            # Exact clearance check: sample circular arc chords and verify legality & 0 conflicts
            a1 = math.atan2(T1[1] - cy, T1[0] - cx)
            a2 = math.atan2(T2[1] - cy, T2[0] - cx)
            am = math.atan2(M_pt[1] - cy, M_pt[0] - cx)
            sweep = (a2 - a1) % (2.0 * math.pi)
            if not (((am - a1) % (2.0 * math.pi)) < sweep):
                sweep -= 2.0 * math.pi
            nseg = max(4, int(math.ceil(abs(sweep) * r_eff / max(G.g * 0.5, 0.02))))
            arc_pts = [[cx + r_eff * math.cos(a1 + sweep * k / nseg),
                        cy + r_eff * math.sin(a1 + sweep * k / nseg)] for k in range(nseg + 1)]
            w = t1['width']
            rc = M.net_rcs[net][0]
            own_l = M.own_trk[rc, li]
            legal = True
            for qx, qy in arc_pts:
                ii, jj = G.ij(qx, qy)
                if not (0 <= ii < G.nx and 0 <= jj < G.ny) or own_l[jj, ii] not in (-1, net):
                    legal = False
                    break
            if not legal:
                continue
            chords = [(li, arc_pts[k][0], arc_pts[k][1], arc_pts[k + 1][0], arc_pts[k + 1][1], w)
                      for k in range(nseg)]
            if router.trial_segs_conflict(net, chords):
                continue

            # Accept fillet: trim t1 & t2 to T1 & T2 and emit PCB_ARC entry
            if end1 == 0:
                t1['a'] = T1
            else:
                t1['b'] = T1
            if end2 == 0:
                t2['a'] = T2
            else:
                t2['b'] = T2
            new_arcs.append(dict(net_name=nname, layer=layer, a=T1, mid=M_pt, b=T2, width=w, arc=True))
            filleted += 1

    # Drop any degenerate zero-length non-arc segments left after trimming (preserve existing arcs!)
    kept = [t for t in tracks if t.get('arc') or math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1]) > 1e-5]
    sol['tracks'] = kept + new_arcs
    return filleted


def add_tapered_neckdowns(problem_d, sol, max_narrow_mm=0.085, taper_len_mm=0.25, steps=2,
                          min_cl_mm=0.10, include_vias=False):
    """Add symmetric stepped-width tapered neckdowns where narrow traces (`w <= max_narrow_mm`) enter
    wider SMT pads (`min_dim >= 1.8 * w`), or optionally vias when `include_vias=True` (disabled by
    default so fine-pitch microvias stay smooth via native teardrops without impedance steps).

    Checks clearance against all nearby non-same-net segments so tapers never introduce DRC violations.
    Mutates `sol['tracks']` in place and returns the number of tapered transitions added.
    """
    tracks = list(sol.get('tracks', ()))
    if not tracks:
        return 0
    id2nm = {n['id']: n['name'] for n in problem_d.get('nets', ())}
    # Collect wide pad (and optional via) landing points per (net_name, layer) -> target wider entry width
    targets = defaultdict(list)
    for p in problem_d.get('pads', ()):
        nm = id2nm.get(p.get('net', 0), '')
        if not nm:
            continue
        sh = p.get('shape')
        if isinstance(sh, dict) and 'pts' in sh and sh['pts']:
            xs = [q[0] for q in sh['pts']]; ys = [q[1] for q in sh['pts']]
            r = float(sh.get('r', 0.0))
            dim = min(max(xs) - min(xs), max(ys) - min(ys)) + 2.0 * r
        elif isinstance(sh, dict) and 'w' in sh:
            dim = min(float(sh['w']), float(sh.get('h', sh['w'])))
        else:
            dim = 0.30
        for L in p.get('layers', ()):
            targets[(nm, L)].append((float(p['pos'][0]), float(p['pos'][1]), dim))
    if include_vias:
        for src in (problem_d.get('vias', ()), sol.get('vias', ())):
            for v in src:
                nm = v.get('net_name') or id2nm.get(v.get('net'), '')
                if not nm:
                    continue
                sp = v.get('span') or ['F.Cu', 'B.Cu']
                vd = float(v.get('diameter', 0.25))
                for L in (sp[0], sp[-1]):
                    targets[(nm, L)].append((float(v['pos'][0]), float(v['pos'][1]), vd))

    # Index tracks per layer for quick neighbor clearance check
    by_layer = defaultdict(list)
    for idx, t in enumerate(tracks):
        if not t.get('arc'):
            by_layer[t['layer']].append((idx, t))

    def _pt_seg_d(px, py, ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 <= 1e-12:
            return math.hypot(px - ax, py - ay)
        u = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
        return math.hypot(px - (ax + u * dx), py - (ay + u * dy))

    def _taper_clear(idx_self, nm, layer, ax, ay, bx, by, w_new):
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        for oi, ot in by_layer[layer]:
            if oi == idx_self or ot['net_name'] == nm:
                continue
            if abs(0.5 * (ot['a'][0] + ot['b'][0]) - mx) > 2.0 or abs(0.5 * (ot['a'][1] + ot['b'][1]) - my) > 2.0:
                continue
            d = min(_pt_seg_d(ax, ay, ot['a'][0], ot['a'][1], ot['b'][0], ot['b'][1]),
                    _pt_seg_d(bx, by, ot['a'][0], ot['a'][1], ot['b'][0], ot['b'][1]),
                    _pt_seg_d(mx, my, ot['a'][0], ot['a'][1], ot['b'][0], ot['b'][1]))
            if d < 0.5 * (w_new + ot['width']) + min_cl_mm:
                return False
        return True

    new_tracks = []
    added = 0
    for idx, t in enumerate(tracks):
        if t.get('arc') or t['width'] > max_narrow_mm:
            new_tracks.append(t)
            continue
        w0 = float(t['width'])
        ax, ay = float(t['a'][0]), float(t['a'][1])
        bx, by = float(t['b'][0]), float(t['b'][1])
        L = math.hypot(bx - ax, by - ay)
        if L < taper_len_mm * 1.6:
            new_tracks.append(t)
            continue
        tlist = targets.get((t['net_name'], t['layer']), ())
        hit_a = max((dim for (tx, ty, dim) in tlist if math.hypot(tx - ax, ty - ay) < 0.04), default=0.0)
        hit_b = max((dim for (tx, ty, dim) in tlist if math.hypot(tx - bx, ty - by) < 0.04), default=0.0)
        if hit_a < 1.8 * w0 and hit_b < 1.8 * w0:
            new_tracks.append(t)
            continue
        ux, uy = (bx - ax) / L, (by - ay) / L
        # Build stepped taper on whichever end(s) hit a wide pad/via
        s_lo, s_hi = 0.0, L
        end_segs = []
        for is_start, dim in ((True, hit_a), (False, hit_b)):
            if dim < 1.8 * w0 or (s_hi - s_lo) < taper_len_mm * 1.4:
                continue
            w_max = min(0.65 * dim, w0 * 1.8)
            step_l = taper_len_mm / max(1, steps)
            cand_s = []
            ok = True
            for k in range(steps):
                # k=0 is closest to pad (widest), k=steps-1 transitions into w0
                frac = (steps - k) / (steps + 1)
                wk = round(w0 + frac * (w_max - w0), 4)
                if is_start:
                    p0 = [round(ax + k * step_l * ux, 6), round(ay + k * step_l * uy, 6)]
                    p1 = [round(ax + (k + 1) * step_l * ux, 6), round(ay + (k + 1) * step_l * uy, 6)]
                else:
                    p1 = [round(bx - k * step_l * ux, 6), round(by - k * step_l * uy, 6)]
                    p0 = [round(bx - (k + 1) * step_l * ux, 6), round(by - (k + 1) * step_l * uy, 6)]
                if not _taper_clear(idx, t['net_name'], t['layer'], p0[0], p0[1], p1[0], p1[1], wk):
                    ok = False
                    break
                cand_s.append(dict(net_name=t['net_name'], layer=t['layer'], a=p0, b=p1, width=wk))
            if ok and cand_s:
                end_segs.extend(cand_s)
                if is_start:
                    s_lo += taper_len_mm
                else:
                    s_hi -= taper_len_mm
                added += 1
        if end_segs:
            if s_hi - s_lo > 1e-4:
                mid_seg = dict(net_name=t['net_name'], layer=t['layer'],
                               a=[round(ax + s_lo * ux, 6), round(ay + s_lo * uy, 6)],
                               b=[round(ax + s_hi * ux, 6), round(ay + s_hi * uy, 6)],
                               width=w0)
                new_tracks.append(mid_seg)
            new_tracks.extend(end_segs)
        else:
            new_tracks.append(t)
    sol['tracks'] = new_tracks
    return added


def fillet_single_tracks_standalone(sol, fillet_mm=0.25, pinned=None, check_fn=None, nets=None):
    """Replace remaining unfilleted non-pinned bends (such as single-leg outward phase-matching
    bumps or asymmetric 45-degree corners) on `nets` with smooth tangent `PCB_ARC` curves.

    Optional `check_fn(net_name, layer, arc_pts, width, ign_idxs) -> bool` validates exact
    clearance before committing each arc. Mutates `sol['tracks']` in place and returns count added.
    """
    if fillet_mm <= 0.0 or not sol.get('tracks'):
        return 0
    pinned = pinned or defaultdict(set)
    net_set = set(nets) if nets is not None else None
    tracks = [dict(t) for t in sol['tracks']]

    def _pt_key(p):
        return (round(float(p[0]), 4), round(float(p[1]), 4))

    # Build vertex adjacency per (net_name, layer) for straight segments only
    by_nl = defaultdict(list)
    for idx, t in enumerate(tracks):
        if t.get('arc'):
            continue
        if net_set is not None and t['net_name'] not in net_set:
            continue
        by_nl[(t['net_name'], t['layer'])].append(idx)

    added_arcs = []
    dead = set()
    for (nm, layer), idxs in by_nl.items():
        pin_set = pinned.get((nm, layer), set())
        adj = defaultdict(list)
        for ti in idxs:
            t = tracks[ti]
            adj[_pt_key(t['a'])].append((ti, 0))
            adj[_pt_key(t['b'])].append((ti, 1))
        for vk, inc in sorted(adj.items()):
            if len(inc) != 2 or vk in pin_set:
                continue
            (ti1, e1), (ti2, e2) = inc
            if ti1 in dead or ti2 in dead or ti1 == ti2:
                continue
            t1, t2 = tracks[ti1], tracks[ti2]
            if abs(float(t1['width']) - float(t2['width'])) > 1e-4:
                continue
            v = t1['a'] if e1 == 0 else t1['b']
            o1 = t1['b'] if e1 == 0 else t1['a']
            o2 = t2['b'] if e2 == 0 else t2['a']
            d1x, d1y = o1[0] - v[0], o1[1] - v[1]
            d2x, d2y = o2[0] - v[0], o2[1] - v[1]
            L1, L2 = math.hypot(d1x, d1y), math.hypot(d2x, d2y)
            if L1 < 0.08 or L2 < 0.08:
                continue
            u1x, u1y = d1x / L1, d1y / L1
            u2x, u2y = d2x / L2, d2y / L2
            cos_a = max(-1.0, min(1.0, u1x * u2x + u1y * u2y))
            if cos_a < -0.995 or cos_a > 0.985:
                continue  # collinear or hairpin
            ang = math.acos(cos_a)  # interior angle between legs (0..pi)
            tan_h = math.tan(0.5 * ang)
            if tan_h < 1e-4:
                continue
            # Trim distance t_dist = r / tan(ang/2), capped at 42% of shorter leg so neighbor bends stay clean
            t_max = min(0.42 * L1, 0.42 * L2)
            r_try = min(fillet_mm, t_max * tan_h)
            if r_try < 0.05:
                continue
            t_dist = r_try / tan_h
            T1 = [round(v[0] + t_dist * u1x, 6), round(v[1] + t_dist * u1y, 6)]
            T2 = [round(v[0] + t_dist * u2x, 6), round(v[1] + t_dist * u2y, 6)]
            # Circle center along interior angle bisector
            bx, by = u1x + u2x, u1y + u2y
            bL = math.hypot(bx, by)
            if bL < 1e-6:
                continue
            bx /= bL; by /= bL
            sin_h = math.sin(0.5 * ang)
            dc = r_try / sin_h
            cx, cy = v[0] + dc * bx, v[1] + dc * by
            # Arc midpoint faces TOWARD vertex v (convex inside the corner!)
            M = [round(cx - r_try * bx, 6), round(cy - r_try * by, 6)]
            if check_fn is not None:
                a1 = math.atan2(T1[1] - cy, T1[0] - cx)
                am = math.atan2(M[1] - cy, M[0] - cx)
                a2 = math.atan2(T2[1] - cy, T2[0] - cx)
                ccw = (a2 - a1) % (2.0 * math.pi)
                sw = ccw if ((am - a1) % (2.0 * math.pi)) < ccw else -(2.0 * math.pi - ccw)
                arc_pts = [(cx + r_try * math.cos(a1 + sw * k / 8),
                            cy + r_try * math.sin(a1 + sw * k / 8)) for k in range(9)]
                if not check_fn(nm, layer, arc_pts, float(t1['width']), {ti1, ti2}):
                    continue
            # Commit trimmed straight legs + new smooth arc
            if e1 == 0:
                t1['a'] = T1
            else:
                t1['b'] = T1
            if e2 == 0:
                t2['a'] = T2
            else:
                t2['b'] = T2
            added_arcs.append(dict(
                net_name=nm, layer=layer, a=T1, mid=M, b=T2,
                width=t1['width'], arc=True,
            ))

    if added_arcs:
        kept = [t for i, t in enumerate(tracks) if i not in dead and
                (t.get('arc') or math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1]) > 1e-4)]
        sol['tracks'] = kept + added_arcs
    return len(added_arcs)

