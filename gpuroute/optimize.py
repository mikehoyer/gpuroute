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
import numpy as np

from .router import DI, DJ, REV, STEP_K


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

    def legal(self, net, s, cells):
        M = self.M
        li, v = s // M.NV, s % M.NV
        rc = M.net_rcs[net][v]
        c = np.asarray(cells, np.int64)
        if len(c) == 0:
            return True
        if (c < 0).any() or (c >= self.N).any():
            return False
        o = M.own_trk[rc, li].reshape(-1)[c]
        return bool((((o == -1) | (o == net)) & (self.R.cnt_trk[rc, li].reshape(-1)[c] == 0)).all())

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

    def pinned(self, net, paths):
        """Cells (li, cell) a run must not move away from: path ends, vias / transitions, attach cells of islands
        (pads, locked copper) and cells shared by two paths."""
        M, N = self.M, self.N
        out, seen = set(), {}
        for pi, p in enumerate(paths):
            s_arr, c_arr = (np.asarray(p) // N).tolist(), (np.asarray(p) % N).tolist()
            for k, (s, c) in enumerate(zip(s_arr, c_arr)):
                if s >= self.plane:
                    continue
                key = (s // M.NV, c)
                if k == 0 or k == len(s_arr) - 1 or s_arr[k - 1] != s or s_arr[k + 1] != s:
                    out.add(key)
                if key in seen and seen[key] != pi:
                    out.add(key)
                seen[key] = pi
        for a in M.attach[net]:
            for c in np.asarray(a).tolist():
                out.add(((c // N) // M.NV, c % N))
        return out

    # ------------------------------------------------------------------ edits on one run (list of cells)
    def fix_jog(self, net, s, cells, pin, li, jog_cells):
        """One Z-jog removal in the run; returns the new cell list or None. Pieces A, P1, J (the jog, <= jog_cells),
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
            for side in (0, 1):
                if side == 0:
                    if q - 2 < 0:
                        continue
                    kA, aA, _ = P[q - 2]
                    kB, bB = k3, b3
                else:
                    if q + 2 >= len(P):
                        continue
                    kA, aA = k1, a1
                    kB, _, bB = P[q + 2]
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
                if not self.legal(net, s, segA + segB):
                    self.why['illegal'] += 1
                    continue
                if any((li, c) in pin for c in set(cells) - set(new)):
                    self.why['pinned'] += 1
                    continue                                  # a branch, via or island cell would be left behind
                return new
        return None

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
        dx, dy = i1 - i0, j1 - j0
        if dx == 0 and dy == 0:
            return []
        if dx and dy and abs(dx) != abs(dy):
            return None
        n = max(abs(dx), abs(dy))
        sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
        return [(j0 + sy * t) * self.nx + i0 + sx * t for t in range(1, n + 1)]

    def contiguous(self, cells):
        nx = self.nx
        for a, b in zip(cells, cells[1:]):
            if max(abs(a % nx - b % nx), abs(a // nx - b // nx)) != 1:
                return False
        return len(set(cells)) == len(cells)

    def chamfer(self, net, s, cells, pin, li, cmax):
        """One 90-degree corner of the run replaced by a 45-degree chamfer (largest legal size <= cmax cells)."""
        nx = self.nx
        P = pieces(cells, nx)
        for q in range(len(P) - 1):
            k1, a1, b1 = P[q]
            k2, a2, b2 = P[q + 1]
            if k1 >= 4 or k2 >= 4 or k2 in (k1, REV[k1]):
                continue                                      # only orthogonal 90-degree corners
            corner = b1
            if (li, cells[corner]) in pin:
                continue
            for c in range(min(cmax, b1 - a1, b2 - a2), 0, -1):
                ia, ib = corner - c, corner + c
                if any((li, cells[i]) in pin for i in range(ia + 1, ib)):
                    continue
                pa, pb = cells[ia], cells[ib]
                seg = self.line(pa % nx, pa // nx, pb % nx, pb // nx)
                if seg is None or len(seg) != c:
                    continue
                if self.legal(net, s, seg):
                    new = cells[:ia + 1] + seg + cells[ib + 1:]
                    if self.contiguous(new) and not any((li, x) in pin for x in set(cells) - set(new)):
                        return new
        return None

    # ------------------------------------------------------------------ per net
    def clean_net(self, net, jog_cells, cmax):
        R, N = self.R, self.N
        M = self.M
        old = [np.asarray(p, np.int64) for p in R.routes[net]]
        if not old:
            return 0, 0
        R.stamp(net, -1)
        paths = [p.tolist() for p in old]
        njog = ncham = 0
        for _ in range(50):
            pin = self.pinned(net, paths)
            done = False
            for pi, p in enumerate(paths):
                for (s, a, b) in self.runs(p):
                    if b - a < 2:
                        continue
                    li = s // M.NV
                    cells = [c % N for c in p[a:b + 1]]
                    for kind in ('jog', 'cham'):
                        if kind == 'jog':
                            new = self.fix_jog(net, s, cells, pin, li, jog_cells) if jog_cells else None
                        else:
                            new = self.chamfer(net, s, cells, pin, li, cmax) if cmax else None
                        if new is not None and (new[0], new[-1]) == (cells[0], cells[-1]):
                            paths[pi] = p[:a] + [s * N + c for c in new] + p[b + 1:]
                            njog += kind == 'jog'
                            ncham += kind == 'cham'
                            done = True
                            break
                    if done:
                        break
                if done:
                    break
            if not done:
                break
        R.routes[net] = [np.array(p, np.int64) for p in paths]
        R.stamp(net, +1)
        if R.conflicts_near(net) or not R.pour_ok():
            R.stamp(net, -1)
            R.routes[net] = old
            R.stamp(net, +1)
            return 0, 0
        return njog, ncham


def clean(router, nets, jog_mm=0.5, chamfer_mm=0.25):
    """Jog removal and chamfering over the nets; returns (jogs removed, corners chamfered)."""
    C = Cleaner(router)
    g = router.m.grid.g
    jc, cm = int(round(jog_mm / g)), int(round(chamfer_mm / g))
    tj = tc = 0
    for net in nets:
        if router.frozen(net):
            continue
        a, b = C.clean_net(net, jc, cm)
        tj += a
        tc += b
    router.log(f'jog removal rejections: {dict(C.why)}')
    return tj, tc
