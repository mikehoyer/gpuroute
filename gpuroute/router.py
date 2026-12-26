"""PathFinder negotiated-congestion router over the Model's grid.

Per net a *program* (generator) yields lists of independent search jobs and receives their paths: tree growth for
ordinary nets (one job per step), fan-outs to the plane for plane nets (one job per island, islands with disjoint
fan-out regions in the same round). The scheduler runs a *batch* of nets together: all their pending jobs go to the
core in one call (GPU: one batched launch; CPU: a thread pool over the C++ Dijkstra), so nets in a batch see each
other only through the previous stamps (Jacobi), batches see each other's results (Gauss-Seidel).

Dynamic count maps: cnt_trk[rc][L][x] = number of routed nets whose copper is closer to x than (rc's half width +
clearance), i.e. that a track of class rc centred at x on layer L would violate; cnt_via[rc][x] likewise for a via.
Stamps are unions per net, so a net's own route contributes exactly 1 on its own cells and conflict = cnt - 1.
"""
import math
import time
from collections import defaultdict

import numpy as np

from . import geom
from .core import ptr_array, i32p, f32p
from .model import MARGIN, ATTACH_DEPTH

# grid step directions k (di, dj) shared with the C++ cores; perpendicular-move masks per step axis
DI = (1, -1, 0, 0, 1, 1, -1, -1)
DJ = (0, 0, 1, -1, 1, -1, 1, -1)
ANG = (0, 4, 2, 6, 1, 7, 3, 5)                 # heading in units of 45 degrees
PERP = {0: 0b1100, 1: 0b1100, 2: 0b0011, 3: 0b0011, 4: 0b01100000, 7: 0b01100000, 5: 0b10010000, 6: 0b10010000}
STEP_K = {(DI[k], DJ[k]): k for k in range(8)}
REV = (1, 0, 3, 2, 7, 6, 5, 4)                 # opposite step direction

# Precomputed 256-entry lookup tables for arm_masks / lookup_masks
_ARM_STRAIGHT = tuple(
    bin(b).count('1') == 2 and any(((b >> a) & 1) and ((b >> REV[a]) & 1) for a in range(8))
    for b in range(256)
)
_ARM_LEAVE = tuple(
    sum(
        (1 << k) for k in range(8)
        if all(min(abs(ANG[k] - ANG[a]), 8 - abs(ANG[k] - ANG[a])) >= 2 for a in range(8) if (b >> a) & 1)
    )
    for b in range(256)
)
_REV_MASK_ARR = np.array([sum(((m >> REV[d]) & 1) << d for d in range(8)) for m in range(256)], dtype=np.uint8)


class Params:
    pres0 = 2.0          # present-congestion factor, first iteration (sweep 23 Oct: fastest, same length)
    pres_mult = 2.5
    pres_max = 2000.0     # cap: beyond this the GPU's packed cost field overflows (grc_search_batch -1)
    hist_inc = 1.0       # history added per iteration to a cell in conflict
    via_cost = 1.5       # mm of track equivalent
    plane_via_cost = 0.6  # mm equivalent for plane-net fanout vias (-1 = use via_cost / polish_via_cost)
    plane_direct_drop = 1  # 1: prefer direct POFV via-in-pad or short local plane-via stub over signal-layer daisy-chaining
    plane_direct_mm = 0.9  # mm local ROI for direct plane-via fanout stub before falling back to signal-layer chaining
    neck_down = 0        # 0: off by default (nominal width only, except pads physically unattachable at nominal width);
                         # 1: allow neck-down globally; -1: strictly disable neck-down everywhere
    wchange = 1.0        # cost of a width change (neck-down) at a cell (when neck_down=1 or unattachable pad)
    neck_factor = 3.0    # cost multiplier for neck-down cells
    max_iter = 80
    roi_margin = 2.0     # mm around the net's islands
    fan_margin = 1.5     # mm around a plane-net island for its fan-out
    batch = 'gs'         # gs: one net per batch; disjoint: nets with disjoint regions together; jacobi: all nets
    order = 'small-first'
    astar = 1            # A* bound (CPU: A* search; GPU: prune d + h >= best)
    cleanup = 1          # after convergence: reroute every net alone, history off, other nets as hard costs
    cleanup_pres = 1000.0
    smooth = 1           # octilinear smoothing of every same-layer run (fixed: path ends, cells in islands)
    delta = 4.0          # GPU delta-stepping bucket width (cost units = mm); large = plain Bellman-Ford sweeps
    # direction costs (negotiation and polish): per routable layer 'h' (along x), 'v' (along y) or '-' (none)
    pref = '-'
    wrong_way = 1.0      # step factor against a layer's preferred direction
    diag_cost = 1.0      # step factor for 45-degree steps (all layers)
    # optional per-routable-layer step cost multipliers >= 1.0 (e.g. '1.0,1.25' or 'auto' to keep B.Cu
    # underpasses short and local to crossings; empty = 1.0 on all layers)
    layer_cost = ''
    # polish: after smoothing, every net is re-routed alone (CPU, hard occupancy) with a direction-aware search:
    # bend costs, orthogonal pad / via exits, no acute turns, T-junctions only perpendicular off straight track runs
    polish = 0
    polish_passes = 2
    polish_min_gain = 0.015  # stop remaining polish passes early when relative cost drop < this (0 = off)
    b45 = 0.8            # mm-equivalent cost of a 45-degree turn
    b90 = 2.0            # ... of a 90-degree turn (two 45s with a short diagonal are cheaper: chamfered corners)
    bexit = 0.3          # diagonal first step out of a pad / via, or diagonal entry into a target (< b45 avoids stub bends)
    via_head = 1         # heading carries through mid-air vias (prefer 45-deg chamfers over 90-deg turns; 0 = free exit)
    pth_as_via = 1       # same-net PTH pad barrels act as 0-cost layer-transition portals (no extra via emitted)
    no_neck_first = 1    # polish: prefer full-width route with 0 neck-down whenever all islands allow nominal width
    polish_margin = 3.0  # mm around the net's islands (no full-board fallback in the polish)
    polish_via_cost = -1.0   # polish: via cost (-1 = max(via_cost, 6.0)); higher = via minimisation (M7)
    polish_wchange = -1.0    # polish: width-change cost (-1 = max(wchange, 2.5, 3*b45)); higher = fewer neck-downs
    widen_necks = 1          # post-polish: widen or nudge necked-down runs back to nominal width when space exists
    pad_center = 1           # 1: center-anchor PTH pads during polish & snap ends to center; 2: PTH + SMD <= 4 mm
    pad_entry_cost = 3.0     # polish metric: an end that enters such a pad off its centre lines (mm equivalent)
    pour_rounds = 10         # negotiation: extra rounds that push pour cutters out of the pours (pour_guard)
    pour_cut_hist = 5.0      # ... history added per round on a cutter's cells inside the pour
    pour_repair_cost = 50.0  # rip-up for a cut pour: history added inside the pours for the cutter's re-route
    ripup = 0                # negotiation: rip up stuck nets and the nets in their way (M8)
    ripup_after = 4          # ... after this many iterations with the same nets in conflict at pres_max
    ripup_plateau = 8        # ... or after this many flat iterations at pres_max even if the conflicting net set oscillates
    ripup_max_nets = 12      # ... maximum stuck nets ripped up together per intervention
    clean = 0                # after the polish: jog removal + 45-degree chamfers on the grid paths (optimize.py, M7)
    jog_mm = 0.5             # longest jog piece removed
    chamfer_mm = 0.25        # largest chamfer cut into a 90-degree corner (24 Oct: also grows shorter chamfers to it)
    stair_mm = 0.15          # clean: straighten >= 4-piece alternating staircases (0 = off)
    spoke_rounds_tht_only = 1  # negotiation spoke rounds protect through-hole pads only (SMD: solid downstream)
    spoke_penalty = 1.0      # polish: history cost near thermal spoke corridors (pour_guard)
    thermal_mm = 0.5         # thermal spoke corridor length outside a through-hole pad (pour_guard)
    pour_guard = 1           # post-route passes: reject edits that split a pour-net pour further (pour_islands)
    keep_matched = 1         # post-route passes (polish, M7) skip length-matched / coupled nets
    pad_approach = 0.25      # mm of straight centre-line track outside a pad before any bend (pad_axis)
    pad_axis = 0             # polish: enter / leave non-round pads along their grid centre lines, end at the centre (M7)
    polish_gpu = 1       # GPU backends: the polish's direction-aware search on the GPU (0 = CPU reference)
    pour_penalty = 0.0   # extra step cost factor for routing through a pour-net's pour on its layer (keeps it whole)
    # Via placement preference: vias belong near the source or load rather than mid-line.
    # With via_near_mm > 0 the polish first re-routes each signal (tree) net with its vias confined to within
    # via_near_mm of the net's own fixed copper (pads, locked pre-routes); the polish metric charges via_far_cost
    # per via outside that zone, so a near-via route wins unless it is much longer.
    via_near_mm = 0.0
    # Solder-wicking guard: keep via copper >= via_pad_gap from every SMD pad's copper, same net included
    # (hard constraint in the model's via maps); -1 = rules default (fanout.clear.via_own_smd, gpuroute/viapad.py).
    # route.py writes it into the problem's rules.
    via_pad_gap = -1.0
    # Post-polish repath & bus-spacing pass: groups of nets around staircases / jogs / short layer hops are
    # re-routed together by a negotiated polish (bend-cost search, soft occupancy, PathFinder history; repath.py),
    # then clean-up, then buses re-spaced to uniform pitch (optimize.space_buses). 0 = off.
    repath = 0
    repath_short_mm = 1.5    # defect window: >= 3 consecutive segments shorter than this with a turn reversal
    repath_hop_mm = 3.0      # ... or a same-layer run between two layer changes shorter than this
    repath_rounds = 2
    repath_max_group = 16
    repath_iters = 25        # negotiated polish rounds per group (25 Oct: 12 left 9 of 13 carrier24 boxes unconverged)
    repath_pres0 = 0.5       # ... present-cost factor of the first round (x pres_mult per round)
    repath_pres_mult = 1.8
    repath_hist_inc = 0.3    # ... history added on shared cells per round
    neg_polish = 0           # 25 Oct (hand routing): whole-board negotiated polish (bend-cost PathFinder) after the polish
    neg_polish_iters = 30
    repath_accept = 'legacy'  # 'legacy': the 25 Oct rule; 'kinds': no defect kind may grow, lambda mm per unit (26 Oct bench: no gain)
    repath_lambda = 1.0      # ... acceptance: polish cost + lambda (mm) per defect unit must drop (25 Oct, hand routing)
    repath_ban = 0           # ... first try with the group's hairpin / hop via sites banned (26 Oct bench: no gain)
    repath_hist_halo = 0.3   # ... on a disc of this radius round each conflict cell
    repath_pres_max = 50.0   # ... cap (x 21 on the other nets' copper, which counts 20 extra: below pres_max)
    bus_space = 1
    bus_max_gap_mm = 3.0     # max edge-to-edge gap (mm) to group parallel runs in a shared corridor for even spacing
    decap_first = 0          # 25 Oct: join each IC power pin to its nearest cap first; the net then joins at the cap
    decap_mm = 3.0           # ... cap pad within this distance (centre to centre) of the IC pin
    flyby = 1                # honour explicit physics.nets.<name>.order pin-chain sequences (e.g. J1 -> D1 -> U1)
    flyby_esd = 0            # auto-detect Connector -> ESD/TVS protection -> downstream IC fly-by ordering
    flyby_esd_mm = 12.0      # ... ESD/TVS pad within this distance (centre to centre) of the connector pad
    via_far_cost = 6.0
    via_near_route = 0       # ... and the negotiation / clean-up searches price far vias the same way (topology)
    # physics (docs/physics-aware-routing.md): with a problem `physics` section, per-net cost profiles (reference
    # plane margin, switch-node / pair keep-away, neck limits) are added to the history term; 0 = ignore them
    physics = 1
    return_vias = 1          # physics: GND return via beside every reference-changing signal via (route.py, S7)
    current_vias = 1         # physics: via arrays sized for the current at every layer change of a current net (C6)
    thermal_vias = 1         # physics: closed-loop 3-D thermal via stitching under/around hot parts (T2/T3)
    # HDI blind / buried / microvia cost multipliers relative to via_cost (Part B)
    microvia_cost = 0.85
    blind_via_cost = 1.0
    buried_via_cost = 1.1
    allow_stacked_microvias = 0
    # Coupled differential-pair routing and serpentine length / skew tuning (Part C)
    diff_pairs = 1
    diff_pair_layer_pen = 6.0  # step multiplier on layers not used by a fallback diff-pair's mate (<= 1.0 = off)
    diff_pair_via_sym_pen = 6.0  # mm-equivalent penalty per via-count asymmetry between fallback diff-pair legs
    length_tune = 1
    # Best-effort conflict-free partial output: if negotiation ends with residual conflicts (or is stopped early),
    # deterministically unroute the minimal set of conflicting nets so the output has 0 shorts/conflicts.
    best_effort = 0
    # Post-polish multi-net via-reduction pass (pairwise layer swap & high-via-cost squeeze)
    reduce_vias = 0
    # Optional tangent-arc corner fillet radius in mm (0 = off; emits PCB_ARC entries in solution.json)
    fillet_mm = 0.0
    # Plateau / stall hotspot diagnostic detector: when > 0, dumps top conflicting net names & (x, y, layer)
    # hotspot clusters (with blocking pads/keepouts/nets) after `plateau_iters` flat iterations at pres_max.
    plateau_iters = 10
    plateau_stop = 0         # 1 = exit negotiation early when plateau_iters triggers

    def __init__(self, **kw):
        self._explicit = frozenset(kw.keys())
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)


class Job:
    __slots__ = ('net', 'roi', 'src', 'tgt', 'plane', 'vblock', 'pres', 'path', 'cost', 'tag', 'osub', 'smask',
                 'tmask', 'tboxes', 'tails')

    def __init__(self, net, roi, src, tgt, plane, vblock, pres, tag=None):
        self.net, self.roi, self.src, self.tgt, self.plane, self.vblock, self.pres = net, roi, src, tgt, plane, \
            vblock, pres
        self.path, self.cost, self.tag = None, None, tag
        self.osub = None          # [ns][h][w] uint8: own previous stamp still in the maps (Jacobi batches)
        self.smask = self.tmask = None   # polish: allowed first moves per source / arrival headings per target
        self.tails = None         # polish pad access: {approach state: tail states to the pad centre}
        self.tboxes = None        # [n, 4] int32 target boxes (one per target island) for a tighter A* bound


class Router:
    def __init__(self, model, core, params=None, log=print):
        self.m, self.core, self.p, self.log = model, core, params or Params(), log
        M, G = model, model.grid
        nrc, nvt = len(M.rcs), M.nvt
        self.cnt_trk = np.zeros((nrc, M.nr, G.ny, G.nx), np.int32)
        self.cnt_via_vt = np.zeros((nrc, nvt, G.ny, G.nx), np.int32)
        self.cnt_via = self.cnt_via_vt[:, 0] if nvt else np.zeros((nrc, G.ny, G.nx), np.int32)
        # history per (cost profile, routing layer): profile 0 is the plain history (hist_trk is a view of it); the
        # physics profiles p >= 1 hold hist_trk + their static extra cost (sync_hist), see physroute.build_profiles
        self.phys = None
        if self.p.physics and model.prob.d.get('physics'):
            from .physroute import build_profiles
            self.phys = build_profiles(self, log)
        nprof = 1 + (len(self.phys['extra']) if self.phys else 0)
        self._hist_buf = np.zeros((nprof, M.nr, G.ny, G.nx), np.float32)
        self.hist_trk = self._hist_buf[0]
        self.net_prof = self.phys['net_prof'] if self.phys else {}
        self.hist_via_vt = np.zeros((nvt, G.ny, G.nx), np.float32)
        self.hist_via = self.hist_via_vt[0] if nvt else np.zeros((G.ny, G.nx), np.float32)
        self.routes = defaultdict(list)       # net -> list of paths (int64 state indices)
        self.extra_segs = {}                  # net -> custom exact segs [(li, x1, y1, x2, y2, w)] (diff pairs / tuned)
        self.extra_vias = {}                  # net -> custom exact vias [(x, y, vt_idx)]
        self.protected_nets = set()           # nets routed by coupled diff-pair engine (protected from single-ended edits)
        self.fallback_diff_pairs = {}         # single-ended fallback diff-pair mate map {net_id: mate_id}
        self.stamps = {}                      # net -> int32 [n, 4] spans
        self._stamp_bbox = {}                 # net -> (j0, j1, i0, i1) or None
        self._defer_gpu = False
        self.unrouted = {}                    # net -> list of island ids not connected
        self.dropped_nets = []                # nets unrouted by best_effort conflict resolution
        self.N = G.nx * G.ny
        self._S = {}
        self.stats = defaultdict(float)
        self.state_layer = np.array([s // M.NV for s in range(M.nr * M.NV)] + [-1], np.int32)
        self.state_phys = np.array([int(M.rl_phys[s // M.NV]) for s in range(M.nr * M.NV)] + [-1], np.int32)
        self.cmat = M.prob.cmat
        self.cell_isl = {}
        for net in M.route_nets:
            d = {}
            for k, a in enumerate(M.attach[net]):
                for c in a.tolist():
                    li = (c // self.N) // M.NV
                    d[li * self.N + c % self.N] = k
            self.cell_isl[net] = d
        self.net_bbox = {}
        for net in M.route_nets:
            cells = np.concatenate([a for a in M.attach[net] if len(a)] or [np.zeros(0, np.int64)]) % self.N
            if len(cells):
                jj, ii = cells // G.nx, cells % G.nx
                self.net_bbox[net] = (int(ii.min()), int(jj.min()), int(ii.max()), int(jj.max()))
        self.base_hist = self.pour_base()
        self.hist_trk[:] = self.base_hist
        self.sync_hist()
        self.polishing = False
        self._ver = {}                        # net -> stamp version (caches keyed on a net's current routes)
        self._fmask = {}
        self._polish_old = {}
        if hasattr(core, 'attach'):
            core.attach(self)

    def vt_cost_mults(self):
        """Per-via-type relative cost multiplier (float32 [nvt])."""
        p = self.p
        km = {'through': 1.0, 'microvia': p.microvia_cost, 'blind': p.blind_via_cost, 'buried': p.buried_via_cost}
        return np.array([float(vt['cost']) * float(km.get(vt['kind'], 1.0)) for vt in self.m.via_types], np.float32)

    def vt_costs(self, base_via_cost):
        return (self.vt_cost_mults() * float(base_via_cost)).astype(np.float32)

    def via_meta(self, net, vt):
        """Return (diameter, drill, span, kind, phys_mask) for net using via type vt."""
        vtd = self.m.via_types[vt]
        n = self.m.prob.nets[net]
        diam = vtd['diameter'] if vtd['diameter'] is not None else n['via_diameter']
        drill = vtd['drill'] if vtd['drill'] is not None else n['via_drill']
        return float(diam), float(drill), list(vtd['span']), vtd['kind'], int(vtd['phys_mask'])

    def pick_via_type(self, net, c, la, lb=None, plane_entry=False):
        """Deterministically choose the lowest-cost legal via type at flat cell c for transition la -> lb (or plane)."""
        M = self.m
        if M.nvt == 1:
            return 0
        rc0 = M.net_rcs[net][0]
        vtc = self.vt_costs(self.p.via_cost)
        ps = int(M.plane_site[net].reshape(-1)[c]) if (plane_entry and net in M.plane_site) else 0
        la_bit = 1 << la
        need = la_bit if plane_entry else (la_bit | (1 << lb))
        best_vt, best_c = None, float('inf')
        for vt in range(M.nvt):
            if plane_entry:
                if not ((int(M.vt_rl_mask[vt]) & la_bit) and (ps & int(M.vt_plane_mask[vt]))):
                    continue
            else:
                if (int(M.vt_rl_mask[vt]) & need) != need:
                    continue
            o = int(M.own_via_vt[rc0, vt].reshape(-1)[c])
            if o != -1 and o != net:
                continue
            cost = float(vtc[vt]) * (1.0 + float(self.hist_via_vt[vt].reshape(-1)[c]))
            if cost < best_c:
                best_c, best_vt = cost, vt
        if best_vt is not None:
            return best_vt
        # fallback: first spanning via type
        for vt in range(M.nvt):
            if plane_entry and (int(M.vt_rl_mask[vt]) & la_bit) and (ps & int(M.vt_plane_mask[vt])):
                return vt
            if not plane_entry and (int(M.vt_rl_mask[vt]) & need) == need:
                return vt
        return 0

    def net_allows_neck(self, net):
        """True if `net` is permitted to use neck-down width variant (v == 1).
        With neck_down=0 (default), neck-down is disabled for all nets whose islands can attach at nominal width
        and enabled only when an island has zero legal full-width attach cells (e.g. fine-pitch 0.4 mm pads)."""
        if self.m.NV <= 1 or getattr(self, '_force_full_width', False):
            return False
        if self.p.neck_down >= 1:
            return True
        if self.p.neck_down < 0:
            return False
        if not hasattr(self, '_neck_ok_cache'):
            self._neck_ok_cache = {}
        hit = self._neck_ok_cache.get(net)
        if hit is None:
            hit = not self.can_route_full_width(net)
            self._neck_ok_cache[net] = hit
        return hit

    # ------------------------------------------------------------------ search state per net (CPU core)
    def S(self, net):
        if net in self._S:
            S = self._S[net]
            if getattr(self, '_force_full_width', False) or (net in self.fallback_diff_pairs):
                S = dict(S, factor=self.factor(net))
            return S
        M = self.m
        rcs = M.net_rcs[net]
        allow_neck = self.net_allows_neck(net)
        if not allow_neck and M.NV > 1 and not hasattr(self, '_blocked_plane'):
            self._blocked_plane = np.full((M.grid.ny, M.grid.nx), -2, np.int32)
        own, cnt, hist = [], [], []
        for s in range(M.nr * M.NV):
            li, v = s // M.NV, s % M.NV
            own.append(self._blocked_plane if (v > 0 and not allow_neck) else M.own_trk[rcs[v], li])
            cnt.append(self.cnt_trk[rcs[v], li])
            hist.append(self.hist_layer(net, s))
        own.append(None)
        cnt.append(None)
        hist.append(None)
        ov_list = [M.own_via_vt[rcs[0], vt] for vt in range(M.nvt)]
        cv_list = [self.cnt_via_vt[rcs[0], vt] for vt in range(M.nvt)]
        hv_list = [self.hist_via_vt[vt] for vt in range(M.nvt)]
        S = dict(
            nx=M.grid.nx, ny=M.grid.ny, ns=M.ns, nvt=M.nvt,
            own_p=ptr_array(own, i32p), cnt_p=ptr_array(cnt, i32p), hist_p=ptr_array(hist, f32p),
            state_layer=self.state_layer, state_phys=self.state_phys,
            factor=self.factor(net), dirf=np.ascontiguousarray(self.dirf().reshape(-1)),
            own_via=M.own_via[rcs[0]], cnt_via=self.cnt_via[rcs[0]], hist_via=self.hist_via,
            own_via_p=ptr_array(ov_list, i32p), cnt_via_p=ptr_array(cv_list, i32p),
            hist_via_p=ptr_array(hv_list, f32p),
            vt_rl_mask=M.vt_rl_mask, vt_plane_mask=M.vt_plane_mask, vt_cost_mult=self.vt_cost_mults(),
            keep=(own, cnt, hist, ov_list, cv_list, hv_list),
        )
        self._S[net] = S
        return S

    def prof(self, net, v):
        """Cost profile of a net's width variant v (0 = none)."""
        pr = self.net_prof.get(net)
        return pr[v] if pr else 0

    def hist_layer(self, net, s):
        """History (+ the net's physics extra) array of state layer s, [ny, nx] float32."""
        M = self.m
        return self._hist_buf[self.prof(net, s % M.NV), s // M.NV]

    def sync_hist(self):
        """Profiles >= 1 = plain history + their static extra cost (after every history change)."""
        if len(self._hist_buf) > 1:
            np.add(self._hist_buf[0][None], self.phys['extra'], out=self._hist_buf[1:])

    def hist_changed(self, core=None):
        self.sync_hist()
        core = core or self.core
        if hasattr(core, 'on_hist'):
            core.on_hist()

    def phys_extra_cost(self, net):
        """Physics extra cost (mm equivalent, at zero history) of the net's current routes."""
        if not self.phys or net not in self.net_prof:
            return 0.0
        M, N, nx, g = self.m, self.N, self.m.grid.nx, self.m.grid.g
        tot = 0.0
        for path in self.routes[net]:
            s_arr, c_arr = path // N, path % N
            for a in range(len(path) - 1):
                sa, sb = int(s_arr[a]), int(s_arr[a + 1])
                if sa != sb or sb >= M.nr * M.NV:
                    continue
                pf = self.prof(net, sb % M.NV)
                if pf:
                    ca, cb = int(c_arr[a]), int(c_arr[a + 1])
                    diag = (ca % nx != cb % nx) and (ca // nx != cb // nx)
                    tot += g * (1.41421356 if diag else 1.0) * float(self.phys['extra'][pf - 1, sb // M.NV].reshape(-1)[cb])
        return tot

    def net_used_layers(self, net):
        """Set of routing layer indices currently used by track segments of `net`."""
        M, N = self.m, self.N
        if net in self.extra_segs:
            return {int(s[0]) for s in self.extra_segs[net]}
        plane = M.nr * M.NV
        used = set()
        for path in self.routes.get(net, ()):
            if len(path) < 2:
                continue
            s_arr = np.asarray(path, np.int64) // N
            same = (s_arr[1:] == s_arr[:-1]) & (s_arr[:-1] < plane)
            if same.any():
                used.update((s_arr[:-1][same] // M.NV).tolist())
        return used

    def net_via_count(self, net):
        """Number of unique vias currently placed on `net`."""
        return len(self.net_geometry_hdi(net)[1])

    def factor(self, net=None):
        M = self.m
        nf = 1e4 if getattr(self, '_force_full_width', False) else self.p.neck_factor
        fac = np.array([1.0 if s % M.NV == 0 else nf for s in range(M.nr * M.NV)] + [1.0],
                       np.float32)
        pen = float(self.p.diff_pair_layer_pen)
        if net is not None and pen > 1.0 and net in self.fallback_diff_pairs:
            mate = self.fallback_diff_pairs[net]
            mate_layers = self.net_used_layers(mate)
            if mate_layers:
                for s in range(M.nr * M.NV):
                    if (s // M.NV) not in mate_layers:
                        fac[s] = np.float32(fac[s] * pen)
        return fac

    def dirf(self):
        """[ns, 3] float32 step factors (along x, along y, diagonal) per state layer, all >= 1."""
        M, p = self.m, self.p
        prefs = [q.strip() for q in str(p.pref).split(',')] if p.pref else []
        lc_spec = str(p.layer_cost).strip() if p.layer_cost else ''
        lcosts = []
        if lc_spec.lower() == 'auto':
            # On 2-signal-layer single-sided SMD boards, gently bias the non-component outer layer (1.20)
            # so opposite-layer underpasses stay short and local to actual crossings.
            if M.nr == 2:
                smd_by_l = [0, 0]
                rl_map = {L: i for i, L in enumerate(M.rl)}
                for pad in M.prob.d.get('pads', ()):
                    if pad.get('kind') == 'smd' and pad.get('net', 0) > 0:
                        for L in pad.get('layers', ()):
                            if L in rl_map:
                                smd_by_l[rl_map[L]] += 1
                if smd_by_l[0] >= 4 * max(1, smd_by_l[1]):
                    lcosts = [1.0, 1.20]
                elif smd_by_l[1] >= 4 * max(1, smd_by_l[0]):
                    lcosts = [1.20, 1.0]
        elif lc_spec:
            lcosts = [float(q.strip()) for q in lc_spec.split(',') if q.strip()]
        out = np.ones((M.ns, 3), np.float32)
        for s_ in range(M.nr * M.NV):
            li = s_ // M.NV
            pr = prefs[li] if li < len(prefs) else '-'
            out[s_, 2] = p.diag_cost
            if pr == 'h':
                out[s_, 1] = p.wrong_way
            elif pr == 'v':
                out[s_, 0] = p.wrong_way
            if li < len(lcosts):
                out[s_, :] *= lcosts[li]
        assert (out >= 1.0).all(), 'direction factors must be >= 1 (A* bound)'
        return out

    # ------------------------------------------------------------------ geometry
    def pth_portal_cells(self, net):
        """Frozenset of flat grid cells (jc * nx + ic) at the centers of same-net plated through-hole pads that are
        legal on >= 2 routable layers, allowing 0-cost layer transitions through the PTH barrel (no extra via)."""
        if not hasattr(self, '_pth_portals'):
            self._pth_portals = {}
        hit = self._pth_portals.get(net)
        if hit is not None:
            return hit
        M, G, P = self.m, self.m.grid, self.m.prob
        if M.nr < 2:
            out = frozenset()
            self._pth_portals[net] = out
            return out
        rl_set = set(M.rl)
        rcs = M.net_rcs[net]
        cells = set()
        for pad in P.d['pads']:
            if pad['net'] != net or not (pad.get('plated') or pad.get('kind') == 'pth'):
                continue
            if sum(1 for L in pad['layers'] if L in rl_set) < 2:
                continue
            ic, jc = G.ij(*pad['pos'])
            if not (0 <= ic < G.nx and 0 <= jc < G.ny):
                continue
            ok_layers = sum(1 for li in range(M.nr)
                            if any(M.own_trk[rcs[v], li, jc, ic] in (-1, net) for v in range(M.NV)))
            if ok_layers >= 2:
                cells.add(jc * G.nx + ic)
        out = frozenset(cells)
        self._pth_portals[net] = out
        return out

    def _is_pth_portal(self, net, c):
        return bool(self.p.pth_as_via and c in self.pth_portal_cells(net))

    def apply_pth_portals(self, net, roi, vb):
        """Stamp byte 255 (0-cost PTH layer-transition portal) onto `vb` at same-net PTH centers inside `roi`."""
        if not self.p.pth_as_via or self.m.nr < 2:
            return vb
        cells = self.pth_portal_cells(net)
        if not cells:
            return vb
        G = self.m.grid
        i0, j0, i1, j1 = roi
        pts = [(c % G.nx - i0, c // G.nx - j0) for c in cells
               if i0 <= c % G.nx < i1 and j0 <= c // G.nx < j1]
        if not pts:
            return vb
        if vb is None:
            vb = np.zeros((j1 - j0, i1 - i0), np.uint8)
        else:
            vb = np.array(vb, np.uint8, copy=True)
        for dx, dy in pts:
            if vb.ndim == 3:
                vb[:, dy, dx] = 255
            else:
                vb[dy, dx] = 255
        return vb

    def _is_pour_entry(self, net, s, prev_s, c):
        M = self.m
        plane = M.nr * M.NV
        if s == plane and prev_s < plane and net in M.plane_site:
            p_phys = int(M.rl_phys[prev_s // M.NV])
            return bool((int(M.plane_site[net].reshape(-1)[c]) >> p_phys) & 1)
        return False

    def path_geometry_hdi(self, net, path):
        """-> segs [(li, x1, y1, x2, y2, width)], vias [(x, y, vt_idx)] (grid points, collinear runs merged)."""
        M, G = self.m, self.m.grid
        N = self.N
        widths = [M.rcs[r][1] for r in M.net_rcs[net]]
        segs, vias = [], []
        if len(path) < 2:
            return segs, vias
        s_arr, c_arr = path // N, path % N
        plane = M.nr * M.NV
        run, run_s = [], None

        def flush():
            if run_s is not None and run_s < plane and len(run) >= 2:
                li, v = run_s // M.NV, run_s % M.NV
                pts = [run[0]]
                for k in range(1, len(run) - 1):
                    (ax, ay), (bx, by), (cx, cy) = pts[-1], run[k], run[k + 1]
                    if (bx - ax) * (cy - by) - (by - ay) * (cx - bx) != 0:
                        pts.append(run[k])
                pts.append(run[-1])
                for a, b in zip(pts, pts[1:]):
                    segs.append((li, *G.xy(*a), *G.xy(*b), widths[v]))

        prev_s = None
        for s, c in zip(s_arr.tolist(), c_arr.tolist()):
            ij = (c % G.nx, c // G.nx)
            if prev_s is None:
                run, run_s = [ij], s
            elif s == prev_s:
                run.append(ij)
            else:
                flush()
                pour_in = self._is_pour_entry(net, s, prev_s, c)
                pth_in = self._is_pth_portal(net, c)
                if not pour_in and not pth_in and (s == plane or prev_s == plane or (s // M.NV) != (prev_s // M.NV)):
                    if s == plane:
                        vt = self.pick_via_type(net, c, prev_s // M.NV, plane_entry=True)
                    elif prev_s == plane:
                        vt = self.pick_via_type(net, c, s // M.NV, plane_entry=True)
                    else:
                        vt = self.pick_via_type(net, c, prev_s // M.NV, s // M.NV, plane_entry=False)
                    vias.append((*G.xy(*ij), vt))
                run, run_s = [ij], s
            prev_s = s
        flush()
        return segs, vias

    def path_geometry(self, net, path):
        segs, vias = self.path_geometry_hdi(net, path)
        return segs, [(x, y) for (x, y, _) in vias]

    def net_geometry_hdi(self, net):
        """-> segs [(li, x1, y1, x2, y2, w)], vias [(x, y, vt_idx)] including custom extra_segs/extra_vias."""
        if net in self.extra_segs or net in self.extra_vias:
            segs = list(self.extra_segs.get(net, ()))
            vias = sorted(set((round(x, 6), round(y, 6), int(vt)) for (x, y, vt) in self.extra_vias.get(net, ())))
            return segs, vias
        segs, vias = [], []
        for p in self.routes[net]:
            s, v = self.path_geometry_hdi(net, p)
            segs += s
            vias += v
        vias = sorted(set((round(x, 6), round(y, 6), int(vt)) for (x, y, vt) in vias))
        return segs, vias

    def net_geometry(self, net):
        segs, vias = self.net_geometry_hdi(net)
        return segs, sorted(set((x, y) for (x, y, _) in vias))

    # ------------------------------------------------------------------ stamping
    def _stamp_rcp(self, sigB):
        M = self.m
        if not hasattr(self, '_rcp_hdi_cache'):
            self._rcp_hdi_cache = {}
        hit = self._rcp_hdi_cache.get(sigB)
        if hit is None:
            rcp_trk = np.array([(w, float(self.cmat[sig, sigB])) for (sig, w, _, _) in M.rcs], np.float64)
            rcp_via = np.array([
                (2.0 * M.rc_vt_via_r(rc, vt), 2.0 * M.rc_vt_drill_r(rc, vt), float(self.cmat[M.rcs[rc][0], sigB]))
                for rc in range(len(M.rcs)) for vt in range(M.nvt)
            ], np.float64)
            hit = (rcp_trk, rcp_via)
            self._rcp_hdi_cache[sigB] = hit
        return hit

    def stamp(self, net, delta):
        """Add (+1) or remove (-1) the net's copper in every routing class's count maps (row spans, gr_stamp_hdi)."""
        M, P, G = self.m, self.m.prob, self.m.grid
        core = self.core
        nrc, nvt = len(M.rcs), M.nvt
        if delta < 0:
            sp = self.stamps.pop(net, None)
            self._stamp_bbox.pop(net, None)
            if sp is not None and len(sp):
                core.apply_spans(G, nrc, M.nr, self.cnt_trk, self.cnt_via_vt, sp, -1, nvt=nvt)
                if not self._defer_gpu and hasattr(core, 'on_stamp4'):
                    core.on_stamp4(sp, -1)
            return
        t0 = time.perf_counter()
        segs, vias = self.net_geometry_hdi(net)
        if not segs and not vias:
            self.stamps[net] = np.zeros((0, 4), np.int32)
            self._stamp_bbox[net] = None
            return
        nB = P.nets[net]
        rcp_trk, rcp_via = self._stamp_rcp(nB['cclass'])
        v_arr = []
        for (x, y, vt) in vias:
            diam, drill, _, kind, pmask = self.via_meta(net, vt)
            v_arr.append((x, y, diam / 2.0, drill / 2.0, float(pmask), 1.0 if kind == 'microvia' else 0.0))
        sp = core.stamp_hdi(
            G, np.array(segs, np.float64) if segs else np.zeros((0, 6), np.float64),
            np.array(v_arr, np.float64) if v_arr else np.zeros((0, 6), np.float64),
            nrc, M.nr, nvt, M.rl_phys, M.vt_phys_mask, rcp_trk, rcp_via,
            P.rules['hole_clearance'], P.rules['hole_to_hole'], MARGIN,
            self.cnt_trk, self.cnt_via_vt, +1,
        )
        if not self._defer_gpu and hasattr(core, 'on_stamp4') and len(sp):
            core.on_stamp4(sp, +1)
        self.stamps[net] = sp
        self._stamp_bbox[net] = (int(sp[:, 1].min()), int(sp[:, 1].max()),
                                 int(sp[:, 2].min()), int(sp[:, 3].max())) if len(sp) else None
        self._ver[net] = self._ver.get(net, 0) + 1
        self.stats['stamp_s'] += time.perf_counter() - t0

    # ------------------------------------------------------------------ helpers
    def roi(self, cells, margin):
        G = self.m.grid
        c = cells % self.N
        jj, ii = c // G.nx, c % G.nx
        m = int(np.ceil(margin / G.g))
        return (max(0, int(ii.min()) - m), max(0, int(jj.min()) - m),
                min(G.nx, int(ii.max()) + m + 1), min(G.ny, int(jj.max()) + m + 1))

    def cell_box(self, cells):
        c = np.asarray(cells, np.int64) % self.N
        nx = self.m.grid.nx
        jj, ii = c // nx, c % nx
        return (int(ii.min()), int(jj.min()), int(ii.max()), int(jj.max()))

    def full_roi(self):
        return (0, 0, self.m.grid.nx, self.m.grid.ny)

    def tree_cells(self, net, path):
        """Path cells on routing layers, expanded to every width variant that is legal there (cell-major order)."""
        M, N = self.m, self.N
        path = np.asarray(path, np.int64)
        s_arr, c_arr = path // N, path % N
        keep = s_arr < M.nr * M.NV
        li, c = s_arr[keep] // M.NV, c_arr[keep]
        rcs = M.net_rcs[net]
        nv_lim = M.NV if self.net_allows_neck(net) else 1
        cand = np.empty((len(c), nv_lim), np.int64)
        ok = np.empty((len(c), nv_lim), bool)
        own = M.own_trk.reshape(len(M.rcs), M.nr, -1)
        for v in range(nv_lim):
            o = own[rcs[v], li, c]
            ok[:, v] = (o == -1) | (o == net)
            cand[:, v] = (li * M.NV + v) * N + c
        return cand[ok].tolist()

    def via_block_cells(self, net, vias):
        """Flat board cells where a new via of `net` would be too close (hole-to-hole) to one of `vias`; the via
        centres themselves stay free so a path may reuse an existing via."""
        P, G = self.m.prob, self.m.grid
        if not vias:
            return np.zeros(0, np.int64)
        r = P.nets[net]['via_drill'] + P.rules['hole_to_hole'] + MARGIN
        idx = self.core.capsule_cells(G, np.array([(x, y, x, y, r) for x, y in vias]))
        centre = [G.ij(x, y) for x, y in vias]
        return idx[~np.isin(idx, [j * G.nx + i for i, j in centre])]

    def via_near(self, net):
        """[ny, nx] bool: via centres within via_near_mm of the net's own fixed copper (any layer: pads, locked
        tracks and vias), cached per net."""
        if not hasattr(self, '_vnear'):
            self._vnear = {}
        if net in self._vnear:
            return self._vnear[net]
        M, G = self.m, self.m.grid
        r = self.p.via_near_mm
        m = np.zeros((G.ny, G.nx), bool)
        for isl in M.net_islands[net]:
            for i in isl['items']:
                it = M.items[i]
                i0, j0, i1, j1 = G.window(*geom.bbox(it['pts'], it['r'] + r))
                X, Y = G.coords(i0, j0, i1, j1)
                m[j0:j1, i0:i1] |= geom.prim_dist(X, Y, it['pts'], it['r']) <= r
        self._vnear[net] = m
        return m

    def near_vblock(self, net, roi, vb):
        """Via block mask of a polish job with the mid-line via surcharge: cells outside the net's via_near zone get
        byte 1 + via_far_cost / 0.5 (the direction-aware search adds (b - 1) * 0.5 mm to a via there; 1 stays 'no
        via'), so the search prices exactly what polish_metric charges."""
        i0, j0, i1, j1 = roi
        b = np.uint8(1 + self.far_units())
        far = np.where(self.via_near(net)[j0:j1, i0:i1], np.uint8(0), b).astype(np.uint8)
        if vb is not None:
            far[vb == 1] = 1
        return far

    def far_units(self):
        """via_far_cost in the via_block surcharge's 0.5 mm units (1 .. 253, keeping 255 reserved for PTH portals)."""
        return int(min(253, max(1, round(self.p.via_far_cost / 0.5))))

    def vblock(self, roi, cells):
        if len(cells) == 0:
            return None
        G = self.m.grid
        i0, j0, i1, j1 = roi
        jj, ii = cells // G.nx, cells % G.nx
        ok = (ii >= i0) & (ii < i1) & (jj >= j0) & (jj < j1)
        if not ok.any():
            return None
        vb = np.zeros((j1 - j0, i1 - i0), np.uint8)
        vb[jj[ok] - j0, ii[ok] - i0] = 1
        return vb

    def touched_islands(self, net, path, among):
        M, ci = self.m, self.cell_isl[net]
        hit = set()
        for st in path.tolist():
            s, c = st // self.N, st % self.N
            if s < M.nr * M.NV:
                k = ci.get((s // M.NV) * self.N + c)
                if k is not None and k in among:
                    hit.add(k)
        return hit

    # ------------------------------------------------------------------ net programs
    def program(self, net, pres):
        if net in self.m.plane_site:
            return self.prog_plane(net, pres)
        return self.prog_tree(net, pres)

    def decap_pairs(self, net):
        """[(IC pin island, cap island)] of the net for decap_first: a two-pad capacitor (ref C...) whose pad on this
        net lies within decap_mm (centre to centre) of an IC pin (ref U..., >= 3 pads) of the same net, nearest cap
        per pin, each cap once. Cached per net."""
        if not hasattr(self, '_decap'):
            self._decap = {}
        if net in self._decap:
            return self._decap[net]
        M, P = self.m, self.m.prob
        npads = defaultdict(int)
        for p in P.d['pads']:
            npads[p['ref']] += 1
        isl = M.net_islands[net]
        pos = {}
        for k, s_ in enumerate(isl):
            for it in s_['items']:
                item = M.items[it]
                if item['kind'] == 'pad':
                    pos.setdefault(k, []).append((item['ref'], item['pos']))
        caps, ics = [], []
        for k, lst in pos.items():
            refs = {r.split('.')[0] for r, _ in lst}
            if len(isl[k]['items']) and all(r[:1] == 'C' and r[1:2].isdigit() and npads[r] == 2 for r in refs) \
                    and len(refs) == 1:
                caps.append((k, lst[0][1]))
            elif any(r[:1] == 'U' and npads[r] >= 3 for r in refs) and not any(r[:1] == 'C' for r in refs):
                ics.append((k, [q for r, q in lst if r.split('.')[0][:1] == 'U']))
        cand = []
        for k, qs in ics:
            for c, cq in caps:
                d = min(math.hypot(q[0] - cq[0], q[1] - cq[1]) for q in qs)
                if d <= self.p.decap_mm:
                    cand.append((d, k, c))
        out, used_i, used_c = [], set(), set()
        for d, k, c in sorted(cand):
            if k in used_i or c in used_c:
                continue
            used_i.add(k)
            used_c.add(c)
            out.append((k, c))
        self._decap[net] = out
        return out

    def ordered_chains(self, net):
        """[[k0, k1, ...]] ordered island chains for fly-by routing: explicit `physics.nets.<name>.order`
        (when flyby=1) or auto-detected Connector -> ESD/TVS -> downstream IC pairs (when flyby_esd=1). Cached."""
        if not hasattr(self, '_flyby'):
            self._flyby = {}
        if net in self._flyby:
            return self._flyby[net]
        M, P = self.m, self.m.prob
        isl = M.net_islands[net]
        if len(isl) < 2:
            self._flyby[net] = []
            return []
        net_name = P.nets[net]['name']
        ph_nets = (P.d.get('physics') or {}).get('nets') or {}
        spec = (ph_nets.get(net_name) or {}).get('order') if self.p.flyby else None
        # Island positions & pad metadata
        isl_pos = {}
        isl_refs = {}
        for k, s_ in enumerate(isl):
            pts, refs = [], []
            for it in s_['items']:
                item = M.items[it]
                if item['kind'] == 'pad':
                    pts.append(item['pos'])
                    refs.append(item['ref'])
            if pts:
                isl_pos[k] = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
                isl_refs[k] = refs
        if spec and len(spec) >= 2:
            chain, used = [], set()
            for tok in spec:
                tok_s = str(tok)
                if '.' in tok_s:
                    cands = [k for k, rs in isl_refs.items() if k not in used and tok_s in rs]
                else:
                    cands = [k for k, rs in isl_refs.items()
                             if k not in used and any(r.split('.')[0] == tok_s for r in rs)]
                if not cands:
                    continue
                if chain and chain[-1] in isl_pos:
                    px, py = isl_pos[chain[-1]]
                    best = min(cands, key=lambda k: (math.hypot(isl_pos[k][0] - px, isl_pos[k][1] - py), k))
                else:
                    best = min(cands)
                chain.append(best)
                used.add(best)
            out = [chain] if len(chain) >= 2 else []
            self._flyby[net] = out
            return out
        if not self.p.flyby_esd or len(isl) < 3:
            self._flyby[net] = []
            return []
        # Auto-detect Connector -> ESD/TVS -> downstream IC fly-by ordering.
        if not hasattr(self, '_esd_refs'):
            import re
            gnd_nets = set()
            for n_ in P.d['nets']:
                nm = (n_['name'] or '').lstrip('/').upper()
                kind = (ph_nets.get(n_['name'], {}) or {}).get('kind')
                if kind == 'ground' or re.match(r'^(D?GND|AGND|PGND|GND\w*|VSS)$', nm):
                    gnd_nets.add(n_['id'])
            ref_gnd = set()
            ref_val = {}
            for p_ in P.d['pads']:
                r_ = p_.get('ref', '')
                if p_.get('net') in gnd_nets:
                    ref_gnd.add(r_)
                if r_ and p_.get('fp_value'):
                    ref_val[r_] = p_['fp_value'].upper()
            esd_val_re = re.compile(r'(TVS|ESD|USBLC|TPD\d|PRTR|PESD|SRV05|SP05|SMBJ|SMAJ|SMF\d|VARISTOR)')
            esd_ref_re = re.compile(r'^(TVS|ESD|VR|MOV)\d+$')
            diode_ref_re = re.compile(r'^D\d+$')
            conn_ref_re = re.compile(r'^(J|CN|CON|USB)\d+$')
            esd_refs = set()
            conn_refs = set()
            for r_ in {p_.get('ref', '') for p_ in P.d['pads']}:
                if conn_ref_re.match(r_):
                    conn_refs.add(r_)
                elif esd_ref_re.match(r_) or esd_val_re.search(ref_val.get(r_, '')):
                    esd_refs.add(r_)
                elif diode_ref_re.match(r_) and r_ in ref_gnd:
                    esd_refs.add(r_)
            self._esd_refs = (conn_refs, esd_refs)
        conn_refs, esd_refs = self._esd_refs
        conns, esds = [], []
        for k, rs in isl_refs.items():
            base_refs = {r.split('.')[0] for r in rs}
            if base_refs & conn_refs and not (base_refs & esd_refs):
                conns.append(k)
            elif len(base_refs) == 1 and (base_refs & esd_refs):
                esds.append(k)
        cand = []
        for kc in conns:
            cx, cy = isl_pos[kc]
            for ke in esds:
                ex, ey = isl_pos[ke]
                d = math.hypot(cx - ex, cy - ey)
                if d <= self.p.flyby_esd_mm:
                    cand.append((d, kc, ke))
        out, used_c, used_e = [], set(), set()
        for d, kc, ke in sorted(cand):
            if kc in used_c or ke in used_e:
                continue
            used_c.add(kc)
            used_e.add(ke)
            out.append([kc, ke])
        self._flyby[net] = out
        return out

    def _filter_full_width(self, arr):
        M, N = self.m, self.N
        if M.NV <= 1 or not len(arr):
            return arr
        s = arr // N
        keep = (s >= M.nr * M.NV) | ((s % M.NV) == 0)
        return arr[keep]

    def _tree_connect(self, net, src, tgt, tboxes, vias, rois, pres, pm):
        """One tree-growth search (generator: yields the job(s), returns the path, empty if none)."""
        pol = self.polishing
        if not self.net_allows_neck(net):
            src = self._filter_full_width(src)
            tgt = self._filter_full_width(tgt)
            if not len(src) or not len(tgt):
                return np.zeros(0, np.int64)
        path = np.zeros(0, np.int64)
        for roi in rois:
            vb = self.vblock(roi, self.via_block_cells(net, vias))
            if (pol and getattr(self, '_near_pass', False)) or (not pol and self.p.via_near_route):
                vb = self.near_vblock(net, roi, vb)
            vb = self.apply_pth_portals(net, roi, vb)
            job = Job(net, roi, src, tgt, False, vb, pres)
            job.tboxes = tboxes
            if pol:
                self.pol_job_masks(job, pm)
            jobs = yield [job]
            path = self.pol_finish(jobs[0]) if pol else jobs[0].path
            if not len(path) and pol and (self.p.pad_axis or self.p.pad_center):
                job = Job(net, roi, src, tgt, False, vb, pres)       # pad entry blocked: unrestricted
                job.tboxes = tboxes
                self.pol_job_masks(job, pm, pad=False)
                jobs = yield [job]
                path = jobs[0].path
            if len(path):
                break
        return path

    def prog_tree(self, net, pres):
        M = self.m
        isl, att = M.net_islands[net], M.attach[net]
        unrouted = []
        order = sorted(range(len(isl)), key=lambda k: -len(att[k]))
        allc = np.concatenate([att[k] for k in range(len(isl)) if len(att[k])] or [np.zeros(1, np.int64)])
        bbox_roi = self.roi(allc, self.p.roi_margin)
        pol = self.polishing
        if pol:
            pm = dict(self.fixed_masks(net))
            if getattr(self, '_force_full_width', False):
                rois = (self.roi(np.concatenate([allc, self._polish_old.get(net, allc)]), max(self.p.polish_margin, 16.0)),)
            else:
                rois = (self.roi(np.concatenate([allc, self._polish_old.get(net, allc)]), self.p.polish_margin),)
        else:
            pm = None
            rois = (bbox_roi, self.full_roi())
        vias = []
        # Decoupling-first routing: each IC power pin with an adjacent bypass cap is joined to that cap first,
        # and the rest of the net then joins at the cap (or beyond), never at the pin or on the pin-cap link,
        # enforcing supply -> cap -> pin ordering.
        comp = list(range(len(isl)))
        excl = set()                 # islands / cells that are no source or target for the other joins
        excl_cells = set()
        if self.p.decap_first:
            for (ki, kc) in self.decap_pairs(net):
                if not len(att[ki]) or not len(att[kc]):
                    continue
                tb = np.array([self.cell_box(att[kc])], np.int32)
                path = yield from self._tree_connect(net, np.asarray(att[ki], np.int64), np.asarray(att[kc], np.int64),
                                                     tb, vias, rois, pres, pm)
                if not len(path):
                    continue
                self.routes[net].append(path)
                vias += self.path_geometry(net, path)[1]
                for k in self.touched_islands(net, path, set(range(len(isl))) - {ki}) | {kc}:
                    a, b = comp[ki], comp[k]
                    comp = [a if x == b else x for x in comp]
                excl.add(ki)
                excl_cells.update(self.tree_cells(net, path))
                if pol:
                    pm = self.net_masks(net)
        # Ordered / fly-by pin-chain routing (explicit physics.nets.<name>.order or auto Connector -> ESD -> IC):
        # route each sequential hop (a -> b) first, exclude `a` + the hop's cells, and temporarily stamp the hop's
        # copper (outside `b`'s pad) into cnt_trk so subsequent hops cannot cross or bypass `b` on a T-stub.
        temp_spans = []
        G = M.grid
        nrc, nvt = len(M.rcs), M.nvt

        def _hop_block_spans(path, ka_isl, kb_isl):
            kb_cells = {(int(st // self.N) // M.NV, int(st % self.N))
                        for st in np.asarray(att[kb_isl], np.int64).tolist()
                        if int(st // self.N) < M.nr * M.NV}
            segs_h, _ = self.path_geometry(net, path)
            w_rad = M.prob.nets[net]['track_width'] + 0.15
            by_li = defaultdict(set)
            # Block all cells of the upstream island ka (e.g. connector pad) and the hop's trace outside kb's pad
            for st in np.asarray(att[ka_isl], np.int64).tolist():
                s_ = int(st // self.N)
                if s_ < M.nr * M.NV:
                    li_s, c = s_ // M.NV, int(st % self.N)
                    if (li_s, c) not in kb_cells:
                        by_li[li_s].add(c)
            for (li_s, x1, y1, x2, y2, w_s) in segs_h:
                caps = np.array([[x1, y1, x2, y2, max(w_s, w_rad)]], np.float64)
                for c in self.core.capsule_cells(G, caps).tolist():
                    if (li_s, c) not in kb_cells:
                        by_li[li_s].add(c)
            rows = []
            for rc in sorted(set(M.net_rcs[net])):
                for li_s, cset in by_li.items():
                    pmap = rc * M.nr + li_s
                    by_row = defaultdict(list)
                    for c in cset:
                        j_c, i_c = divmod(c, G.nx)
                        by_row[j_c].append(i_c)
                    for j_c in sorted(by_row):
                        xs = sorted(by_row[j_c])
                        i0 = i1 = xs[0]
                        for x in xs[1:]:
                            if x == i1 + 1:
                                i1 = x
                            else:
                                rows.append((pmap, j_c, i0, i1))
                                i0 = i1 = x
                        rows.append((pmap, j_c, i0, i1))
            return np.array(rows, np.int32) if rows else np.zeros((0, 4), np.int32)

        hop_delta = 1 if pol else max(1, min(25, int(round(50.0 / max(float(pres), 0.5)))))
        try:
            for chain in self.ordered_chains(net):
                for idx in range(len(chain) - 1):
                    ka, kb = chain[idx], chain[idx + 1]
                    if comp[ka] == comp[kb] or not len(att[ka]) or not len(att[kb]):
                        continue
                    tb = np.array([self.cell_box(att[kb])], np.int32)
                    path = yield from self._tree_connect(net, np.asarray(att[ka], np.int64), np.asarray(att[kb], np.int64),
                                                         tb, vias, rois, pres, pm)
                    if not len(path):
                        continue
                    self.routes[net].append(path)
                    vias += self.path_geometry(net, path)[1]
                    for k in self.touched_islands(net, path, set(range(len(isl))) - {ka}) | {kb}:
                        a, b = comp[ka], comp[k]
                        comp = [a if x == b else x for x in comp]
                    excl.add(ka)
                    excl_cells.update(self.tree_cells(net, path))
                    sp_h = _hop_block_spans(path, ka, kb)
                    if len(sp_h):
                        self.core.apply_spans(G, nrc, M.nr, self.cnt_trk, self.cnt_via_vt, sp_h, +hop_delta, nvt=nvt)
                        if not self._defer_gpu and hasattr(self.core, 'on_stamp4'):
                            self.core.on_stamp4(sp_h, +hop_delta)
                        temp_spans.append((sp_h, hop_delta))
                    if pol:
                        pm = self.net_masks(net)
            members = defaultdict(list)
            for k, c in enumerate(comp):
                members[c].append(k)

            def cells_of(c):
                out = []
                for k in members[c]:
                    if k not in excl:
                        out += att[k].tolist()
                return out
            start = next((k for k in order if k not in excl and len(att[k])), order[0])
            tree = [x for x in cells_of(comp[start]) if x not in excl_cells]
            remaining = {k for k in range(len(isl)) if comp[k] != comp[start]}
            while remaining:
                tg = [k for k in remaining if len(att[k]) and k not in excl]
                if not tg or not tree:
                    unrouted += sorted(remaining)
                    break
                tgt = np.concatenate([att[k] for k in tg])
                src = np.array(tree, np.int64)
                tboxes = np.array([self.cell_box(att[k]) for k in tg], np.int32)
                path = yield from self._tree_connect(net, src, tgt, tboxes, vias, rois, pres, pm)
                if len(path) == 0:
                    unrouted += sorted(remaining)
                    break
                self.routes[net].append(path)
                vias += self.path_geometry(net, path)[1]
                hit = self.touched_islands(net, path, remaining)
                if not hit:
                    raise RuntimeError(f'path for net {net} reached no island')
                for c in {comp[k] for k in hit}:
                    for k in members[c]:
                        remaining.discard(k)
                    tree += [x for x in cells_of(c) if x not in excl_cells]
                tree += self.tree_cells(net, path)
                if pol:
                    pm = self.net_masks(net)
        finally:
            for sp_h, dlt in reversed(temp_spans):
                self.core.apply_spans(G, nrc, M.nr, self.cnt_trk, self.cnt_via_vt, sp_h, -dlt, nvt=nvt)
                if not self._defer_gpu and hasattr(self.core, 'on_stamp4'):
                    self.core.on_stamp4(sp_h, -dlt)
        self._set_unrouted(net, unrouted)

    def _try_direct_pofv_plane_via(self, net, att_k, vbc):
        """Return a 2-state POFV via-in-pad path `[pad_state, plane_state]` for an island directly over a
        dedicated plane layer when an `allow_in_pad=True` via type can legally drop straight into the plane."""
        M, G, N = self.m, self.m.grid, self.N
        pmask = int(M.prob.plane_phys_mask)
        if not pmask or net not in M.plane_site or not len(att_k):
            return None
        vip_vts = [vt for vt in range(M.nvt)
                   if M.via_types[vt]['allow_in_pad'] and (int(M.vt_plane_mask[vt]) & pmask)]
        if not vip_vts:
            return None
        plane = M.nr * M.NV
        rc0 = M.net_rcs[net][0]
        ps_flat = M.plane_site[net].reshape(-1)
        vbc_set = set(vbc.tolist()) if (vbc is not None and len(vbc)) else set()
        cells_u = np.unique(att_k % N)
        cx = float((cells_u % G.nx).mean())
        cy = float((cells_u // G.nx).mean())
        best = None
        for st in att_k.tolist():
            s, c = st // N, st % N
            if s >= plane or c in vbc_set:
                continue
            ps_val = int(ps_flat[c]) & pmask
            if not ps_val:
                continue
            li, v = s // M.NV, s % M.NV
            li_bit = 1 << li
            ok_vt = False
            for vt in vip_vts:
                if not ((int(M.vt_rl_mask[vt]) & li_bit) and (ps_val & int(M.vt_plane_mask[vt]))):
                    continue
                o = int(M.own_via_vt[rc0, vt].reshape(-1)[c])
                if (o == -1 or o == net) and int(self.cnt_via_vt[rc0, vt].reshape(-1)[c]) == 0:
                    ok_vt = True
                    break
            if not ok_vt:
                continue
            dx = (c % G.nx) - cx
            dy = (c // G.nx) - cy
            key = (v, round(dx * dx + dy * dy, 6), c, st)
            if best is None or key < best:
                best = key
        if best is None:
            return None
        c_best, st_best = best[2], best[3]
        return np.array([st_best, plane * N + c_best], np.int64)

    def prog_plane(self, net, pres):
        M, G = self.m, self.m.grid
        isl, att = M.net_islands[net], M.attach[net]
        done = {k for k, s in enumerate(isl) if s['plane']}
        tree = list(np.concatenate([att[k] for k in done] + [np.zeros(0, np.int64)]).tolist())
        unrouted = [k for k in range(len(isl)) if k not in done and len(att[k]) == 0]
        todo = [k for k in range(len(isl)) if k not in done and len(att[k])]
        vias = []
        pad = int(np.ceil(0.5 / G.g))
        pol = self.polishing
        pm = dict(self.fixed_masks(net)) if pol else None
        no_neck = not self.net_allows_neck(net)

        # Direct plane-pad via drop pass for SMD pads sitting over a dedicated power/ground plane layer:
        # prefer an immediate POFV via-in-pad (0 mm signal track) or a short local fanout stub directly to the
        # plane over multi-millimeter daisy-chaining across signal layers.
        pmask = int(M.prob.plane_phys_mask)
        has_vip = any(M.via_types[vt]['allow_in_pad'] and (int(M.vt_plane_mask[vt]) & pmask) for vt in range(M.nvt))
        use_direct = bool(self.p.plane_direct_drop and pmask and (self.p.plane_via_cost >= 0.0 or has_vip))
        if use_direct and todo:
            ps_map = M.plane_site[net]
            # Phase A: immediate POFV via-in-pad (0.0 mm signal track)
            if has_vip:
                for k in list(todo):
                    if k in done:
                        continue
                    src_k = self._filter_full_width(att[k]) if no_neck else att[k]
                    vbc = self.via_block_cells(net, vias)
                    p_vip = self._try_direct_pofv_plane_via(net, src_k, vbc)
                    if p_vip is not None:
                        self.routes[net].append(p_vip)
                        vias += self.path_geometry(net, p_vip)[1]
                        done.add(k)
                        tree += att[k].tolist()
                        if pol:
                            pm = self.net_masks(net)
            # Phase B: short local plane-only fanout stub (no signal-layer daisy-chaining)
            rem_direct = [k for k in todo if k not in done]
            direct_rois = {}
            for k in rem_direct:
                roi_d = self.roi(att[k], self.p.plane_direct_mm)
                i0, j0, i1, j1 = roi_d
                if (ps_map[j0:j1, i0:i1] & pmask).any():
                    direct_rois[k] = roi_d
            if direct_rois:
                d_rounds = []
                for k in sorted(direct_rois):
                    a = direct_rois[k]
                    for rd in d_rounds:
                        if all(a[0] - pad >= b[2] + pad or b[0] - pad >= a[2] + pad or a[1] - pad >= b[3] + pad or
                               b[1] - pad >= a[3] + pad for b in (direct_rois[q] for q in rd)):
                            rd.append(k)
                            break
                    else:
                        d_rounds.append([k])
                empty_tgt = np.zeros(0, np.int64)
                max_stub = max(float(self.p.plane_direct_mm) * 1.6, 1.0)
                for rd in d_rounds:
                    rd = [k for k in rd if k not in done]
                    if not rd:
                        continue
                    vbc = self.via_block_cells(net, vias)
                    js = [Job(net, direct_rois[k],
                              self._filter_full_width(att[k]) if no_neck else att[k],
                              empty_tgt, True,
                              self.apply_pth_portals(net, direct_rois[k], self.vblock(direct_rois[k], vbc)),
                              pres, tag=k)
                          for k in rd]
                    if pol:
                        for j in js:
                            self.pol_job_masks(j, pm)
                    jobs = yield js
                    for j in jobs:
                        if pol:
                            self.pol_finish(j)
                        k = j.tag
                        if len(j.path) < 2:
                            continue
                        segs_j, vias_j = self.path_geometry(net, j.path)
                        stub_mm = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in segs_j)
                        if vias_j and stub_mm <= max_stub:
                            self.routes[net].append(j.path)
                            vias += vias_j
                            done.add(k)
                            done |= self.touched_islands(net, j.path, set(todo))
                            tree += att[k].tolist()
                            if pol:
                                pm = self.net_masks(net)

        todo = [k for k in todo if k not in done]
        # rounds: islands whose fan-out regions (+ hole-to-hole reach) are disjoint go together
        rois = {k: self.roi(att[k], self.p.fan_margin) for k in todo}
        rounds = []
        for k in todo:
            a = rois[k]
            for rd in rounds:
                if all(a[0] - pad >= b[2] + pad or b[0] - pad >= a[2] + pad or a[1] - pad >= b[3] + pad or
                       b[1] - pad >= a[3] + pad for b in (rois[q] for q in rd)):
                    rd.append(k)
                    break
            else:
                rounds.append([k])
        retry = []
        for rd in rounds:
            rd = [k for k in rd if k not in done]
            if not rd:
                continue
            tarr = np.array(tree, np.int64)
            no_neck = not self.net_allows_neck(net)
            if no_neck:
                tarr = self._filter_full_width(tarr)
            vbc = self.via_block_cells(net, vias)
            js = [Job(net, rois[k],
                      self._filter_full_width(att[k]) if no_neck else att[k],
                      tarr, True, self.apply_pth_portals(net, rois[k], self.vblock(rois[k], vbc)), pres, tag=k)
                  for k in rd]
            if pol:
                for j in js:
                    self.pol_job_masks(j, pm)
            jobs = yield js
            for j in jobs:
                if pol:
                    self.pol_finish(j)
                k = j.tag
                if len(j.path) == 0:
                    retry.append(k)
                    continue
                self.routes[net].append(j.path)
                vias += self.path_geometry(net, j.path)[1]
                done.add(k)
                done |= self.touched_islands(net, j.path, set(todo))
                tree += self.tree_cells(net, j.path) + att[k].tolist()
                if pol:
                    pm = self.net_masks(net)
        for k in retry:
            if k in done:
                continue
            ok = False
            for margin, padr in (((5.0, True), (5.0, False)) if pol else ((5.0, True), (None, True))):
                roi = self.roi(att[k], margin) if margin else self.full_roi()
                vb = self.apply_pth_portals(net, roi, self.vblock(roi, self.via_block_cells(net, vias)))
                tarr = np.array(tree, np.int64)
                src_k = att[k]
                if not self.net_allows_neck(net):
                    tarr = self._filter_full_width(tarr)
                    src_k = self._filter_full_width(src_k)
                job = Job(net, roi, src_k, tarr, True, vb, pres, tag=k)
                if pol:
                    self.pol_job_masks(job, pm, pad=padr)
                jobs = yield [job]
                if pol:
                    self.pol_finish(jobs[0])
                if len(jobs[0].path):
                    path = jobs[0].path
                    self.routes[net].append(path)
                    vias += self.path_geometry(net, path)[1]
                    done.add(k)
                    done |= self.touched_islands(net, path, set(todo))
                    tree += self.tree_cells(net, path) + att[k].tolist()
                    if pol:
                        pm = self.net_masks(net)
                    ok = True
                    break
            if not ok:
                unrouted.append(k)
        self._set_unrouted(net, unrouted)

    def _set_unrouted(self, net, unrouted):
        if unrouted:
            self.unrouted[net] = unrouted
        else:
            self.unrouted.pop(net, None)

    # ------------------------------------------------------------------ scheduler
    def own_sub(self, net, roi):
        """ROI-local mask of the net's own stamp per state layer (+ per-via-type via maps after nrot)."""
        M = self.m
        i0, j0, i1, j1 = roi
        nrot = M.nr * M.NV
        out = np.zeros((nrot + M.nvt, j1 - j0, i1 - i0), np.uint8)
        rcs = M.net_rcs[net]
        sp = self.stamps.get(net)
        if sp is None or not len(sp):
            return out
        ntrk = len(M.rcs) * M.nr
        for v in range(M.NV):
            for li in range(M.nr):
                sel = sp[sp[:, 0] == rcs[v] * M.nr + li][:, 1:]
                if len(sel):
                    self.core.spans_mask(np.ascontiguousarray(sel), roi, out[li * M.NV + v])
        for vt in range(M.nvt):
            sel = sp[sp[:, 0] == ntrk + rcs[0] * M.nvt + vt][:, 1:]
            if len(sel):
                self.core.spans_mask(np.ascontiguousarray(sel), roi, out[nrot + vt])
        return out

    def route_batch(self, nets, pres):
        """Gauss-Seidel batch (one net): rip up, route, stamp. Multi-net batch (Jacobi): every net routes against
        the maps as they were (other nets' previous routes included, its own previous stamp subtracted per job),
        then all old stamps are replaced by the new routes."""
        jacobi = len(nets) > 1
        for net in nets:
            if not jacobi:
                self.stamp(net, -1)
            self.routes[net] = []
        gens, pending = {}, {}
        for net in nets:
            g = self.program(net, pres)
            try:
                pending[net] = next(g)
                gens[net] = g
            except StopIteration:
                pass
        while pending:
            flat = [j for js in pending.values() for j in js]
            if jacobi:
                for j in flat:
                    if self.stamps.get(j.net) is not None and len(self.stamps[j.net]):
                        j.osub = self.own_sub(j.net, j.roi)
            t0 = time.perf_counter()
            self.core.run_jobs(self, flat)
            self.stats['search_s'] += time.perf_counter() - t0
            self.stats['searches'] += len(flat)
            self.stats['batches'] += 1
            nxt = {}
            for net, js in pending.items():
                try:
                    nxt[net] = gens[net].send(js)
                except StopIteration:
                    pass
            pending = nxt
        for net in nets:
            if jacobi:
                self.stamp(net, -1)
            self.stamp(net, +1)

    def make_batches(self, nets):
        mode = self.p.batch
        if mode == 'gs':
            return [[n] for n in nets]
        if mode == 'jacobi':
            return [list(nets)]
        reach = int(np.ceil((self.p.roi_margin + 3.0) / self.m.grid.g))
        batches, boxes = [], []
        for n in nets:
            b = self.net_bbox.get(n, (0, 0, 0, 0))
            b = (b[0] - reach, b[1] - reach, b[2] + reach, b[3] + reach)
            for bt, bx in zip(batches, boxes):
                if all(b[0] > c[2] or c[0] > b[2] or b[1] > c[3] or c[1] > b[3] for c in bx):
                    bt.append(n)
                    bx.append(b)
                    break
            else:
                batches.append([n])
                boxes.append([b])
        return batches

    # ------------------------------------------------------------------ conflicts
    def conflicts(self, net, check_own_vias=True):
        """List of conflicting cells of the net's route: ('t', li, cell) / ('v', cell) or ('v', cell, vt)."""
        if net in self.protected_nets:
            return []
        M, N = self.m, self.N
        rcs = M.net_rcs[net]
        plane = M.nr * M.NV
        ct = self.cnt_trk.reshape(len(M.rcs), M.nr, -1)
        cv_vt = self.cnt_via_vt[rcs[0]].reshape(M.nvt, -1)
        out = []
        for path in self.routes[net]:
            path = np.asarray(path, np.int64)
            if not len(path):
                continue
            s_arr, c_arr = path // N, path % N
            same_prev = np.zeros(len(path), bool)
            same_next = np.zeros(len(path), bool)
            if len(path) >= 2:
                same_prev[1:] = s_arr[1:] == s_arr[:-1]
                same_next[:-1] = s_arr[:-1] == s_arr[1:]
            # Isolated single-cell state runs (e.g. a via-in-pad landing with no track on that layer) emit no
            # track segment in path_geometry_hdi; only check cnt_trk on cells belonging to actual track runs.
            tr = (s_arr < plane) & (same_prev | same_next)
            li, v = s_arr // M.NV, s_arr % M.NV
            bad_t = np.zeros(len(path), bool)
            rcv = np.asarray(rcs)[np.where(tr, v, 0)]
            bad_t[tr] = ct[rcv[tr], li[tr], c_arr[tr]] > 1
            for i in np.nonzero(bad_t)[0].tolist():
                out.append(('t', int(li[i]), int(c_arr[i])))
            k = np.nonzero((c_arr[1:] == c_arr[:-1]) & (li[1:] != li[:-1]))[0] + 1
            for i in k.tolist():
                sa, sb, c = int(s_arr[i - 1]), int(s_arr[i]), int(c_arr[i])
                if self._is_pour_entry(net, sb, sa, c) or self._is_pth_portal(net, c):
                    continue
                if sb == plane:
                    vt = self.pick_via_type(net, c, sa // M.NV, plane_entry=True)
                elif sa == plane:
                    vt = self.pick_via_type(net, c, sb // M.NV, plane_entry=True)
                else:
                    vt = self.pick_via_type(net, c, sa // M.NV, sb // M.NV, plane_entry=False)
                if cv_vt[vt, c] > 1:
                    out.append(('v', c, vt))
        if check_own_vias:
            out += self.own_via_clash(net)
        return out

    def own_via_clash(self, net):
        """('v', cell, vt) for the net's own distinct overlapping-span vias closer than drill + hole-to-hole."""
        M, N, G, P = self.m, self.N, self.m.grid, self.m.prob
        plane = M.nr * M.NV
        items = set()
        for path in self.routes[net]:
            path = np.asarray(path, np.int64)
            if len(path) < 2:
                continue
            s_arr, c_arr = path // N, path % N
            k = np.nonzero((c_arr[1:] == c_arr[:-1]) & ((s_arr[1:] // M.NV) != (s_arr[:-1] // M.NV)))[0] + 1
            for i in k.tolist():
                sa, sb, c = int(s_arr[i - 1]), int(s_arr[i]), int(c_arr[i])
                if self._is_pour_entry(net, sb, sa, c) or self._is_pth_portal(net, c):
                    continue
                if sb == plane:
                    vt = self.pick_via_type(net, c, sa // M.NV, plane_entry=True)
                elif sa == plane:
                    vt = self.pick_via_type(net, c, sb // M.NV, plane_entry=True)
                else:
                    vt = self.pick_via_type(net, c, sa // M.NV, sb // M.NV, plane_entry=False)
                items.add((c, vt))
        if len(items) < 2:
            return []
        lst = sorted(items)
        out = []
        h2h = P.rules['hole_to_hole']
        for a in range(len(lst)):
            ca, vta = lst[a]
            xa, ya = (ca % G.nx) * G.g, (ca // G.nx) * G.g
            _, dra, _, ka, pma = self.via_meta(net, vta)
            vda = M.via_types[vta]
            for b in range(a + 1, len(lst)):
                cb, vtb = lst[b]
                _, drb, _, kb, pmb = self.via_meta(net, vtb)
                if (pma & pmb) == 0:
                    continue                                  # non-overlapping drill spans: legal even at same (x, y)
                vdb = M.via_types[vtb]
                if (self.p.allow_stacked_microvias or (vda['allow_stacked'] and vdb['allow_stacked'])) and \
                        ka == 'microvia' and kb == 'microvia' and \
                        (vda['l_hi'] == vdb['l_lo'] or vdb['l_hi'] == vda['l_lo']):
                    continue                                  # stacked same-net microvias allowed
                xb, yb = (cb % G.nx) * G.g, (cb // G.nx) * G.g
                lim = 0.5 * (dra + drb) + h2h + MARGIN
                if math.hypot(xa - xb, ya - yb) < lim:
                    out.append(('v', ca, vta))
                    out.append(('v', cb, vtb))
        return list(dict.fromkeys(out))

    # ------------------------------------------------------------------ PathFinder
    def save_routes(self, path):
        """Checkpoint: routes + unrouted islands (npz), to resume at the polish with load_routes."""
        d = {}
        for net, ps in self.routes.items():
            for k, a in enumerate(ps):
                d[f'r_{net}_{k}'] = np.asarray(a, np.int64)
        for net, ks in self.unrouted.items():
            d[f'u_{net}'] = np.asarray(ks, np.int64)
        np.savez_compressed(path, **d)

    def load_routes(self, path):
        rs = defaultdict(dict)
        with np.load(path) as z:
            for key in z.files:
                kind, net, *k = key.split('_')
                if kind == 'r':
                    rs[int(net)][int(k[0])] = z[key]
                else:
                    self.unrouted[int(net)] = z[key].tolist()
        for net, d in rs.items():
            self.routes[net] = [d[k] for k in sorted(d)]
            self.stamp(net, +1)
        self.hist_trk[:] = self.base_hist
        self.hist_via_vt[:] = 0
        self.hist_changed()

    def load_solution(self, sol):
        """Grid routes from a solution dict (or unlocked tracks/vias dict), stamped. Accepts tracks with 'net_name' or
        'net' id and vias with 'span'/'layers'."""
        M, G, N = self.m, self.m.grid, self.N
        P = M.prob
        for net in list(self.routes):
            self.stamp(net, -1)
        self.routes = defaultdict(list)
        self.unrouted = {}
        by_name = {n['name']: n['id'] for n in P.d['nets']}
        rl_idx = {L: i for i, L in enumerate(M.rl)}
        for t in sol.get('tracks', ()):
            net = by_name.get(t['net_name']) if 'net_name' in t else t.get('net')
            if net is None or net not in M.net_rcs:
                continue
            li = rl_idx.get(t['layer'])
            if li is None:
                continue
            ws = [M.rcs[r][1] for r in M.net_rcs[net]]
            v = int(np.argmin([abs(w - t['width']) for w in ws]))
            (i0, j0), (i1, j1) = G.ij(*t['a']), G.ij(*t['b'])
            i0 = max(0, min(G.nx - 1, i0))
            j0 = max(0, min(G.ny - 1, j0))
            i1 = max(0, min(G.nx - 1, i1))
            j1 = max(0, min(G.ny - 1, j1))
            n = max(abs(i1 - i0), abs(j1 - j0))
            cells = [(j0 + round(k * (j1 - j0) / n)) * G.nx + i0 + round(k * (i1 - i0) / n) for k in range(n + 1)] \
                if n else [j0 * G.nx + i0]
            s_ = li * M.NV + v
            self.routes[net].append(np.array([s_ * N + c for c in cells], np.int64))
        for v_ in sol.get('vias', ()):
            net = by_name.get(v_['net_name']) if 'net_name' in v_ else v_.get('net')
            if net is None or net not in M.net_rcs or M.nr < 2:
                continue
            i, j = G.ij(*v_['pos'])
            i = max(0, min(G.nx - 1, i))
            j = max(0, min(G.ny - 1, j))
            c = j * G.nx + i
            vlays = P.via_layers(v_)
            rl_hit = [rl_idx[L] for L in vlays if L in rl_idx]
            if len(rl_hit) >= 2:
                s0, s1 = rl_hit[0] * M.NV, rl_hit[-1] * M.NV
            else:
                s0, s1 = 0, (M.nr - 1) * M.NV
            self.routes[net].append(np.array([s0 * N + c, s1 * N + c], np.int64))
        for net in self.routes:
            self.stamp(net, +1)

    def resolve_best_effort(self):
        """Deterministically unroute the minimal greedy set of conflicting nets until 0 conflicts remain."""
        M = self.m
        dropped = []
        while True:
            bad = {n: c for n in M.route_nets for c in [self.conflicts(n)] if c}
            if not bad:
                break
            # Drop the net involved in the most conflict cells (greedy vertex-cover approximation; deterministic tie-break)
            victim = max(sorted(bad), key=lambda n: (len(bad[n]), len(self.blockers(n, bad[n])), n))
            self.stamp(victim, -1)
            self.routes[victim] = []
            self.extra_segs.pop(victim, None)
            self.extra_vias.pop(victim, None)
            isl = M.net_islands[victim]
            if victim in M.planes:
                self.unrouted[victim] = [k for k, s in enumerate(isl) if not s['plane']]
            else:
                self.unrouted[victim] = list(range(1, len(isl)))
            dropped.append(victim)
        self.dropped_nets = dropped
        self.stats['best_effort_dropped'] = len(dropped)
        if dropped:
            names = [M.prob.nets[n]['name'] for n in dropped]
            self.log(f'best-effort: dropped {len(dropped)} conflicting net(s) to guarantee 0 conflicts: {names}')
        return dropped

    def _net_label(self, nid):
        n = self.m.prob.nets.get(nid)
        nm = n.get('name', '') if n else ''
        return f'{nm}({nid})' if nm else str(nid)

    def _fmt_nets(self, nids, limit=12):
        ids = sorted(nids)
        shown = [self._net_label(n) for n in ids[:limit]]
        if len(ids) > limit:
            shown.append(f'...+{len(ids) - limit}')
        return shown

    def conflict_hotspots(self, bad, radius_mm=2.5, top_k=8):
        """Summarize residual/plateau conflicts into top net names and (x_mm, y_mm, layer) hotspot clusters,
        annotated with nearby blocking pads, keepouts, and neighboring routed nets."""
        G, M, P = self.m.grid, self.m, self.m.prob
        top_nets = []
        pts = []
        total_cells = 0
        for nid, cells in sorted(bad.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            nm = P.nets[nid]['name'] if nid in P.nets else str(nid)
            top_nets.append(dict(net=nm, id=int(nid), cells=len(cells)))
            total_cells += len(cells)
            for c in cells:
                if c[0] == 't':
                    li, cell = int(c[1]), int(c[2])
                    lname = M.rl[li] if 0 <= li < len(M.rl) else f'L{li}'
                else:
                    cell = int(c[1])
                    lname = 'via'
                j, i = divmod(cell, G.nx)
                x, y = G.xy(i, j)
                pts.append((x, y, lname, nm))
        by_layer = defaultdict(list)
        for x, y, lname, nm in pts:
            by_layer[lname].append((x, y, nm))
        # Precompute keepout bboxes once for fast hotspot annotation
        ko_boxes = []
        for ki, ko in enumerate(P.d.get('keepouts') or ()):
            regs = ko.get('outline') or ()
            if not regs:
                continue
            xs = [pt[0] for r in regs for pt in r.get('outer', ())]
            ys = [pt[1] for r in regs for pt in r.get('outer', ())]
            if not xs:
                continue
            ko_boxes.append((
                ko.get('name') or f'keepout#{ki}',
                list(ko.get('layers') or ()),
                bool(ko.get('no_vias')),
                bool(ko.get('no_tracks')),
                (min(xs), min(ys), max(xs), max(ys)),
            ))
        clusters = []
        r2 = float(radius_mm) ** 2
        pad_c = int(round(radius_mm / G.g))
        for lname in sorted(by_layer):
            rem = list(by_layer[lname])
            while rem:
                bins = defaultdict(int)
                for x, y, _ in rem:
                    bins[(int(round(x)), int(round(y)))] += 1
                bx, by = max(bins.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))[0]
                sx, sy = float(bx), float(by)
                hit, nxt = [], []
                for item in rem:
                    if (item[0] - sx) ** 2 + (item[1] - sy) ** 2 <= r2:
                        hit.append(item)
                    else:
                        nxt.append(item)
                if not hit:
                    hit = [rem[0]]
                    nxt = rem[1:]
                cx = sum(h[0] for h in hit) / len(hit)
                cy = sum(h[1] for h in hit) / len(hit)
                cnets = sorted({h[2] for h in hit})
                cnet_set = set(cnets)
                # Nearby blocking pads
                bpads = []
                for pad in P.d.get('pads', ()):
                    if lname != 'via' and lname not in (pad.get('layers') or ()):
                        continue
                    px, py = pad['pos']
                    d2 = (px - cx) ** 2 + (py - cy) ** 2
                    if d2 <= r2:
                        pnid = pad.get('net', 0)
                        pnm = P.nets[pnid]['name'] if pnid in P.nets else ''
                        lbl = f"{pad.get('ref', '?')}.{pad.get('num', '?')}" + (f"({pnm})" if pnm else "")
                        bpads.append((d2, lbl))
                bpads.sort(key=lambda t: (round(t[0], 4), t[1]))
                blocking_pads = [lbl for _, lbl in bpads[:8]]
                # Nearby blocking keepouts
                blocking_keepouts = []
                for kname, klays, nv, nt, (kx0, ky0, kx1, ky1) in ko_boxes:
                    if cx < kx0 - radius_mm or cx > kx1 + radius_mm or cy < ky0 - radius_mm or cy > ky1 + radius_mm:
                        continue
                    if lname == 'via' and not nv:
                        continue
                    if lname != 'via' and klays and lname not in klays:
                        continue
                    ls = ','.join(klays) if klays else 'all'
                    blocking_keepouts.append(f'{kname}[{ls}]')
                blocking_keepouts = sorted(set(blocking_keepouts))[:6]
                # Neighboring non-conflicting routed nets passing through the hotspot
                ci_c, cj_c = G.ij(cx, cy)
                i0_h, i1_h = ci_c - pad_c, ci_c + pad_c
                j0_h, j1_h = cj_c - pad_c, cj_c + pad_c
                bnets = []
                for other, sp in self.stamps.items():
                    if sp is None or not len(sp):
                        continue
                    onm = P.nets[other]['name'] if other in P.nets else str(other)
                    if onm in cnet_set:
                        continue
                    if ((sp[:, 1] >= j0_h) & (sp[:, 1] <= j1_h) & (sp[:, 3] >= i0_h) & (sp[:, 2] <= i1_h)).any():
                        bnets.append(onm)
                blocking_nets = sorted(set(bnets))[:8]
                clusters.append(dict(
                    x_mm=round(cx, 2), y_mm=round(cy, 2), layer=lname,
                    cells=len(hit), nets=cnets,
                    blocking_pads=blocking_pads,
                    blocking_keepouts=blocking_keepouts,
                    blocking_nets=blocking_nets,
                ))
                rem = nxt
        clusters.sort(key=lambda c: (-c['cells'], c['x_mm'], c['y_mm'], c['layer']))
        return dict(
            conflict_nets=len(bad),
            total_conflict_cells=total_cells,
            top_nets=top_nets[:top_k],
            hotspots=clusters[:top_k],
        )

    def _log_conflict_hotspots(self, tag, bad, it_num):
        rep = self.conflict_hotspots(bad)
        rep['iter'] = int(it_num)
        self.conflict_report = rep
        top_s = ', '.join(f"{t['net']}({t['cells']})" for t in rep['top_nets'][:8])
        self.log(f'{tag} at iter {it_num}: {rep["conflict_nets"]} conflicting nets ({rep["total_conflict_cells"]} cells); '
                 f'top nets: {top_s}')
        for h in rep['hotspots'][:6]:
            ns = ', '.join(h['nets'][:6]) + (f' +{len(h["nets"]) - 6}' if len(h['nets']) > 6 else '')
            extras = []
            if h.get('blocking_keepouts'):
                extras.append('keepouts: ' + ', '.join(h['blocking_keepouts'][:3]))
            if h.get('blocking_pads'):
                extras.append('pads: ' + ', '.join(h['blocking_pads'][:4]))
            if h.get('blocking_nets'):
                extras.append('nearby nets: ' + ', '.join(h['blocking_nets'][:4]))
            ext_s = (' | ' + '; '.join(extras)) if extras else ''
            self.log(f'  hotspot ({h["x_mm"]:.2f}, {h["y_mm"]:.2f}) mm on {h["layer"]}: '
                     f'{h["cells"]} cells [{ns}]{ext_s}')
        return rep

    def run(self, resume=None, save=None, initial_solution=None, optimize_only=False,
            stop_check=None, progress_cb=None):
        """resume: checkpoint from save_routes (skips negotiation, clean-up and smoothing); save: write one after
        smoothing; initial_solution + optimize_only: optimize existing unlocked routes without PathFinder rip-up;
        stop_check: optional callable returning True to stop early; progress_cb: optional callback(dict)."""
        M, p = self.m, self.p
        self.stopped = False
        self.baseline_shorts = M.prob.baseline_pad_shorts()
        if self.baseline_shorts:
            self.stats['baseline_pad_shorts'] = len(self.baseline_shorts)
            self.log(f'WARNING: {len(self.baseline_shorts)} pre-existing baseline pad-to-pad short(s) detected before routing:')
            for sh in self.baseline_shorts[:8]:
                lays = ','.join(sh['layers'])
                self.log(f"  baseline short: {sh['pad_a']} ({sh['net_a']}) overlaps {sh['pad_b']} ({sh['net_b']}) "
                         f"on {lays} at ({sh['pos'][0]:.2f}, {sh['pos'][1]:.2f}) mm (overlap {sh['overlap_mm']:.3f} mm)")
            if len(self.baseline_shorts) > 8:
                self.log(f'  ... +{len(self.baseline_shorts) - 8} more baseline short(s)')
        nets = list(M.route_nets)
        if p.order == 'small-first':
            def area(n):
                b = self.net_bbox.get(n, (0, 0, 0, 0))
                return (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
            nets.sort(key=area)
        if resume:
            self.load_routes(resume)
            self.history = []
            t_start = time.perf_counter()
            bad = {n: c for n in nets for c in [self.conflicts(n)] if c}
            if bad and p.best_effort:
                self.resolve_best_effort()
                bad = {}
            return self._post(nets, bad, t_start, progress_cb=progress_cb)
        if optimize_only:
            t_start = time.perf_counter()
            self.history = []
            if initial_solution is not None:
                self.load_solution(initial_solution)
            opt_nets = [n for n in nets if self.routes.get(n)]
            bad = {n: c for n in opt_nets for c in [self.conflicts(n)] if c}
            if bad and p.best_effort:
                self.resolve_best_effort()
                opt_nets = [n for n in opt_nets if self.routes.get(n)]
                bad = {}
            if not bad and p.smooth and opt_nets:
                self.smooth_all(opt_nets)
            return self._post(opt_nets, bad, t_start, progress_cb=progress_cb)
        t_start = time.perf_counter()
        if p.diff_pairs and M.prob.diff_pairs:
            from .diffpair import route_all_diff_pairs
            dp_res = route_all_diff_pairs(self)
            self.stats['diff_pairs_routed'] = sum(1 for r in dp_res if r.get('ok'))
            nets = [n for n in nets if n not in self.protected_nets]
        pres = p.pres0
        todo = nets
        self.history = []
        self.conflict_report = None
        bad = {}
        stuck, last_key, ripups, pour_rounds = 0, None, 0, 0
        last_rip_key, same_rip = None, 0
        rip_best_cells, rip_flat = None, 0
        best_pres_max_cells, plateau_streak, plateau_logged = None, 0, False
        for it in range(p.max_iter if nets else 0):
            if stop_check is not None and stop_check():
                self.stopped = True
                self.log(f'stopped by caller before iter {it + 1}')
                break
            t0 = time.perf_counter()
            batches = self.make_batches(todo)
            for b in batches:
                if stop_check is not None and stop_check():
                    self.stopped = True
                    break
                self.route_batch(b, pres)
            bad = {}
            for net in nets:
                c = self.conflicts(net)
                if c:
                    bad[net] = c
            ncells = sum(len(c) for c in bad.values())
            dt = time.perf_counter() - t0
            rec = dict(iter=it + 1, routed=len(todo), batches=len(batches), conflict_nets=len(bad),
                       conflict_cells=ncells, unrouted_nets=len(self.unrouted), seconds=dt, pres=pres)
            self.history.append(rec)
            self.log(f'iter {it + 1:2d}: rerouted {len(todo):3d} nets in {len(batches):3d} batches, {len(bad):3d} in '
                     f'conflict ({ncells} cells), {len(self.unrouted)} with unrouted islands, pres {pres:.2f}, '
                     f'{dt:.1f} s')
            if progress_cb is not None:
                progress_cb(dict(stage='negotiate', max_iter=p.max_iter, total_nets=len(nets), **rec))
            if self.stopped:
                break
            if p.neck_down == 0 and M.NV > 1 and self.unrouted:
                trapped = [n for n in sorted(self.unrouted) if not self.net_allows_neck(n)]
                if trapped:
                    for n in trapped:
                        self._neck_ok_cache[n] = True
                        self._S.pop(n, None)
                    self.log(f'neck-down fallback enabled for {len(trapped)} trapped net(s): '
                             f'{self._fmt_nets(trapped)}')
                    todo = [n for n in nets if n in bad or n in trapped]
                    continue
            if not bad and p.pour_guard and pour_rounds < p.pour_rounds:
                cutters = self.pour_cutters() if self.m.pour_layers else set()
                starvers, pads = self.spoke_starvers()
                if cutters or starvers:
                    pour_rounds += 1
                    pad_desc = ''
                    if pads and hasattr(self, '_spoke_meta'):
                        pitems = []
                        for pk in pads[:4]:
                            pm = self._spoke_meta[pk]
                            pitems.append(f"{pm['ref']}.{pm['num']}@{pm['pos'][0]:.2f},{pm['pos'][1]:.2f}({pm['layer']})")
                        if len(pads) > 4:
                            pitems.append(f'+{len(pads) - 4}')
                        pad_desc = f' [{", ".join(pitems)}]'
                    self.log(f'pour split by {self._fmt_nets(cutters)}, thermal spokes of {len(pads)} pads{pad_desc} '
                             f'blocked by {self._fmt_nets(starvers)}: history, re-route (round {pour_rounds})')
                    for net in cutters:
                        self.pour_history(net)
                    self.spoke_history(p.pour_cut_hist, pads=pads)
                    self.hist_changed()
                    todo = [n for n in nets if n in cutters | starvers]
                    continue
            if not bad:
                break
            # Plateau / stall detector at pres_max (requires >= 5% or >= 4-cell drop to reset streak so 1-cell jitter
            # does not delay plateau detection for dozens of iterations)
            if p.plateau_iters > 0 and pres >= p.pres_max:
                drop_need = max(4, int(0.05 * best_pres_max_cells)) if best_pres_max_cells is not None else 1
                if best_pres_max_cells is None or ncells <= best_pres_max_cells - drop_need:
                    best_pres_max_cells = ncells
                    plateau_streak = 0
                else:
                    if ncells < best_pres_max_cells:
                        best_pres_max_cells = ncells
                    plateau_streak += 1
                if plateau_streak >= p.plateau_iters:
                    if not plateau_logged or p.plateau_stop:
                        self._log_conflict_hotspots('plateau detected', bad, it + 1)
                        plateau_logged = True
                    if p.plateau_stop:
                        self.log(f'plateau-stop: exiting negotiation after {plateau_streak} flat iterations at pres_max')
                        break
                    plateau_streak = 0
            for net, cells in bad.items():
                for c in cells:
                    if c[0] == 't':
                        self.hist_trk[c[1]].reshape(-1)[c[2]] += p.hist_inc
                    else:
                        vt = c[2] if len(c) > 2 else 0
                        self.hist_via_vt[vt].reshape(-1)[c[1]] += p.hist_inc
            self.hist_changed()
            pres = min(pres * p.pres_mult, p.pres_max)
            todo = [n for n in nets if n in bad]
            # M8 rip-up and retry: the same few nets stuck in conflict at full pressure (or oscillating on a flat
            # conflict-cell plateau for ripup_plateau iterations at pres_max) -> rip up stuck nets (up to
            # ripup_max_nets worst nets when oscillating across 4-12+ nets) and the nets in their way, routing
            # the stuck ones first, then the ripped-up ones around them.
            key = tuple(sorted(bad))
            stuck = stuck + 1 if key == last_key else 0
            last_key = key
            if pres >= p.pres_max:
                rip_drop = max(4, int(0.05 * rip_best_cells)) if rip_best_cells is not None else 1
                if rip_best_cells is None or ncells <= rip_best_cells - rip_drop:
                    rip_best_cells = ncells
                    rip_flat = 0
                else:
                    if ncells < rip_best_cells:
                        rip_best_cells = ncells
                    rip_flat += 1
            else:
                rip_best_cells = None
                rip_flat = 0
            plateau_rip = (p.ripup_plateau > 0 and rip_flat >= p.ripup_plateau)
            exact_rip = (stuck >= p.ripup_after and len(bad) <= p.ripup_max_nets)
            if p.ripup and pres >= p.pres_max and (exact_rip or plateau_rip):
                if len(bad) <= p.ripup_max_nets:
                    rip_bad = bad
                else:
                    top_ids = [nid for nid, _ in sorted(bad.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:p.ripup_max_nets]]
                    rip_bad = {nid: bad[nid] for nid in top_ids}
                rip_key = tuple(sorted(rip_bad))
                blk = set()
                for net, cells in rip_bad.items():
                    blk |= self.blockers(net, cells)
                blk -= set(rip_bad) | self.protected_nets
                same_rip = (same_rip + 1) if (last_rip_key is not None and (rip_key == last_rip_key or bool(set(rip_key) & set(last_rip_key)))) else 1
                last_rip_key = rip_key
                if not blk or same_rip >= 2:
                    # Pure mutual pinch, protected-only blocker, or repeated stall: include nearby non-protected
                    # nets within 1.5 mm (2.5 mm on further retries) so rip-up can open a corridor around the pinch.
                    rad = 1.5 if same_rip <= 3 else 2.5
                    for cells in rip_bad.values():
                        blk |= self.nearby_nets(cells, rad)
                    blk -= set(rip_bad) | self.protected_nets
                ripups += 1
                order = [n for n in nets if n in rip_bad] + [n for n in nets if n in blk]
                why_rip = 'plateau' if (plateau_rip and not exact_rip) else 'stuck'
                self.log(f'rip-up {ripups} ({why_rip}): {len(rip_bad)} stuck nets {self._fmt_nets(rip_bad)}, '
                         f'{len(blk)} nets in their way {self._fmt_nets(blk)}, re-routed stuck first')
                for n in order:
                    self.stamp(n, -1)
                for n in order:
                    self.route_batch([n], pres)
                self.stats['ripups'] = ripups
                stuck = 0
                rip_flat = 0
                rip_best_cells = None
                todo = [n for n in nets if self.conflicts(n)]
                if not todo:
                    bad = {}
                    break
        if bad and not plateau_logged:
            self._log_conflict_hotspots('residual conflicts', bad, len(self.history))
        if not bad and p.pour_guard and pour_rounds >= p.pour_rounds:
            rem_starvers, rem_pads = self.spoke_starvers()
            if rem_pads and hasattr(self, '_spoke_meta'):
                cur_sp = self.thermal_spokes()
                for pk in rem_pads:
                    pm = self._spoke_meta[pk]
                    net_nm = self._net_label(pm['net'])
                    hint = (' (elongated oval/shield PTH: consider solid zone_connect 2 if soldering allows)'
                            if pm.get('aspect', 1.0) >= 1.35 else '')
                    self.log(f"warning: thermal spoke ripup exhausted ({pour_rounds} rounds) for "
                             f"{pm['ref']}.{pm['num']} ({net_nm}) at ({pm['pos'][0]:.2f}, {pm['pos'][1]:.2f}) mm "
                             f"on {pm['layer']}: {cur_sp[pk]}/{self._spoke_inherent[pk]} free spokes, "
                             f"blocked by {self._fmt_nets(rem_starvers)}{hint}")
        if bad and p.best_effort:
            self.resolve_best_effort()
            nets = [n for n in nets if self.routes.get(n)]
            bad = {}
        if not bad and p.pour_guard and self.m.pour_layers:
            if p.ripup and not self.stopped:
                self.pour_repair(nets)
            self.pour_ok()                      # guard baseline for every later pass
            self.log(f'guards: pour fill islands holding their net {self._pour_base[0]}, '
                     f'{len(self._pour_base[1])} thermal pads, {sum(1 for x in self._pour_base[1] if x < 2)} with < 2 '
                     f'free spokes')
        if not bad and p.cleanup and not self.stopped:
            if self.phys and (self.phys.get('xtal_profiles') or self.phys.get('sw_profiles')):
                from .physroute import stamp_routed_keepaway
                stamp_routed_keepaway(self)
            if progress_cb is not None:
                progress_cb(dict(stage='cleanup', total_nets=len(nets)))
            t0 = time.perf_counter()
            n = self.cleanup(nets)
            self.stats['cleanup_s'] = time.perf_counter() - t0
            self.log(f'clean-up: {n} of {len(nets)} nets rerouted shorter, {self.stats["cleanup_s"]:.1f} s')
        if not bad and p.smooth and not self.stopped:
            if progress_cb is not None:
                progress_cb(dict(stage='smooth', total_nets=len(nets)))
            t0 = time.perf_counter()
            n0, n1 = self.smooth_all(nets)
            self.stats['smooth_s'] = time.perf_counter() - t0
            self.log(f'smoothing: {n0} -> {n1} track segments, {self.stats["smooth_s"]:.1f} s')
        if save:
            self.save_routes(save)
        return self._post(nets, bad, t_start, progress_cb=progress_cb, stop_check=stop_check)

    def _post(self, nets, bad, t_start, progress_cb=None, stop_check=None):
        """Passes after negotiation, clean-up and smoothing: polish, then the post-route optimizer (optimize.py)."""
        p = self.p
        if not bad and (p.polish or p.clean) and p.pour_guard and not hasattr(self, '_pour_base'):
            self.pour_ok()                      # resumed run: guard baseline here
        if not bad and p.polish and not self.stopped:
            t0 = time.perf_counter()
            passes_run = 0
            for ps_ in range(p.polish_passes):
                if stop_check is not None and stop_check():
                    self.stopped = True
                    break
                if self.phys and (self.phys.get('xtal_profiles') or self.phys.get('sw_profiles')):
                    from .physroute import stamp_routed_keepaway
                    stamp_routed_keepaway(self)
                if progress_cb is not None:
                    progress_cb(dict(stage='polish', pass_num=ps_ + 1, polish_passes=p.polish_passes, total_nets=len(nets)))
                n0, n1, nb = self.polish(nets)
                passes_run += 1
                rel_gain = (n0 - n1) / n0 if n0 > 1e-9 else 0.0
                self.log(f'polish pass {ps_ + 1}: {nb} of {len(nets)} nets re-routed cleaner, cost {n0:.0f} -> {n1:.0f}')
                if nb == 0:
                    break
                if p.polish_min_gain > 0.0 and ps_ + 1 < p.polish_passes and rel_gain < p.polish_min_gain:
                    self.log(f'polish early-stop after pass {ps_ + 1}: relative cost drop '
                             f'{rel_gain * 100:.2f}% < {p.polish_min_gain * 100:.1f}%')
                    break
            self.stats['polish_passes_run'] = passes_run
            if p.neg_polish:
                from .repath import negotiated_polish
                st = negotiated_polish(self, nets, iters=p.neg_polish_iters)
                self.stats.update({f'negpolish_{k}': v for k, v in st.items() if not isinstance(v, list)})
                self.log(f'negotiated polish: {st}')
            if p.repath:
                from .repath import repath as _repath
                st = _repath(self, nets, short_mm=p.repath_short_mm, hop_mm=p.repath_hop_mm, rounds=p.repath_rounds,
                             max_group=p.repath_max_group)
                self.stats.update({f'repath_{k}': v for k, v in st.items()})
                self.log(f'repath: {st}')
            if p.pad_axis:
                n = self.center_pad_ends(nets)
                self.log(f'pad centring: {n} track ends extended to their pad centre')
            if p.clean:
                from .optimize import clean
                t1 = time.perf_counter()
                nj, nc, ns_ = clean(self, nets, p.jog_mm, p.chamfer_mm, p.stair_mm)
                self.log(f'clean-up geometry: {ns_} staircases straightened, {nj} jogs removed, {nc} corners chamfered, '
                         f'{time.perf_counter() - t1:.1f} s')
            if p.widen_necks:
                from .optimize import widen_necks
                t1 = time.perf_counter()
                nr_w, nc_w = widen_necks(self, nets)
                self.stats['necks_widened'], self.stats['neck_cells_widened'] = nr_w, nc_w
                if nr_w:
                    self.log(f'neck widening: {nr_w} necked runs ({nc_w} cells) restored to nominal width, '
                             f'{time.perf_counter() - t1:.1f} s')
            if p.bus_space:
                from .optimize import space_buses
                t1 = time.perf_counter()
                nb_, nm_ = space_buses(self, nets, gap_mm=p.bus_max_gap_mm)
                self.stats['bus_spaced'], self.stats['bus_moves'] = nb_, nm_
                self.log(f'bus spacing: {nb_} buses evened, {nm_} pieces moved, {time.perf_counter() - t1:.1f} s')
            if p.clean or p.pad_center:
                from .optimize import center_smd_jumpers
                nj_c = center_smd_jumpers(self, nets)
                self.stats['smd_jumpers_centered'] = nj_c
                if nj_c:
                    self.log(f'SMD jumper centering: {nj_c} pad-to-pad jumpers centered')
            if p.pad_center:
                nc_p = self.center_all_pad_ends(nets)
                self.stats['pad_ends_centered'] = nc_p
                if nc_p:
                    self.log(f'pad center snap: {nc_p} track ends snapped to pad center')
            if p.reduce_vias and not self.stopped:
                from .optimize import reduce_vias as _reduce_vias
                t1 = time.perf_counter()
                vr, vp = _reduce_vias(self, nets)
                self.stats['vias_reduced'], self.stats['via_reduce_pairs'] = vr, vp
                if vr:
                    self.log(f'via reduction: {vr} vias eliminated ({vp} cooperative swaps), {time.perf_counter() - t1:.1f} s')
            self.stats['polish_s'] = time.perf_counter() - t0
            self.log(f'polish: {self.stats["polish_s"]:.1f} s')
        elif not bad and p.clean:
            from .optimize import clean
            t1 = time.perf_counter()
            nj, nc, ns_ = clean(self, nets, p.jog_mm, p.chamfer_mm, p.stair_mm)
            self.log(f'clean-up geometry: {ns_} staircases straightened, {nj} jogs removed, {nc} corners chamfered, '
                     f'{time.perf_counter() - t1:.1f} s')
        if not bad and p.length_tune and (self.m.prob.diff_pairs or getattr(self.m.prob, 'series_diff_pairs', None) or self.m.prob.length_groups):
            from .length_tune import tune_all
            t1 = time.perf_counter()
            lt = tune_all(self)
            self.stats['length_tune_s'] = time.perf_counter() - t1
            self.stats['length_tuned_pairs'] = len(lt['pairs'])
            self.stats['length_tuned_series_pairs'] = len(lt.get('series_pairs', ()))
            self.stats['length_tuned_groups'] = len(lt['groups'])
        bad = {n: c for n in self.m.route_nets for c in [self.conflicts(n)] if c}
        self.stats['total_s'] = time.perf_counter() - t_start
        self.final_conflicts = bad
        # 25 Oct: a pour-net pour left in more pieces than on the unrouted board is a failed route too (KiCad: an
        # unconnected zone). The negotiation's pour rounds can run out with the split in place, and the post-route
        # guards then only keep it from getting worse; report it so the caller retries (route.py exit 1)
        self.pour_split = False
        if not bad and p.pour_guard and self.m.pour_layers:
            if self.pour_cutters():
                self.pour_split = True
                self.stats['pour_split'] = 1
                self.log(f'pour split at the end: cut by {self._fmt_nets(self.pour_cutters())}')
        return not bad and not self.pour_split

    # ------------------------------------------------------------------ clean-up
    def _diff_pair_sym_penalty(self, net, segs=None, vias=None):
        """Extra cost (mm) penalizing asymmetric layer/via splits between legs of a fallback diff pair."""
        if net not in self.fallback_diff_pairs:
            return 0.0
        mate = self.fallback_diff_pairs[net]
        mate_layers = self.net_used_layers(mate)
        if not mate_layers:
            return 0.0
        if segs is None or vias is None:
            segs, vias = self.net_geometry(net)
        tot = 0.0
        lpen = float(self.p.diff_pair_layer_pen)
        if lpen > 1.0:
            for (li, x1, y1, x2, y2, _) in segs:
                if li not in mate_layers:
                    tot += math.hypot(x2 - x1, y2 - y1) * (lpen - 1.0)
        vpen = float(self.p.diff_pair_via_sym_pen)
        if vpen > 0.0:
            tot += vpen * abs(len(vias) - self.net_via_count(mate))
        return tot

    def route_cost(self, net):
        """Track length + vias * via_cost of the net's current routes (mm)."""
        segs, vias = self.net_geometry(net)
        return sum(np.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in segs) + len(vias) * self.job_via_cost(net) \
            + self.phys_extra_cost(net) + self._diff_pair_sym_penalty(net, segs, vias)

    def pour_base(self):
        """[nr, ny, nx] float32: pour_penalty inside the pours that count as planes (other nets' tracks there split
        the pour), 0 elsewhere. It is the floor of the history map (negotiation adds to it, clean-up resets to it)."""
        M, G, p = self.m, self.m.grid, self.p
        base = np.zeros((M.nr, G.ny, G.nx), np.float32)
        if p.pour_penalty <= 0:
            return base
        for net, layers in M.pour_layers.items():
            for (L, reg) in M.planes.get(net, []):
                if L not in layers:
                    continue
                li = M.rl.index(L)
                i0, j0, i1, j1 = G.window(*geom.bbox(reg['outer']))
                _, ins, _ = M.region_dist((i0, j0, i1, j1), reg)
                base[li, j0:j1, i0:i1] = np.maximum(base[li, j0:j1, i0:i1], ins * np.float32(p.pour_penalty))
        return base

    def cleanup(self, nets):
        self.hist_trk[:] = self.base_hist
        self.hist_via_vt[:] = 0
        self.hist_changed()
        better = 0
        for net in nets:
            if net in self.protected_nets:
                continue
            old_routes, old_unr = list(self.routes[net]), self.unrouted.get(net)
            old_cost = self.route_cost(net)
            self.route_batch([net], self.p.cleanup_pres)
            if self.conflicts_near(net) or self.unrouted.get(net) != old_unr or self.route_cost(net) > old_cost + 1e-9 \
                    or not self.pour_ok():
                self.stamp(net, -1)
                self.routes[net] = old_routes
                self._set_unrouted(net, old_unr or [])
                self.stamp(net, +1)
            elif self.route_cost(net) < old_cost - 1e-9:
                better += 1
        return better

    # ------------------------------------------------------------------ polish
    def fixed_masks(self, net):
        """{(li, cell): mask} for attach cells on the net's locked straight track bodies: branch off / join them only
        perpendicularly (bit k = step k allowed). Pads, vias, off-grid-angle tracks and free track ends are absent
        (any direction)."""
        if net in self._fmask:
            return self._fmask[net]
        M, G = self.m, self.m.grid
        out, anyc = {}, set()
        for isl in M.net_islands[net]:
            items = [M.items[i] for i in isl['items']]
            for it in items:
                if it['layer'] not in M.rl:
                    continue
                li = M.rl.index(it['layer'])
                i0, j0, i1, j1 = G.window(*geom.bbox(it['pts'], it['r']))
                X, Y = G.coords(i0, j0, i1, j1)
                d = geom.prim_dist(X, Y, it['pts'], it['r'])
                jj, ii = np.nonzero(d <= -ATTACH_DEPTH)
                cells = ((jj + j0) * G.nx + (ii + i0)).tolist()
                k = axis_k(it) if it['kind'] == 'track' else None
                if k is None:
                    anyc.update((li, c) for c in cells)
                    continue
                ends = []
                for e in it['pts']:
                    ex, ey = np.array([e[0]]), np.array([e[1]])
                    if not any(o is not it and o['layer'] == it['layer'] and
                               geom.prim_dist(ex, ey, o['pts'], o['r'])[0] <= 1e-6 for o in items):
                        ends.append(e)
                xs, ys = X[jj, ii], Y[jj, ii]
                near = np.zeros(len(cells), bool)
                for (ex, ey) in ends:
                    near |= np.hypot(xs - ex, ys - ey) <= it['r'] + G.g
                for c, nr in zip(cells, near.tolist()):
                    if nr:
                        anyc.add((li, c))
                    else:
                        out[(li, c)] = out.get((li, c), 0xFF) & PERP[k]
        for key in anyc:
            out.pop(key, None)
        self._fmask[net] = out
        return out

    def path_masks(self, path):
        """{(li, cell): mask} for interior cells of a routed path's straight runs (perpendicular branching only;
        no branching at bends). Vias, width changes and the path's end cells are left open."""
        M, N, nx = self.m, self.N, self.m.grid.nx
        plane = M.nr * M.NV
        s_arr, c_arr = (path // N).tolist(), (path % N).tolist()
        n = len(path)
        out = {}
        for m in range(1, n - 1):
            s, c = s_arr[m], c_arr[m]
            if s >= plane:
                continue
            ks = []
            for a, b in ((m - 1, m), (m, m + 1)):
                if s_arr[a] != s_arr[b] or c_arr[a] == c_arr[b]:
                    ks = None
                    break
                ks.append(STEP_K[(c_arr[b] % nx - c_arr[a] % nx, c_arr[b] // nx - c_arr[a] // nx)])
            if ks is None:
                continue
            out[(s // M.NV, c)] = PERP[ks[0]] & PERP[ks[1]]
        return out

    def pol_job_masks(self, job, pm, pad=True):
        """Polish job masks: branch masks (pm); with pad_axis, every axis-aligned non-round pad among the sources /
        targets is reached through its approach cells instead of its own cells: cells on the pad's grid centre lines,
        pad_approach mm outside its edge, arrived at heading into the pad (targets) or left heading out of it
        (sources). The straight tail from there to the pad centre is added to the path afterwards (pol_finish)."""
        src, tgt = np.asarray(job.src, np.int64), np.asarray(job.tgt, np.int64)
        sm, tm = self.lookup_masks(pm, src), self.lookup_masks(pm, tgt, True)
        job.tails = None
        if self.p.pad_axis and pad:
            acc = self.pad_access(job.net)
            if acc:
                M, N = self.m, self.N
                tails = {}

                def apply(st, m, outward):
                    key = ((st // N) // M.NV) * N + st % N
                    m = np.full(len(st), 0xFF, np.uint8) if m is None else m
                    ks = set(key.tolist())
                    drop = np.zeros(len(st), bool)
                    add_s, add_m = [], []
                    for P in acc:
                        if not (P['cells'] & ks):
                            continue
                        got = []
                        for (li, ac, kin, tail) in P['entries']:
                            for v in range(M.NV):
                                if self.cells_free(job.net, li, v, [ac] + tail):
                                    sst = (li * M.NV + v) * N + ac
                                    got.append(sst)
                                    add_m.append(1 << (REV[kin] if outward else kin))
                                    tails[sst] = [(li * M.NV + v) * N + c for c in tail]
                        if got:
                            add_s += got
                            drop |= np.isin(key, np.fromiter(P['cells'], np.int64, len(P['cells'])))
                    if not add_s:
                        return st, m
                    return (np.concatenate([st[~drop], np.array(add_s, np.int64)]),
                            np.concatenate([m[~drop], np.array(add_m, np.uint8)]))
                src2, sm2 = apply(src, sm, True)
                if len(tgt):
                    tgt2, tm2 = apply(tgt, tm, False)
                else:
                    tgt2, tm2 = tgt, tm
                if len(src2) and (len(tgt2) or job.plane):
                    src, sm, tgt, tm = src2, sm2, tgt2, tm2
                    job.tails = tails
        elif self.p.pad_center and pad:
            pcent = self.pad_center_map(job.net)
            if pcent:
                M, N = self.m, self.N
                tr_keys = {li * N + c for (li, c) in (pm or ())}

                def apply_center(st, m):
                    if not len(st):
                        return st, m
                    key = ((st // N) // M.NV) * N + st % N
                    ks = set(key.tolist())
                    drop_keys = set()
                    for PE in pcent:
                        ck = PE['center']
                        if ck not in ks:
                            continue
                        li = PE['li']
                        cc = ck % N
                        if not any(self.cells_free(job.net, li, v, [cc]) for v in range(M.NV)):
                            continue
                        # Drop non-center attach cells of this pad (keep center cell and any routed-track cells)
                        drop_keys |= (PE['cells'] - {ck}) - tr_keys
                    if not drop_keys:
                        return st, m
                    keep = ~np.isin(key, np.fromiter(drop_keys, np.int64, len(drop_keys)))
                    if not keep.any():
                        return st, m
                    return st[keep], (m[keep] if m is not None else None)

                src2, sm2 = apply_center(src, sm)
                tgt2, tm2 = apply_center(tgt, tm)
                if len(src2) and (len(tgt2) or job.plane):
                    src, sm, tgt, tm = src2, sm2, tgt2, tm2
        job.src, job.tgt = src, tgt
        job.smask, job.tmask = sm, tm

    def pol_finish(self, job):
        """Add the pad tails of a polish path that starts / ends at a pad approach cell."""
        t = getattr(job, 'tails', None)
        if not t or not len(job.path):
            return job.path
        p = job.path.tolist()
        if p[-1] in t:
            p = p + t[p[-1]]
        if p[0] in t:
            p = t[p[0]][::-1] + p
        job.path = np.array(p, np.int64)
        return job.path

    def cells_free(self, net, li, v, cells):
        M = self.m
        rc = M.net_rcs[net][v]
        c = np.asarray(cells, np.int64)
        o = M.own_trk[rc, li].reshape(-1)[c]
        return bool((((o == -1) | (o == net)) & (self.cnt_trk[rc, li].reshape(-1)[c] == 0)).all())

    def pad_access(self, net):
        """Per lined pad of the net (see pad_lines): {'cells': its attach keys li * N + cell, 'entries': [(li,
        approach cell, inward step k, tail cells from the approach cell (exclusive) to the centre cell)]}."""
        if not hasattr(self, '_padacc'):
            self._padacc = {}
        if net in self._padacc:
            return self._padacc[net]
        lines, drop = self.pad_lines(net)
        M, G, N = self.m, self.m.grid, self.N
        nx, ny = G.nx, G.ny
        m = max(1, int(round(self.p.pad_approach / G.g)))
        bypad = defaultdict(set)
        for k in list(lines) + drop.tolist():
            bypad[self._pad_id[(net, k)]].add(k)
        out = []
        for pid, keys in bypad.items():
            ic, jc, li = pid[1], pid[2], pid[3]
            cells = {k % N for k in keys}
            row = sorted(c % nx for c in cells if c // nx == jc)
            col = sorted(c // nx for c in cells if c % nx == ic)
            ents = []
            centre = jc * nx + ic
            if centre not in cells:
                continue
            if row:
                ia, ib = row[0], row[-1]
                if ib + m < nx:            # approach from +x, moving -x (k 1)
                    ents.append((li, jc * nx + ib + m, 1, [jc * nx + i for i in range(ib + m - 1, ic - 1, -1)]))
                if ia - m >= 0:            # from -x, moving +x (k 0)
                    ents.append((li, jc * nx + ia - m, 0, [jc * nx + i for i in range(ia - m + 1, ic + 1)]))
            if col:
                ja, jb = col[0], col[-1]
                if jb + m < ny:            # from +y, moving -y (k 3)
                    ents.append((li, (jb + m) * nx + ic, 3, [j * nx + ic for j in range(jb + m - 1, jc - 1, -1)]))
                if ja - m >= 0:            # from -y, moving +y (k 2)
                    ents.append((li, (ja - m) * nx + ic, 2, [j * nx + ic for j in range(ja - m + 1, jc + 1)]))
            if ents:
                out.append(dict(cells={li * N + c for c in cells}, entries=ents))
        self._padacc[net] = out
        return out

    def pad_lines(self, net):
        """({li * N + cell: axis mask}, drop keys) for the net's axis-aligned, non-round pads on routing layers: cells
        on the grid row / column nearest the pad centre (mask: steps along that line, bits 0-1 = x, 2-3 = y); the
        pad's other attach cells are 'drop' (only for pads that have line cells)."""
        if not hasattr(self, '_padlines'):
            self._padlines = {}
        if net in self._padlines:
            return self._padlines[net]
        M, G, N = self.m, self.m.grid, self.N
        allc = set()
        for a in M.attach[net]:
            for c in np.asarray(a).tolist():
                allc.add(((c // N) // M.NV) * N + c % N)
        lines, drop = {}, []
        self._pad_of = getattr(self, '_pad_of', {})
        for isl in M.net_islands[net]:
            for i in isl['items']:
                it = M.items[i]
                if it['kind'] != 'pad' or it['layer'] not in M.rl or len(it['pts']) < 2:
                    continue
                q = np.asarray(it['pts'], float)
                e = np.diff(np.vstack([q, q[:1]]) if len(q) > 2 else q, axis=0)
                if not np.all((np.abs(e[:, 0]) < 1e-6) | (np.abs(e[:, 1]) < 1e-6)):
                    continue                                      # rotated pad: no grid centre lines
                li = M.rl.index(it['layer'])
                x0, y0, x1, y1 = geom.bbox(it['pts'], it['r'])
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                ic, jc = G.ij(cx, cy)
                i0, j0, i1, j1 = G.window(x0, y0, x1, y1)
                X, Y = G.coords(i0, j0, i1, j1)
                d = geom.prim_dist(X, Y, it['pts'], it['r'])
                jj, ii = np.nonzero(d <= -ATTACH_DEPTH)
                cells = [(int(a + i0), int(b + j0)) for a, b in zip(ii, jj)]
                keys = [li * N + b * G.nx + a for a, b in cells]
                on = {}
                for (a, b), k in zip(cells, keys):
                    if k not in allc:
                        continue
                    m = (0b0011 if b == jc else 0) | (0b1100 if a == ic else 0)
                    if m:
                        on[k] = m
                if not on:
                    continue
                self._pad_id = getattr(self, '_pad_id', {})
                for (a, b), k in zip(cells, keys):
                    if k in allc:
                        self._pad_id[(net, k)] = (i, ic, jc, li)
                    if k in on:
                        lines[k] = lines.get(k, 0) | on[k]
                        self._pad_of[(net, k)] = (ic, jc)
                    elif k in allc:
                        drop.append(k)
        drop = np.array(sorted(set(drop) - set(lines)), np.int64)
        self._padlines[net] = (lines, drop)
        return lines, drop

    def pad_center_map(self, net):
        """Per pad on routing layers (PTH of any size, or SMD <= 4 mm): {'cells': set(li*N+c), 'center': li*N+cc,
        'li': li, 'ic': ic, 'jc': jc, 'pos': (cx, cy), 'pth': bool}. Cached per net."""
        if not hasattr(self, '_padcent'):
            self._padcent = {}
        if net in self._padcent:
            return self._padcent[net]
        M, G, N, P = self.m, self.m.grid, self.N, self.m.prob
        allc = set()
        for a in M.attach[net]:
            for c in np.asarray(a).tolist():
                allc.add(((c // N) // M.NV) * N + c % N)
        pth_refs = {(p['ref'] + '.' + p['num']) for p in P.d['pads']
                    if p['net'] == net and (p.get('plated') or p.get('kind') == 'pth')}
        out = []
        by_key = {}
        for isl in M.net_islands[net]:
            for i in isl['items']:
                it = M.items[i]
                if it['kind'] != 'pad' or it['layer'] not in M.rl:
                    continue
                li = M.rl.index(it['layer'])
                x0, y0, x1, y1 = geom.bbox(it['pts'], it['r'])
                is_pth = it.get('ref', '') in pth_refs
                if not is_pth:
                    if self.p.pad_center < 2 or max(x1 - x0, y1 - y0) > 4.0:
                        continue                              # pad_center=1: PTH only; pad_center=2: also SMD <= 4 mm
                cx, cy = it['pos'] if it.get('pos') else ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
                ic, jc = G.ij(cx, cy)
                if not (0 <= ic < G.nx and 0 <= jc < G.ny):
                    continue
                cc = jc * G.nx + ic
                ck = li * N + cc
                if ck not in allc:
                    continue
                i0, j0, i1, j1 = G.window(x0, y0, x1, y1)
                X, Y = G.coords(i0, j0, i1, j1)
                d = geom.prim_dist(X, Y, it['pts'], it['r'])
                jj, ii = np.nonzero(d <= 0.0)
                pcells = {li * N + (int(b + j0) * G.nx + int(a + i0)) for a, b in zip(ii, jj)}
                pcells = (pcells & allc) | {ck}
                rec = dict(cells=pcells, center=ck, li=li, ic=ic, jc=jc, pos=(cx, cy), pth=is_pth)
                out.append(rec)
                for k in pcells:
                    by_key[k] = rec
        self._padcent[net] = out
        if not hasattr(self, '_padcent_key'):
            self._padcent_key = {}
        self._padcent_key[net] = by_key
        return out

    def center_all_pad_ends(self, nets):
        """Post-polish/bus-space pass: extend any path end terminating inside a pad off-center to the pad's
        grid center cell along an octilinear path inside the pad copper. Reverted per net on any conflict."""
        M, G, N, nx = self.m, self.m.grid, self.N, self.m.grid.nx
        plane = M.nr * M.NV
        total = 0
        for net in nets:
            if not self.routes[net] or self.frozen(net):
                continue
            pcent = self.pad_center_map(net)
            if not pcent:
                continue
            by_key = self._padcent_key[net]
            old = list(self.routes[net])
            self.stamp(net, -1)
            new, n_ext = [], 0
            for path in old:
                p = [int(x) for x in path]
                for end in (1, 0):
                    if len(p) < 2:
                        break
                    b = p[-1] if end else p[0]
                    sb = b // N
                    if sb >= plane:
                        continue
                    cb = b % N
                    li, v = sb // M.NV, sb % M.NV
                    key = li * N + cb
                    PE = by_key.get(key)
                    if PE is None or key == PE['center']:
                        continue
                    ic, jc = PE['ic'], PE['jc']
                    rc = M.net_rcs[net][v]
                    own, cnt = M.own_trk[rc, li].reshape(-1), self.cnt_trk[rc, li].reshape(-1)
                    # Try straight-first and diag-first octilinear extension inside pad copper to (ic, jc)
                    ext = None
                    for var in (1, 0):
                        pts = self.octi_cells((cb % nx, cb // nx), (ic, jc), var)
                        if not pts:
                            continue
                        cs = [y * nx + x for (x, y) in pts]
                        if all((li * N + c in PE['cells']) and (own[c] == -1 or own[c] == net) and cnt[c] == 0
                               for c in cs):
                            ext = [sb * N + c for c in cs]
                            break
                    if ext:
                        n_ext += 1
                        p = p + ext if end else ext[::-1] + p
                new.append(np.array(p, np.int64))
            self.routes[net] = new
            self.stamp(net, +1)
            if self.conflicts_near(net) or not self.pour_ok():
                self.stamp(net, -1)
                self.routes[net] = old
                self.stamp(net, +1)
            else:
                total += n_ext
        return total

    def center_pad_ends(self, nets):
        """After the polish: extend every path end that arrived along a pad's centre line on into the pad, cell by
        cell while legal, to the cell nearest the pad centre. Reverted per net on any conflict. Returns the number of
        extended ends."""
        M, N, nx = self.m, self.N, self.m.grid.nx
        plane = M.nr * M.NV
        total = 0
        for net in nets:
            if not self.routes[net] or self.frozen(net):
                continue
            lines, _ = self.pad_lines(net)
            if not lines:
                continue
            old = list(self.routes[net])
            self.stamp(net, -1)
            new, n_ext = [], 0
            for path in old:
                p = [int(x) for x in path]
                for end in (1, 0):                      # 1: last cell, 0: first cell
                    if len(p) < 2:
                        break
                    a, b = (p[-2], p[-1]) if end else (p[1], p[0])
                    sa, sb = a // N, b // N
                    if sa != sb or sb >= plane:
                        continue
                    ca, cb = a % N, b % N
                    li = sb // M.NV
                    key = li * N + cb
                    if key not in lines:
                        continue
                    ic, jc = self._pad_of[(net, key)]
                    di_, dj_ = cb % nx - ca % nx, cb // nx - ca // nx
                    if (di_ != 0) == (dj_ != 0):
                        continue                        # diagonal arrival
                    rc = M.net_rcs[net][sb % M.NV]
                    own, cnt = M.own_trk[rc, li].reshape(-1), self.cnt_trk[rc, li].reshape(-1)
                    ext = []
                    c = cb
                    while True:
                        i, j = c % nx, c // nx
                        if (di_ and i == ic) or (dj_ and j == jc):
                            break
                        if di_ and (ic - i) * di_ < 0 or dj_ and (jc - j) * dj_ < 0:
                            break                       # moving away from the centre
                        nc = c + di_ + dj_ * nx
                        if li * N + nc not in lines or not (own[nc] == -1 or own[nc] == net) or cnt[nc] != 0:
                            break
                        ext.append(sb * N + nc)
                        c = nc
                    if ext:
                        n_ext += 1
                        p = p + ext if end else ext[::-1] + p
                new.append(np.array(p, np.int64))
            self.routes[net] = new
            self.stamp(net, +1)
            if self.conflicts_near(net) or not self.pour_ok():
                self.stamp(net, -1)
                self.routes[net] = old
                self.stamp(net, +1)
            else:
                total += n_ext
        return total

    def net_masks(self, net):
        """Branch masks of the net's fixed copper and current routes: {(li, cell): allowed leave directions}."""
        out = dict(self.fixed_masks(net))
        for key, m in self.arm_masks(self.routes[net]).items():
            out[key] = out.get(key, 0xFF) & m
        return out

    def arm_masks(self, paths):
        """{(li, cell): mask} of directions a new track may leave a routed cell in (bit k = step k): at least 90
        degrees from every track arm already at the cell. Straight run interiors therefore allow perpendicular
        branches only; bends, width changes inside bends and cells with three or more arms allow none; via cells and
        path ends allow every direction >= 90 degrees from their arms (no acute junctions at vias or track ends)."""
        M, N, nx = self.m, self.N, self.m.grid.nx
        plane = M.nr * M.NV
        nv = M.NV
        arms, node = {}, set()
        for path in paths:
            if len(path) == 0:
                continue
            p_arr = np.asarray(path)
            s_arr, c_arr = (p_arr // N).tolist(), (p_arr % N).tolist()
            n = len(s_arr)
            if s_arr[0] < plane:
                node.add((s_arr[0] // nv, c_arr[0]))
            if s_arr[-1] < plane:
                node.add((s_arr[-1] // nv, c_arr[-1]))
            for a in range(n - 1):
                sa, sb, ca, cb = s_arr[a], s_arr[a + 1], c_arr[a], c_arr[a + 1]
                if sa == sb and sa < plane:
                    k = STEP_K[(cb % nx - ca % nx, cb // nx - ca // nx)]
                    li = sa // nv
                    ka, kb = (li, ca), (li, cb)
                    arms[ka] = arms.get(ka, 0) | (1 << k)
                    arms[kb] = arms.get(kb, 0) | (1 << REV[k])
                elif ca == cb and (sa // nv) != (sb // nv):          # via (or plane entry) at this cell
                    if sa < plane:
                        node.add((sa // nv, ca))
                    if sb < plane:
                        node.add((sb // nv, ca))
        out = {}
        for key, ks in arms.items():
            if key not in node and not _ARM_STRAIGHT[ks]:
                out[key] = 0                                      # bend or junction: no branching
            else:
                out[key] = _ARM_LEAVE[ks]
        return out

    def lookup_masks(self, pm, states, arrival=False):
        """Masks of states from {(li, cell): mask} (0xFF where absent), vectorised by a sorted key array.
        arrival: as arrival-heading masks (a track arriving with heading d leaves the cell's arm towards REV[d])."""
        if not pm:
            return None
        M, N = self.m, self.N
        st = np.asarray(states, np.int64)
        q = ((st // N) // M.NV) * N + st % N
        keys = np.fromiter((a * N + b for (a, b) in pm.keys()), np.int64, len(pm))
        vals = np.fromiter(pm.values(), np.uint8, len(pm))
        o = np.argsort(keys)
        keys, vals = keys[o], vals[o]
        pos = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
        res = np.where(keys[pos] == q, vals[pos], 0xFF).astype(np.uint8)
        return _REV_MASK_ARR[res] if arrival else res

    def pour_islands(self):
        """Per pour net (sorted): the number of separately connected groups of its pour fill, modelled like KiCad's
        fill (groups = fill islands holding the net's copper, joined through the net's own tracks, vias and fixed
        copper on any layer); the fill: inside the zone outline (minus no-pour rule areas),
        at max(zone clearance, pair clearance) + min width / 2 from every other net's copper (fixed and routed) and
        holes, edge clearance from the board edge. A post-route edit must not raise it (split pour -> KiCad
        'unconnected')."""
        from .core import label4, cpu_lib, _ptr, i32p, f64p, u8p
        M, N, G, P = self.m, self.N, self.m.grid, self.m.prob
        if not hasattr(self, '_pour_reg'):
            self._pour_reg = []
            for net, layers in sorted(M.pour_layers.items()):
                if net not in M.route_nets:
                    continue
                for L in sorted(layers):
                    li = M.rl.index(L)
                    zs = [z for z in P.d['zones'] if z['net'] == net and L in z['layers']]
                    regs = [reg for z in zs for reg in z['outline']]
                    if not regs:
                        continue
                    zcl = max(z['clearance'] for z in zs)
                    mw = min(z['min_width'] for z in zs) / 2
                    i0 = j0 = 10 ** 9
                    i1 = j1 = 0
                    for reg in regs:
                        a = G.window(*geom.bbox(reg['outer']))
                        i0, j0, i1, j1 = min(i0, a[0]), min(j0, a[1]), max(i1, a[2]), max(j1, a[3])
                    win = (i0, j0, i1, j1)
                    ins = np.zeros((j1 - j0, i1 - i0), bool)
                    for reg in regs:
                        _, m, _ = M.region_dist(win, reg)
                        ins |= m
                    for k in P.d['keepouts']:
                        if k['no_pour'] and L in k['layers']:
                            for reg in k['outline']:
                                _, m, _ = M.region_dist(win, reg)
                                ins &= ~m
                    # static obstacles: one pseudo class (track radius mw, the net's signature), clearance floored at
                    # the zone clearance per item; on the full grid (the C++ windows are global), cropped
                    sig = P.nets[net]['cclass']
                    own = np.full((1, 1, G.ny, G.nx), -1, np.int32)
                    ownv = np.full((1, G.ny, G.nx), -1, np.int32)
                    items = [c for c in P.copper(L) if c['net'] != net]
                    q = [np.asarray(c['pts'], np.float64).reshape(-1, 2) for c in items]
                    arr = lambda xs, t: np.ascontiguousarray(np.array(xs, t))
                    A = [arr([0] * len(items), np.int32), arr([c['net'] for c in items], np.int32),
                         arr([P.nets[c['net']]['cclass'] if c['net'] in P.nets else 0 for c in items], np.int32),
                         arr([1 if c['kind'] in ('pad', 'graphic') else 0 for c in items], np.uint8),
                         arr([max(c['lc'], zcl) for c in items], np.float64), arr([c['r'] for c in items], np.float64),
                         arr([len(x) for x in q], np.int32)]
                    pts = np.ascontiguousarray(np.concatenate(q).reshape(-1) if q else np.zeros(2))
                    one = lambda v: np.array([v], np.float64)
                    tr, vr, dr = one(mw), one(0.0), one(0.0)
                    sg = np.array([sig], np.int32)
                    cm = np.ascontiguousarray(P.cmat, np.float64)
                    cmp_ = np.ascontiguousarray(P.cmat_pad, np.float64)
                    reach = mw + max(zcl, float(cm.max()), float(cmp_.max())) + 0.1
                    lib = cpu_lib()
                    lib.gr_static_copper(G.nx, G.ny, G.x0, G.y0, G.g, 1, 1, _ptr(tr, f64p), _ptr(vr, f64p),
                                         _ptr(dr, f64p), _ptr(sg, i32p), cm.shape[0], _ptr(cm, f64p), _ptr(cmp_, f64p),
                                         reach, 0.0, 0.0, len(items), _ptr(A[0], i32p), _ptr(A[1], i32p),
                                         _ptr(A[2], i32p), _ptr(A[3], u8p), _ptr(A[4], f64p), _ptr(A[5], f64p),
                                         _ptr(A[6], i32p), _ptr(pts, f64p), _ptr(own, i32p), _ptr(ownv, i32p))
                    hs = [h for h in P.holes() if h['net'] != net]
                    hq = [np.asarray(h['pts'], np.float64).reshape(-1, 2) for h in hs]
                    if hs:
                        hp = np.ascontiguousarray(np.concatenate(hq).reshape(-1))
                        hn1, hl0 = arr([1] * len(hs), np.uint8), arr([0.0] * len(hs), np.float64)
                        hr_, hnp = arr([h['r'] for h in hs], np.float64), arr([len(x) for x in hq], np.int32)
                        lib.gr_static_holes(G.nx, G.ny, G.x0, G.y0, G.g, 1, 1, _ptr(tr, f64p), _ptr(vr, f64p),
                                            _ptr(dr, f64p), reach, max(P.rules['hole_clearance'], zcl), 0.0, 0.0,
                                            len(hs), _ptr(hn1, u8p), _ptr(hl0, f64p), _ptr(hr_, f64p),
                                            _ptr(hnp, i32p), _ptr(hp, f64p), _ptr(own, i32p), _ptr(ownv, i32p))
                    stat = own[0, 0, j0:j1, i0:i1] == -1
                    ed = M.own_trk[M.net_rcs[net][-1], li, j0:j1, i0:i1] != -2   # board edge / rule areas
                    att = np.zeros_like(ins)
                    for a in M.attach[net]:
                        c = np.asarray(a, np.int64)
                        c = c[((c // N) // M.NV) == li] % N
                        jj, ii = c // G.nx - j0, c % G.nx - i0
                        ok = (ii >= 0) & (ii < i1 - i0) & (jj >= 0) & (jj < j1 - j0)
                        att[jj[ok], ii[ok]] = True
                    self._pour_reg.append((net, li, win, ins & stat, att & ins, zcl, mw, ins))
        out = []
        if not hasattr(self, '_pour_sp'):
            self._pour_sp = {}
        if not hasattr(self, '_pour_lab_cache'):
            self._pour_lab_cache = {}
        self._pour_last = {}
        for k, (net, li, (i0, j0, i1, j1), base, att, zcl, mw, ins) in enumerate(self._pour_reg):
            sigB = P.nets[net]['cclass']
            active_sps = []
            sig_parts = [self._ver.get(net, 0), len(self.routes.get(net, ()))]
            for other in sorted(self.routes):
                if other == net or not self.routes[other]:
                    continue
                ver = self._ver.get(other, 0)
                got = self._pour_sp.get((k, other))
                sp = got[1] if got is not None and got[0] == ver else None
                if sp is None:
                    c = max(zcl, float(P.cmat[P.nets[other]['cclass'], sigB]))
                    segs, vias = self.net_geometry(other)
                    caps = [(x1, y1, x2, y2, w / 2 + c + mw) for (l, x1, y1, x2, y2, w) in segs if l == li]
                    rv = P.nets[other]['via_diameter'] / 2
                    caps += [(x, y, x, y, rv + c + mw) for (x, y) in vias]
                    sp = self.core.capsule_spans(G, np.array(caps)) if caps else np.zeros((0, 3), np.int32)
                    sp = sp[(sp[:, 0] >= j0) & (sp[:, 0] < j1) & (sp[:, 2] >= i0) & (sp[:, 1] < i1)] if len(sp) else sp
                    self._pour_sp[(k, other)] = (ver, sp)
                if len(sp):
                    active_sps.append(sp)
                    sig_parts.append((other, ver))
            cache_sig = tuple(sig_parts)
            cached = self._pour_lab_cache.get(k)
            if cached is not None and cached[0] == cache_sig:
                self._pour_last[k] = (cached[1], cached[2])
                continue
            blk = np.zeros((j1 - j0, i1 - i0), np.uint8)
            for sp in active_sps:
                self.core.spans_mask(np.ascontiguousarray(sp), (i0, j0, i1, j1), blk)
            free = base & (blk == 0)
            mine = att.copy()
            for p in self.routes.get(net, []):
                p = np.asarray(p, np.int64)
                c = p[(p // N) // M.NV == li] % N
                jj, ii = c // G.nx - j0, c % G.nx - i0
                ok = (ii >= 0) & (ii < i1 - i0) & (jj >= 0) & (jj < j1 - j0)
                mine[jj[ok], ii[ok]] = True
            mine &= ins                                    # only the net's copper inside the zone outline
            lab, n = label4(free | mine)
            self._pour_lab_cache[k] = (cache_sig, lab, mine)
            self._pour_last[k] = (lab, mine)
        # connected groups per pour net: fill islands holding its copper, joined by any of its routed paths or
        # fixed islands (pads, pre-routes: connected copper, any layer) that touch several of them
        out = []
        for net in sorted({r[0] for r in self._pour_reg}):
            ks = [k for k, r in enumerate(self._pour_reg) if r[0] == net]
            par = {}

            def find(a):
                while par.setdefault(a, a) != a:
                    par[a] = par[par[a]]
                    a = par[a]
                return a
            nodes = set()
            for k in ks:
                lab, mine = self._pour_last[k]
                nodes |= {(k, x) for x in np.unique(lab[mine]).tolist() if x}
            groups = [np.asarray(p, np.int64) for p in self.routes.get(net, []) if len(p)]
            groups += self.copper_groups(net)
            for grp in groups:
                hit = []
                st_li = (grp // N) // M.NV
                c = grp % N
                for k in ks:
                    _, li, (i0, j0, i1, j1) = self._pour_reg[k][:3]
                    lab, _ = self._pour_last[k]
                    cc = c[st_li == li]
                    jj, ii = cc // G.nx - j0, cc % G.nx - i0
                    ok = (ii >= 0) & (ii < i1 - i0) & (jj >= 0) & (jj < j1 - j0)
                    hit += [(k, x) for x in np.unique(lab[jj[ok], ii[ok]]).tolist() if x and (k, x) in nodes]
                for a in hit[1:]:
                    par[find(a)] = find(hit[0])
            out.append(len({find(a) for a in nodes}))
        return tuple(out)

    def conflicts_near(self, net):
        """Conflicts of the net or of any net whose copper comes near it (after an edit of this net: count maps are
        not exactly symmetric between two nets, so the neighbour can be the one left in conflict)."""
        if self.conflicts(net):
            return True
        bb = self._stamp_bbox.get(net)
        if bb is None:
            return False
        j0, j1, i0, i1 = bb
        for other, bo in self._stamp_bbox.items():
            if other == net or bo is None:
                continue
            if bo[1] < j0 or bo[0] > j1 or bo[3] < i0 or bo[2] > i1:
                continue
            if self.conflicts(other, check_own_vias=False):
                return True
        return False

    def trial_segs_conflict(self, net, segs):
        """Fast conflict test for a candidate set of track segments of an unstamped `net` (no vias changed):
        stamps only `segs`, checks only other nets whose stamp bbox overlaps `segs`'s spans, then unstamps."""
        if not segs:
            return False
        M, P, G = self.m, self.m.prob, self.m.grid
        nrc = len(M.rcs)
        nB = P.nets[net]
        rcp_trk, rcp_via = self._stamp_rcp(nB['cclass'])
        sp = self.core.stamp_hdi(
            G, np.array(segs, np.float64), np.zeros((0, 6), np.float64),
            nrc, M.nr, M.nvt, M.rl_phys, M.vt_phys_mask, rcp_trk, rcp_via,
            P.rules['hole_clearance'], P.rules['hole_to_hole'], MARGIN,
            self.cnt_trk, self.cnt_via_vt, +1,
        )
        if not len(sp):
            return False
        hit = False
        try:
            j0, j1 = int(sp[:, 1].min()), int(sp[:, 1].max())
            i0, i1 = int(sp[:, 2].min()), int(sp[:, 3].max())
            for other, bo in self._stamp_bbox.items():
                if other == net or bo is None:
                    continue
                if bo[1] < j0 or bo[0] > j1 or bo[3] < i0 or bo[2] > i1:
                    continue
                if self.conflicts(other, check_own_vias=False):
                    hit = True
                    break
        finally:
            self.core.apply_spans(G, nrc, M.nr, self.cnt_trk, self.cnt_via_vt, sp, -1, nvt=M.nvt)
        return hit

    def blockers(self, net, cells):
        """Other nets whose copper causes the net's conflict cells (their stamps cover the cell in the map the
        conflict was counted in)."""
        M, G = self.m, self.m.grid
        rcs = M.net_rcs[net]
        ntrk = len(M.rcs) * M.nr
        q = []
        for c in cells:
            if c[0] == 't':
                for v in range(M.NV):
                    q.append((rcs[v] * M.nr + c[1], c[2] // G.nx, c[2] % G.nx))
            else:
                vt = c[2] if len(c) > 2 else 0
                q.append((ntrk + rcs[0] * M.nvt + vt, c[1] // G.nx, c[1] % G.nx))
        q = np.array(q, np.int64)
        out = set()
        for other, sp in self.stamps.items():
            if other == net or sp is None or not len(sp):
                continue
            for m_, j, i in q:
                hit = (sp[:, 0] == m_) & (sp[:, 1] == j) & (sp[:, 2] <= i) & (sp[:, 3] >= i)
                if hit.any():
                    out.add(other)
                    break
        return out

    def nearby_nets(self, cells, radius_mm=1.5):
        """Non-protected, non-frozen nets whose copper stamps pass within `radius_mm` of `cells`."""
        if not cells:
            return set()
        G = self.m.grid
        pad_c = int(round(radius_mm / G.g))
        js = [(c[2] if c[0] == 't' else c[1]) // G.nx for c in cells]
        is_ = [(c[2] if c[0] == 't' else c[1]) % G.nx for c in cells]
        j0, j1 = min(js) - pad_c, max(js) + pad_c
        i0, i1 = min(is_) - pad_c, max(is_) + pad_c
        out = set()
        for other, sp in self.stamps.items():
            if other in self.protected_nets or self.frozen(other) or sp is None or not len(sp):
                continue
            hit = (sp[:, 1] >= j0) & (sp[:, 1] <= j1) & (sp[:, 3] >= i0) & (sp[:, 2] <= i1)
            if hit.any():
                out.add(other)
        return out

    def pour_cutters(self):
        """Nets whose routes split a pour-net pour (more connected fill groups than on the unrouted board; removing
        the net rejoins it). Empty when no pour is split."""
        if not hasattr(self, '_pour_inherent'):
            saved = self.routes
            self.routes = defaultdict(list)
            self._pour_inherent = self.pour_islands()
            self.routes = saved
        cur = self.pour_islands()
        if all(a <= b for a, b in zip(cur, self._pour_inherent)):
            return set()
        out = set()
        for net in self.m.route_nets:
            if not self.routes[net] or net in self.m.pour_layers or self.frozen(net):
                continue
            keep = self.routes[net]
            self.routes[net] = []
            self._ver[net] = self._ver.get(net, 0) + 1
            without = self.pour_islands()
            self.routes[net] = keep
            self._ver[net] += 1
            if any(a < b for a, b in zip(without, cur)):
                out.add(net)
        return out

    def pour_history(self, net):
        """History on the net's routed cells inside the pour-net pours (on the pour's layer, with a 0.3 mm halo)."""
        M, N, G, p = self.m, self.N, self.m.grid, self.p
        h = int(np.ceil(0.3 / G.g))
        for (pn, li, (i0, j0, i1, j1), base, att, zcl, mw, ins) in self._pour_reg:
            m = np.zeros((j1 - j0, i1 - i0), bool)
            for path in self.routes[net]:
                path = np.asarray(path, np.int64)
                c = path[(path // N) // M.NV == li] % N
                jj, ii = c // G.nx - j0, c % G.nx - i0
                ok = (ii >= 0) & (ii < i1 - i0) & (jj >= 0) & (jj < j1 - j0)
                m[jj[ok], ii[ok]] = True
            if not m.any():
                continue
            jj, ii = np.nonzero(m)
            for dj in range(-h, h + 1):
                for di in range(-h, h + 1):
                    a, b = np.clip(jj + dj, 0, j1 - j0 - 1), np.clip(ii + di, 0, i1 - i0 - 1)
                    m[a, b] = True
            self.hist_trk[li, j0:j1, i0:i1] += (m & ins) * np.float32(p.pour_cut_hist)

    def pour_repair(self, nets):
        """M8 rip-up for pours: after the negotiation, while a pour-net pour has more fill islands holding its net than
        the unrouted board, find the nets whose removal joins them again (the cutters) and re-route each with the
        pours as forbidden ground (history raised inside them), against everyone else at full pressure; kept when
        the cut is gone without new conflicts."""
        saved = self.routes
        self.routes = defaultdict(list)
        inherent = self.pour_islands()
        self.routes = saved
        cur = self.pour_islands()
        if all(a <= b for a, b in zip(cur, inherent)):
            return 0
        fixed = 0
        for net in nets:
            if not self.routes[net] or self.frozen(net) or net in self.m.pour_layers:
                continue
            keep = self.routes[net]
            self.routes[net] = []
            self._ver[net] = self._ver.get(net, 0) + 1
            without = self.pour_islands()
            self.routes[net] = keep
            self._ver[net] += 1
            if all(a >= b for a, b in zip(without, cur)):
                continue                          # not a cutter
            old = list(keep)
            hist_save = self.hist_trk.copy()
            for (pn, li, (i0, j0, i1, j1), base, att, zcl, mw, ins) in self._pour_reg:
                self.hist_trk[li, j0:j1, i0:i1] += ins * np.float32(self.p.pour_repair_cost)
            self.hist_changed()
            self.route_batch([net], self.p.cleanup_pres)
            self.hist_trk[:] = hist_save
            self.hist_changed()
            new = self.pour_islands()
            moved = {}
            if not self.unrouted.get(net) and any(a < b for a, b in zip(new, cur)) and self.conflicts_near(net):
                moved = self.local_negotiate({net}, avoid_pours=True)       # move the others around it
                new = self.pour_islands()
            if self.conflicts_near(net) or self.unrouted.get(net) or all(a >= b for a, b in zip(new, cur)) or \
                    any(self.unrouted.get(o) != moved[o][1] or self.conflicts_near(o) for o in moved):
                self.revert(moved)
                self.stamp(net, -1)
                self.routes[net] = old
                self.stamp(net, +1)
                self.log(f'pour repair: re-routing net {net} did not rejoin the pour'
                         + (f' ({len(moved)} nets negotiated)' if moved else ''))
                continue
            fixed += 1
            cur = new
            self.log(f'pour repair: net {net} re-routed, pour fill islands {cur} (unrouted board {inherent})')
            if all(a <= b for a, b in zip(cur, inherent)):
                break
        if any(a > b for a, b in zip(cur, inherent)):
            fixed += self.pour_bridge(inherent)
        return fixed

    def local_negotiate(self, fixed, max_iter=30, max_nets=12, avoid_pours=False):
        """Rip-up and retry with the nets in `fixed` held in place: while other nets are in conflict, rip them up and
        re-route them (Gauss-Seidel, full pressure, history added on their conflict cells each round), at most
        max_nets distinct nets. Returns {net: (old routes, old unrouted)} of every net touched (for a revert);
        success = no net left in conflict. History is restored afterwards."""
        M, p = self.m, self.p
        moved = {}
        hist_t, hist_v = self.hist_trk.copy(), self.hist_via_vt.copy()
        if avoid_pours and hasattr(self, '_pour_reg'):
            for (pn, li, (i0, j0, i1, j1), base, att, zcl, mw, ins) in self._pour_reg:
                self.hist_trk[li, j0:j1, i0:i1] += ins * np.float32(p.pour_repair_cost)
        for it in range(max_iter):
            bad = {o: c for o in M.route_nets if o not in fixed for c in [self.conflicts(o)] if c}
            if any(self.conflicts(f) for f in fixed):
                # the fixed net is the one counted in conflict: the nets near it have to move
                for f in fixed:
                    for o in self.blockers(f, self.conflicts(f)):
                        if o not in fixed:
                            bad.setdefault(o, [])
            if not bad:
                break
            if any(self.frozen(o) for o in bad) or len(set(moved) | set(bad)) > max_nets:
                break
            for o, cells in bad.items():
                for c in cells:
                    if c[0] == 't':
                        self.hist_trk[c[1]].reshape(-1)[c[2]] += p.hist_inc
                    else:
                        vt = c[2] if len(c) > 2 else 0
                        self.hist_via_vt[vt].reshape(-1)[c[1]] += p.hist_inc
            self.hist_changed()
            for o in bad:
                if o not in moved:
                    moved[o] = (list(self.routes[o]), self.unrouted.get(o))
                self.route_batch([o], p.pres_max)
        self.hist_trk[:], self.hist_via_vt[:] = hist_t, hist_v
        self.hist_changed()
        return moved

    def revert(self, moved):
        for o, (r, u) in moved.items():
            self.stamp(o, -1)
            self.routes[o] = r
            self._set_unrouted(o, u or [])
            self.stamp(o, +1)

    def pour_bridge(self, inherent):
        """Connect every cut-off fill island of a pour-net pour to its largest island with a track of the net
        (sources: the net's copper in the small island; targets: fill cells of the large one), routed against
        everyone at full pressure; kept when the island count drops without new conflicts."""
        M, N, G = self.m, self.N, self.m.grid
        done = 0
        for _ in range(8):
            cur = self.pour_islands()
            nets_ = sorted({r[0] for r in self._pour_reg})
            bad = [nets_[q] for q, (a, b) in enumerate(zip(cur, inherent)) if a > b]
            if not bad:
                break
            q = nets_.index(bad[0])
            # the pour (layer) of that net with the most fill islands holding copper
            ks = [k for k, r in enumerate(self._pour_reg) if r[0] == bad[0]]
            k = max(ks, key=lambda k: len(set(np.unique(self._pour_last[k][0][self._pour_last[k][1]]).tolist())))
            net, li, (i0, j0, i1, j1) = self._pour_reg[k][:3]
            lab, mine = self._pour_last[k]
            labs = [x for x in np.unique(lab[mine]).tolist() if x]
            sizes = {x: int((lab == x).sum()) for x in labs}
            main = max(sizes, key=sizes.get)
            progress = False
            for x in sorted(labs, key=sizes.get):
                if x == main:
                    continue
                jj, ii = np.nonzero((lab == x) & mine)
                cells = (jj + j0) * G.nx + (ii + i0)
                jt, it = np.nonzero(lab == main)
                tcells = (jt + j0) * G.nx + (it + i0)
                tcells = tcells[::max(1, len(tcells) // 20000)]
                src = np.concatenate([(li * M.NV + v) * N + cells for v in range(M.NV)])
                tgt = np.concatenate([(li * M.NV + v) * N + tcells for v in range(M.NV)])
                roi = self.roi(np.concatenate([cells, tcells[:1]]), 6.0)
                job = Job(net, roi, src, tgt, False, None, self.p.cleanup_pres)
                self.core.run_jobs(self, [job])
                if not len(job.path):
                    self.log(f'pour bridge: no path for island {x} of net {net}')
                    continue
                self.stamp(net, -1)
                self.routes[net].append(job.path)
                self.stamp(net, +1)
                new = self.pour_islands()
                moved = {}
                if new[q] < cur[q] and self.conflicts_near(net):
                    # rip-up and retry around the bridge (kept fixed)
                    moved = self.local_negotiate({net}, avoid_pours=True)
                    new = self.pour_islands()
                    self.log(f'pour bridge: re-routed {sorted(moved)} around the bridge, islands {new}, in conflict '
                             f'{[o for o in M.route_nets if self.conflicts(o)]}')
                if self.conflicts_near(net) or not (new[q] < cur[q]) or \
                        any(self.unrouted.get(o) != moved[o][1] or self.conflicts_near(o) for o in moved):
                    self.revert(moved)
                    self.stamp(net, -1)
                    self.routes[net].pop()
                    self.stamp(net, +1)
                    self.log(f'pour bridge: island {x} of net {net} not joined (conflicts '
                             f'{bool(self.conflicts(net))} / near, islands {cur} -> {new}, path {len(job.path)} '
                             f'states, cost {job.cost:.1f})')
                    continue
                done += 1
                progress = True
                self.log(f'pour bridge: island {x} of net {net} joined, pour fill islands {new}')
                break
            if not progress:
                break
        return done

    def copper_groups(self, net):
        """Fixed copper of the net as physical components (Model.copper_comp: overlap only, no plane membership),
        each as state indices (layer, variant 0) of the cells inside its copper on routing layers."""
        if not hasattr(self, '_cgroups'):
            self._cgroups = {}
        if net in self._cgroups:
            return self._cgroups[net]
        M, G, N = self.m, self.m.grid, self.N
        out = []
        for comp in M.copper_comp.get(net, []):
            cells = []
            for i in comp:
                it = M.items[i]
                if it['layer'] not in M.rl:
                    continue
                li = M.rl.index(it['layer'])
                i0, j0, i1, j1 = G.window(*geom.bbox(it['pts'], it['r']))
                X, Y = G.coords(i0, j0, i1, j1)
                jj, ii = np.nonzero(geom.prim_dist(X, Y, it['pts'], it['r']) <= 0)
                cells.append((li * M.NV) * N + (jj + j0) * G.nx + (ii + i0))
            if cells:
                out.append(np.concatenate(cells).astype(np.int64))
        self._cgroups[net] = out
        return out

    def thermal_spokes(self):
        """Free thermal spokes per pad (through-hole or SMD) of a net that has a thermal-relief zone on its routing
        layer, modelled on KiCad's fill: a spoke along each axis from the pad edge across the thermal gap and min
        width into the fill, inside the zone outline, every centre-line cell at spoke width / 2 + max(zone
        clearance, pair clearance) from other nets' fixed and routed copper (and holes). Tuple of counts (0..4)."""
        from .core import cpu_lib, _ptr, i32p, f64p, u8p
        M, N, G, P = self.m, self.N, self.m.grid, self.m.prob
        if not hasattr(self, '_spokes'):
            self._spokes, self._spoke_zones, self._spoke_kind, self._spoke_meta = [], [], [], []
            for z in P.d['zones']:
                if not z.get('thermal', True) or z['net'] <= 0:
                    continue
                for L in z['layers']:
                    if L not in M.rl:
                        continue
                    li = M.rl.index(L)
                    net, zcl, rr = z['net'], z['clearance'], z.get('spoke_width', 0.3) / 2
                    reach = z.get('thermal_gap', 0.25) + z['min_width']
                    n_out = int(np.ceil(reach / G.g))
                    win = G.window(*geom.bbox(np.concatenate([np.asarray(r['outer']) for r in z['outline']])))
                    i0, j0, i1, j1 = win
                    ins = np.zeros((j1 - j0, i1 - i0), bool)
                    for reg in z['outline']:
                        _, m, _ = M.region_dist(win, reg)
                        ins |= m
                    pads, kinds, metas = [], [], []
                    for pad in P.d['pads']:
                        if pad['net'] != net or pad['kind'] not in ('pth', 'smd', 'conn') or L not in pad['layers']:
                            continue
                        zc = pad.get('zone_conn', -1)
                        if zc in (0, 2) or (zc == 3 and pad['kind'] != 'pth'):
                            continue                          # no connection / solid: no spokes to keep
                        sh = pad['shape'] or pad['shapes'][L]
                        x0, y0, x1, y1 = geom.bbox(sh['pts'], sh['r'])
                        pw_bb, ph_bb = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
                        aspect = max(pw_bb / ph_bb, ph_bb / pw_bb)
                        cx, cy = pad['pos'] if pad.get('pos') else ((x0 + x1) / 2, (y0 + y1) / 2)
                        ic, jc = G.ij(cx, cy)
                        if not (i0 <= ic < i1 and j0 <= jc < j1) or not ins[jc - j0, ic - i0]:
                            continue
                        ang = pad.get('spoke_angle', 90.0) % 90.0
                        diag = abs(ang - 45.0) < 1.0
                        steps = ((1, 1), (-1, 1), (1, -1), (-1, -1)) if diag else ((1, 0), (-1, 0), (0, 1), (0, -1))
                        no = int(np.ceil(reach / (G.g * (1.41421356 if diag else 1.0))))
                        dirs = []
                        for (di_, dj_) in steps:
                            # walk out of the pad copper along the spoke, then across gap + min width
                            t = 0
                            while t < 400:
                                x, y = G.xy(ic + di_ * t, jc + dj_ * t)
                                if geom.prim_dist(np.array([x]), np.array([y]), sh['pts'], sh['r'])[0] > 0:
                                    break
                                t += 1
                            # the spoke must land in fill beyond the gap: test the fill part of the corridor
                            ng = int(np.floor(z.get('thermal_gap', 0.25) / (G.g * (1.41421356 if diag else 1.0))))
                            cl = [(jc + dj_ * (t + u), ic + di_ * (t + u)) for u in range(ng, no)]
                            ok = all(j0 <= a < j1 and i0 <= b < i1 and ins[a - j0, b - i0] for a, b in cl)
                            dirs.append(np.array([a * G.nx + b for a, b in cl], np.int64) if ok else None)
                        pads.append(dirs)
                        kinds.append(pad['kind'])
                        metas.append(dict(
                            ref=pad.get('ref', '?'), num=str(pad.get('num', '?')),
                            pos=(float(cx), float(cy)), layer=L, net=int(net),
                            kind=pad['kind'], aspect=round(float(aspect), 2),
                        ))
                    if not pads:
                        continue
                    allc = np.unique(np.concatenate([d for dirs in pads for d in dirs if d is not None]
                                                    or [np.zeros(0, np.int64)]))
                    # static obstacles at the corridor cells
                    items = [c for c in P.copper(L) if c['net'] != net]
                    stat = self._static_free(items, P.holes(), net, zcl, rr) if len(allc) else None
                    sfree = stat.reshape(-1)[allc] if stat is not None else np.zeros(0, bool)
                    # higher-priority zones of other nets on this layer fill first (their outline bounds their fill)
                    for z2 in P.d['zones']:
                        if z2['net'] == net or L not in z2['layers'] or z2['priority'] <= z['priority'] or \
                                not len(allc):
                            continue
                        for reg in z2['outline']:
                            cj, ci = allc // G.nx, allc % G.nx
                            w2 = (int(ci.min()), int(cj.min()), int(ci.max()) + 1, int(cj.max()) + 1)
                            d2, _, _ = M.region_dist(w2, reg)
                            sfree &= d2[cj - w2[1], ci - w2[0]] >= max(zcl, z2['clearance']) + rr
                    zk = len(self._spoke_zones)
                    self._spoke_zones.append(dict(net=net, li=li, zcl=zcl, rr=rr, cells=allc, sfree=sfree, pads=pads))
                    for dirs, kind, meta in zip(pads, kinds, metas):
                        d_arrs = [d if d is not None else np.zeros(0, np.int64) for d in dirs]
                        d_idx = [np.searchsorted(allc, d) for d in d_arrs if len(d)]
                        self._spokes.append((net, li, d_arrs, zk, d_idx))
                        self._spoke_kind.append(kind)
                        self._spoke_meta.append(meta)
        if not hasattr(self, '_spoke_dyn'):
            self._spoke_dyn = {}
        free_by_zone = []
        for zk, Z in enumerate(self._spoke_zones):
            free = Z['sfree'].copy()
            sigB = P.nets[Z['net']]['cclass']
            for other in self.routes:
                if other == Z['net'] or not self.routes[other]:
                    continue
                ver = self._ver.get(other, 0)
                got = self._spoke_dyn.get((zk, other))
                if got is None or got[0] != ver:
                    c = max(Z['zcl'], float(P.cmat[P.nets[other]['cclass'], sigB]))
                    segs, vias = self.net_geometry(other)
                    caps = [(x1, y1, x2, y2, w / 2 + c + Z['rr']) for (l, x1, y1, x2, y2, w) in segs if l == Z['li']]
                    rv = P.nets[other]['via_diameter'] / 2
                    caps += [(x, y, x, y, rv + c + Z['rr']) for (x, y) in vias]
                    if caps:
                        blk = self.core.capsule_hit(G, np.array(caps, np.float64), Z['cells'])
                    else:
                        blk = np.zeros(len(Z['cells']), bool)
                    got = (ver, blk)
                    self._spoke_dyn[(zk, other)] = got
                free &= ~got[1]
            free_by_zone.append(free)
        out = []
        for net, li, dirs, zk, d_idx in self._spokes:
            free = free_by_zone[zk]
            out.append(sum(1 for ix in d_idx if free[ix].all()))
        return tuple(out)

    def _static_free(self, items, holes, net, zcl, rr):
        """Full-grid bool map: cells at rr + max(zone clearance, pair / pad clearance, local clearance) from every
        fixed copper item in `items` and at rr + max(hole clearance, zone clearance) from holes of other nets."""
        from .core import cpu_lib, _ptr, i32p, f64p, u8p
        M, G, P = self.m, self.m.grid, self.m.prob
        own = np.full((1, 1, G.ny, G.nx), -1, np.int32)
        ownv = np.full((1, G.ny, G.nx), -1, np.int32)
        q = [np.asarray(c['pts'], np.float64).reshape(-1, 2) for c in items]
        arr = lambda xs, t: np.ascontiguousarray(np.array(xs, t))
        A = [arr([0] * len(items), np.int32), arr([c['net'] for c in items], np.int32),
             arr([P.nets[c['net']]['cclass'] if c['net'] in P.nets else 0 for c in items], np.int32),
             arr([1 if c['kind'] in ('pad', 'graphic') else 0 for c in items], np.uint8),
             arr([max(c['lc'], zcl) for c in items], np.float64), arr([c['r'] for c in items], np.float64),
             arr([len(x) for x in q], np.int32)]
        pts = np.ascontiguousarray(np.concatenate(q).reshape(-1) if q else np.zeros(2))
        one = lambda v: np.array([v], np.float64)
        tr, vr, dr = one(rr), one(0.0), one(0.0)
        sg = np.array([P.nets[net]['cclass']], np.int32)
        cm = np.ascontiguousarray(P.cmat, np.float64)
        cmp_ = np.ascontiguousarray(P.cmat_pad, np.float64)
        reach = rr + max(zcl, float(cm.max()), float(cmp_.max())) + 0.1
        lib = cpu_lib()
        lib.gr_static_copper(G.nx, G.ny, G.x0, G.y0, G.g, 1, 1, _ptr(tr, f64p), _ptr(vr, f64p), _ptr(dr, f64p),
                             _ptr(sg, i32p), cm.shape[0], _ptr(cm, f64p), _ptr(cmp_, f64p), reach, 0.0, 0.0,
                             len(items), _ptr(A[0], i32p), _ptr(A[1], i32p), _ptr(A[2], i32p), _ptr(A[3], u8p),
                             _ptr(A[4], f64p), _ptr(A[5], f64p), _ptr(A[6], i32p), _ptr(pts, f64p),
                             _ptr(own, i32p), _ptr(ownv, i32p))
        hs = [h for h in holes if h['net'] != net]
        if hs:
            hq = [np.asarray(h['pts'], np.float64).reshape(-1, 2) for h in hs]
            hp = np.ascontiguousarray(np.concatenate(hq).reshape(-1))
            hn1, hl0 = arr([1] * len(hs), np.uint8), arr([0.0] * len(hs), np.float64)
            hr_, hnp = arr([h['r'] for h in hs], np.float64), arr([len(x) for x in hq], np.int32)
            lib.gr_static_holes(G.nx, G.ny, G.x0, G.y0, G.g, 1, 1, _ptr(tr, f64p), _ptr(vr, f64p), _ptr(dr, f64p),
                                reach, max(P.rules['hole_clearance'], zcl), 0.0, 0.0, len(hs), _ptr(hn1, u8p),
                                _ptr(hl0, f64p), _ptr(hr_, f64p), _ptr(hnp, i32p), _ptr(hp, f64p),
                                _ptr(own, i32p), _ptr(ownv, i32p))
        return own[0, 0] == -1

    def spoke_starvers(self):
        """(nets, pad indices): pads whose free thermal spokes fell below min(2, their count on the unrouted board),
        and the other nets whose routed copper blocks one of their corridors."""
        cur = self.thermal_spokes()
        if not hasattr(self, '_spoke_inherent'):
            saved = self.routes
            self.routes = defaultdict(list)
            self._spoke_inherent = self.thermal_spokes()
            self.routes = saved
            cur = self.thermal_spokes()
        # through-hole pads only: route_pcb.py turns SMD pads left with one spoke solid after its DRC
        pads = [k for k, (a, b) in enumerate(zip(cur, self._spoke_inherent))
                if a < min(2, b) and (self._spoke_kind[k] == 'pth' or not self.p.spoke_rounds_tht_only)]
        nets = set()
        for k in pads:
            net, li, dirs, zk, d_idx = self._spokes[k]
            idx = np.concatenate(d_idx) if d_idx else np.zeros(0, np.int64)
            for (zz, o), (ver, blk) in self._spoke_dyn.items():
                if zz == zk and o != net and ver == self._ver.get(o, 0) and self.routes.get(o) and blk[idx].any() \
                        and not self.frozen(o):
                    nets.add(o)
        return nets, pads

    def spoke_history(self, cost, halo=0.35, pads=None):
        """Add `cost` to the history on cells within halo mm of the thermal spoke corridors (of `pads`, indices
        into thermal_spokes(), or all): the polish then keeps them free instead of being rejected, the negotiation
        moves blocking nets off them. Elongated oval PTH pads (aspect >= 1.35) receive +0.15 mm extra halo so
        narrow-side spokes avoid creating isolated copper peninsulas."""
        self.thermal_spokes()
        G = self.m.grid
        for k, (net, li, dirs, zk, _d_idx) in enumerate(self._spokes):
            if pads is not None and k not in pads:
                continue
            extra_h = 0.15 if (pads is not None and hasattr(self, '_spoke_meta')
                               and self._spoke_meta[k].get('kind') == 'pth'
                               and self._spoke_meta[k].get('aspect', 1.0) >= 1.35) else 0.0
            h = int(np.ceil((halo + extra_h) / G.g))
            for c in dirs:
                if not len(c):
                    continue
                jj, ii = c // G.nx, c % G.nx
                j0, j1 = max(0, jj.min() - h), min(G.ny, jj.max() + h + 1)
                i0, i1 = max(0, ii.min() - h), min(G.nx, ii.max() + h + 1)
                self.hist_trk[li, j0:j1, i0:i1] += np.float32(cost)

    def own_cells(self, net, rc, li):
        """Flat uint8 mask of the net's own stamp in map (rc, li), or None."""
        sp = self.stamps.get(net)
        if sp is None or not len(sp):
            return None
        sel = sp[sp[:, 0] == rc * self.m.nr + li][:, 1:]
        if not len(sel):
            return None
        G = self.m.grid
        m = np.zeros((G.ny, G.nx), np.uint8)
        self.core.spans_mask(np.ascontiguousarray(sel), (0, 0, G.nx, G.ny), m)
        return m.reshape(-1)

    def pour_ok(self):
        """Post-route guards against the state at the start of the post-route passes: no pour more split (see
        pour_islands), no through-hole pad on a zone left with fewer than min(2, before) free thermal spokes."""
        if not self.p.pour_guard:
            return True
        if not hasattr(self, '_pour_base'):
            self._pour_base = (self.pour_islands() if self.m.pour_layers else (), self.thermal_spokes())
            return True
        if self.m.pour_layers:
            pi = self.pour_islands()
            if not all(a <= b for a, b in zip(pi, self._pour_base[0])):
                self.stats['guard_pour'] += 1
                return False
        ts = self.thermal_spokes()
        if not all(a >= min(2, b) for a, b in zip(ts, self._pour_base[1])):
            self.stats['guard_thermal'] += 1
            return False
        return True

    def frozen(self, net):
        """Nets the post-route passes leave alone: length-matched / coupled nets or protected diff-pair nets."""
        if net in self.protected_nets:
            return True
        return bool(self.p.keep_matched and self.m.prob.nets[net].get('matched'))

    def _has_dedicated_plane(self, net):
        """True if `net` has a dedicated non-routable power/ground plane layer (not merely a routing-layer --pour-net)."""
        M = self.m
        if net not in M.plane_site or not M.prob.plane_phys_mask:
            return False
        pours = M.pour_layers.get(net, ())
        return any(L not in pours for (L, _) in M.planes.get(net, ()))

    def job_via_cost(self, net):
        """Base via cost for `net` during negotiation/cleanup (uses plane_via_cost for dedicated plane nets when >= 0)."""
        if self.p.plane_via_cost >= 0.0 and self._has_dedicated_plane(net):
            return self.p.plane_via_cost
        return self.p.via_cost

    def pol_via_cost(self, net=None):
        """Via cost of the polish search and its acceptance metric (polish_via_cost; -1 = max(via_cost, 3.0)):
        discourages unnecessary vias next to same-net PTH pads or short layer hops, while honoring
        plane_via_cost for dedicated plane-net fanout vias so power/GND pads drop straight to solid planes."""
        expl = getattr(self.p, '_explicit', ())
        if net is not None and self.p.plane_via_cost >= 0.0 and self._has_dedicated_plane(net):
            if self.p.polish_via_cost < 0 or 'plane_via_cost' in expl:
                return self.p.plane_via_cost
        if self.p.polish_via_cost >= 0:
            return self.p.polish_via_cost
        return max(self.p.via_cost, 3.0)

    def pol_wchange(self):
        """Width-change cost in the polish (polish_wchange; -1 = strong default hysteresis against gratuitous neck-downs)."""
        if getattr(self, '_force_full_width', False):
            return 1e5
        if self.p.polish_wchange >= 0:
            return self.p.polish_wchange
        return max(self.p.wchange, 2.5, 3.0 * self.p.b45)

    def net_necked_mm(self, net):
        """Total track length (mm) of `net` currently routed below nominal width."""
        M = self.m
        if M.NV <= 1:
            return 0.0
        nom_w = M.rcs[M.net_rcs[net][0]][1]
        segs, _ = self.net_geometry(net)
        return sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, w) in segs if w < nom_w - 1e-6)

    def can_route_full_width(self, net):
        """True if every attachable island of `net` has at least one legal full-width (v == 0) attach cell
        and no pad of `net` is clearance-pinched at full width against an adjacent different-net pad."""
        M, N = self.m, self.N
        if M.NV <= 1:
            return True
        plane = M.nr * M.NV
        for a in M.attach[net]:
            arr = np.asarray(a, np.int64)
            if not len(arr):
                continue
            s = arr // N
            if not ((s >= plane) | ((s % M.NV) == 0)).any():
                return False
        nom_w = M.rcs[M.net_rcs[net][0]][1]
        neck_w = M.rcs[M.net_rcs[net][1]][1]
        if nom_w <= neck_w + 1e-6:
            return True
        # Check whether any fine-pitch footprint pad on a routable layer is too tight for nominal width + clearance
        # against a neighboring different-net pad on the same footprint (e.g. 50 Ohm RF or Power on a 0.4 mm QFN).
        P = M.prob
        rl_set = set(M.rl)
        if not hasattr(self, '_fp_pads_by_ref'):
            by_ref = {}
            for p in P.d['pads']:
                by_ref.setdefault(p['ref'], []).append(p)
            self._fp_pads_by_ref = by_ref
        sig_n = P.nets[net]['cclass']
        grid_pad = 1.5 * M.grid.g
        for p in P.d['pads']:
            if p['net'] != net:
                continue
            pl = [L for L in p['layers'] if L in rl_set]
            if not pl:
                continue
            px, py = p['pos']
            for q in self._fp_pads_by_ref.get(p['ref'], ()):
                qn = q['net']
                if qn == net or qn <= 0:
                    continue
                if not any(L in q['layers'] for L in pl):
                    continue
                pitch = math.hypot(px - q['pos'][0], py - q['pos'][1])
                if pitch <= 1e-6:
                    continue
                sig_q = P.nets[qn]['cclass']
                cl = max(float(P.cmat[sig_n, sig_q]), float(P.cmat_pad[sig_n, sig_q]),
                         p['local_clearance'], q['local_clearance'])
                w_q = float(P.nets[qn]['track_width'])
                if pitch < 0.5 * (nom_w + w_q) + cl + grid_pad:
                    return False
        return True

    def polish_metric(self, net):
        """The polish search's cost of the net's current routes (length x factors + bends + exits + vias)."""
        M, p, G = self.m, self.p, self.m.grid
        N, nx, g = self.N, G.nx, G.g
        plane = M.nr * M.NV
        dirf, fac = self.dirf(), self.factor(net)
        bend = (0.0, p.b45, p.b90, 1e3, 1e3)
        tot = 0.0
        near = self.via_near(net) if (p.via_near_mm > 0 and net not in M.plane_site) else None
        if p.pad_axis:
            lines, drop = self.pad_lines(net)
            dset = set(drop.tolist())
        elif p.pad_center:
            self.pad_center_map(net)
            pcent_key = self._padcent_key.get(net, {})
        for path in self.routes[net]:
            s_arr, c_arr = (path // N).tolist(), (path % N).tolist()
            if p.pad_axis and len(path) >= 2:
                # pad entry: an end on a pad that has centre lines must sit on a line and run along it
                for a, b in ((len(path) - 2, len(path) - 1), (1, 0)):
                    sb = s_arr[b]
                    if sb >= plane:
                        continue
                    key = (sb // M.NV) * N + c_arr[b]
                    if key in dset:
                        tot += p.pad_entry_cost
                    elif key in lines and s_arr[a] == sb:
                        di_, dj_ = c_arr[b] % nx - c_arr[a] % nx, c_arr[b] // nx - c_arr[a] // nx
                        ax = (0b0011 if dj_ == 0 else 0) | (0b1100 if di_ == 0 else 0)
                        if not (lines[key] & ax):
                            tot += p.pad_entry_cost
            elif p.pad_center and len(path) >= 2 and pcent_key:
                for b in (len(path) - 1, 0):
                    sb = s_arr[b]
                    if sb >= plane:
                        continue
                    key = (sb // M.NV) * N + c_arr[b]
                    PE = pcent_key.get(key)
                    if PE is not None and key != PE['center']:
                        dist = math.hypot((c_arr[b] % nx - PE['ic']) * g, (c_arr[b] // nx - PE['jc']) * g)
                        if dist > 0.12:
                            tot += p.pad_entry_cost
            head = None
            for a in range(len(path) - 1):
                sa, sb, ca, cb = s_arr[a], s_arr[a + 1], c_arr[a], c_arr[a + 1]
                if sa == sb:
                    di_, dj_ = cb % nx - ca % nx, cb // nx - ca // nx
                    k = STEP_K[(di_, dj_)]
                    tot += g * (1.0 if k < 4 else 1.41421356) * dirf[sb, 0 if dj_ == 0 else (1 if di_ == 0 else 2)] * fac[sb] \
                        * (1.0 + float(self.hist_layer(net, sb).reshape(-1)[cb]))
                    if head is None:
                        tot += p.bexit if k >= 4 else 0.0
                    else:
                        t = abs(ANG[head] - ANG[k])
                        tot += bend[min(t, 8 - t)]
                    head = k
                elif sa < plane and sb < plane and sa // M.NV == sb // M.NV:
                    tot += self.pol_wchange()
                elif self._is_pth_portal(net, cb):
                    if sa < plane and sb < plane and (sa % M.NV) != (sb % M.NV):
                        tot += self.pol_wchange()
                    head = None
                else:
                    tot += self.pol_via_cost(net)
                    if near is not None and not near.reshape(-1)[cb]:
                        tot += 0.5 * self.far_units()
                    if not (p.via_head and sa < plane and sb < plane):
                        head = None
        if net in self.fallback_diff_pairs and float(p.diff_pair_via_sym_pen) > 0.0:
            mate = self.fallback_diff_pairs[net]
            if self.net_used_layers(mate):
                tot += float(p.diff_pair_via_sym_pen) * abs(self.net_via_count(net) - self.net_via_count(mate))
        return tot

    def polish(self, nets):
        """One Gauss-Seidel pass: every net alone with the direction-aware search against the others' copper (hard),
        kept when it is legal, complete and cheaper in the polish metric."""
        from .core import CpuCore
        if not hasattr(self, '_pcpu'):
            self._pcpu = CpuCore(1)
        base = self.core
        self.core = PolishCore(base, self._pcpu)
        self.polishing = True
        hist_save = None
        if self.p.pour_guard and self.p.spoke_penalty > 0:
            hist_save = self.hist_trk.copy()
            self.spoke_history(self.p.spoke_penalty)
            self.hist_changed(base)
        c0 = c1 = 0.0
        better = 0
        try:
            for net in nets:
                if self.frozen(net):
                    continue                    # length-matched / coupled: keep its negotiated length
                old_routes, old_unr = list(self.routes[net]), self.unrouted.get(net)
                old_cost = self.polish_metric(net)
                old_neck = self.net_necked_mm(net) if (self.p.no_neck_first and self.m.NV > 1) else 0.0
                cells = [r % self.N for r in old_routes if len(r)]
                self._polish_old[net] = np.concatenate(cells) if cells else np.zeros(0, np.int64)
                passes = (self.p.via_near_mm > 0 and net not in self.m.plane_site,)
                new_cost = old_cost
                for near_pass in passes:
                    self._near_pass = near_pass
                    try:
                        self.route_batch([net], 0.0)
                    finally:
                        self._near_pass = False
                    new_cost = self.polish_metric(net)
                    new_neck = self.net_necked_mm(net) if (self.p.no_neck_first and self.m.NV > 1) else 0.0
                    why = ('conflict' if self.conflicts_near(net) else 'unrouted' if self.unrouted.get(net) != old_unr
                           else 'necked' if (self.p.no_neck_first and old_neck < 1e-6 and new_neck > 1e-6)
                           else 'dearer' if new_cost > old_cost + 1e-6 else 'guard' if not self.pour_ok() else None)
                    if why:
                        self.stats[f'polish_reject_{why}' + ('_near' if near_pass else '')] += 1
                        self.stamp(net, -1)
                        self.routes[net] = old_routes
                        self._set_unrouted(net, old_unr or [])
                        self.stamp(net, +1)
                        new_cost = old_cost
                    else:
                        if near_pass:
                            self.stats['polish_near_kept'] += 1
                        break
                # Full-width-first trial: if this net still has necked-down segments but every island allows
                # nominal width, try routing full-width only (wider ROI) and prefer it over any necked route.
                fw_kept = False
                if self.p.no_neck_first and self.m.NV > 1 and self.net_necked_mm(net) > 1e-6 \
                        and self.can_route_full_width(net):
                    cur_routes, cur_unr = list(self.routes[net]), self.unrouted.get(net)
                    cur_segs, _ = self.net_geometry(net)
                    cur_len = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in cur_segs)
                    self._force_full_width = True
                    try:
                        self.route_batch([net], 0.0)
                    finally:
                        self._force_full_width = False
                    fw_segs, _ = self.net_geometry(net)
                    fw_len = sum(math.hypot(x2 - x1, y2 - y1) for (_, x1, y1, x2, y2, _) in fw_segs)
                    fw_ok = (not self.conflicts_near(net) and self.unrouted.get(net) == cur_unr
                             and self.net_necked_mm(net) < 1e-6 and fw_len <= cur_len + 60.0 and self.pour_ok())
                    if fw_ok:
                        self.stats['polish_full_width_kept'] += 1
                        new_cost = self.polish_metric(net)
                        fw_kept = True
                    else:
                        self.stamp(net, -1)
                        self.routes[net] = cur_routes
                        self._set_unrouted(net, cur_unr or [])
                        self.stamp(net, +1)
                if fw_kept or new_cost < old_cost - 1e-6:
                    better += 1
                c0 += old_cost
                c1 += new_cost
        finally:
            self.core = base
            self.polishing = False
            if hist_save is not None:
                self.hist_trk[:] = hist_save
                self.hist_changed(base)
        return c0, c1, better

    # ------------------------------------------------------------------ smoothing
    @staticmethod
    def octi_cells(a, b, variant):
        """Grid cells from a (exclusive) to b (inclusive) along an octilinear 2-segment path: variant 0 diagonal
        first, 1 straight first."""
        (i0, j0), (i1, j1) = a, b
        dx, dy = i1 - i0, j1 - j0
        sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
        nd = min(abs(dx), abs(dy))
        ns_ = max(abs(dx), abs(dy)) - nd
        st = (sx, 0) if abs(dx) > abs(dy) else (0, sy)
        steps = [(sx, sy)] * nd + [st] * ns_ if variant == 0 else [st] * ns_ + [(sx, sy)] * nd
        out, i, j = [], i0, j0
        for (u, v) in steps:
            i += u
            j += v
            out.append((i, j))
        return out

    def smooth_path(self, net, path, fixed, extra_block=None):
        M, G, N = self.m, self.m.grid, self.N
        nx = G.nx
        plane = M.nr * M.NV
        s_arr, c_arr = (path // N).tolist(), (path % N).tolist()
        out = []
        k = 0
        n = len(path)
        while k < n:
            s = s_arr[k]
            e = k
            while e + 1 < n and s_arr[e + 1] == s:
                e += 1
            run = [(c % nx, c // nx) for c in c_arr[k:e + 1]]
            if s >= plane or len(run) < 3:
                out += [s * N + j * nx + i for (i, j) in run]
                k = e + 1
                continue
            li, v = s // M.NV, s % M.NV
            rc = M.net_rcs[net][v]
            fx = np.fromiter(((li, run[q][1] * nx + run[q][0]) in fixed for q in range(len(run))), np.uint8, len(run))
            cnt2d = self.cnt_trk[rc, li]
            if extra_block:
                blk_li = extra_block.get(li)
                if blk_li is not None and len(blk_li):
                    cnt2d = cnt2d.copy()
                    cnt2d.reshape(-1)[blk_li] += 1
            cells = self.core.smooth_run(nx, M.own_trk[rc, li], cnt2d, net, np.array(run, np.int32),
                                         fx).tolist()
            out += [s * N + j * nx + i for (i, j) in cells]
            k = e + 1
        return np.array(out, np.int64)

    def smooth_all(self, nets):
        M = self.m
        n0 = n1 = 0
        for net in nets:
            if net in self.protected_nets or not self.routes[net]:
                continue
            fixed = set()
            for p in self.routes[net]:
                for c in (int(p[0]), int(p[-1])):
                    s = c // self.N
                    if s < M.nr * M.NV:
                        fixed.add((s // M.NV, c % self.N))
            for a in M.attach[net]:
                for c in a.tolist():
                    fixed.add(((c // self.N) // M.NV, c % self.N))
            old = list(self.routes[net])
            n0 += len(self.net_geometry(net)[0])
            self.stamp(net, -1)
            if self.ordered_chains(net):
                plane = M.nr * M.NV
                # For ordered-chain nets, prevent smoothing of any hop from shortcutting across other hops/islands.
                new_routes = []
                for pi, p in enumerate(old):
                    ends = set()
                    for st in (int(p[0]), int(p[-1])):
                        s_ = st // self.N
                        if s_ < plane:
                            k_isl = self.cell_isl[net].get((s_ // M.NV) * self.N + (st % self.N))
                            if k_isl is not None:
                                ends.add(k_isl)
                    blk = defaultdict(set)
                    for ki, a in enumerate(M.attach[net]):
                        if ki not in ends:
                            for st in a.tolist():
                                s_ = st // self.N
                                if s_ < plane:
                                    blk[s_ // M.NV].add(st % self.N)
                    for pj, q in enumerate(old):
                        if pj == pi:
                            continue
                        for st in np.asarray(q).tolist():
                            s_ = st // self.N
                            if s_ < plane:
                                c_ = st % self.N
                                li_ = s_ // M.NV
                                k_isl = self.cell_isl[net].get(li_ * self.N + c_)
                                if k_isl not in ends:
                                    blk[li_].add(c_)
                    blk_arr = {li_: np.array(sorted(cs), np.int64) for li_, cs in blk.items() if cs}
                    new_routes.append(self.smooth_path(net, p, fixed, extra_block=blk_arr))
                self.routes[net] = new_routes
            else:
                self.routes[net] = [self.smooth_path(net, p, fixed) for p in old]
            self.stamp(net, +1)
            if self.conflicts_near(net) or not self.pour_ok():
                self.stamp(net, -1)
                self.routes[net] = old
                self.stamp(net, +1)
            n1 += len(self.net_geometry(net)[0])
        return n0, n1

    # ------------------------------------------------------------------ output
    def solution(self):
        M, P = self.m, self.m.prob
        tracks, vias = [], []
        for net in M.route_nets:
            segs, vs = self.net_geometry_hdi(net)
            vs_xy = [(x, y) for (x, y, _) in vs]
            segs = split_junctions(segs, vs_xy)
            n = P.nets[net]
            for (li, x1, y1, x2, y2, w) in segs:
                tracks.append(dict(net_name=n['name'], layer=M.rl[li], a=[round(x1, 6), round(y1, 6)],
                                   b=[round(x2, 6), round(y2, 6)], width=w))
            for (x, y, vt) in vs:
                diam, drill, span, kind, _ = self.via_meta(net, vt)
                vrec = dict(net_name=n['name'], pos=[x, y], diameter=diam, drill=drill, span=span)
                if kind != 'through' or M.nvt > 1:
                    vrec['via_type'] = kind
                vias.append(vrec)
        unrouted = []
        for net, ks in self.unrouted.items():
            for k in ks:
                unrouted.append(dict(net_name=P.nets[net]['name'], island_pads=M.net_islands[net][k]['refs']))
        out = dict(format='gpuroute-solution', version=1, tracks=tracks, vias=vias, unrouted=unrouted,
                   conflicts={P.nets[n]['name']: len(c) for n, c in getattr(self, 'final_conflicts', {}).items()},
                   stats=dict(self.stats), history=getattr(self, 'history', []))
        if self.p.fillet_mm > 0.0 and not getattr(self, 'final_conflicts', None):
            from .optimize import fillet_solution
            nf = fillet_solution(self, out, self.p.fillet_mm)
            out['stats']['arcs_filleted'] = nf
        if getattr(self, 'dropped_nets', None):
            out['dropped_nets'] = [P.nets[n]['name'] for n in self.dropped_nets]
        if getattr(self, 'baseline_shorts', None):
            out['baseline_shorts'] = list(self.baseline_shorts)
        return out


def split_junctions(segs, vias):
    """Split every segment at each same-layer segment end point or via that lies on its interior (grid-exact), so
    every connection is end-to-end (KiCad reports T-junction stubs as dangling)."""
    pts = defaultdict(set)
    for (li, x1, y1, x2, y2, w) in segs:
        pts[li].add((round(x1, 6), round(y1, 6)))
        pts[li].add((round(x2, 6), round(y2, 6)))
    for (x, y) in vias:
        for li in list(pts):
            pts[li].add((round(x, 6), round(y, 6)))
    out = []
    for (li, x1, y1, x2, y2, w) in segs:
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        cuts = []
        for (px, py) in pts[li]:
            if L2 == 0:
                break
            t = ((px - x1) * dx + (py - y1) * dy) / L2
            if 1e-9 < t < 1 - 1e-9 and abs((px - x1) * dy - (py - y1) * dx) / np.sqrt(L2) < 1e-6:
                cuts.append((t, px, py))
        cuts.sort()
        chain = [(x1, y1)] + [(px, py) for _, px, py in cuts] + [(x2, y2)]
        for a, b in zip(chain, chain[1:]):
            out.append((li, a[0], a[1], b[0], b[1], w))
    return out


def axis_k(it):
    """Step direction k of a straight track item along a grid axis or diagonal (within 0.5 degrees), else None."""
    (ax, ay), (bx, by) = it['pts'][0], it['pts'][-1]
    dx, dy = bx - ax, by - ay
    L = np.hypot(dx, dy)
    if L < 1e-9:
        return None
    a = np.degrees(np.arctan2(dy, dx)) % 180.0
    for ang, k in ((0.0, 0), (180.0, 0), (90.0, 2), (45.0, 4), (135.0, 6)):
        if abs(a - ang) < 0.5:
            return k
    return None


_PLOG = None


def _polish_log():
    global _PLOG
    if _PLOG is None:
        import os
        p = os.environ.get('GPUROUTE_POLISH_LOG')
        if p:
            import atexit
            _PLOG = open(p, 'w')
            atexit.register(_PLOG.close)
        else:
            _PLOG = False
    return _PLOG or None


class PolishCore:
    """Search core for the polish pass: direction-aware search (GPU when polish_gpu=1 and ns <= 5, else CPU);
    stamping and map sync delegate to the base core."""
    name = 'polish'

    def __init__(self, base, cpu):
        self.base, self.cpu = base, cpu

    def __getattr__(self, k):
        return getattr(self.base, k)

    def run_jobs(self, router, jobs):
        if not jobs:
            return
        from .core import target_box
        p, g = router.p, router.m.grid.g
        plog = _polish_log()
        if router.p.polish_gpu and hasattr(self.base, 'plane_idx') and router.m.ns <= 49:
            from .gpu import run_jobs_dir
            t0 = time.perf_counter()
            run_jobs_dir(self.base, router, jobs)
            if plog:
                for j in jobs:
                    i0, j0, i1, j1 = j.roi
                    print(j.net, int(j.plane), (i1 - i0) * (j1 - j0), len(j.src), len(j.tgt), 0,
                          round((time.perf_counter() - t0) * 1e3 / len(jobs), 1), len(j.path), file=plog, flush=True)
            return
        wch_c = router.pol_wchange()
        def _one(j):
            via_c = router.pol_via_cost(j.net)
            vtc = router.vt_costs(via_c)
            ps = router.m.plane_site.get(j.net) if j.plane else None
            vb = np.ascontiguousarray(j.vblock) if j.vblock is not None else None
            t0 = time.perf_counter()
            path, cost, e = self.cpu.search_dir(router.S(j.net), j.net, j.roi, j.src, j.tgt, via_c, wch_c,
                                                g, p.b45, p.b90, p.bexit, ps, vb, target_box(router, j),
                                                j.smask, j.tmask, float(j.pres), via_head=p.via_head, vt_cost=vtc)
            j.path, j.cost = path, cost
            return e, time.perf_counter() - t0

        if len(jobs) > 1 and getattr(self.cpu, 'threads', 1) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(len(jobs), self.cpu.threads)) as ex:
                res = list(ex.map(_one, jobs))
        else:
            res = [_one(j) for j in jobs]
        exp = 0
        for j, (e, dt) in zip(jobs, res):
            exp += e
            if plog:
                i0, j0, i1, j1 = j.roi
                print(j.net, int(j.plane), (i1 - i0) * (j1 - j0), len(j.src), len(j.tgt), e,
                      round(dt * 1e3, 1), len(j.path), file=plog, flush=True)
        router.stats['expanded'] += exp
