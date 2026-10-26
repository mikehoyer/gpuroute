// gpuroute CPU reference core (C ABI, called from Python via ctypes). No I/O, no network.
//
// Cost model shared with the CUDA core (see DESIGN.md "Search contract"):
//   state = (s, j, i): s = state layer (routing layer x width variant, or the virtual plane layer).
//   lateral step into (s, x) of length len (mm) and step class c (0 along x, 1 along y, 2 diagonal):
//       len * dirf[s][c] * factor[s] * (1 + hist[s][x]) * (1 + pres * cnt[s][x]),   (dirf >= 1: preferred direction)
//       legal iff own[s][x] in {-1, net}; no lateral moves on the plane layer.
//   via at x between states on different routing layers, or into the plane layer:
//       via_cost * (1 + hist_via[x]) * (1 + pres * cnt_via[x]), legal iff own_via[x] in {-1, net}, the entered
//       routing state is legal, and (plane layer) bit 0 of plane_site[x].
//   into the plane without a via (the net's pour on the current routing layer L counts as its plane): wchange, legal
//       iff bit 1 + L of plane_site[x]; preferred over the via when both are possible.
//   width change on the same routing layer: wchange, legal iff the entered state is legal.
//   via_block (optional) [h][w], ROI-local: extra cells where no via may go (own vias, hole-to-hole).
//   own_sub (optional) [ns][h][w], ROI-local: 1 where the net's own previous route is counted in cnt (Jacobi
//       batches keep the old stamps in the maps): subtracted from cnt[s]; slot ns-1 (plane state) is for cnt_via.
//   targets: listed states, plus every plane-layer state when plane_site != null.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <queue>
#include <algorithm>
#include <array>
#include <thread>
#include <cstdlib>

extern "C" {

int gr_version() { return 1; }

// Union of capsules (segment a-b with radius R; a == b for a disk) as sorted unique flat cell indices j*nx+i.
// Returns the count, or -(count) if it exceeds cap (nothing written past cap).
// x-interval (lo, hi) of the capsule (segment a-b, radius R) on the horizontal line y; false if empty.
// The capsule is convex, so its intersection with the line is the hull of the intersections with the two end
// disks and with the strip between them (|distance to the segment's line| < R, projection within [0, 1]).
static bool capsule_row(double ax, double ay, double bx, double by, double R, double y, double& lo, double& hi) {
    lo = INFINITY; hi = -INFINITY;
    for (int e = 0; e < 2; ++e) {
        double cx = e ? bx : ax, cy = e ? by : ay, dy = y - cy, q = R * R - dy * dy;
        if (q > 0) { double r = std::sqrt(q); lo = std::min(lo, cx - r); hi = std::max(hi, cx + r); }
    }
    double dx = bx - ax, dyy = by - ay, L = std::sqrt(dx * dx + dyy * dyy);
    if (L > 0) {
        double nx = -dyy / L, ny = dx / L;           // unit normal
        double ux = dx / (L * L), uy = dyy / (L * L);  // t = (p - a) . u
        double s0 = -INFINITY, s1 = INFINITY;        // strip: |nx (x-ax) + ny (y-ay)| < R
        if (std::fabs(nx) > 1e-12) {
            double c = ny * (y - ay);
            double x1 = ax + (-R - c) / nx, x2 = ax + (R - c) / nx;
            s0 = std::min(x1, x2); s1 = std::max(x1, x2);
        } else if (std::fabs(ny * (y - ay)) >= R) s0 = INFINITY;
        if (std::fabs(ux) > 1e-12) {                 // 0 <= ux (x-ax) + uy (y-ay) <= 1
            double c = uy * (y - ay);
            double x1 = ax + (0 - c) / ux, x2 = ax + (1 - c) / ux;
            s0 = std::max(s0, std::min(x1, x2)); s1 = std::min(s1, std::max(x1, x2));
        } else {
            double t = uy * (y - ay);
            if (t < 0 || t > 1) s0 = INFINITY;
        }
        if (s0 < s1) { lo = std::min(lo, s0); hi = std::max(hi, s1); }
    }
    return lo < hi;
}

// Union of capsules (segment a-b with radius R; a == b for a disk) as sorted unique flat cell indices j*nx+i.
// A cell is included when its centre lies inside the closed capsule (row spans, boundary cells included).
// Returns the count, or -(count) if it exceeds cap (nothing written then).
int64_t gr_capsule_cells(int nx, int ny, double x0, double y0, double g, int ncap, const double* caps,
                         int64_t* out, int64_t cap) {
    static thread_local std::vector<uint8_t> mark;
    if (mark.size() < (size_t)nx * ny) mark.assign((size_t)nx * ny, 0);
    std::vector<int64_t> cells;
    for (int k = 0; k < ncap; ++k) {
        const double* c = caps + 5 * k;
        double ax = c[0], ay = c[1], bx = c[2], by = c[3], R = c[4];
        int cj0 = std::max(0, (int)std::floor((std::min(ay, by) - R - y0) / g));
        int cj1 = std::min(ny, (int)std::ceil((std::max(ay, by) + R - y0) / g) + 1);
        for (int j = cj0; j < cj1; ++j) {
            double lo, hi;
            if (!capsule_row(ax, ay, bx, by, R, y0 + j * g, lo, hi)) continue;
            int i0 = std::max(0, (int)std::ceil((lo - x0) / g - 1e-9));
            int i1 = std::min(nx - 1, (int)std::floor((hi - x0) / g + 1e-9));
            int64_t row = (int64_t)j * nx;
            for (int i = i0; i <= i1; ++i)
                if (!mark[row + i]) { mark[row + i] = 1; cells.push_back(row + i); }
        }
    }
    for (int64_t id : cells) mark[id] = 0;
    std::sort(cells.begin(), cells.end());
    int64_t n = (int64_t)cells.size();
    if (n > cap) return -n;
    std::memcpy(out, cells.data(), n * sizeof(int64_t));
    return n;
}

// Union of capsules as row spans (j, i0, i1) inclusive, merged per row, sorted. Same cells as gr_capsule_cells.
// out: 3 int32 per span. Returns the span count, or -(count) if it exceeds cap.
int64_t gr_capsule_spans(int nx, int ny, double x0, double y0, double g, int ncap, const double* caps,
                         int32_t* out, int64_t cap) {
    std::vector<std::array<int32_t, 3>> sp;
    for (int k = 0; k < ncap; ++k) {
        const double* c = caps + 5 * k;
        double ax = c[0], ay = c[1], bx = c[2], by = c[3], R = c[4];
        int cj0 = std::max(0, (int)std::floor((std::min(ay, by) - R - y0) / g));
        int cj1 = std::min(ny, (int)std::ceil((std::max(ay, by) + R - y0) / g) + 1);
        for (int j = cj0; j < cj1; ++j) {
            double lo, hi;
            if (!capsule_row(ax, ay, bx, by, R, y0 + j * g, lo, hi)) continue;
            int i0 = std::max(0, (int)std::ceil((lo - x0) / g - 1e-9));
            int i1 = std::min(nx - 1, (int)std::floor((hi - x0) / g + 1e-9));
            if (i0 <= i1) sp.push_back({j, i0, i1});
        }
    }
    std::sort(sp.begin(), sp.end());
    int64_t n = 0;
    for (size_t k = 0; k < sp.size(); ++k) {
        if (n > 0 && n <= cap && out[3 * (n - 1)] == sp[k][0] && sp[k][1] <= out[3 * (n - 1) + 2] + 1) {
            out[3 * (n - 1) + 2] = std::max(out[3 * (n - 1) + 2], sp[k][2]);
            continue;
        }
        if (n < cap) { out[3 * n] = sp[k][0]; out[3 * n + 1] = sp[k][1]; out[3 * n + 2] = sp[k][2]; }
        ++n;
    }
    return n <= cap ? n : -(int64_t)sp.size();
}

// Stamp one net's copper into every routing class's count maps (router.stamp, DESIGN rev 1 "Count maps").
// segs: nseg x (li, x1, y1, x2, y2, track width), vias: nvia x (x, y), rcp: nrc x (w, c, vd, vdr) = the class's
// track width, its clearance to this net, via diameter and drill. Capsule radii, in this exact operation order (so
// the cells match the Python reference bit for bit):
//   track map (rc, li):  segments on li  w/2 + c + sw/2 + margin      vias  w/2 + c + vrB + margin
//   via map rc:          all segments    max(vd/2 + c, vdr/2 + hc) + sw/2 + margin
//                        vias            max(vd/2 + c + vrB, vdr/2 + vdB + h2h) + margin
// Classes with the same radii share one rasterisation. Out: spans (map, j, i0, i1), map = rc*nr + li for track maps,
// nrc*nr + rc for via maps, in (rc, li..., via) order; delta is added to cnt_trk [nrc][nr][ny][nx] / cnt_via
// [nrc][ny][nx] when delta != 0. Returns the span count, or -(count) if it exceeds cap (maps untouched then).
int64_t gr_stamp(int nx, int ny, double x0, double y0, double g, int nseg, const double* segs, int nvia,
                 const double* vias, int nrc, const double* rcp, int nr, double vrB, double vdB, double hc, double h2h,
                 double margin, int32_t* cnt_trk, int32_t* cnt_via, int32_t delta, int32_t* out, int64_t cap) {
    std::vector<std::array<int32_t, 4>> all;
    std::vector<double> caps;
    std::vector<int32_t> sp;
    struct Key { int li; double a, b; std::vector<int32_t> sp; };
    std::vector<Key> cache;
    auto raster = [&](int li, double a, double b, bool via_map) -> const std::vector<int32_t>& {
        for (auto& k : cache) if (k.li == li && k.a == a && k.b == b) return k.sp;
        caps.clear();
        for (int k = 0; k < nseg; ++k) {
            const double* q = segs + 6 * k;
            if (!via_map && (int)q[0] != li) continue;
            double r = via_map ? a + q[5] / 2 + margin : a + q[5] / 2 + margin;
            caps.insert(caps.end(), {q[1], q[2], q[3], q[4], r});
        }
        for (int k = 0; k < nvia; ++k) caps.insert(caps.end(), {vias[2 * k], vias[2 * k + 1], vias[2 * k], vias[2 * k + 1], b + margin});
        Key key{li, a, b, {}};
        int ncap = (int)(caps.size() / 5);
        if (ncap) {
            int64_t c = 1 << 12;
            for (;;) {
                key.sp.resize(3 * c);
                int64_t n = gr_capsule_spans(nx, ny, x0, y0, g, ncap, caps.data(), key.sp.data(), c);
                if (n >= 0) { key.sp.resize(3 * n); break; }
                c = -n;
            }
        }
        cache.push_back(std::move(key));
        return cache.back().sp;
    };
    for (int rc = 0; rc < nrc; ++rc) {
        const double w = rcp[4 * rc], c = rcp[4 * rc + 1], vd = rcp[4 * rc + 2], vdr = rcp[4 * rc + 3];
        for (int li = 0; li < nr; ++li) {
            // seg radius w/2 + c + sw/2 + margin: a = w/2 + c; via radius w/2 + c + vrB (+ margin)
            const double a = w / 2 + c, b = w / 2 + c + vrB;
            const std::vector<int32_t> v = raster(li, a, b, false);
            for (size_t k = 0; k < v.size(); k += 3) all.push_back({rc * nr + li, v[k], v[k + 1], v[k + 2]});
        }
        const double a = std::max(vd / 2 + c, vdr / 2 + hc), b = std::max(vd / 2 + c + vrB, vdr / 2 + vdB + h2h);
        const std::vector<int32_t> v = raster(-1, a, b, true);
        for (size_t k = 0; k < v.size(); k += 3) all.push_back({nrc * nr + rc, v[k], v[k + 1], v[k + 2]});
    }
    int64_t n = (int64_t)all.size();
    if (n > cap) return -n;
    const int64_t N = (int64_t)nx * ny;
    for (int64_t k = 0; k < n; ++k) {
        const auto& q = all[k];
        std::memcpy(out + 4 * k, q.data(), 16);
        if (delta) {
            int32_t* row = (q[0] < nrc * nr ? cnt_trk + (int64_t)q[0] * N : cnt_via + (int64_t)(q[0] - nrc * nr) * N) + (int64_t)q[1] * nx;
            for (int i = q[2]; i <= q[3]; ++i) row[i] += delta;
        }
    }
    return n;
}

// Octilinear smoothing of one same-layer run (router.smooth_path): run = n cells (i, j); fixed[q] = 1 where the run
// must keep its cell (path ends, island cells). Between fixed cells, greedily replace run[i..j] by the 2-segment
// octilinear connection (diagonal first, else straight first) of the farthest j whose cells are all legal (own in
// {-1, net} and cnt == 0; the net's own stamp is removed by the caller), giving up after 8 consecutive misses.
// out: up to cap cells (i, j); returns the count or -1 if cap is too small.
static void octi_cells(int i0, int j0, int i1, int j1, int variant, std::vector<std::array<int32_t, 2>>& out) {
    int dx = i1 - i0, dy = j1 - j0;
    int sx = (dx > 0) - (dx < 0), sy = (dy > 0) - (dy < 0);
    int nd = std::min(std::abs(dx), std::abs(dy)), ns_ = std::max(std::abs(dx), std::abs(dy)) - nd;
    int stx = std::abs(dx) > std::abs(dy) ? sx : 0, sty = std::abs(dx) > std::abs(dy) ? 0 : sy;
    out.clear();
    int i = i0, j = j0;
    for (int pass = 0; pass < 2; ++pass) {
        bool diag = (pass == 0) == (variant == 0);
        int cnt = diag ? nd : ns_;
        for (int k = 0; k < cnt; ++k) {
            i += diag ? sx : stx; j += diag ? sy : sty;
            out.push_back({i, j});
        }
    }
}

int64_t gr_smooth_run(int nx, const int32_t* own, const int32_t* cnt, int net, int n, const int32_t* run,
                      const uint8_t* fixed, int32_t* out, int64_t cap) {
    std::vector<std::array<int32_t, 2>> res, cc, best;
    auto ok = [&](const std::vector<std::array<int32_t, 2>>& cells) {
        for (auto& c : cells) {
            int64_t x = (int64_t)c[1] * nx + c[0];
            if (!(own[x] == -1 || own[x] == net) || cnt[x] != 0) return false;
        }
        return true;
    };
    std::vector<int> fx{0};
    for (int q = 1; q < n - 1; ++q) if (fixed[q]) fx.push_back(q);
    fx.push_back(n - 1);
    res.push_back({run[0], run[1]});
    for (size_t f = 0; f + 1 < fx.size(); ++f) {
        int a = fx[f], b = fx[f + 1];
        int i = a;
        while (i < b) {
            int best_j = i + 1;
            best.assign(1, {run[2 * (i + 1)], run[2 * (i + 1) + 1]});
            int misses = 0;
            for (int j = i + 2; j <= b; ++j) {
                bool found = false;
                for (int var = 0; var < 2 && !found; ++var) {
                    octi_cells(run[2 * i], run[2 * i + 1], run[2 * j], run[2 * j + 1], var, cc);
                    if (ok(cc)) found = true;
                }
                if (found) { best_j = j; best = cc; misses = 0; }
                else if (++misses > 8) break;
            }
            res.insert(res.end(), best.begin(), best.end());
            i = best_j;
        }
    }
    if ((int64_t)res.size() > cap) return -1;
    for (size_t k = 0; k < res.size(); ++k) { out[2 * k] = res[k][0]; out[2 * k + 1] = res[k][1]; }
    return (int64_t)res.size();
}


// ---------------------------------------------------------------------------------------------------------------
// Static legality maps (model.py _static_maps), bit-identical to the numpy reference: the same float64 formulas in
// the same order (the library is built with -ffp-contract=off). Owner merge per cell: -1 free; n = only net n's
// copper within reach; -2 blocked for all (two nets, netless copper, holes, rule areas).
static inline void merge_owner1(int32_t& m, int net) {
    if (net <= 0) { m = -2; return; }
    m = (m == -1 || m == net) ? net : -2;
}
static inline double seg_dist1(double X, double Y, double ax, double ay, double bx, double by) {
    double dx = bx - ax, dy = by - ay;
    double L2 = dx * dx + dy * dy;
    if (L2 <= 0) return std::hypot(X - ax, Y - ay);
    double t = ((X - ax) * dx + (Y - ay) * dy) / L2;
    t = std::min(1.0, std::max(0.0, t));
    return std::hypot(X - (ax + t * dx), Y - (ay + t * dy));
}
static inline double boundary_dist1(double X, double Y, const double* p, int n, bool closed) {
    if (n == 1) return std::hypot(X - p[0], Y - p[1]);
    double d = INFINITY;
    int m = (closed && n > 2) ? n : n - 1;
    for (int i = 0; i < m; ++i) {
        int j = (i + 1) % n;
        d = std::min(d, seg_dist1(X, Y, p[2 * i], p[2 * i + 1], p[2 * j], p[2 * j + 1]));
    }
    return d;
}
static inline bool inside1(double X, double Y, const double* p, int n) {
    bool in = false;
    for (int i = 0; i < n; ++i) {
        double x1 = p[2 * i], y1 = p[2 * i + 1], x2 = p[2 * ((i + 1) % n)], y2 = p[2 * ((i + 1) % n) + 1];
        if (y1 == y2) continue;
        bool cond = (Y >= std::min(y1, y2)) && (Y < std::max(y1, y2));
        double xc = x1 + (Y - y1) * (x2 - x1) / (y2 - y1);
        if (cond && X < xc) in = !in;
    }
    return in;
}
static inline double prim_dist1(double X, double Y, const double* p, int n, double r) {
    double d = boundary_dist1(X, Y, p, n, true);
    if (n >= 3 && inside1(X, Y, p, n)) d = -d;
    return d - r;
}
struct Win { int i0, j0, i1, j1; };
static Win window1(int nx, int ny, double x0, double y0, double g, const double* p, int n, double r) {
    double xmin = INFINITY, ymin = INFINITY, xmax = -INFINITY, ymax = -INFINITY;
    for (int k = 0; k < n; ++k) {
        xmin = std::min(xmin, p[2 * k]); xmax = std::max(xmax, p[2 * k]);
        ymin = std::min(ymin, p[2 * k + 1]); ymax = std::max(ymax, p[2 * k + 1]);
    }
    xmin -= r; ymin -= r; xmax += r; ymax += r;
    Win w;
    w.i0 = std::max(0, (int)std::floor((xmin - x0) / g));
    w.j0 = std::max(0, (int)std::floor((ymin - y0) / g));
    w.i1 = std::min(nx, (int)std::ceil((xmax - x0) / g) + 1);
    w.j1 = std::min(ny, (int)std::ceil((ymax - y0) / g) + 1);
    return w;
}

// Fixed copper. Per item: ili = routable layer index or -1, inet, icsig (clearance signature of its net), iflags bit 0
// = use the pad matrix cmp (pads, graphics), bit 1 = SMD pad (no via inside), ilc = local clearance, ir = radius,
// inpts points (x, y) in pts. Per class rc: tr / vr / drr = track, via and drill radius, sig = its signature.
static int worker_threads() {               // owner rule: at most 8 worker threads on trogdor
    const char* e = getenv("GPUROUTE_THREADS");
    int n = e ? atoi(e) : 8;
    return std::max(1, std::min(8, n));
}

}  // extern "C"
template <class F> static void parallel_ranges(int n, F f) {
    int nt = std::min(worker_threads(), std::max(1, n));
    if (nt == 1) { f(0, n); return; }
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) th.emplace_back(f, n * t / nt, n * (t + 1) / nt);
    for (auto& x : th) x.join();
}

extern "C" {
void gr_static_copper(int nx, int ny, double x0, double y0, double g, int nrc, int nr, const double* tr,
                      const double* vr, const double* drr, const int32_t* sig, int nsig, const double* cm,
                      const double* cmp, double reach, double hc, double margin, int nitem, const int32_t* ili,
                      const int32_t* inet, const int32_t* icsig, const uint8_t* iflags, const double* ilc,
                      const double* ir, const int32_t* inpts, const double* pts, int32_t* own_trk, int32_t* own_via) {
    const int64_t N = (int64_t)nx * ny;
    // classes are split over the worker threads: each owns the maps of its classes (no shared writes)
    parallel_ranges(nrc, [&](int rc0, int rc1) {
        std::vector<double> thr_t(nrc), thr_v(nrc), thr_s(nrc);
        const double* p = pts;
        for (int it = 0; it < nitem; ++it) {
            const int n = inpts[it];
            const double r = ir[it];
            Win w = window1(nx, ny, x0, y0, g, p, n, r + reach);
            const double* cmx = (iflags[it] & 1) ? cmp : cm;
            double tmax = -INFINITY;
            for (int rc = rc0; rc < rc1; ++rc) {
                double cl = std::max(cmx[(int64_t)sig[rc] * nsig + icsig[it]], ilc[it]);
                thr_t[rc] = tr[rc] + cl + margin;
                thr_v[rc] = std::max(vr[rc] + cl, drr[rc] + hc) + margin;
                thr_s[rc] = vr[rc] + margin;
                tmax = std::max(tmax, std::max(ili[it] >= 0 ? thr_t[rc] : -INFINITY, std::max(thr_v[rc], thr_s[rc])));
            }
            for (int j = w.j0; j < w.j1; ++j) {
                const double Y = y0 + j * g;
                for (int i = w.i0; i < w.i1; ++i) {
                    const double X = x0 + i * g;
                    const double d = prim_dist1(X, Y, p, n, r);
                    if (!(d < tmax)) continue;
                    const int64_t c = (int64_t)j * nx + i;
                    for (int rc = rc0; rc < rc1; ++rc) {
                        if (ili[it] >= 0 && d < thr_t[rc]) merge_owner1(own_trk[((int64_t)rc * nr + ili[it]) * N + c], inet[it]);
                        if (d < thr_v[rc]) merge_owner1(own_via[(int64_t)rc * N + c], inet[it]);
                        if ((iflags[it] & 2) && d < thr_s[rc]) merge_owner1(own_via[(int64_t)rc * N + c], -1);
                    }
                }
            }
            p += 2 * n;
        }
    });
}

// Drilled holes: hole-to-hole for vias of every class; NPTH (inpth) also keep tracks and vias at max(hc, lc).
void gr_static_holes(int nx, int ny, double x0, double y0, double g, int nrc, int nr, const double* tr,
                     const double* vr, const double* drr, double reach, double hc, double h2h, double margin, int nh,
                     const uint8_t* inpth, const double* ilc, const double* ir, const int32_t* inpts,
                     const double* pts, int32_t* own_trk, int32_t* own_via) {
    const int64_t N = (int64_t)nx * ny;
    parallel_ranges(nrc, [&](int rc0, int rc1) {
        const double* p = pts;
        for (int it = 0; it < nh; ++it) {
            const int n = inpts[it];
            const double r = ir[it];
            Win w = window1(nx, ny, x0, y0, g, p, n, r + reach);
            const double cl = std::max(hc, ilc[it]);
            for (int j = w.j0; j < w.j1; ++j) {
                const double Y = y0 + j * g;
                for (int i = w.i0; i < w.i1; ++i) {
                    const double X = x0 + i * g;
                    const double d = prim_dist1(X, Y, p, n, r);
                    const int64_t c = (int64_t)j * nx + i;
                    for (int rc = rc0; rc < rc1; ++rc) {
                        if (d < drr[rc] + h2h + margin) merge_owner1(own_via[(int64_t)rc * N + c], -1);
                        if (inpth[it]) {
                            if (d < tr[rc] + cl + margin)
                                for (int li = 0; li < nr; ++li) merge_owner1(own_trk[((int64_t)rc * nr + li) * N + c], -1);
                            if (d < vr[rc] + cl + margin) merge_owner1(own_via[(int64_t)rc * N + c], -1);
                        }
                    }
                }
            }
            p += 2 * n;
        }
    });
}

// geom.poly_region_dist over a window [i0, i1) x [j0, j1): loops = outer then holes. Out (window row-major):
// dist (0 inside, else distance to the boundary), inside, boundary distance.
void gr_region_dist(double x0, double y0, double g, int i0, int j0, int i1, int j1, int nloops, const int32_t* npts,
                    const double* pts, double* dist, uint8_t* inside, double* dbound) {
    const int w = i1 - i0;
    auto rows = [&](int ja, int jb) {
    for (int j = ja; j < jb; ++j) {
        const double Y = y0 + j * g;
        for (int i = i0; i < i1; ++i) {
            const double X = x0 + i * g;
            const double* p = pts;
            bool in = false;
            double d = INFINITY;
            for (int L = 0; L < nloops; ++L) {
                const int n = npts[L];
                bool li = inside1(X, Y, p, n);
                double bd = boundary_dist1(X, Y, p, n, true);
                if (L == 0) { in = li; d = bd; }
                else { in = in && !li; d = std::min(d, bd); }
                p += 2 * n;
            }
            const int64_t k = (int64_t)(j - j0) * w + (i - i0);
            dist[k] = in ? 0.0 : d;
            inside[k] = in;
            dbound[k] = d;
        }
    }
    };
    if ((int64_t)(j1 - j0) * w < 200000) rows(j0, j1);
    else parallel_ranges(j1 - j0, [&](int a, int b) { rows(j0 + a, j0 + b); });
}


// 4-connected component labels of a w x h uint8 mask (0 = background): lab[] = 1.. per component, 0 background.
// Returns the component count.
int32_t gr_label(int w, int h, const uint8_t* mask, int32_t* lab) {
    const int64_t n = (int64_t)w * h;
    std::fill(lab, lab + n, 0);
    std::vector<int64_t> st;
    int32_t c = 0;
    for (int64_t s0 = 0; s0 < n; ++s0) {
        if (!mask[s0] || lab[s0]) continue;
        lab[s0] = ++c;
        st.assign(1, s0);
        while (!st.empty()) {
            int64_t q = st.back(); st.pop_back();
            int x = (int)(q % w), y = (int)(q / w);
            const int64_t nb[4] = {x > 0 ? q - 1 : -1, x < w - 1 ? q + 1 : -1, y > 0 ? q - w : -1, y < h - 1 ? q + w : -1};
            for (int k = 0; k < 4; ++k)
                if (nb[k] >= 0 && mask[nb[k]] && !lab[nb[k]]) { lab[nb[k]] = c; st.push_back(nb[k]); }
        }
    }
    return c;
}

// Add delta over spans (map, j, i0, i1) as written by gr_stamp.
void gr_apply_spans(int nx, int ny, int nrc, int nr, int32_t* cnt_trk, int32_t* cnt_via, const int32_t* sp, int64_t n,
                    int32_t delta) {
    const int64_t N = (int64_t)nx * ny;
    for (int64_t k = 0; k < n; ++k) {
        const int32_t* q = sp + 4 * k;
        int32_t* row = (q[0] < nrc * nr ? cnt_trk + (int64_t)q[0] * N : cnt_via + (int64_t)(q[0] - nrc * nr) * N) + (int64_t)q[1] * nx;
        for (int i = q[2]; i <= q[3]; ++i) row[i] += delta;
    }
}

void gr_span_add(int32_t* map, int nx, const int32_t* spans, int64_t n, int32_t delta) {
    for (int64_t k = 0; k < n; ++k) {
        int32_t* row = map + (int64_t)spans[3 * k] * nx;
        for (int i = spans[3 * k + 1]; i <= spans[3 * k + 2]; ++i) row[i] += delta;
    }
}

// Mark row spans (j, i0, i1) inside the ROI [i0,i1) x [j0,j1) into a w*h uint8 mask (value 1).
void gr_spans_mask(const int32_t* spans, int64_t n, int ri0, int rj0, int ri1, int rj1, uint8_t* mask) {
    const int w = ri1 - ri0;
    for (int64_t k = 0; k < n; ++k) {
        int j = spans[3 * k];
        if (j < rj0 || j >= rj1) continue;
        int a = std::max(spans[3 * k + 1], ri0), b = std::min(spans[3 * k + 2], ri1 - 1);
        uint8_t* row = mask + (int64_t)(j - rj0) * w;
        for (int i = a; i <= b; ++i) row[i - ri0] = 1;
    }
}

// A* lower bound to the targets' bounding box, dx / dy cells away: the cheapest lateral step along x / y / diagonal
// over the routing states (factor x direction factor; history, congestion, bends and transitions only add), with a
// diagonal never counted dearer than the two straight steps it can be replaced by. Shared with gpu_core.cu.
static inline void astar_coef(int ns, const int32_t* state_layer, const float* factor, const float* dirf, float g,
                              float* hc) {
    float mx = INFINITY, my = INFINITY, md = INFINITY;
    for (int s = 0; s < ns; ++s) {
        if (state_layer[s] < 0) continue;
        mx = std::min(mx, factor[s] * dirf[3 * s]);
        my = std::min(my, factor[s] * dirf[3 * s + 1]);
        md = std::min(md, factor[s] * dirf[3 * s + 2]);
    }
    hc[0] = g * mx; hc[1] = g * my; hc[2] = std::min(g * 1.41421356f * md, hc[0] + hc[1]);
}
static inline float astar_h(int dx, int dy, const float* hc) {
    int mn = std::min(dx, dy);
    return (float)mn * hc[2] + (float)(dx - mn) * hc[0] + (float)(dy - mn) * hc[1];
}

struct Node { float d; int32_t k; };
// Per-search scratch state without per-call allocation or O(ROI) initialisation: entries are valid only when their
// epoch matches the current search (thread-local pools, so the CPU core's worker threads do not share them).
#pragma pack(push, 1)
struct SState { uint32_t ep; float d; int32_t par; uint8_t f; };     // 13 bytes
#pragma pack(pop)
}  // extern "C"
template <class E> struct Lazy {
    std::vector<E> a;
    uint32_t cur = 0;
    E init{};
    void begin(size_t n, E ini) {
        init = ini;
        if (a.size() < n) a.resize(n);
        if (++cur == 0) { for (auto& e : a) e.ep = 0; cur = 1; }
        init.ep = cur;
    }
    inline E& operator[](size_t i) { E& e = a[i]; if (e.ep != cur) e = init; return e; }
};
struct SMask { uint32_t ep; uint8_t flag, smask, tmask; };
static thread_local Lazy<SState> TL_ST;
static thread_local Lazy<SMask> TL_MK;
extern "C" {
// step classes for the per-layer direction factor dirf[3*s + cls]: 0 = along x (horizontal), 1 = along y, 2 = diagonal
static const int DCLS[8] = {0, 0, 1, 1, 2, 2, 2, 2};
struct Cmp { bool operator()(const Node& a, const Node& b) const { return a.d > b.d || (a.d == b.d && a.k > b.k); } };

static inline bool legal_own(int32_t o, int net) { return o == -1 || o == net; }

// via_block byte b (both searches): 0 free, 1 no via, b >= 2 via allowed at + (b - 1) * 0.5 mm
// (24 Oct: the mid-line via surcharge, Router.near_vblock)
static inline float via_surcharge(uint8_t b) { return b >= 2 ? 0.5f * (float)(b - 1) : 0.f; }

// Multi-source / multi-target Dijkstra inside the ROI [i0,i1) x [j0,j1) on ns state layers.
// src/tgt: global state indices s*ny*nx + j*nx + i. Returns path length written to `path` (target first), 0 = no
// path, -1 = path longer than cap. out[0] = cost, out[1] = expanded states.
int gr_search(int nx, int ny, int ns,
              const int32_t* const* own, const int32_t* const* cnt, const float* const* hist,
              const int32_t* state_layer, const float* factor, const float* dirf,
              const int32_t* own_via, const int32_t* cnt_via, const float* hist_via, const uint8_t* plane_site,
              const uint8_t* via_block, const uint8_t* own_sub, int net, float pres, float via_cost, float wchange, float g,
              int i0, int j0, int i1, int j1, const int32_t* tbox, int ntbox,
              int nsrc, const int64_t* src, int ntgt, const int64_t* tgt,
              int64_t* path, int cap, double* out) {
    const int w = i1 - i0, h = j1 - j0;
    const int64_t plane = (int64_t)nx * ny, lplane = (int64_t)w * h;
    const int64_t nloc = lplane * ns;
    Lazy<SState>& ST = TL_ST;              // d = dist, par, f: bit0 target, bit1 done
    ST.begin(nloc, SState{0, INFINITY, -1, 0});
    auto loc = [&](int64_t gidx, int64_t& l) -> bool {
        int s = (int)(gidx / plane); int64_t r = gidx % plane;
        int j = (int)(r / nx), i = (int)(r % nx);
        if (i < i0 || i >= i1 || j < j0 || j >= j1 || s < 0 || s >= ns) return false;
        l = s * lplane + (int64_t)(j - j0) * w + (i - i0);
        return true;
    };
    for (int k = 0; k < ntgt; ++k) { int64_t l; if (loc(tgt[k], l)) ST[l].f |= 1; }
    // A*: h = octile distance (mm) to the targets' bounding box tbox = (i0, j0, i1, j1) on the board grid; every
    // lateral step costs at least its length (factor >= 1), transitions >= 0, so h is admissible and consistent.
    const bool use_h = tbox && ntbox > 0 && tbox[0] <= tbox[2];
    float hc[3];
    astar_coef(ns, state_layer, factor, dirf, g, hc);
    auto hfun = [&](int64_t l) -> float {
        if (!use_h) return 0.f;
        int64_t r = l % lplane;
        int i = (int)(r % w) + i0, j = (int)(r / w) + j0;
        float h = INFINITY;                // nearest of the target boxes (one per target island)
        for (int b = 0; b < ntbox; ++b) {
            const int32_t* t = tbox + 4 * b;
            int dx = std::max(0, std::max(t[0] - i, i - t[2])), dy = std::max(0, std::max(t[1] - j, j - t[3]));
            h = std::min(h, astar_h(dx, dy, hc));
        }
        return h;
    };
    std::priority_queue<Node, std::vector<Node>, Cmp> pq;
    for (int k = 0; k < nsrc; ++k) {
        int64_t l;
        if (loc(src[k], l) && ST[l].d > 0) { ST[l].d = 0; ST[l].par = -1; pq.push({hfun(l), (int32_t)l}); }
    }
    const int di[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const float SQ2 = 1.41421356f;
    int64_t expanded = 0, found = -1;
    while (!pq.empty()) {
        Node nd = pq.top(); pq.pop();
        int64_t l = nd.k;
        if (ST[l].f & 2) continue;
        ST[l].f |= 2;
        ++expanded;
        int s = (int)(l / lplane); int64_t r = l % lplane;
        int jj = (int)(r / w), ii = (int)(r % w);
        bool is_plane = state_layer[s] < 0;
        if ((ST[l].f & 1) || (is_plane && plane_site)) { found = l; break; }
        int64_t gx = (int64_t)(jj + j0) * nx + (ii + i0);
        float d0 = ST[l].d;
        if (!is_plane) {
            for (int k = 0; k < 8; ++k) {
                int ni = ii + di[k], nj = jj + dj[k];
                if (ni < 0 || ni >= w || nj < 0 || nj >= h) continue;
                int64_t ng = (int64_t)(nj + j0) * nx + (ni + i0);
                if (!legal_own(own[s][ng], net)) continue;
                int cn = cnt[s][ng] - (own_sub ? own_sub[s * lplane + (int64_t)nj * w + ni] : 0);
                float c = (k < 4 ? g : g * SQ2) * dirf[3 * s + DCLS[k]] * factor[s] * (1.f + hist[s][ng]) * (1.f + pres * (float)cn);
                int64_t nl = s * lplane + (int64_t)nj * w + ni;
                if (d0 + c < ST[nl].d) { ST[nl].d = d0 + c; ST[nl].par = (int32_t)l; pq.push({ST[nl].d + hfun(nl), (int32_t)nl}); }
            }
        }
        // layer / width transitions at the same cell
        const uint8_t vbb = via_block ? via_block[(int64_t)jj * w + ii] : 0;
        bool via_ok = legal_own(own_via[gx], net) && vbb != 1;
        int cv = cnt_via[gx] - (own_sub ? own_sub[(ns - 1) * lplane + r] : 0);
        float vc = via_ok ? via_cost * (1.f + hist_via[gx]) * (1.f + pres * (float)cv) + via_surcharge(vbb) : INFINITY;
        for (int t = 0; t < ns; ++t) {
            if (t == s) continue;
            float c;
            if (state_layer[t] < 0) {                                  // into the plane
                if (is_plane || !plane_site) continue;
                const uint8_t ps = plane_site[gx];
                if ((ps >> (1 + state_layer[s])) & 1) c = wchange;     // a pour on this layer: the track ends in it
                else if ((ps & 1) && via_ok) c = vc;                   // an inner plane: through a via
                else continue;
            } else if (is_plane) {
                continue;                                              // the plane is a terminal
            } else {
                if (!legal_own(own[t][gx], net)) continue;
                if (state_layer[t] == state_layer[s]) c = wchange;
                else { if (!via_ok) continue; c = vc; }
            }
            int64_t nl = t * lplane + r;
            if (d0 + c < ST[nl].d) { ST[nl].d = d0 + c; ST[nl].par = (int32_t)l; pq.push({ST[nl].d + hfun(nl), (int32_t)nl}); }
        }
    }
    out[1] = (double)expanded;
    if (found < 0) { out[0] = INFINITY; return 0; }
    out[0] = ST[found].d;
    int n = 0;
    for (int64_t l = found; l >= 0; l = ST[l].par) {
        if (n >= cap) return -1;
        int s = (int)(l / lplane); int64_t r = l % lplane;
        int jj = (int)(r / w), ii = (int)(r % w);
        path[n++] = s * plane + (int64_t)(jj + j0) * nx + (ii + i0);
    }
    return n;
}

// ---------------------------------------------------------------------------------------------------------------
// Direction-aware search for the polish pass (CPU only; not part of the PathFinder negotiation, so no GPU twin).
// State = (s, cell, heading d): d = 0..7 the direction of the step that entered the cell (di/dj tables below), 8 =
// free (a source, or just after a via / at a plane). Hard occupancy: a cell is legal iff own in {-1, net} and
// cnt == 0 (the net's own stamp has been removed by the caller). Costs:
//   lateral step k:     len_k * dirf[s][cls k] * factor[s] * (1 + hist[s][x])   (hist = static pour penalty here)
//                       + bend(d, k): 0 straight, b45 for a 45-degree turn, b90 for 90 degrees, illegal beyond
//                       + bexit if d == 8 and k is diagonal (leave pads / vias orthogonally)
//                       + bexit if the entered cell is a target and k is diagonal (enter pads orthogonally)
//   via / plane:        via_cost (state heading becomes 8, or with via_head the arriving heading carries through
//                       a via: no hairpins); width change: wchange (heading kept)
// pres > 0 (shove trials): cells / vias with other nets' copper (cnt > 0) are legal at x (1 + pres * cnt) on the
// step / via cost instead of forbidden (the width-change cost stays flat).
// smask[l] (per local state s*lplane + cell, optional): allowed first moves out of a free-heading state there
// (bit k; sources on the net's own straight track runs only branch off perpendicularly: no acute T-junctions).
// tmask[l] (optional): headings in which a target state counts as reached (track targets: perpendicular only);
// heading 8 (arrived by a via) always counts. A* bound = octile distance to the target box (all costs >= length).
int gr_search_dir(int nx, int ny, int ns,
                  const int32_t* const* own, const int32_t* const* cnt, const float* const* hist,
                  const int32_t* state_layer, const float* factor, const float* dirf,
                  const int32_t* own_via, const int32_t* cnt_via, const uint8_t* plane_site,
                  const uint8_t* via_block, int net, float via_cost, float wchange, float g,
                  float b45, float b90, float bexit, int via_head, float pres,
                  int i0, int j0, int i1, int j1, const int32_t* tbox, int ntbox,
                  int nsrc, const int64_t* src, const uint8_t* src_mask, int ntgt, const int64_t* tgt,
                  const uint8_t* tgt_mask, int64_t* path, int cap, double* out) {
    const int w = i1 - i0, h = j1 - j0;
    const int64_t plane = (int64_t)nx * ny, lplane = (int64_t)w * h;
    const int64_t nloc = lplane * ns;
    const int ND = 9;
    if (nloc * ND >= (int64_t)INT32_MAX) { out[0] = INFINITY; out[1] = 0; return 0; }
    Lazy<SState>& ST = TL_ST;              // per (state, heading): d = dist, par, f = done
    ST.begin(nloc * ND, SState{0, INFINITY, -1, 0});
    Lazy<SMask>& MK = TL_MK;               // per state: flag (target), smask, tmask
    MK.begin(nloc, SMask{0, 0, 0xFF, 0xFF});
    auto loc = [&](int64_t gidx, int64_t& l) -> bool {
        int s = (int)(gidx / plane); int64_t r = gidx % plane;
        int j = (int)(r / nx), i = (int)(r % nx);
        if (i < i0 || i >= i1 || j < j0 || j >= j1 || s < 0 || s >= ns) return false;
        l = s * lplane + (int64_t)(j - j0) * w + (i - i0);
        return true;
    };
    for (int k = 0; k < ntgt; ++k) {
        int64_t l;
        if (loc(tgt[k], l)) { MK[l].flag |= 1; if (tgt_mask) MK[l].tmask = tgt_mask[k]; }
    }
    const bool use_h = tbox && ntbox > 0 && tbox[0] <= tbox[2];
    float hc[3];
    astar_coef(ns, state_layer, factor, dirf, g, hc);
    auto hfun = [&](int64_t l) -> float {
        if (!use_h) return 0.f;
        int64_t r = l % lplane;
        int i = (int)(r % w) + i0, j = (int)(r / w) + j0;
        float h = INFINITY;                // nearest of the target boxes (one per target island)
        for (int b = 0; b < ntbox; ++b) {
            const int32_t* t = tbox + 4 * b;
            int dx = std::max(0, std::max(t[0] - i, i - t[2])), dy = std::max(0, std::max(t[1] - j, j - t[3]));
            h = std::min(h, astar_h(dx, dy, hc));
        }
        return h;
    };
    std::priority_queue<Node, std::vector<Node>, Cmp> pq;
    for (int k = 0; k < nsrc; ++k) {
        int64_t l;
        if (!loc(src[k], l)) continue;
        if (src_mask) MK[l].smask = src_mask[k];
        int64_t L = l * ND + 8;
        if (ST[L].d > 0) { ST[L].d = 0; pq.push({hfun(l), (int32_t)L}); }
    }
    const int di[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const int ang[8] = {0, 4, 2, 6, 1, 7, 3, 5};       // heading in units of 45 degrees
    const float SQ2 = 1.41421356f;
    int64_t expanded = 0, found = -1;
    while (!pq.empty()) {
        Node nd = pq.top(); pq.pop();
        int64_t L = nd.k;
        if (ST[L].f) continue;
        ST[L].f = 1;
        ++expanded;
        int64_t l = L / ND; int d = (int)(L % ND);
        int s = (int)(l / lplane); int64_t r = l % lplane;
        int jj = (int)(r / w), ii = (int)(r % w);
        bool is_plane = state_layer[s] < 0;
        if (is_plane && plane_site) { found = L; break; }
        if ((MK[l].flag & 1) && (d == 8 || ((MK[l].tmask >> d) & 1))) { found = L; break; }
        int64_t gx = (int64_t)(jj + j0) * nx + (ii + i0);
        float d0 = ST[L].d;
        if (!is_plane) {
            for (int k = 0; k < 8; ++k) {
                float bend;
                if (d == 8) {
                    if (!((MK[l].smask >> k) & 1)) continue;
                    bend = k >= 4 ? bexit : 0.f;
                } else {
                    int t = std::abs(ang[d] - ang[k]); t = std::min(t, 8 - t);
                    if (t >= 3) continue;
                    bend = t == 0 ? 0.f : (t == 1 ? b45 : b90);
                }
                int ni = ii + di[k], nj = jj + dj[k];
                if (ni < 0 || ni >= w || nj < 0 || nj >= h) continue;
                int64_t ng = (int64_t)(nj + j0) * nx + (ni + i0);
                if (!legal_own(own[s][ng], net) || (cnt[s][ng] > 0 && pres <= 0)) continue;
                int64_t nl = s * lplane + (int64_t)nj * w + ni;
                float c = (k < 4 ? g : g * SQ2) * dirf[3 * s + DCLS[k]] * factor[s] * (1.f + hist[s][ng]);
                if (cnt[s][ng] > 0) c *= 1.f + pres * (float)cnt[s][ng];      // soft occupancy (shove trials)
                c += bend;
                if ((MK[nl].flag & 1) && k >= 4) c += bexit;
                int64_t NL = nl * ND + k;
                if (d0 + c < ST[NL].d) { ST[NL].d = d0 + c; ST[NL].par = (int32_t)L; pq.push({ST[NL].d + hfun(nl), (int32_t)NL}); }
            }
        }
        const uint8_t vbb = via_block ? via_block[(int64_t)jj * w + ii] : 0;
        bool via_ok = legal_own(own_via[gx], net) && (cnt_via[gx] == 0 || pres > 0) && vbb != 1;
        const float vcost = via_cost * (cnt_via[gx] > 0 ? 1.f + pres * (float)cnt_via[gx] : 1.f) + via_surcharge(vbb);
        for (int t = 0; t < ns; ++t) {
            if (t == s) continue;
            float c; int nd2;
            if (state_layer[t] < 0) {
                if (is_plane || !plane_site) continue;
                const uint8_t ps = plane_site[gx];
                if ((ps >> (1 + state_layer[s])) & 1) c = wchange;     // pour on this layer, no via
                else if ((ps & 1) && via_ok) c = vcost;
                else continue;
                nd2 = 8;
            } else if (is_plane) {
                continue;
            } else {
                if (!legal_own(own[t][gx], net) || (cnt[t][gx] > 0 && pres <= 0)) continue;
                if (state_layer[t] == state_layer[s]) { c = wchange; nd2 = d; }
                // via: the heading becomes free (any exit), or with via_head it carries through the via, so the next
                // step pays its turn from the arriving direction and a hairpin (turn >= 135 degrees) is impossible
                else { if (!via_ok) continue; c = vcost; nd2 = (via_head && d < 8) ? d : 8; }
            }
            int64_t nl = t * lplane + r;
            int64_t NL = nl * ND + nd2;
            if (d0 + c < ST[NL].d) { ST[NL].d = d0 + c; ST[NL].par = (int32_t)L; pq.push({ST[NL].d + hfun(nl), (int32_t)NL}); }
        }
    }
    out[1] = (double)expanded;
    if (found < 0) { out[0] = INFINITY; return 0; }
    out[0] = ST[found].d;
    int n = 0;
    for (int64_t L = found; L >= 0; L = ST[L].par) {
        if (n >= cap) return -1;
        int64_t l = L / ND;
        int s = (int)(l / lplane); int64_t r = l % lplane;
        int jj = (int)(r / w), ii = (int)(r % w);
        path[n++] = s * plane + (int64_t)(jj + j0) * nx + (ii + i0);
    }
    return n;
}

}  // extern "C"
