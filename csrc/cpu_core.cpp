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

#if defined(_WIN32)
#define GR_API __declspec(dllexport)
#else
#define GR_API __attribute__((visibility("default")))
#endif

extern "C" {

GR_API int gr_version() { return 1; }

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
GR_API int64_t gr_capsule_cells(int nx, int ny, double x0, double y0, double g, int ncap, const double* caps,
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
GR_API int64_t gr_capsule_spans(int nx, int ny, double x0, double y0, double g, int ncap, const double* caps,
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

// Test which sorted flat cell indices `cells[0..ncells-1]` (j*nx + i) lie inside any capsule (ax, ay, bx, by, R).
// Exact same row-interval formula as gr_capsule_cells / gr_capsule_spans, O(sum of overlapping cells) instead of full grid.
GR_API void gr_capsule_hit(int nx, int ny, double x0, double y0, double g, int ncap, const double* caps,
                    int64_t ncells, const int64_t* cells, uint8_t* out) {
    std::memset(out, 0, (size_t)ncells);
    if (ncells <= 0 || ncap <= 0) return;
    for (int k = 0; k < ncap; ++k) {
        const double* c = caps + 5 * k;
        double ax = c[0], ay = c[1], bx = c[2], by = c[3], R = c[4];
        int cj0 = std::max(0, (int)std::floor((std::min(ay, by) - R - y0) / g));
        int cj1 = std::min(ny, (int)std::ceil((std::max(ay, by) + R - y0) / g) + 1);
        if (cj0 >= cj1) continue;
        int64_t lo_id = (int64_t)cj0 * nx, hi_id = (int64_t)cj1 * nx;
        const int64_t* p0 = std::lower_bound(cells, cells + ncells, lo_id);
        const int64_t* p1 = std::lower_bound(p0, cells + ncells, hi_id);
        if (p0 == p1) continue;
        int last_j = -1;
        bool row_ok = false;
        int i0 = 0, i1 = -1;
        for (const int64_t* p = p0; p < p1; ++p) {
            size_t idx = (size_t)(p - cells);
            if (out[idx]) continue;
            int64_t cid = *p;
            int j = (int)(cid / nx), i = (int)(cid - (int64_t)j * nx);
            if (j != last_j) {
                last_j = j;
                double lo, hi;
                row_ok = capsule_row(ax, ay, bx, by, R, y0 + j * g, lo, hi);
                if (row_ok) {
                    i0 = std::max(0, (int)std::ceil((lo - x0) / g - 1e-9));
                    i1 = std::min(nx - 1, (int)std::floor((hi - x0) / g + 1e-9));
                }
            }
            if (row_ok && i >= i0 && i <= i1) out[idx] = 1;
        }
    }
}

// Stamp one net's copper into every routing class's count maps (router.stamp, DESIGN rev 1 "Count maps").
// Parallelises unique-radius rasterisation and per-map count updates across worker threads while preserving exact
// output span order and bit-identical cells.
static int worker_threads_stamp() {
    const char* e = getenv("GPUROUTE_THREADS");
    int hw = std::max(1, (int)std::thread::hardware_concurrency());
    if (e && *e) return std::max(1, std::min(hw, atoi(e)));
    return std::min(8, hw);
}

GR_API int64_t gr_stamp(int nx, int ny, double x0, double y0, double g, int nseg, const double* segs, int nvia,
                 const double* vias, int nrc, const double* rcp, int nr, double vrB, double vdB, double hc, double h2h,
                 double margin, int32_t* cnt_trk, int32_t* cnt_via, int32_t delta, int32_t* out, int64_t cap) {
    struct Key { int li; double a, b; bool via_map; std::vector<int32_t> sp; };
    std::vector<Key> cache;
    const int nmaps = nrc * nr + nrc;
    std::vector<int> map_key(nmaps);
    auto get_key = [&](int li, double a, double b, bool via_map) -> int {
        for (size_t i = 0; i < cache.size(); ++i)
            if (cache[i].li == li && cache[i].a == a && cache[i].b == b && cache[i].via_map == via_map) return (int)i;
        cache.push_back(Key{li, a, b, via_map, {}});
        return (int)cache.size() - 1;
    };
    for (int rc = 0; rc < nrc; ++rc) {
        const double w = rcp[4 * rc], c = rcp[4 * rc + 1], vd = rcp[4 * rc + 2], vdr = rcp[4 * rc + 3];
        for (int li = 0; li < nr; ++li) {
            const double a = w / 2 + c, b = w / 2 + c + vrB;
            map_key[rc * nr + li] = get_key(li, a, b, false);
        }
        const double a = std::max(vd / 2 + c, vdr / 2 + hc), b = std::max(vd / 2 + c + vrB, vdr / 2 + vdB + h2h);
        map_key[nrc * nr + rc] = get_key(-1, a, b, true);
    }
    auto raster_one = [&](size_t ki) {
        Key& key = cache[ki];
        std::vector<double> caps;
        caps.reserve((size_t)(nseg + nvia) * 5);
        for (int k = 0; k < nseg; ++k) {
            const double* q = segs + 6 * k;
            if (!key.via_map && (int)q[0] != key.li) continue;
            double r = key.a + q[5] / 2 + margin;
            caps.insert(caps.end(), {q[1], q[2], q[3], q[4], r});
        }
        for (int k = 0; k < nvia; ++k)
            caps.insert(caps.end(), {vias[2 * k], vias[2 * k + 1], vias[2 * k], vias[2 * k + 1], key.b + margin});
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
    };
    const int nkeys = (int)cache.size();
    const int nt_k = std::min(worker_threads_stamp(), std::max(1, nkeys));
    if (nt_k == 1 || (nseg + nvia) < 8) {
        for (int ki = 0; ki < nkeys; ++ki) raster_one((size_t)ki);
    } else {
        std::vector<std::thread> th;
        for (int t = 0; t < nt_k; ++t) {
            int a0 = nkeys * t / nt_k, a1 = nkeys * (t + 1) / nt_k;
            th.emplace_back([&, a0, a1] { for (int ki = a0; ki < a1; ++ki) raster_one((size_t)ki); });
        }
        for (auto& x : th) x.join();
    }
    // compute per-map output offsets in exact (rc, li..., via) order
    std::vector<int64_t> moff(nmaps + 1, 0);
    for (int rc = 0; rc < nrc; ++rc) {
        for (int li = 0; li < nr; ++li) {
            int m = rc * nr + li;
            moff[m + 1] = moff[m] + (int64_t)(cache[map_key[m]].sp.size() / 3);
        }
    }
    // Note: original order is for rc: [rc*nr + 0..nr-1, nrc*nr + rc]; compute exact offsets in that order
    std::vector<int> order;
    order.reserve(nmaps);
    for (int rc = 0; rc < nrc; ++rc) {
        for (int li = 0; li < nr; ++li) order.push_back(rc * nr + li);
        order.push_back(nrc * nr + rc);
    }
    int64_t total = 0;
    std::vector<int64_t> ord_off(nmaps);
    for (int oi = 0; oi < nmaps; ++oi) {
        ord_off[oi] = total;
        total += (int64_t)(cache[map_key[order[oi]]].sp.size() / 3);
    }
    if (total > cap) return -total;
    const int64_t N = (int64_t)nx * ny;
    const int ntrk = nrc * nr;
    auto write_range = [&](int o0, int o1) {
        for (int oi = o0; oi < o1; ++oi) {
            int m = order[oi];
            const std::vector<int32_t>& v = cache[map_key[m]].sp;
            int32_t* dst = out + 4 * ord_off[oi];
            int32_t* base = delta ? (m < ntrk ? cnt_trk + (int64_t)m * N : cnt_via + (int64_t)(m - ntrk) * N) : nullptr;
            for (size_t k = 0; k < v.size(); k += 3) {
                int32_t j = v[k], i0 = v[k + 1], i1 = v[k + 2];
                dst[0] = m; dst[1] = j; dst[2] = i0; dst[3] = i1;
                dst += 4;
                if (delta) {
                    int32_t* row = base + (int64_t)j * nx;
                    for (int i = i0; i <= i1; ++i) row[i] += delta;
                }
            }
        }
    };
    const int nt_m = std::min(worker_threads_stamp(), std::max(1, nmaps));
    if (nt_m == 1 || total < 1024) {
        write_range(0, nmaps);
    } else {
        std::vector<std::thread> th;
        for (int t = 0; t < nt_m; ++t) th.emplace_back(write_range, nmaps * t / nt_m, nmaps * (t + 1) / nt_m);
        for (auto& x : th) x.join();
    }
    return total;
}

// HDI multi-via-type stamp: segs = [li, x1, y1, x2, y2, w] (6 doubles),
// vias = [x, y, vr_v, dr_v, phys_mask_bits, flags] (6 doubles).
// rcp_trk = [w_rc, cl_rc_B] (2 doubles per rc); rcp_via = [vd, vdr, cl_rc_B] (3 doubles per (rc, vt)).
// Map IDs: 0..nrc*nr-1 -> cnt_trk[rc, li]; nrc*nr..nrc*nr+nrc*nvt-1 -> cnt_via_vt[rc, vt].
GR_API int64_t gr_stamp_hdi(int nx, int ny, double x0, double y0, double g, int nseg, const double* segs, int nvia,
                     const double* vias, int nrc, int nr, int nvt, const int32_t* rl_phys,
                     const uint32_t* vt_phys_mask, const double* rcp_trk, const double* rcp_via,
                     double hc, double h2h, double margin, int32_t* cnt_trk, int32_t* cnt_via,
                     int32_t delta, int32_t* out, int64_t cap) {
    struct Key { int li; uint32_t pmask; double a, b, c_dr; bool via_map; std::vector<int32_t> sp; };
    std::vector<Key> cache;
    const int ntrk = nrc * nr;
    const int nmaps = ntrk + nrc * nvt;
    std::vector<int> map_key(nmaps);
    auto get_key = [&](int li, uint32_t pm, double a, double b, double c_dr, bool via_map) -> int {
        for (size_t i = 0; i < cache.size(); ++i)
            if (cache[i].li == li && cache[i].pmask == pm && cache[i].a == a && cache[i].b == b &&
                cache[i].c_dr == c_dr && cache[i].via_map == via_map) return (int)i;
        cache.push_back(Key{li, pm, a, b, c_dr, via_map, {}});
        return (int)cache.size() - 1;
    };
    for (int rc = 0; rc < nrc; ++rc) {
        const double w = rcp_trk[2 * rc], cl = rcp_trk[2 * rc + 1];
        for (int li = 0; li < nr; ++li) {
            uint32_t pm = 1u << rl_phys[li];
            map_key[rc * nr + li] = get_key(li, pm, w / 2 + cl, w / 2 + cl, w / 2 + hc, false);
        }
        for (int vt = 0; vt < nvt; ++vt) {
            const double* rv = rcp_via + 3 * (rc * nvt + vt);
            const double vd = rv[0], vdr = rv[1], clv = rv[2];
            const double a = std::max(vd / 2 + clv, vdr / 2 + hc);
            map_key[ntrk + rc * nvt + vt] = get_key(-1, vt_phys_mask[vt], a, vd / 2 + clv, vdr / 2 + h2h, true);
        }
    }
    auto raster_one = [&](size_t ki) {
        Key& key = cache[ki];
        std::vector<double> caps;
        caps.reserve((size_t)(nseg + nvia) * 5);
        for (int k = 0; k < nseg; ++k) {
            const double* q = segs + 6 * k;
            int sli = (int)q[0];
            if (!key.via_map) {
                if (sli != key.li) continue;
            } else {
                if (!((key.pmask >> rl_phys[sli]) & 1u)) continue;
            }
            double r = key.a + q[5] / 2 + margin;
            caps.insert(caps.end(), {q[1], q[2], q[3], q[4], r});
        }
        for (int k = 0; k < nvia; ++k) {
            const double* v = vias + 6 * k;
            uint32_t vpm = (uint32_t)v[4];
            if ((vpm & key.pmask) == 0u) continue;
            double vr_v = v[2], dr_v = v[3];
            double r = std::max(key.b + vr_v, key.c_dr + dr_v) + margin;
            caps.insert(caps.end(), {v[0], v[1], v[0], v[1], r});
        }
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
    };
    const int nkeys = (int)cache.size();
    const int nt_k = std::min(worker_threads_stamp(), std::max(1, nkeys));
    if (nt_k == 1 || (nseg + nvia) < 8) {
        for (int ki = 0; ki < nkeys; ++ki) raster_one((size_t)ki);
    } else {
        std::vector<std::thread> th;
        for (int t = 0; t < nt_k; ++t) {
            int a0 = nkeys * t / nt_k, a1 = nkeys * (t + 1) / nt_k;
            th.emplace_back([&, a0, a1] { for (int ki = a0; ki < a1; ++ki) raster_one((size_t)ki); });
        }
        for (auto& x : th) x.join();
    }
    std::vector<int> order;
    order.reserve(nmaps);
    for (int rc = 0; rc < nrc; ++rc) {
        for (int li = 0; li < nr; ++li) order.push_back(rc * nr + li);
        for (int vt = 0; vt < nvt; ++vt) order.push_back(ntrk + rc * nvt + vt);
    }
    int64_t total = 0;
    std::vector<int64_t> ord_off(nmaps);
    for (int oi = 0; oi < nmaps; ++oi) {
        ord_off[oi] = total;
        total += (int64_t)(cache[map_key[order[oi]]].sp.size() / 3);
    }
    if (total > cap) return -total;
    const int64_t N = (int64_t)nx * ny;
    auto write_range = [&](int o0, int o1) {
        for (int oi = o0; oi < o1; ++oi) {
            int m = order[oi];
            const std::vector<int32_t>& v = cache[map_key[m]].sp;
            int32_t* dst = out + 4 * ord_off[oi];
            int32_t* base = delta ? (m < ntrk ? cnt_trk + (int64_t)m * N : cnt_via + (int64_t)(m - ntrk) * N) : nullptr;
            for (size_t k = 0; k < v.size(); k += 3) {
                int32_t j = v[k], i0 = v[k + 1], i1 = v[k + 2];
                dst[0] = m; dst[1] = j; dst[2] = i0; dst[3] = i1;
                dst += 4;
                if (delta) {
                    int32_t* row = base + (int64_t)j * nx;
                    for (int i = i0; i <= i1; ++i) row[i] += delta;
                }
            }
        }
    };
    const int nt_m = std::min(worker_threads_stamp(), std::max(1, nmaps));
    if (nt_m == 1 || total < 1024) {
        write_range(0, nmaps);
    } else {
        std::vector<std::thread> th;
        for (int t = 0; t < nt_m; ++t) th.emplace_back(write_range, nmaps * t / nt_m, nmaps * (t + 1) / nt_m);
        for (auto& x : th) x.join();
    }
    return total;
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

GR_API int64_t gr_smooth_run(int nx, const int32_t* own, const int32_t* cnt, int net, int n, const int32_t* run,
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
static int worker_threads() {
    const char* e = getenv("GPUROUTE_THREADS");
    int hw = std::max(1, (int)std::thread::hardware_concurrency());
    if (e && *e) return std::max(1, std::min(hw, atoi(e)));
    return std::min(8, hw);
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
GR_API void gr_static_copper(int nx, int ny, double x0, double y0, double g, int nrc, int nr, const double* tr,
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
            const double* cmx = (iflags[it] & 1) ? cmp : cm;
            double tmax = -INFINITY;
            for (int rc = rc0; rc < rc1; ++rc) {
                double cl = std::max(cmx[(int64_t)sig[rc] * nsig + icsig[it]], ilc[it]);
                thr_t[rc] = tr[rc] + cl + margin;
                thr_v[rc] = std::max(vr[rc] + cl, drr[rc] + hc) + margin;
                thr_s[rc] = vr[rc] + margin;
                tmax = std::max(tmax, std::max(ili[it] >= 0 ? thr_t[rc] : -INFINITY, std::max(thr_v[rc], thr_s[rc])));
            }
            const double pad = std::min(reach, std::max(0.0, tmax) + g);
            Win w = window1(nx, ny, x0, y0, g, p, n, r + pad);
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
GR_API void gr_static_holes(int nx, int ny, double x0, double y0, double g, int nrc, int nr, const double* tr,
                     const double* vr, const double* drr, double reach, double hc, double h2h, double margin, int nh,
                     const uint8_t* inpth, const double* ilc, const double* ir, const int32_t* inpts,
                     const double* pts, int32_t* own_trk, int32_t* own_via) {
    const int64_t N = (int64_t)nx * ny;
    parallel_ranges(nrc, [&](int rc0, int rc1) {
        const double* p = pts;
        for (int it = 0; it < nh; ++it) {
            const int n = inpts[it];
            const double r = ir[it];
            const double cl = std::max(hc, ilc[it]);
            double tmax = -INFINITY;
            for (int rc = rc0; rc < rc1; ++rc) {
                tmax = std::max(tmax, drr[rc] + h2h + margin);
                if (inpth[it]) tmax = std::max(tmax, std::max(tr[rc], vr[rc]) + cl + margin);
            }
            const double pad = std::min(reach, std::max(0.0, tmax) + g);
            Win w = window1(nx, ny, x0, y0, g, p, n, r + pad);
            for (int j = w.j0; j < w.j1; ++j) {
                const double Y = y0 + j * g;
                for (int i = w.i0; i < w.i1; ++i) {
                    const double X = x0 + i * g;
                    const double d = prim_dist1(X, Y, p, n, r);
                    if (!(d < tmax)) continue;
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

// HDI multi-via-type static copper & holes (per-via-type physical layer mask and allow_in_pad).
GR_API void gr_static_copper_hdi(int nx, int ny, double x0, double y0, double g, int nrc, int nr, int nvt,
                          const double* tr, const double* vr_vt, const double* dr_vt,
                          const uint32_t* vt_pmask, const uint8_t* vt_vip, const int32_t* sig, int nsig,
                          const double* cm, const double* cmp, double reach, double hc, double margin,
                          int nitem, const int32_t* ili, const int32_t* iphys, const int32_t* inet,
                          const int32_t* icsig, const uint8_t* iflags, const double* ilc, const double* ir,
                          const int32_t* inpts, const double* pts, int32_t* own_trk, int32_t* own_via_vt) {
    const int64_t N = (int64_t)nx * ny;
    parallel_ranges(nrc, [&](int rc0, int rc1) {
        std::vector<double> thr_t(nrc);
        std::vector<double> thr_v(nrc * nvt), thr_s(nrc * nvt);
        const double* p = pts;
        for (int it = 0; it < nitem; ++it) {
            const int n = inpts[it];
            const double r = ir[it];
            const int ph = iphys[it];
            const uint32_t pbit = 1u << ph;
            const double* cmx = (iflags[it] & 1) ? cmp : cm;
            double tmax = -INFINITY;
            for (int rc = rc0; rc < rc1; ++rc) {
                double cl = std::max(cmx[(int64_t)sig[rc] * nsig + icsig[it]], ilc[it]);
                thr_t[rc] = tr[rc] + cl + margin;
                if (ili[it] >= 0) tmax = std::max(tmax, thr_t[rc]);
                for (int vt = 0; vt < nvt; ++vt) {
                    if (!(vt_pmask[vt] & pbit)) continue;
                    int idx = rc * nvt + vt;
                    thr_v[idx] = std::max(vr_vt[idx] + cl, dr_vt[idx] + hc) + margin;
                    thr_s[idx] = vr_vt[idx] + margin;
                    tmax = std::max(tmax, std::max(thr_v[idx], (iflags[it] & 2) && !vt_vip[vt] ? thr_s[idx] : -INFINITY));
                }
            }
            if (tmax == -INFINITY) { p += 2 * n; continue; }
            const double pad = std::min(reach, std::max(0.0, tmax) + g);
            Win w = window1(nx, ny, x0, y0, g, p, n, r + pad);
            for (int j = w.j0; j < w.j1; ++j) {
                const double Y = y0 + j * g;
                for (int i = w.i0; i < w.i1; ++i) {
                    const double X = x0 + i * g;
                    const double d = prim_dist1(X, Y, p, n, r);
                    if (!(d < tmax)) continue;
                    const int64_t c = (int64_t)j * nx + i;
                    for (int rc = rc0; rc < rc1; ++rc) {
                        if (ili[it] >= 0 && d < thr_t[rc])
                            merge_owner1(own_trk[((int64_t)rc * nr + ili[it]) * N + c], inet[it]);
                        for (int vt = 0; vt < nvt; ++vt) {
                            if (!(vt_pmask[vt] & pbit)) continue;
                            int idx = rc * nvt + vt;
                            if (d < thr_v[idx]) merge_owner1(own_via_vt[(int64_t)idx * N + c], inet[it]);
                            if ((iflags[it] & 2) && !vt_vip[vt] && d < thr_s[idx])
                                merge_owner1(own_via_vt[(int64_t)idx * N + c], -1);
                        }
                    }
                }
            }
            p += 2 * n;
        }
    });
}

GR_API void gr_static_holes_hdi(int nx, int ny, double x0, double y0, double g, int nrc, int nr, int nvt,
                         const double* tr, const double* vr_vt, const double* dr_vt,
                         const uint32_t* vt_pmask, const int32_t* vt_lo, const int32_t* vt_hi,
                         const uint8_t* vt_micro, const uint8_t* vt_stacked,
                         double reach, double hc, double h2h, double margin, int nh,
                         const uint8_t* inpth, const uint32_t* h_pmask, const int32_t* h_lo, const int32_t* h_hi,
                         const uint8_t* h_micro, const int32_t* h_net,
                         const double* ilc, const double* ir, const int32_t* inpts, const double* pts,
                         int32_t* own_trk, int32_t* own_via_vt) {
    const int64_t N = (int64_t)nx * ny;
    parallel_ranges(nrc, [&](int rc0, int rc1) {
        const double* p = pts;
        for (int it = 0; it < nh; ++it) {
            const int n = inpts[it];
            const double r = ir[it];
            const double cl = std::max(hc, ilc[it]);
            const uint32_t hpm = h_pmask[it];
            double tmax = -INFINITY;
            for (int rc = rc0; rc < rc1; ++rc) {
                if (inpth[it]) tmax = std::max(tmax, tr[rc] + cl + margin);
                for (int vt = 0; vt < nvt; ++vt) {
                    if (!inpth[it] && !(vt_pmask[vt] & hpm)) continue;
                    int idx = rc * nvt + vt;
                    tmax = std::max(tmax, dr_vt[idx] + h2h + margin);
                    if (inpth[it]) tmax = std::max(tmax, vr_vt[idx] + cl + margin);
                }
            }
            if (tmax == -INFINITY) { p += 2 * n; continue; }
            const double pad = std::min(reach, std::max(0.0, tmax) + g);
            Win w = window1(nx, ny, x0, y0, g, p, n, r + pad);
            for (int j = w.j0; j < w.j1; ++j) {
                const double Y = y0 + j * g;
                for (int i = w.i0; i < w.i1; ++i) {
                    const double X = x0 + i * g;
                    const double d = prim_dist1(X, Y, p, n, r);
                    if (!(d < tmax)) continue;
                    const int64_t c = (int64_t)j * nx + i;
                    for (int rc = rc0; rc < rc1; ++rc) {
                        if (inpth[it] && d < tr[rc] + cl + margin)
                            for (int li = 0; li < nr; ++li) merge_owner1(own_trk[((int64_t)rc * nr + li) * N + c], -1);
                        for (int vt = 0; vt < nvt; ++vt) {
                            if (!inpth[it] && !(vt_pmask[vt] & hpm)) continue;
                            int idx = rc * nvt + vt;
                            if (d < dr_vt[idx] + h2h + margin) {
                                bool stacked_ok = !inpth[it] && vt_stacked[vt] && vt_micro[vt] && h_micro[it] &&
                                                  h_net[it] > 0 && (h_hi[it] == vt_lo[vt] || vt_hi[vt] == h_lo[it]);
                                merge_owner1(own_via_vt[(int64_t)idx * N + c], stacked_ok ? h_net[it] : -1);
                            }
                            if (inpth[it] && d < vr_vt[idx] + cl + margin)
                                merge_owner1(own_via_vt[(int64_t)idx * N + c], -1);
                        }
                    }
                }
            }
            p += 2 * n;
        }
    });
}
// dist (0 inside, else distance to the boundary), inside, boundary distance.
GR_API void gr_region_dist(double x0, double y0, double g, int i0, int j0, int i1, int j1, int nloops, const int32_t* npts,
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


// 4-connected component labels of a w x h uint8 mask (0 = background): lab[] = 1..c per component, 0 background.
// Scanline run-length union-find (no per-pixel integer division). Returns the component count.
GR_API int32_t gr_label(int w, int h, const uint8_t* mask, int32_t* lab) {
    const int64_t n = (int64_t)w * h;
    if (n <= 0) return 0;
    struct Run { int32_t x0, x1, id; };
    std::vector<int32_t> par(1, 0);
    auto find = [&](int32_t a) {
        while (par[a] != a) { par[a] = par[par[a]]; a = par[a]; }
        return a;
    };
    auto unite = [&](int32_t a, int32_t b) {
        a = find(a); b = find(b);
        if (a != b) { if (a < b) par[b] = a; else par[a] = b; }
    };
    std::vector<Run> prev, cur;
    std::vector<std::pair<int32_t, std::pair<int32_t, int32_t>>> row_runs; // unused; write lab in pass 1 then remap
    std::fill(lab, lab + n, 0);
    for (int y = 0; y < h; ++y) {
        const uint8_t* mrow = mask + (int64_t)y * w;
        int32_t* lrow = lab + (int64_t)y * w;
        cur.clear();
        int x = 0;
        size_t pi = 0;
        while (x < w) {
            while (x < w && !mrow[x]) ++x;
            if (x >= w) break;
            int x0 = x;
            while (x < w && mrow[x]) ++x;
            int x1 = x;
            while (pi < prev.size() && prev[pi].x1 <= x0) ++pi;
            int32_t rid = 0;
            size_t pj = pi;
            while (pj < prev.size() && prev[pj].x0 < x1) {
                int32_t pid = find(prev[pj].id);
                if (rid == 0) rid = pid;
                else unite(rid, pid);
                ++pj;
            }
            if (rid == 0) {
                rid = (int32_t)par.size();
                par.push_back(rid);
            } else {
                rid = find(rid);
            }
            cur.push_back({x0, x1, rid});
            for (int i = x0; i < x1; ++i) lrow[i] = rid;
            if (pj > pi) pi = pj - 1;
        }
        prev.swap(cur);
    }
    int32_t c = 0;
    std::vector<int32_t> remap(par.size(), 0);
    for (size_t i = 1; i < par.size(); ++i) {
        int32_t r = find((int32_t)i);
        if (remap[r] == 0) remap[r] = ++c;
        remap[i] = remap[r];
    }
    for (int64_t k = 0; k < n; ++k) if (lab[k]) lab[k] = remap[lab[k]];
    return c;
}

// Add delta over spans (map, j, i0, i1) as written by gr_stamp / gr_stamp_hdi. Parallelised over disjoint maps.
GR_API void gr_apply_spans_hdi(int nx, int ny, int ntrk, int nvia_maps, int32_t* cnt_trk, int32_t* cnt_via,
                        const int32_t* sp, int64_t n, int32_t delta) {
    if (n <= 0 || delta == 0) return;
    const int64_t N = (int64_t)nx * ny;
    const int nmaps = ntrk + nvia_maps;
    if (n < 1024 || worker_threads() == 1) {
        for (int64_t k = 0; k < n; ++k) {
            const int32_t* q = sp + 4 * k;
            int32_t* row = (q[0] < ntrk ? cnt_trk + (int64_t)q[0] * N : cnt_via + (int64_t)(q[0] - ntrk) * N) + (int64_t)q[1] * nx;
            for (int i = q[2]; i <= q[3]; ++i) row[i] += delta;
        }
        return;
    }
    std::vector<int64_t> r_start, r_end;
    std::vector<int32_t> r_map;
    std::vector<uint8_t> seen(nmaps, 0);
    bool disjoint = true;
    int64_t k = 0;
    while (k < n) {
        int32_t m = sp[4 * k];
        if (m < 0 || m >= nmaps || seen[m]) { disjoint = false; break; }
        seen[m] = 1;
        int64_t k0 = k;
        while (k < n && sp[4 * k] == m) ++k;
        r_map.push_back(m);
        r_start.push_back(k0);
        r_end.push_back(k);
    }
    if (!disjoint || r_map.size() < 2) {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t* q = sp + 4 * i;
            int32_t* row = (q[0] < ntrk ? cnt_trk + (int64_t)q[0] * N : cnt_via + (int64_t)(q[0] - ntrk) * N) + (int64_t)q[1] * nx;
            for (int x = q[2]; x <= q[3]; ++x) row[x] += delta;
        }
        return;
    }
    parallel_ranges((int)r_map.size(), [&](int a, int b) {
        for (int ri = a; ri < b; ++ri) {
            int32_t m = r_map[ri];
            int32_t* base = m < ntrk ? cnt_trk + (int64_t)m * N : cnt_via + (int64_t)(m - ntrk) * N;
            for (int64_t idx = r_start[ri]; idx < r_end[ri]; ++idx) {
                const int32_t* q = sp + 4 * idx;
                int32_t* row = base + (int64_t)q[1] * nx;
                for (int x = q[2]; x <= q[3]; ++x) row[x] += delta;
            }
        }
    });
}

GR_API void gr_apply_spans(int nx, int ny, int nrc, int nr, int32_t* cnt_trk, int32_t* cnt_via, const int32_t* sp, int64_t n,
                    int32_t delta) {
    gr_apply_spans_hdi(nx, ny, nrc * nr, nrc, cnt_trk, cnt_via, sp, n, delta);
}

GR_API void gr_span_add(int32_t* map, int nx, const int32_t* spans, int64_t n, int32_t delta) {
    for (int64_t k = 0; k < n; ++k) {
        int32_t* row = map + (int64_t)spans[3 * k] * nx;
        for (int i = spans[3 * k + 1]; i <= spans[3 * k + 2]; ++i) row[i] += delta;
    }
}

// Mark row spans (j, i0, i1) inside the ROI [i0,i1) x [j0,j1) into a w*h uint8 mask (value 1).
GR_API void gr_spans_mask(const int32_t* spans, int64_t n, int ri0, int rj0, int ri1, int rj1, uint8_t* mask) {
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
struct SState { uint32_t ep; float d; int32_t par; uint8_t f; };     // naturally aligned (16 bytes)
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
static thread_local std::vector<Node> TL_PQ;
extern "C" {
// step classes for the per-layer direction factor dirf[3*s + cls]: 0 = along x (horizontal), 1 = along y, 2 = diagonal
static const int DCLS[8] = {0, 0, 1, 1, 2, 2, 2, 2};
struct Cmp { bool operator()(const Node& a, const Node& b) const { return a.d > b.d || (a.d == b.d && a.k > b.k); } };

static inline bool legal_own(int32_t o, int net) { return o == -1 || o == net; }

// via_block byte b (both searches): 0 free, 1 no via, 2..254 via allowed at + (b - 1) * 0.5 mm, 255 same-net PTH portal (0-cost layer change)
static inline float via_surcharge(uint8_t b) { return (b >= 2 && b < 255) ? 0.5f * (float)(b - 1) : 0.f; }

// Multi-source / multi-target A* inside the ROI [i0,i1) x [j0,j1) on ns state layers and nvt via types.
// plane_site: uint32 bitmask per cell (bit p = physical copper layer p has plane/pour for this net).
// src/tgt: global state indices s*ny*nx + j*nx + i. Returns path length written to `path` (target first), 0 = no
// path, -1 = path longer than cap. out[0] = cost, out[1] = expanded states.
GR_API int gr_search(int nx, int ny, int ns, int nvt,
              const int32_t* const* own, const int32_t* const* cnt, const float* const* hist,
              const int32_t* state_layer, const int32_t* state_phys, const float* factor, const float* dirf,
              const int32_t* const* own_via_vt, const int32_t* const* cnt_via_vt, const float* const* hist_via_vt,
              const uint32_t* vt_rl_mask, const uint32_t* vt_plane_mask, const float* vt_cost,
              const uint32_t* plane_site, const uint8_t* via_block, int vblock_nvt, const uint8_t* own_sub,
              int net, float pres, float wchange, float g,
              int i0, int j0, int i1, int j1, const int32_t* tbox, int ntbox,
              int nsrc, const int64_t* src, int ntgt, const int64_t* tgt,
              int64_t* path, int cap, double* out) {
    const int w = i1 - i0, h = j1 - j0;
    const int64_t plane = (int64_t)nx * ny, lplane = (int64_t)w * h;
    const int64_t nloc = lplane * ns;
    if (nloc >= (int64_t)INT32_MAX || nvt <= 0 || nvt > 16) { out[0] = INFINITY; out[1] = 0; return 0; }
    int nrot = ns;
    for (int s = 0; s < ns; ++s) if (state_layer[s] < 0) { nrot = s; break; }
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
    const bool use_h = tbox && ntbox > 0 && tbox[0] <= tbox[2];
    float hc[3];
    astar_coef(ns, state_layer, factor, dirf, g, hc);
    auto hxy = [&](int bi, int bj) -> float {
        if (!use_h) return 0.f;
        float best_h = INFINITY;
        for (int b = 0; b < ntbox; ++b) {
            const int32_t* t = tbox + 4 * b;
            int dx = std::max(0, std::max(t[0] - bi, bi - t[2])), dy = std::max(0, std::max(t[1] - bj, bj - t[3]));
            best_h = std::min(best_h, astar_h(dx, dy, hc));
        }
        return best_h;
    };
    TL_PQ.clear();
    Cmp cmp;
    auto push = [&](float f, int32_t k) { TL_PQ.push_back({f, k}); std::push_heap(TL_PQ.begin(), TL_PQ.end(), cmp); };
    for (int k = 0; k < nsrc; ++k) {
        int64_t l;
        if (loc(src[k], l) && ST[l].d > 0) {
            ST[l].d = 0; ST[l].par = -1;
            int64_t r = l % lplane;
            push(hxy((int)(r % w) + i0, (int)(r / w) + j0), (int32_t)l);
        }
    }
    const int di[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const float SQ2 = 1.41421356f;
    int64_t expanded = 0, found = -1;
    while (!TL_PQ.empty()) {
        std::pop_heap(TL_PQ.begin(), TL_PQ.end(), cmp);
        Node nd = TL_PQ.back(); TL_PQ.pop_back();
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
            const int32_t* own_s = own[s];
            const int32_t* cnt_s = cnt[s];
            const float* hist_s = hist[s];
            const float fac_s = factor[s];
            const float df0 = g * dirf[3 * s] * fac_s;
            const float df1 = g * dirf[3 * s + 1] * fac_s;
            const float df2 = g * SQ2 * dirf[3 * s + 2] * fac_s;
            const float step_base[8] = {df0, df0, df1, df1, df2, df2, df2, df2};
            const int64_t s_off = s * lplane;
            for (int k = 0; k < 8; ++k) {
                int ni = ii + di[k], nj = jj + dj[k];
                if ((unsigned)ni >= (unsigned)w || (unsigned)nj >= (unsigned)h) continue;
                int64_t ng = (int64_t)(nj + j0) * nx + (ni + i0);
                if (!legal_own(own_s[ng], net)) continue;
                int64_t ncell = (int64_t)nj * w + ni;
                int cn = cnt_s[ng] - (own_sub ? own_sub[s_off + ncell] : 0);
                float c = step_base[k] * (1.f + hist_s[ng]) * (1.f + pres * (float)cn);
                int64_t nl = s_off + ncell;
                float nd_ = d0 + c;
                SState& stn = ST[nl];
                if (nd_ < stn.d) { stn.d = nd_; stn.par = (int32_t)l; push(nd_ + hxy(ni + i0, nj + j0), (int32_t)nl); }
            }
        }
        // layer / width transitions at the same cell (per-via-type costs; via_block == 255 is a 0-cost PTH portal)
        const bool pth_portal = (via_block && vblock_nvt > 0 && via_block[r] == 255);
        const int nv = (nrot >= 2 && state_layer[0] == state_layer[1]) ? 2 : 1;
        float vc[16];
        if (!pth_portal) {
            for (int vt = 0; vt < nvt; ++vt) {
                const uint8_t vbb = (via_block && vblock_nvt > 0)
                                        ? via_block[(vblock_nvt > 1 ? (int64_t)vt * lplane : 0) + r] : 0;
                bool ok = legal_own(own_via_vt[vt][gx], net) && vbb != 1;
                if (!ok) { vc[vt] = INFINITY; continue; }
                int cv = cnt_via_vt[vt][gx] - (own_sub ? own_sub[(nrot + vt) * lplane + r] : 0);
                vc[vt] = vt_cost[vt] * (1.f + hist_via_vt[vt][gx]) * (1.f + pres * (float)cv) + via_surcharge(vbb);
            }
        }
        const int ls = state_layer[s];
        const uint32_t ls_bit = ls >= 0 ? (1u << ls) : 0u;
        const float h_here = hxy(ii + i0, jj + j0);
        for (int t = 0; t < ns; ++t) {
            if (t == s) continue;
            float c = INFINITY;
            if (state_layer[t] < 0) {                                  // into the plane
                if (is_plane || !plane_site) continue;
                const uint32_t ps = plane_site[gx];
                if ((ps >> state_phys[s]) & 1u) {
                    c = wchange;                                       // a pour on this layer: track ends in it
                } else if (pth_portal && ps != 0u) {
                    c = 0.f;                                           // PTH barrel already spans all copper layers
                } else if (!pth_portal) {
                    for (int vt = 0; vt < nvt; ++vt) {
                        if (vc[vt] < c && (vt_rl_mask[vt] & ls_bit) && (ps & vt_plane_mask[vt])) c = vc[vt];
                    }
                    if (c == INFINITY) continue;
                } else {
                    continue;
                }
            } else if (is_plane) {
                continue;                                              // the plane is a terminal
            } else {
                if (!legal_own(own[t][gx], net)) continue;
                if (state_layer[t] == ls) {
                    c = wchange;
                } else if (pth_portal) {
                    c = ((s % nv) != (t % nv)) ? wchange : 0.f;
                } else {
                    const uint32_t need = ls_bit | (1u << state_layer[t]);
                    for (int vt = 0; vt < nvt; ++vt) {
                        if (vc[vt] < c && (vt_rl_mask[vt] & need) == need) c = vc[vt];
                    }
                    if (c == INFINITY) continue;
                }
            }
            int64_t nl = t * lplane + r;
            float nd_ = d0 + c;
            SState& stn = ST[nl];
            if (nd_ < stn.d) { stn.d = nd_; stn.par = (int32_t)l; push(nd_ + h_here, (int32_t)nl); }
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
// Direction-aware search for the polish pass (CPU reference; GPU twin in gpu_core.cu grc_search_dir_batch).
GR_API int gr_search_dir(int nx, int ny, int ns, int nvt,
                  const int32_t* const* own, const int32_t* const* cnt, const float* const* hist,
                  const int32_t* state_layer, const int32_t* state_phys, const float* factor, const float* dirf,
                  const int32_t* const* own_via_vt, const int32_t* const* cnt_via_vt,
                  const uint32_t* vt_rl_mask, const uint32_t* vt_plane_mask, const float* vt_cost,
                  const uint32_t* plane_site, const uint8_t* via_block, int vblock_nvt,
                  int net, float wchange, float g, float b45, float b90, float bexit, int via_head, float pres,
                  int i0, int j0, int i1, int j1, const int32_t* tbox, int ntbox,
                  int nsrc, const int64_t* src, const uint8_t* src_mask, int ntgt, const int64_t* tgt,
                  const uint8_t* tgt_mask, int64_t* path, int cap, double* out) {
    const int w = i1 - i0, h = j1 - j0;
    const int64_t plane = (int64_t)nx * ny, lplane = (int64_t)w * h;
    const int64_t nloc = lplane * ns;
    const int ND = 9;
    if (nloc * ND >= (int64_t)INT32_MAX || nvt <= 0 || nvt > 16) { out[0] = INFINITY; out[1] = 0; return 0; }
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
    auto hxy = [&](int bi, int bj) -> float {
        if (!use_h) return 0.f;
        float best_h = INFINITY;
        for (int b = 0; b < ntbox; ++b) {
            const int32_t* t = tbox + 4 * b;
            int dx = std::max(0, std::max(t[0] - bi, bi - t[2])), dy = std::max(0, std::max(t[1] - bj, bj - t[3]));
            best_h = std::min(best_h, astar_h(dx, dy, hc));
        }
        return best_h;
    };
    TL_PQ.clear();
    Cmp cmp;
    auto push = [&](float f, int32_t k) { TL_PQ.push_back({f, k}); std::push_heap(TL_PQ.begin(), TL_PQ.end(), cmp); };
    for (int k = 0; k < nsrc; ++k) {
        int64_t l;
        if (!loc(src[k], l)) continue;
        if (src_mask) MK[l].smask = src_mask[k];
        int64_t L = l * ND + 8;
        if (ST[L].d > 0) {
            ST[L].d = 0;
            int64_t r = l % lplane;
            push(hxy((int)(r % w) + i0, (int)(r / w) + j0), (int32_t)L);
        }
    }
    const int di[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const int ang[8] = {0, 4, 2, 6, 1, 7, 3, 5};       // heading in units of 45 degrees
    // precomputed turn cost table: bend_tbl[d][k] (< 0 means forbidden turn >= 135 deg)
    float bend_tbl[9][8];
    for (int d = 0; d < 8; ++d)
        for (int k = 0; k < 8; ++k) {
            int t = std::abs(ang[d] - ang[k]); t = std::min(t, 8 - t);
            bend_tbl[d][k] = t >= 3 ? -1.f : (t == 0 ? 0.f : (t == 1 ? b45 : b90));
        }
    for (int k = 0; k < 8; ++k) bend_tbl[8][k] = k >= 4 ? bexit : 0.f;
    const float SQ2 = 1.41421356f;
    int64_t expanded = 0, found = -1;
    while (!TL_PQ.empty()) {
        std::pop_heap(TL_PQ.begin(), TL_PQ.end(), cmp);
        Node nd = TL_PQ.back(); TL_PQ.pop_back();
        int64_t L = nd.k;
        if (ST[L].f) continue;
        ST[L].f = 1;
        ++expanded;
        int64_t l = L / ND; int d = (int)(L % ND);
        int s = (int)(l / lplane); int64_t r = l % lplane;
        int jj = (int)(r / w), ii = (int)(r % w);
        bool is_plane = state_layer[s] < 0;
        if (is_plane && plane_site) { found = L; break; }
        const SMask& mkl = MK[l];
        if ((mkl.flag & 1) && (d == 8 || ((mkl.tmask >> d) & 1))) { found = L; break; }
        int64_t gx = (int64_t)(jj + j0) * nx + (ii + i0);
        float d0 = ST[L].d;
        if (!is_plane) {
            const int32_t* own_s = own[s];
            const int32_t* cnt_s = cnt[s];
            const float* hist_s = hist[s];
            const float fac_s = factor[s];
            const float df0 = g * dirf[3 * s] * fac_s;
            const float df1 = g * dirf[3 * s + 1] * fac_s;
            const float df2 = g * SQ2 * dirf[3 * s + 2] * fac_s;
            const float step_base[8] = {df0, df0, df1, df1, df2, df2, df2, df2};
            const uint8_t smask_l = d == 8 ? mkl.smask : 0xFF;
            const float* btbl = bend_tbl[d];
            const int64_t s_off = s * lplane;
            for (int k = 0; k < 8; ++k) {
                float bend = btbl[k];
                if (bend < 0.f || (d == 8 && !((smask_l >> k) & 1))) continue;
                int ni = ii + di[k], nj = jj + dj[k];
                if ((unsigned)ni >= (unsigned)w || (unsigned)nj >= (unsigned)h) continue;
                int64_t ng = (int64_t)(nj + j0) * nx + (ni + i0);
                int cn = cnt_s[ng];
                if (!legal_own(own_s[ng], net) || (cn > 0 && pres <= 0)) continue;
                int64_t nl = s_off + (int64_t)nj * w + ni;
                float c = step_base[k] * (1.f + hist_s[ng]);
                if (cn > 0) c *= 1.f + pres * (float)cn;
                c += bend;
                if ((MK[nl].flag & 1) && k >= 4) c += bexit;
                int64_t NL = nl * ND + k;
                float nd_ = d0 + c;
                SState& stn = ST[NL];
                if (nd_ < stn.d) { stn.d = nd_; stn.par = (int32_t)L; push(nd_ + hxy(ni + i0, nj + j0), (int32_t)NL); }
            }
        }
        const bool pth_portal = (via_block && vblock_nvt > 0 && via_block[r] == 255);
        const int nv = (ns >= 2 && state_layer[0] >= 0 && state_layer[0] == state_layer[1]) ? 2 : 1;
        float vc[16];
        if (!pth_portal) {
            for (int vt = 0; vt < nvt; ++vt) {
                const uint8_t vbb = (via_block && vblock_nvt > 0)
                                        ? via_block[(vblock_nvt > 1 ? (int64_t)vt * lplane : 0) + r] : 0;
                const int cvn = cnt_via_vt[vt][gx];
                bool ok = legal_own(own_via_vt[vt][gx], net) && (cvn <= 0 || pres > 0) && vbb != 1;
                vc[vt] = ok ? vt_cost[vt] * (cvn > 0 ? 1.f + pres * (float)cvn : 1.f) + via_surcharge(vbb) : INFINITY;
            }
        }
        const int ls = state_layer[s];
        const uint32_t ls_bit = ls >= 0 ? (1u << ls) : 0u;
        const float h_here = hxy(ii + i0, jj + j0);
        for (int t = 0; t < ns; ++t) {
            if (t == s) continue;
            float c = INFINITY; int nd2;
            if (state_layer[t] < 0) {
                if (is_plane || !plane_site) continue;
                const uint32_t ps = plane_site[gx];
                if ((ps >> state_phys[s]) & 1u) {
                    c = wchange;                                       // pour on this layer, no via
                } else if (pth_portal && ps != 0u) {
                    c = 0.f;                                           // PTH barrel already spans all copper layers
                } else if (!pth_portal) {
                    for (int vt = 0; vt < nvt; ++vt) {
                        if (vc[vt] < c && (vt_rl_mask[vt] & ls_bit) && (ps & vt_plane_mask[vt])) c = vc[vt];
                    }
                    if (c == INFINITY) continue;
                } else {
                    continue;
                }
                nd2 = 8;
            } else if (is_plane) {
                continue;
            } else {
                if (!legal_own(own[t][gx], net) || (cnt[t][gx] > 0 && pres <= 0)) continue;
                if (state_layer[t] == ls) {
                    c = wchange; nd2 = d;
                } else if (pth_portal) {
                    c = ((s % nv) != (t % nv)) ? wchange : 0.f;
                    nd2 = 8;                                           // PTH barrel: free exit heading on target layer
                } else {
                    const uint32_t need = ls_bit | (1u << state_layer[t]);
                    for (int vt = 0; vt < nvt; ++vt) {
                        if (vc[vt] < c && (vt_rl_mask[vt] & need) == need) c = vc[vt];
                    }
                    if (c == INFINITY) continue;
                    nd2 = (via_head && d < 8) ? d : 8;
                }
            }
            int64_t nl = t * lplane + r;
            int64_t NL = nl * ND + nd2;
            float nd_ = d0 + c;
            SState& stn = ST[NL];
            if (nd_ < stn.d) { stn.d = nd_; stn.par = (int32_t)L; push(nd_ + h_here, (int32_t)NL); }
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
