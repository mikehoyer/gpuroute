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

struct Node { float d; int32_t k; };
// step classes for the per-layer direction factor dirf[3*s + cls]: 0 = along x (horizontal), 1 = along y, 2 = diagonal
static const int DCLS[8] = {0, 0, 1, 1, 2, 2, 2, 2};
struct Cmp { bool operator()(const Node& a, const Node& b) const { return a.d > b.d || (a.d == b.d && a.k > b.k); } };

static inline bool legal_own(int32_t o, int net) { return o == -1 || o == net; }

// Multi-source / multi-target Dijkstra inside the ROI [i0,i1) x [j0,j1) on ns state layers.
// src/tgt: global state indices s*ny*nx + j*nx + i. Returns path length written to `path` (target first), 0 = no
// path, -1 = path longer than cap. out[0] = cost, out[1] = expanded states.
int gr_search(int nx, int ny, int ns,
              const int32_t* const* own, const int32_t* const* cnt, const float* const* hist,
              const int32_t* state_layer, const float* factor, const float* dirf,
              const int32_t* own_via, const int32_t* cnt_via, const float* hist_via, const uint8_t* plane_site,
              const uint8_t* via_block, const uint8_t* own_sub, int net, float pres, float via_cost, float wchange, float g,
              int i0, int j0, int i1, int j1, const int32_t* tbox,
              int nsrc, const int64_t* src, int ntgt, const int64_t* tgt,
              int64_t* path, int cap, double* out) {
    const int w = i1 - i0, h = j1 - j0;
    const int64_t plane = (int64_t)nx * ny, lplane = (int64_t)w * h;
    const int64_t nloc = lplane * ns;
    std::vector<float> dist(nloc, INFINITY);
    std::vector<int32_t> par(nloc, -1);
    std::vector<uint8_t> flag(nloc, 0);   // bit0 target, bit1 done
    auto loc = [&](int64_t gidx, int64_t& l) -> bool {
        int s = (int)(gidx / plane); int64_t r = gidx % plane;
        int j = (int)(r / nx), i = (int)(r % nx);
        if (i < i0 || i >= i1 || j < j0 || j >= j1 || s < 0 || s >= ns) return false;
        l = s * lplane + (int64_t)(j - j0) * w + (i - i0);
        return true;
    };
    for (int k = 0; k < ntgt; ++k) { int64_t l; if (loc(tgt[k], l)) flag[l] |= 1; }
    // A*: h = octile distance (mm) to the targets' bounding box tbox = (i0, j0, i1, j1) on the board grid; every
    // lateral step costs at least its length (factor >= 1), transitions >= 0, so h is admissible and consistent.
    const bool use_h = tbox && tbox[0] <= tbox[2];
    auto hfun = [&](int64_t l) -> float {
        if (!use_h) return 0.f;
        int64_t r = l % lplane;
        int i = (int)(r % w) + i0, j = (int)(r / w) + j0;
        int dx = std::max(0, std::max(tbox[0] - i, i - tbox[2])), dy = std::max(0, std::max(tbox[1] - j, j - tbox[3]));
        int mn = std::min(dx, dy), mx = std::max(dx, dy);
        return g * ((float)(mx - mn) + 1.41421356f * (float)mn);
    };
    std::priority_queue<Node, std::vector<Node>, Cmp> pq;
    for (int k = 0; k < nsrc; ++k) {
        int64_t l;
        if (loc(src[k], l) && dist[l] > 0) { dist[l] = 0; par[l] = -1; pq.push({hfun(l), (int32_t)l}); }
    }
    const int di[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const float SQ2 = 1.41421356f;
    int64_t expanded = 0, found = -1;
    while (!pq.empty()) {
        Node nd = pq.top(); pq.pop();
        int64_t l = nd.k;
        if (flag[l] & 2) continue;
        flag[l] |= 2;
        ++expanded;
        int s = (int)(l / lplane); int64_t r = l % lplane;
        int jj = (int)(r / w), ii = (int)(r % w);
        bool is_plane = state_layer[s] < 0;
        if ((flag[l] & 1) || (is_plane && plane_site)) { found = l; break; }
        int64_t gx = (int64_t)(jj + j0) * nx + (ii + i0);
        float d0 = dist[l];
        if (!is_plane) {
            for (int k = 0; k < 8; ++k) {
                int ni = ii + di[k], nj = jj + dj[k];
                if (ni < 0 || ni >= w || nj < 0 || nj >= h) continue;
                int64_t ng = (int64_t)(nj + j0) * nx + (ni + i0);
                if (!legal_own(own[s][ng], net)) continue;
                int cn = cnt[s][ng] - (own_sub ? own_sub[s * lplane + (int64_t)nj * w + ni] : 0);
                float c = (k < 4 ? g : g * SQ2) * dirf[3 * s + DCLS[k]] * factor[s] * (1.f + hist[s][ng]) * (1.f + pres * (float)cn);
                int64_t nl = s * lplane + (int64_t)nj * w + ni;
                if (d0 + c < dist[nl]) { dist[nl] = d0 + c; par[nl] = (int32_t)l; pq.push({dist[nl] + hfun(nl), (int32_t)nl}); }
            }
        }
        // layer / width transitions at the same cell
        bool via_ok = legal_own(own_via[gx], net) && !(via_block && via_block[(int64_t)jj * w + ii]);
        int cv = cnt_via[gx] - (own_sub ? own_sub[(ns - 1) * lplane + r] : 0);
        float vc = via_ok ? via_cost * (1.f + hist_via[gx]) * (1.f + pres * (float)cv) : INFINITY;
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
            if (d0 + c < dist[nl]) { dist[nl] = d0 + c; par[nl] = (int32_t)l; pq.push({dist[nl] + hfun(nl), (int32_t)nl}); }
        }
    }
    out[1] = (double)expanded;
    if (found < 0) { out[0] = INFINITY; return 0; }
    out[0] = dist[found];
    int n = 0;
    for (int64_t l = found; l >= 0; l = par[l]) {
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
//   via / plane:        via_cost (state heading becomes 8); width change: wchange (heading kept)
// smask[l] (per local state s*lplane + cell, optional): allowed first moves out of a free-heading state there
// (bit k; sources on the net's own straight track runs only branch off perpendicularly: no acute T-junctions).
// tmask[l] (optional): headings in which a target state counts as reached (track targets: perpendicular only);
// heading 8 (arrived by a via) always counts. A* bound = octile distance to the target box (all costs >= length).
int gr_search_dir(int nx, int ny, int ns,
                  const int32_t* const* own, const int32_t* const* cnt, const float* const* hist,
                  const int32_t* state_layer, const float* factor, const float* dirf,
                  const int32_t* own_via, const int32_t* cnt_via, const uint8_t* plane_site,
                  const uint8_t* via_block, int net, float via_cost, float wchange, float g,
                  float b45, float b90, float bexit,
                  int i0, int j0, int i1, int j1, const int32_t* tbox,
                  int nsrc, const int64_t* src, const uint8_t* src_mask, int ntgt, const int64_t* tgt,
                  const uint8_t* tgt_mask, int64_t* path, int cap, double* out) {
    const int w = i1 - i0, h = j1 - j0;
    const int64_t plane = (int64_t)nx * ny, lplane = (int64_t)w * h;
    const int64_t nloc = lplane * ns;
    const int ND = 9;
    if (nloc * ND >= (int64_t)INT32_MAX) { out[0] = INFINITY; out[1] = 0; return 0; }
    std::vector<float> dist(nloc * ND, INFINITY);
    std::vector<int32_t> par(nloc * ND, -1);
    std::vector<uint8_t> done(nloc * ND, 0);
    std::vector<uint8_t> flag(nloc, 0);
    std::vector<uint8_t> smask(nloc, 0xFF), tmask(nloc, 0xFF);
    auto loc = [&](int64_t gidx, int64_t& l) -> bool {
        int s = (int)(gidx / plane); int64_t r = gidx % plane;
        int j = (int)(r / nx), i = (int)(r % nx);
        if (i < i0 || i >= i1 || j < j0 || j >= j1 || s < 0 || s >= ns) return false;
        l = s * lplane + (int64_t)(j - j0) * w + (i - i0);
        return true;
    };
    for (int k = 0; k < ntgt; ++k) {
        int64_t l;
        if (loc(tgt[k], l)) { flag[l] |= 1; if (tgt_mask) tmask[l] = tgt_mask[k]; }
    }
    const bool use_h = tbox && tbox[0] <= tbox[2];
    auto hfun = [&](int64_t l) -> float {
        if (!use_h) return 0.f;
        int64_t r = l % lplane;
        int i = (int)(r % w) + i0, j = (int)(r / w) + j0;
        int dx = std::max(0, std::max(tbox[0] - i, i - tbox[2])), dy = std::max(0, std::max(tbox[1] - j, j - tbox[3]));
        int mn = std::min(dx, dy), mx = std::max(dx, dy);
        return g * ((float)(mx - mn) + 1.41421356f * (float)mn);
    };
    std::priority_queue<Node, std::vector<Node>, Cmp> pq;
    for (int k = 0; k < nsrc; ++k) {
        int64_t l;
        if (!loc(src[k], l)) continue;
        if (src_mask) smask[l] = src_mask[k];
        int64_t L = l * ND + 8;
        if (dist[L] > 0) { dist[L] = 0; pq.push({hfun(l), (int32_t)L}); }
    }
    const int di[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const int ang[8] = {0, 4, 2, 6, 1, 7, 3, 5};       // heading in units of 45 degrees
    const float SQ2 = 1.41421356f;
    int64_t expanded = 0, found = -1;
    while (!pq.empty()) {
        Node nd = pq.top(); pq.pop();
        int64_t L = nd.k;
        if (done[L]) continue;
        done[L] = 1;
        ++expanded;
        int64_t l = L / ND; int d = (int)(L % ND);
        int s = (int)(l / lplane); int64_t r = l % lplane;
        int jj = (int)(r / w), ii = (int)(r % w);
        bool is_plane = state_layer[s] < 0;
        if (is_plane && plane_site) { found = L; break; }
        if ((flag[l] & 1) && (d == 8 || ((tmask[l] >> d) & 1))) { found = L; break; }
        int64_t gx = (int64_t)(jj + j0) * nx + (ii + i0);
        float d0 = dist[L];
        if (!is_plane) {
            for (int k = 0; k < 8; ++k) {
                float bend;
                if (d == 8) {
                    if (!((smask[l] >> k) & 1)) continue;
                    bend = k >= 4 ? bexit : 0.f;
                } else {
                    int t = std::abs(ang[d] - ang[k]); t = std::min(t, 8 - t);
                    if (t >= 3) continue;
                    bend = t == 0 ? 0.f : (t == 1 ? b45 : b90);
                }
                int ni = ii + di[k], nj = jj + dj[k];
                if (ni < 0 || ni >= w || nj < 0 || nj >= h) continue;
                int64_t ng = (int64_t)(nj + j0) * nx + (ni + i0);
                if (!legal_own(own[s][ng], net) || cnt[s][ng] > 0) continue;
                int64_t nl = s * lplane + (int64_t)nj * w + ni;
                float c = (k < 4 ? g : g * SQ2) * dirf[3 * s + DCLS[k]] * factor[s] * (1.f + hist[s][ng]) + bend;
                if ((flag[nl] & 1) && k >= 4) c += bexit;
                int64_t NL = nl * ND + k;
                if (d0 + c < dist[NL]) { dist[NL] = d0 + c; par[NL] = (int32_t)L; pq.push({dist[NL] + hfun(nl), (int32_t)NL}); }
            }
        }
        bool via_ok = legal_own(own_via[gx], net) && cnt_via[gx] == 0 && !(via_block && via_block[(int64_t)jj * w + ii]);
        for (int t = 0; t < ns; ++t) {
            if (t == s) continue;
            float c; int nd2;
            if (state_layer[t] < 0) {
                if (is_plane || !plane_site) continue;
                const uint8_t ps = plane_site[gx];
                if ((ps >> (1 + state_layer[s])) & 1) c = wchange;     // pour on this layer, no via
                else if ((ps & 1) && via_ok) c = via_cost;
                else continue;
                nd2 = 8;
            } else if (is_plane) {
                continue;
            } else {
                if (!legal_own(own[t][gx], net) || cnt[t][gx] > 0) continue;
                if (state_layer[t] == state_layer[s]) { c = wchange; nd2 = d; }
                else { if (!via_ok) continue; c = via_cost; nd2 = 8; }
            }
            int64_t nl = t * lplane + r;
            int64_t NL = nl * ND + nd2;
            if (d0 + c < dist[NL]) { dist[NL] = d0 + c; par[NL] = (int32_t)L; pq.push({dist[NL] + hfun(nl), (int32_t)NL}); }
        }
    }
    out[1] = (double)expanded;
    if (found < 0) { out[0] = INFINITY; return 0; }
    out[0] = dist[found];
    int n = 0;
    for (int64_t L = found; L >= 0; L = par[L]) {
        if (n >= cap) return -1;
        int64_t l = L / ND;
        int s = (int)(l / lplane); int64_t r = l % lplane;
        int jj = (int)(r / w), ii = (int)(r % w);
        path[n++] = s * plane + (int64_t)(jj + j0) * nx + (ii + i0);
    }
    return n;
}

}  // extern "C"
