// gpuroute CPU reference core (C ABI, called from Python via ctypes). No I/O, no network.
//
// Cost model shared with the CUDA core (see DESIGN.md "Search contract"):
//   state = (s, j, i): s = state layer (routing layer x width variant, or the virtual plane layer).
//   lateral step into (s, x) of length len (mm):  len * factor[s] * (1 + hist[s][x]) * (1 + pres * cnt[s][x]),
//       legal iff own[s][x] in {-1, net}; no lateral moves on the plane layer.
//   via at x between states on different routing layers, or into the plane layer:
//       via_cost * (1 + hist_via[x]) * (1 + pres * cnt_via[x]), legal iff own_via[x] in {-1, net}, the entered
//       routing state is legal, and (plane layer) plane_site[x].
//   width change on the same routing layer: wchange, legal iff the entered state is legal.
//   via_block (optional) [ny][nx]: extra cells where no via may go (the net's own vias, hole-to-hole).
//   targets: listed states, plus every plane-layer state when plane_site != null.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <queue>
#include <algorithm>

extern "C" {

int gr_version() { return 1; }

// Union of capsules (segment a-b with radius R; a == b for a disk) as sorted unique flat cell indices j*nx+i.
// Returns the count, or -(count) if it exceeds cap (nothing written past cap).
int64_t gr_capsule_cells(int nx, int ny, double x0, double y0, double g, int ncap, const double* caps,
                         int64_t* out, int64_t cap) {
    if (ncap <= 0) return 0;
    double bx0 = 1e300, by0 = 1e300, bx1 = -1e300, by1 = -1e300;
    for (int k = 0; k < ncap; ++k) {
        const double* c = caps + 5 * k;
        bx0 = std::min(bx0, std::min(c[0], c[2]) - c[4]);
        by0 = std::min(by0, std::min(c[1], c[3]) - c[4]);
        bx1 = std::max(bx1, std::max(c[0], c[2]) + c[4]);
        by1 = std::max(by1, std::max(c[1], c[3]) + c[4]);
    }
    int i0 = std::max(0, (int)std::floor((bx0 - x0) / g)), j0 = std::max(0, (int)std::floor((by0 - y0) / g));
    int i1 = std::min(nx, (int)std::ceil((bx1 - x0) / g) + 1), j1 = std::min(ny, (int)std::ceil((by1 - y0) / g) + 1);
    if (i0 >= i1 || j0 >= j1) return 0;
    int w = i1 - i0, h = j1 - j0;
    std::vector<uint8_t> m((size_t)w * h, 0);
    for (int k = 0; k < ncap; ++k) {
        const double* c = caps + 5 * k;
        double ax = c[0], ay = c[1], bx = c[2], by = c[3], R = c[4];
        double dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy;
        int ci0 = std::max(i0, (int)std::floor((std::min(ax, bx) - R - x0) / g));
        int cj0 = std::max(j0, (int)std::floor((std::min(ay, by) - R - y0) / g));
        int ci1 = std::min(i1, (int)std::ceil((std::max(ax, bx) + R - x0) / g) + 1);
        int cj1 = std::min(j1, (int)std::ceil((std::max(ay, by) + R - y0) / g) + 1);
        double R2 = R * R;
        for (int j = cj0; j < cj1; ++j) {
            double py = y0 + j * g;
            for (int i = ci0; i < ci1; ++i) {
                double px = x0 + i * g;
                double t = L2 > 0 ? ((px - ax) * dx + (py - ay) * dy) / L2 : 0.0;
                t = t < 0 ? 0 : (t > 1 ? 1 : t);
                double qx = ax + t * dx - px, qy = ay + t * dy - py;
                if (qx * qx + qy * qy < R2) m[(size_t)(j - j0) * w + (i - i0)] = 1;
            }
        }
    }
    int64_t n = 0;
    for (int j = 0; j < h; ++j)
        for (int i = 0; i < w; ++i)
            if (m[(size_t)j * w + i]) {
                if (n < cap) out[n] = (int64_t)(j + j0) * nx + (i + i0);
                ++n;
            }
    return n <= cap ? n : -n;
}

struct Node { float d; int32_t k; };
struct Cmp { bool operator()(const Node& a, const Node& b) const { return a.d > b.d || (a.d == b.d && a.k > b.k); } };

static inline bool legal_own(int32_t o, int net) { return o == -1 || o == net; }

// Multi-source / multi-target Dijkstra inside the ROI [i0,i1) x [j0,j1) on ns state layers.
// src/tgt: global state indices s*ny*nx + j*nx + i. Returns path length written to `path` (target first), 0 = no
// path, -1 = path longer than cap. out[0] = cost, out[1] = expanded states.
int gr_search(int nx, int ny, int ns,
              const int32_t* const* own, const int32_t* const* cnt, const float* const* hist,
              const int32_t* state_layer, const float* factor,
              const int32_t* own_via, const int32_t* cnt_via, const float* hist_via, const uint8_t* plane_site,
              const uint8_t* via_block, int net, float pres, float via_cost, float wchange, float g,
              int i0, int j0, int i1, int j1,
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
    std::priority_queue<Node, std::vector<Node>, Cmp> pq;
    for (int k = 0; k < nsrc; ++k) {
        int64_t l;
        if (loc(src[k], l) && dist[l] > 0) { dist[l] = 0; par[l] = -1; pq.push({0.f, (int32_t)l}); }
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
        float d0 = nd.d;
        if (!is_plane) {
            for (int k = 0; k < 8; ++k) {
                int ni = ii + di[k], nj = jj + dj[k];
                if (ni < 0 || ni >= w || nj < 0 || nj >= h) continue;
                int64_t ng = (int64_t)(nj + j0) * nx + (ni + i0);
                if (!legal_own(own[s][ng], net)) continue;
                float c = (k < 4 ? g : g * SQ2) * factor[s] * (1.f + hist[s][ng]) * (1.f + pres * (float)cnt[s][ng]);
                int64_t nl = s * lplane + (int64_t)nj * w + ni;
                if (d0 + c < dist[nl]) { dist[nl] = d0 + c; par[nl] = (int32_t)l; pq.push({dist[nl], (int32_t)nl}); }
            }
        }
        // layer / width transitions at the same cell
        bool via_ok = legal_own(own_via[gx], net) && !(via_block && via_block[gx]);
        float vc = via_ok ? via_cost * (1.f + hist_via[gx]) * (1.f + pres * (float)cnt_via[gx]) : INFINITY;
        for (int t = 0; t < ns; ++t) {
            if (t == s) continue;
            float c;
            if (state_layer[t] < 0) {                                  // into the plane
                if (is_plane || !plane_site || !plane_site[gx] || !via_ok) continue;
                c = vc;
            } else if (is_plane) {
                continue;                                              // the plane is a terminal
            } else {
                if (!legal_own(own[t][gx], net)) continue;
                if (state_layer[t] == state_layer[s]) c = wchange;
                else { if (!via_ok) continue; c = vc; }
            }
            int64_t nl = t * lplane + r;
            if (d0 + c < dist[nl]) { dist[nl] = d0 + c; par[nl] = (int32_t)l; pq.push({dist[nl], (int32_t)nl}); }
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

}  // extern "C"
