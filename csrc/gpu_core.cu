// gpuroute GPU core (C ABI via ctypes), one source for CUDA (nvcc) and HIP/ROCm (hipcc) through gpu_runtime.h.
// Same cost model as cpu_core.cpp (24-layer + HDI blind/buried/microvia parity).
//
// Batched shortest-path search: every job owns a packed state array st[s][y][x] = (float_bits(dist) << 32) | parent.
// Supports up to 24 routable signal layers (NSMAX = 49 = 24 * 2 + 1 plane) and up to MAX_VT = 16 via types / drill spans.
// Automatically chooses shared-memory fast paths (zero regression on 2-4 layer boards) or L1/L2-cached global-memory
// tile relaxation when dynamic shared memory exceeds device LDS limits.
// No network, no file I/O.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>
#include <cstdlib>
#include <algorithm>
#include "gpu_runtime.h"

#define NSMAX 49
#define MAX_VT 16
#define T 16

#define CK(x) do { gpuError_t e = (x); if (e != gpuSuccess) { \
    fprintf(stderr, GPU_BACKEND_NAME " %s at %s:%d\n", gpuGetErrorString(e), __FILE__, __LINE__); return -100; } } while (0)

typedef unsigned long long u64;

struct Job {                       // must match gpuroute/gpu.py JobC
    int32_t i0, j0, w, h;          // ROI on the board grid
    int32_t net, ns, tiles_x, tiles_y;
    int32_t nvt, vblock_nvt;       // number of via types (1..MAX_VT), via-block planes (0, 1, or nvt)
    int64_t own_off[NSMAX];        // element offsets into own_trk / cnt_trk (-1 = plane state)
    int64_t cnt_off[NSMAX];
    int64_t hist_off[NSMAX];       // into hist_trk
    int32_t state_layer[NSMAX];
    int32_t state_phys[NSMAX];     // physical copper layer index (0..23) or -1 for plane state
    float factor[NSMAX];
    float dirf[NSMAX][3];          // per-state direction factor: along x, along y, diagonal (>= 1)
    int64_t vt_own_off[MAX_VT];    // per-via-type offsets into own_via / cnt_via
    int64_t vt_cnt_off[MAX_VT];
    int64_t vt_hist_off[MAX_VT];   // per-via-type offsets into hist_via
    uint32_t vt_rl_mask[MAX_VT];   // routable-layer bitmask reachable by via type vt
    uint32_t vt_plane_mask[MAX_VT];// physical-plane-layer bitmask reachable by via type vt
    float vt_cost[MAX_VT];         // base via cost (mm) for via type vt
    int64_t plane_off;             // element offset into uint32_t plane_site, -1 = none
    int64_t vblock_off;            // into the per-batch via-block pool, -1 = none
    int64_t st_off;                // into the state pool (ns*w*h u64)
    int64_t tgt_off;               // into the target-flag pool (ns*w*h bytes)
    int64_t tile_off;              // into the tile flag pools (tiles_x*tiles_y bytes)
    float pres, wchange, g;
    int32_t tbox[4];               // targets' bounding box on the board grid (A* bound); tbox[0] > tbox[2] = none
    int64_t osub_off;              // into the own-stamp pool ((nrot + nvt)*w*h bytes), -1 = none
};

struct Dev {
    int nx = 0, ny = 0;
    int32_t *own_trk = nullptr, *cnt_trk = nullptr, *own_via = nullptr, *cnt_via = nullptr;
    float *hist_trk = nullptr, *hist_via = nullptr;
    uint32_t *plane = nullptr;
    size_t n_trk = 0, n_via = 0, n_hist = 0, n_hist_via = 0, n_plane = 0;
    // batch pools (grown on demand)
    u64 *st = nullptr; size_t st_cap = 0;
    uint8_t *tgt = nullptr; size_t tgt_cap = 0;
    uint8_t *vb = nullptr; size_t vb_cap = 0;
    uint32_t *tkey = nullptr; size_t tkey_cap = 0;
    float *thr = nullptr; size_t thr_cap = 0;
    int32_t *jact = nullptr; size_t jact_cap = 0;
    uint32_t *jmin = nullptr; size_t jmin_cap = 0;
    int32_t *act = nullptr; size_t act_cap = 0;
    int32_t *nact = nullptr;
    Job *jobs = nullptr; size_t jobs_cap = 0;
    u64 *best = nullptr; size_t best_cap = 0;
    int64_t *idx = nullptr; size_t idx_cap = 0;
    int64_t *path = nullptr; size_t path_cap = 0;
    int32_t *plen = nullptr; size_t plen_cap = 0;
    int32_t *sjob = nullptr; size_t sjob_cap = 0;
    int32_t *spans = nullptr; size_t spans_cap = 0;
    int32_t *counts = nullptr; size_t counts_cap = 0;
    int rgrid_max = 0;
    size_t rgrid_shm = 0;
    int rgrid_gmem = 0;
    uint8_t *osub = nullptr; size_t osub_cap = 0;
    float *fbuf = nullptr; size_t fbuf_cap = 0;
    uint8_t *dsm = nullptr; size_t dsm_cap = 0;
    uint8_t *dtm = nullptr; size_t dtm_cap = 0;
    uint8_t *u8a = nullptr; size_t u8a_cap = 0;
    int64_t *idx2 = nullptr; size_t idx2_cap = 0;
    int rgrid_dir = 0;
    size_t rgrid_dir_shm = 0;
    int rgrid_dir_gmem = 0;
    size_t max_shm = 0;
};
static Dev D;

template <class P> static void dfree(P*& p) {
    if (p) { (void)gpuFree(p); p = nullptr; }
}
template <class P> static void dfree_cap(P*& p, size_t& cap) {
    if (p) { (void)gpuFree(p); p = nullptr; }
    cap = 0;
}

template <class P> static int grow(P*& p, size_t& cap, size_t need) {
    if (need <= cap) return 0;
    if (p) (void)gpuFree(p);
    size_t n = need + need / 2 + 1024;
    if (gpuMalloc((void**)&p, n * sizeof(P)) != gpuSuccess) { p = nullptr; cap = 0; return -1; }
    cap = n;
    return 0;
}

__device__ __forceinline__ u64 pack(float d, uint32_t p) { return ((u64)__float_as_uint(d) << 32) | p; }
__device__ __forceinline__ float pdist(u64 v) { return __uint_as_float((uint32_t)(v >> 32)); }
#define INF_PACK 0x7f800000ffffffffULL
#define KINF 0x7f800000u

__global__ void k_fill(u64* p, size_t n, u64 v) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}

__global__ void k_fill_u32(uint32_t* p, size_t n, uint32_t v) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}

__global__ void k_init_jobs(int njobs, float* thr, float delta, u64* best, int32_t* jact, uint32_t* jmin) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= njobs) return;
    thr[k] = delta;
    best[k] = INF_PACK;
    if (jact) jact[k] = 0;
    if (jmin) jmin[k] = KINF;
}

__global__ void k_scatter_add(int32_t* a, const int64_t* idx, int64_t n, int32_t d) {
    int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (k < n) a[idx[k]] += d;
}

__global__ void k_span_add(int32_t* a, int64_t off, int nx, const int32_t* sp, int64_t n, int32_t d) {
    int64_t k = blockIdx.x;
    if (k >= n) return;
    int64_t row = off + (int64_t)sp[3 * k] * nx;
    for (int i = sp[3 * k + 1] + threadIdx.x; i <= sp[3 * k + 2]; i += blockDim.x) atomicAdd(&a[row + i], d);
}

__global__ void k_span_add4(int32_t* trk, int32_t* via, int ntrk, int64_t N, int nx, const int32_t* sp, int64_t n,
                            int32_t d) {
    int64_t k = blockIdx.x;
    if (k >= n) return;
    const int32_t* q = sp + 4 * k;
    int32_t* row = (q[0] < ntrk ? trk + (int64_t)q[0] * N : via + (int64_t)(q[0] - ntrk) * N) + (int64_t)q[1] * nx;
    for (int i = q[2] + threadIdx.x; i <= q[3]; i += blockDim.x) atomicAdd(&row[i], d);
}

__global__ void k_init_src(u64* st, const int64_t* idx, const int32_t* job, int64_t n, const uint8_t* tgt,
                           const Job* jobs, u64* best) {
    int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (k >= n) return;
    st[idx[k]] = pack(0.f, 0xffffffffu);
    if (tgt[idx[k]]) atomicMin(&best[job[k]], pack(0.f, (uint32_t)(idx[k] - jobs[job[k]].st_off)));
}
__global__ void k_set_u8(uint8_t* a, const int64_t* idx, int64_t n) {
    int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (k < n) a[idx[k]] = 1;
}

#define PRUNE_TOL 1.0001f

__global__ void k_compact(const Job* jobs, int njobs, uint32_t* tkey, const float* thr, const u64* best,
                          int32_t* act, int32_t* nact, size_t act_cap, int32_t* jact, uint32_t* jmin) {
    int jb = blockIdx.y;
    if (jb >= njobs) return;
    const Job& J = jobs[jb];
    int nt = J.tiles_x * J.tiles_y;
    const float th = thr[jb], bd = pdist(best[jb]);
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < nt; t += gridDim.x * blockDim.x) {
        uint32_t* f = tkey + J.tile_off + t;
        uint32_t kb = *f;
        if (kb == KINF) continue;
        float key = __uint_as_float(kb);
        if (key > bd * PRUNE_TOL) { *f = KINF; continue; }
        if (key < th) {
            *f = KINF;
            int k = atomicAdd(nact, 1);
            if ((size_t)k < act_cap) { act[2 * k] = jb; act[2 * k + 1] = t; }
            atomicAdd(&jact[jb], 1);
        } else {
            atomicMin(&jmin[jb], kb);
        }
    }
}

__global__ void k_thresh(int njobs, float* thr, int32_t* jact, uint32_t* jmin, float delta, int32_t* progress) {
    int jb = blockIdx.x * blockDim.x + threadIdx.x;
    if (jb >= njobs) return;
    if (jact[jb] == 0 && jmin[jb] != KINF) {
        thr[jb] = __uint_as_float(jmin[jb]) + delta;
        atomicAdd(progress, 1);
    }
    jact[jb] = 0;
    jmin[jb] = KINF;
}

__global__ void k_compact_fused(const Job* jobs, int njobs, uint32_t* tkey, float* thr, const u64* best, int32_t* act,
                                int32_t* nact, size_t act_cap, float delta) {
    const int jb = blockIdx.x;
    if (jb >= njobs) return;
    __shared__ int s_n;
    __shared__ uint32_t s_min;
    if (threadIdx.x == 0) { s_n = 0; s_min = KINF; }
    __syncthreads();
    const Job& J = jobs[jb];
    const int nt = J.tiles_x * J.tiles_y;
    const float bd = pdist(best[jb]);
    float th = thr[jb];
    for (int t = threadIdx.x; t < nt; t += blockDim.x) {
        uint32_t* f = tkey + J.tile_off + t;
        uint32_t kb = *f;
        if (kb == KINF) continue;
        float key = __uint_as_float(kb);
        if (key > bd * PRUNE_TOL) { *f = KINF; continue; }
        if (key < th) {
            *f = KINF;
            int k = atomicAdd(nact, 1);
            if ((size_t)k < act_cap) { act[2 * k] = jb; act[2 * k + 1] = t; }
            atomicAdd(&s_n, 1);
        } else {
            atomicMin(&s_min, kb);
        }
    }
    __syncthreads();
    if (s_n == 0 && s_min != KINF) {
        th = __uint_as_float(s_min) + delta;
        if (threadIdx.x == 0) thr[jb] = th;
        for (int t = threadIdx.x; t < nt; t += blockDim.x) {
            uint32_t* f = tkey + J.tile_off + t;
            uint32_t kb = *f;
            if (kb == KINF) continue;
            if (__uint_as_float(kb) < th) {
                *f = KINF;
                int k = atomicAdd(nact, 1);
                if ((size_t)k < act_cap) { act[2 * k] = jb; act[2 * k + 1] = t; }
            }
        }
    }
}

__global__ void k_set_key0(uint32_t* tkey, const int64_t* idx, int64_t n) {
    int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (k < n) tkey[idx[k]] = 0;
}

__device__ __forceinline__ bool legal(int32_t o, int net) { return o == -1 || o == net; }

__device__ __forceinline__ float best_via_layers(const Job& J, const float* V_self, int la, int lb) {
    const uint32_t need = (1u << la) | (1u << lb);
    float best = INFINITY;
    for (int vt = 0; vt < J.nvt; ++vt) {
        if (V_self[vt] < best && (J.vt_rl_mask[vt] & need) == need) best = V_self[vt];
    }
    return best;
}

__device__ __forceinline__ float best_via_plane(const Job& J, const float* V_self, int lt, int pt, uint32_t PL_self) {
    if ((PL_self >> pt) & 1u) return J.wchange;
    const uint32_t lbit = 1u << lt;
    float best = INFINITY;
    for (int vt = 0; vt < J.nvt; ++vt) {
        if (V_self[vt] < best && (J.vt_rl_mask[vt] & lbit) && (PL_self & J.vt_plane_mask[vt])) best = V_self[vt];
    }
    return best;
}

// ---------------------------------------------------------------------------------------------------------------
// Base wavefront tile relaxation: USE_SHM=true caches tile states in dynamic shared memory (fast path for
// typical 2-8 signal layers); USE_SHM=false uses L1/L2-cached global memory with two-phase local registers
// (zero dynamic shared memory, scales cleanly to 24 layers).
template <bool USE_SHM>
__device__ void relax_tile_impl(int jb, int tile, const Job* __restrict__ jobs,
        const int32_t* __restrict__ own_trk, const int32_t* __restrict__ cnt_trk,
        const float* __restrict__ hist_trk, const int32_t* __restrict__ own_via, const int32_t* __restrict__ cnt_via,
        const float* __restrict__ hist_via, const uint32_t* __restrict__ plane, const uint8_t* __restrict__ vb,
        u64* st, const uint8_t* __restrict__ tgt, uint32_t* tkey, u64* best, int nx,
        const uint8_t* __restrict__ osub) {
    extern __shared__ u64 S[];
    __shared__ uint64_t dirty[T + 2][T + 2];
    __shared__ uint32_t edge[9];
    const int HH = T + 2;
    const Job& J = jobs[jb];
    const int ns = J.ns, w = J.w, h = J.h;
    int plane_s = -1;
    for (int s = 0; s < ns; ++s) if (J.state_layer[s] < 0) plane_s = s;
    const int nrot = plane_s >= 0 ? plane_s : ns;
    const int tx0 = (tile % J.tiles_x) * T, ty0 = (tile / J.tiles_x) * T;
    const int lx = threadIdx.x % T, ly = threadIdx.x / T;
    const int x = tx0 + lx, y = ty0 + ly;
    const bool in = x < w && y < h;
    const int64_t plane_sz = (int64_t)w * h;
    u64* jst = st + J.st_off;
    const float bestd = pdist(best[jb]);
#define SX(s, hy, hx) S[((s) * HH + (hy)) * HH + (hx)]
    if (threadIdx.x < 9) edge[threadIdx.x] = KINF;
    for (int k = threadIdx.x; k < HH * HH; k += T * T) {
        int hx = k % HH, hy = k / HH;
        int gx = tx0 + hx - 1, gy = ty0 + hy - 1;
        bool ok = gx >= 0 && gx < w && gy >= 0 && gy < h;
        uint64_t dm = 0ULL;
        int64_t ccell = (int64_t)gy * w + gx;
        for (int s = 0; s < nrot; ++s) {
            u64 v = ok ? jst[s * plane_sz + ccell] : INF_PACK;
            if (USE_SHM) SX(s, hy, hx) = v;
            if (v != INF_PACK) dm |= (1ULL << s);
        }
        dirty[hy][hx] = dm;
    }
    float C_self[NSMAX];
    float V_self[MAX_VT];
    uint32_t PL_self = 0u;
    bool pth_portal = false;
    const int nv = (nrot >= 2 && J.state_layer[0] == J.state_layer[1]) ? 2 : 1;
    const int64_t cell = (int64_t)y * w + x;
    if (in) {
        const int64_t bidx = (int64_t)(J.j0 + y) * nx + (J.i0 + x);
        for (int s = 0; s < nrot; ++s) {
            float c = INFINITY;
            if (J.own_off[s] >= 0 && legal(own_trk[J.own_off[s] + bidx], J.net)) {
                int cn = cnt_trk[J.cnt_off[s] + bidx] - (J.osub_off >= 0 ? osub[J.osub_off + s * plane_sz + cell] : 0);
                c = J.factor[s] * (1.f + hist_trk[J.hist_off[s] + bidx]) * (1.f + J.pres * (float)cn);
            }
            C_self[s] = c;
        }
        pth_portal = (J.vblock_off >= 0 && J.vblock_nvt > 0 && vb[J.vblock_off + cell] == 255);
        for (int vt = 0; vt < J.nvt; ++vt) {
            if (pth_portal) { V_self[vt] = INFINITY; continue; }
            const uint8_t vbb = (J.vblock_off >= 0 && J.vblock_nvt > 0)
                                    ? vb[J.vblock_off + (J.vblock_nvt > 1 ? (int64_t)vt * plane_sz : 0) + cell] : 0;
            bool vok = legal(own_via[J.vt_own_off[vt] + bidx], J.net) && vbb != 1;
            if (!vok) { V_self[vt] = INFINITY; continue; }
            int cv = cnt_via[J.vt_cnt_off[vt] + bidx] -
                     (J.osub_off >= 0 ? osub[J.osub_off + (nrot + vt) * plane_sz + cell] : 0);
            V_self[vt] = J.vt_cost[vt] * (1.f + hist_via[J.vt_hist_off[vt] + bidx]) * (1.f + J.pres * (float)cv)
                         + ((vbb >= 2 && vbb < 255) ? 0.5f * (float)(vbb - 1) : 0.f);
        }
        PL_self = (J.plane_off >= 0) ? plane[J.plane_off + bidx] : 0u;
    } else {
        for (int s = 0; s < nrot; ++s) C_self[s] = INFINITY;
        for (int vt = 0; vt < J.nvt; ++vt) V_self[vt] = INFINITY;
    }
    __syncthreads();
    const int di[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const float g = J.g, gd = J.g * 1.41421356f;
    const int dcls[8] = {0, 0, 1, 1, 2, 2, 2, 2};
    float hcell = 0.f;
    if (J.tbox[0] <= J.tbox[2]) {
        int bi = J.i0 + x, bj = J.j0 + y;
        int dx = max(0, max(J.tbox[0] - bi, bi - J.tbox[2])), dy = max(0, max(J.tbox[1] - bj, bj - J.tbox[3]));
        float mx_ = INFINITY, my_ = INFINITY, md_ = INFINITY;
        for (int s = 0; s < nrot; ++s) {
            mx_ = fminf(mx_, J.factor[s] * J.dirf[s][0]);
            my_ = fminf(my_, J.factor[s] * J.dirf[s][1]);
            md_ = fminf(md_, J.factor[s] * J.dirf[s][2]);
        }
        const float hx = g * mx_, hy = g * my_, hd = fminf(g * 1.41421356f * md_, hx + hy);
        int mn = min(dx, dy);
        hcell = (float)mn * hd + (float)(dx - mn) * hx + (float)(dy - mn) * hy;
    }
    const float prune_lim = bestd * PRUNE_TOL;
    uint64_t mine_changed = 0ULL;
    bool capped = true;
    const int max_it = 4 * T * max(8, nrot);
    for (int it = 0; it < max_it; ++it) {
        uint64_t my_ch = 0ULL;
        u64 next_v[NSMAX];
        if (in) {
            const uint64_t d_nb[8] = {
                dirty[ly + 1][lx + 2], dirty[ly + 1][lx], dirty[ly + 2][lx + 1], dirty[ly][lx + 1],
                dirty[ly + 2][lx + 2], dirty[ly][lx + 2], dirty[ly + 2][lx], dirty[ly][lx]
            };
            const uint64_t d_any_nb = d_nb[0] | d_nb[1] | d_nb[2] | d_nb[3] | d_nb[4] | d_nb[5] | d_nb[6] | d_nb[7];
            uint64_t d_self = dirty[ly + 1][lx + 1];
            for (int s = 0; s < nrot; ++s) {
                const float c = C_self[s];
                if (c == INFINITY) continue;
                const uint64_t sbit = 1ULL << s;
                u64 cur = USE_SHM ? SX(s, ly + 1, lx + 1) : jst[s * plane_sz + cell];
                u64 bestv = cur;
                if (d_any_nb & sbit) {
                    const float c0 = g * J.dirf[s][0] * c;
                    const float c1 = g * J.dirf[s][1] * c;
                    const float c2 = gd * J.dirf[s][2] * c;
                    const float sc[3] = {c0, c1, c2};
                    for (int k = 0; k < 8; ++k) {
                        if (!(d_nb[k] & sbit)) continue;
                        int nxl = x + di[k], nyl = y + dj[k];
                        u64 nv;
                        if (USE_SHM) {
                            nv = SX(s, ly + 1 + dj[k], lx + 1 + di[k]);
                        } else {
                            nv = (nxl >= 0 && nxl < w && nyl >= 0 && nyl < h)
                                     ? jst[s * plane_sz + (int64_t)nyl * w + nxl] : INF_PACK;
                        }
                        if (nv == INF_PACK) continue;
                        float d = pdist(nv) + sc[dcls[k]];
                        u64 cand = pack(d, (uint32_t)(s * plane_sz + (int64_t)nyl * w + nxl));
                        if (cand < bestv) bestv = cand;
                    }
                }
                const uint64_t d_cur = d_self | my_ch;
                if (d_cur & ~sbit) {
                    const int ls = J.state_layer[s];
                    const float cur_d = pdist(cur);
                    for (int t = 0; t < nrot; ++t) {
                        if (t == s || !((d_cur >> t) & 1ULL)) continue;
                        u64 tv;
                        if (USE_SHM) tv = SX(t, ly + 1, lx + 1);
                        else tv = ((my_ch >> t) & 1ULL) ? next_v[t] : jst[t * plane_sz + cell];
                        if (tv == INF_PACK) continue;
                        const int lt = J.state_layer[t];
                        float tc = (lt == ls) ? J.wchange
                                 : (pth_portal ? (((s % nv) != (t % nv)) ? J.wchange : 0.f)
                                               : best_via_layers(J, V_self, lt, ls));
                        if (tc == INFINITY) continue;
                        float nd = pdist(tv) + tc;
                        if (tc == 0.f && !(nd < cur_d)) continue;
                        u64 cand = pack(nd, (uint32_t)(t * plane_sz + cell));
                        if (cand < bestv) bestv = cand;
                    }
                }
                if (bestv < cur && pdist(bestv) + hcell <= prune_lim) {
                    if (USE_SHM) SX(s, ly + 1, lx + 1) = bestv;
                    else next_v[s] = bestv;
                    my_ch |= sbit;
                }
            }
            mine_changed |= my_ch;
        }
        if (!USE_SHM) {
            __syncthreads();
            if (in && my_ch) {
                for (int s = 0; s < nrot; ++s) {
                    if ((my_ch >> s) & 1ULL) jst[s * plane_sz + cell] = next_v[s];
                }
            }
        }
        if (!__syncthreads_or(my_ch != 0ULL)) { capped = false; break; }
        if (it == 0) {
            for (int k = threadIdx.x; k < HH * HH; k += T * T) dirty[k / HH][k % HH] = 0ULL;
            __syncthreads();
        }
        dirty[ly + 1][lx + 1] = my_ch;
        __syncthreads();
    }
    if (capped && threadIdx.x == 0) atomicMin(&tkey[J.tile_off + tile], 0u);
    if (in) {
        bool any = false;
        float kmin = INFINITY;
        for (int s = 0; s < nrot; ++s) {
            if (!((mine_changed >> s) & 1ULL)) continue;
            any = true;
            u64 v = USE_SHM ? SX(s, ly + 1, lx + 1) : jst[s * plane_sz + cell];
            kmin = fminf(kmin, pdist(v) + hcell);
            int64_t l = s * plane_sz + cell;
            if (USE_SHM) jst[l] = v;
            if (tgt[J.tgt_off + l]) atomicMin(&best[jb], (v & 0xffffffff00000000ULL) | (uint32_t)l);
        }
        // terminal plane state: evaluated once after routing states converge
        if (plane_s >= 0 && J.plane_off >= 0 && PL_self != 0u) {
            int64_t pl_l = plane_s * plane_sz + cell;
            u64 cur = jst[pl_l], bestv = cur;
            for (int t = 0; t < nrot; ++t) {
                u64 tv = USE_SHM ? SX(t, ly + 1, lx + 1) : jst[t * plane_sz + cell];
                if (tv == INF_PACK) continue;
                float tc = ((PL_self >> J.state_phys[t]) & 1u) ? J.wchange
                         : (pth_portal ? 0.f : best_via_plane(J, V_self, J.state_layer[t], J.state_phys[t], PL_self));
                if (tc == INFINITY) continue;
                u64 cand = pack(pdist(tv) + tc, (uint32_t)(t * plane_sz + cell));
                if (cand < bestv) bestv = cand;
            }
            if (bestv < cur && pdist(bestv) + hcell <= prune_lim) {
                jst[pl_l] = bestv;
                atomicMin(&best[jb], (bestv & 0xffffffff00000000ULL) | (uint32_t)pl_l);
            }
        }
        if (any) {
            int ex = lx == 0 ? 0 : (lx == T - 1 ? 2 : 1), ey = ly == 0 ? 0 : (ly == T - 1 ? 2 : 1);
            if (ex != 1 || ey != 1) {
                for (int oy = -1; oy <= 1; ++oy)
                    for (int ox = -1; ox <= 1; ++ox) {
                        if (ox == 0 && oy == 0) continue;
                        bool sees = (ox == -1 ? ex == 0 : ox == 1 ? ex == 2 : true) &&
                                    (oy == -1 ? ey == 0 : oy == 1 ? ey == 2 : true);
                        if (sees) atomicMin(&edge[(oy + 1) * 3 + (ox + 1)], __float_as_uint(kmin));
                    }
            }
        }
    }
#undef SX
    __syncthreads();
    if (threadIdx.x < 9 && threadIdx.x != 4 && edge[threadIdx.x] != KINF) {
        int ox = (int)threadIdx.x % 3 - 1, oy = (int)threadIdx.x / 3 - 1;
        int tx = tile % J.tiles_x + ox, ty = tile / J.tiles_x + oy;
        if (tx >= 0 && tx < J.tiles_x && ty >= 0 && ty < J.tiles_y)
            atomicMin(&tkey[J.tile_off + ty * J.tiles_x + tx], edge[threadIdx.x]);
    }
}

__global__ void __launch_bounds__(T * T) k_relax(const Job* __restrict__ jobs, const int32_t* __restrict__ act,
        const int32_t* __restrict__ nact, const int32_t* __restrict__ own_trk, const int32_t* __restrict__ cnt_trk,
        const float* __restrict__ hist_trk, const int32_t* __restrict__ own_via, const int32_t* __restrict__ cnt_via,
        const float* __restrict__ hist_via, const uint32_t* __restrict__ plane, const uint8_t* __restrict__ vb,
        u64* st, const uint8_t* __restrict__ tgt, uint32_t* tkey, u64* best, int nx,
        const uint8_t* __restrict__ osub) {
    const int na = *nact;
    for (int k = blockIdx.x; k < na; k += gridDim.x) {
        relax_tile_impl<true>(act[2 * k], act[2 * k + 1], jobs, own_trk, cnt_trk, hist_trk, own_via, cnt_via, hist_via,
                              plane, vb, st, tgt, tkey, best, nx, osub);
        __syncthreads();
    }
}

__global__ void __launch_bounds__(T * T) k_relax_gmem(const Job* __restrict__ jobs, const int32_t* __restrict__ act,
        const int32_t* __restrict__ nact, const int32_t* __restrict__ own_trk, const int32_t* __restrict__ cnt_trk,
        const float* __restrict__ hist_trk, const int32_t* __restrict__ own_via, const int32_t* __restrict__ cnt_via,
        const float* __restrict__ hist_via, const uint32_t* __restrict__ plane, const uint8_t* __restrict__ vb,
        u64* st, const uint8_t* __restrict__ tgt, uint32_t* tkey, u64* best, int nx,
        const uint8_t* __restrict__ osub) {
    const int na = *nact;
    for (int k = blockIdx.x; k < na; k += gridDim.x) {
        relax_tile_impl<false>(act[2 * k], act[2 * k + 1], jobs, own_trk, cnt_trk, hist_trk, own_via, cnt_via, hist_via,
                               plane, vb, st, tgt, tkey, best, nx, osub);
        __syncthreads();
    }
}

__global__ void k_paths(const Job* jobs, int njobs, const u64* st, const u64* best, int64_t* path, int cap,
                        int32_t* plen, int nx, int ny) {
    int jb = blockIdx.x * blockDim.x + threadIdx.x;
    if (jb >= njobs) return;
    const Job& J = jobs[jb];
    u64 b = best[jb];
    if (pdist(b) == INFINITY) { plen[jb] = 0; return; }
    const int64_t psz = (int64_t)J.w * J.h, bplane = (int64_t)nx * ny;
    uint32_t l = (uint32_t)(b & 0xffffffffu);
    int n = 0;
    while (l != 0xffffffffu) {
        if (n >= cap) { plen[jb] = -1; return; }
        int s = (int)(l / psz); int64_t r = l % psz;
        int y = (int)(r / J.w), x = (int)(r % J.w);
        path[(int64_t)jb * cap + n++] = s * bplane + (int64_t)(J.j0 + y) * nx + (J.i0 + x);
        l = (uint32_t)(st[J.st_off + l] & 0xffffffffu);
    }
    plen[jb] = n;
}


// ---------------------------------------------------------------------------------------------------------------
// Direction-aware search (polish pass): GPU twin of cpu_core.cpp gr_search_dir.
// Fast shared-memory path for nrot <= 4 (2-4 layer boards); L1/L2 global-memory path for 5..48 routing states
// (up to 24 layers) with < 1 KB static shared memory.
#define TD 8
#define NDIR 9
#define NROT_DIR_SHM 4

__constant__ int c_di[8] = {1, -1, 0, 0, 1, 1, -1, -1};
__constant__ int c_dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
__constant__ int c_ang[8] = {0, 4, 2, 6, 1, 7, 3, 5};
__constant__ int c_kof[8] = {0, 4, 2, 6, 1, 7, 3, 5};

__device__ void relax_tile_dir_shm(int jb, int tile, const Job* __restrict__ jobs,
        const int32_t* __restrict__ own_trk, const int32_t* __restrict__ cnt_trk, const float* __restrict__ hist_trk,
        const int32_t* __restrict__ own_via, const int32_t* __restrict__ cnt_via, const uint32_t* __restrict__ plane,
        const uint8_t* __restrict__ vb, u64* st, const uint8_t* __restrict__ tg, const uint8_t* __restrict__ sm,
        const uint8_t* __restrict__ tm, uint32_t* tkey, u64* best, int nx, float b45, float b90, float bexit,
        int via_head) {
    extern __shared__ u64 SD[];                    // [nrot * 9][TD + 2][TD + 2]
    __shared__ uint8_t SM[NROT_DIR_SHM][TD + 2][TD + 2];
    __shared__ uint8_t dirty[TD + 2][TD + 2];
    __shared__ uint32_t edge[9];
    const int HH = TD + 2;
    const Job& J = jobs[jb];
    const int ns = J.ns, w = J.w, h = J.h;
    int plane_s = -1;
    for (int s = 0; s < ns; ++s) if (J.state_layer[s] < 0) plane_s = s;
    const int nrot = plane_s >= 0 ? plane_s : ns;
    const int tx0 = (tile % J.tiles_x) * TD, ty0 = (tile / J.tiles_x) * TD;
    const int lx = threadIdx.x % TD, ly = threadIdx.x / TD;
    const int x = tx0 + lx, y = ty0 + ly;
    const bool in = x < w && y < h;
    const int64_t psz = (int64_t)w * h;
    u64* jst = st + J.st_off;
    const uint8_t* jtg = tg + J.tgt_off;
    const uint8_t* jsm = sm + J.tgt_off;
    const uint8_t* jtm = tm + J.tgt_off;
    const float bestd = pdist(best[jb]);
#define SDX(sd, hy, hx) SD[((sd) * HH + (hy)) * HH + (hx)]
    if (threadIdx.x < 9) edge[threadIdx.x] = KINF;
    for (int k = threadIdx.x; k < HH * HH; k += TD * TD) {
        int hx = k % HH, hy = k / HH;
        int gx = tx0 + hx - 1, gy = ty0 + hy - 1;
        bool ok = gx >= 0 && gx < w && gy >= 0 && gy < h;
        int64_t ccell = (int64_t)gy * w + gx;
        uint8_t dm = 0;
        for (int s = 0; s < nrot; ++s) {
            SM[s][hy][hx] = ok ? jsm[s * psz + ccell] : 0;
            bool any_f = false;
            const int64_t base_l = (s * psz + ccell) * NDIR;
            for (int d = 0; d < NDIR; ++d) {
                u64 v = ok ? jst[base_l + d] : INF_PACK;
                SDX(s * NDIR + d, hy, hx) = v;
                if (v != INF_PACK) any_f = true;
            }
            if (any_f) dm |= (uint8_t)(1u << s);
        }
        dirty[hy][hx] = dm;
    }
    float C_self[NROT_DIR_SHM];
    uint8_t TG_self[NROT_DIR_SHM], TM_self[NROT_DIR_SHM];
    float V_self[MAX_VT];
    uint32_t PL_self = 0u;
    bool pth_portal = false;
    const int nv = (nrot >= 2 && J.state_layer[0] == J.state_layer[1]) ? 2 : 1;
    const int64_t cell = (int64_t)y * w + x;
    if (in) {
        const int64_t bidx = (int64_t)(J.j0 + y) * nx + (J.i0 + x);
        for (int s = 0; s < nrot; ++s) {
            float c = INFINITY;
            if (J.own_off[s] >= 0 && legal(own_trk[J.own_off[s] + bidx], J.net)) {
                const int cn = cnt_trk[J.cnt_off[s] + bidx];
                if (cn <= 0) c = J.factor[s] * (1.f + hist_trk[J.hist_off[s] + bidx]);
                else if (J.pres > 0) c = J.factor[s] * (1.f + hist_trk[J.hist_off[s] + bidx]) * (1.f + J.pres * (float)cn);
            }
            C_self[s] = c;
            TG_self[s] = jtg[s * psz + cell];
            TM_self[s] = jtm[s * psz + cell];
        }
        pth_portal = (J.vblock_off >= 0 && J.vblock_nvt > 0 && vb[J.vblock_off + cell] == 255);
        for (int vt = 0; vt < J.nvt; ++vt) {
            if (pth_portal) { V_self[vt] = INFINITY; continue; }
            const int cvn = cnt_via[J.vt_cnt_off[vt] + bidx];
            const uint8_t vbb = (J.vblock_off >= 0 && J.vblock_nvt > 0)
                                    ? vb[J.vblock_off + (J.vblock_nvt > 1 ? (int64_t)vt * psz : 0) + cell] : 0;
            bool vok = legal(own_via[J.vt_own_off[vt] + bidx], J.net) && (cvn <= 0 || J.pres > 0) && vbb != 1;
            V_self[vt] = vok ? J.vt_cost[vt] * (cvn > 0 ? 1.f + J.pres * (float)cvn : 1.f)
                               + ((vbb >= 2 && vbb < 255) ? 0.5f * (float)(vbb - 1) : 0.f) : INFINITY;
        }
        PL_self = (J.plane_off >= 0) ? plane[J.plane_off + bidx] : 0u;
    } else {
        for (int s = 0; s < nrot; ++s) { C_self[s] = INFINITY; TG_self[s] = 0; TM_self[s] = 0; }
        for (int vt = 0; vt < J.nvt; ++vt) V_self[vt] = INFINITY;
    }
    __syncthreads();
    const float g = J.g, gd = J.g * 1.41421356f;
    const int dcls[8] = {0, 0, 1, 1, 2, 2, 2, 2};
    float hcell = 0.f;
    if (J.tbox[0] <= J.tbox[2]) {
        int bi = J.i0 + x, bj = J.j0 + y;
        int dx = max(0, max(J.tbox[0] - bi, bi - J.tbox[2])), dy = max(0, max(J.tbox[1] - bj, bj - J.tbox[3]));
        float mx_ = INFINITY, my_ = INFINITY, md_ = INFINITY;
        for (int s = 0; s < nrot; ++s) {
            mx_ = fminf(mx_, J.factor[s] * J.dirf[s][0]);
            my_ = fminf(my_, J.factor[s] * J.dirf[s][1]);
            md_ = fminf(md_, J.factor[s] * J.dirf[s][2]);
        }
        const float hx = g * mx_, hy = g * my_, hd = fminf(g * 1.41421356f * md_, hx + hy);
        int mn = min(dx, dy);
        hcell = (float)mn * hd + (float)(dx - mn) * hx + (float)(dy - mn) * hy;
    }
    const float prune_lim = bestd * PRUNE_TOL;
    const float bendc[5] = {b90, b45, 0.f, b45, b90};
    unsigned long long changed = 0ULL;
    bool capped = true;
    for (int it = 0; it < 64 * TD; ++it) {
        uint8_t my_ch = 0;
        if (in) {
            const uint8_t d_nb[8] = {
                dirty[ly + 1][lx], dirty[ly + 1][lx + 2], dirty[ly][lx + 1], dirty[ly + 2][lx + 1],
                dirty[ly][lx], dirty[ly + 2][lx], dirty[ly][lx + 2], dirty[ly + 2][lx + 2]
            };
            const uint8_t d_any_nb = d_nb[0] | d_nb[1] | d_nb[2] | d_nb[3] | d_nb[4] | d_nb[5] | d_nb[6] | d_nb[7];
            const uint8_t d_self = dirty[ly + 1][lx + 1];
            for (int s = 0; s < nrot; ++s) {
                const float c = C_self[s];
                if (c == INFINITY) continue;
                const uint8_t sbit = (uint8_t)(1u << s);
                const float bt = (TG_self[s] & 1) ? bexit : 0.f;
                if (d_any_nb & sbit) {
                    const float sc[3] = {g * J.dirf[s][0] * c, g * J.dirf[s][1] * c, gd * J.dirf[s][2] * c};
                    for (int k = 0; k < 8; ++k) {
                        if (!(d_nb[k] & sbit)) continue;
                        const int nxl = lx + 1 - c_di[k], nyl = ly + 1 - c_dj[k];
                        const int gnx = x - c_di[k], gny = y - c_dj[k];
                        const float lc = sc[dcls[k]];
                        const float ex = k >= 4 ? bt : 0.f;
                        u64 cur = SDX(s * NDIR + k, ly + 1, lx + 1), bv = cur;
                        const int64_t nl = s * psz + (int64_t)gny * w + gnx;
                        const int ak = c_ang[k];
                        for (int q = 0; q < 5; ++q) {
                            const int d = c_kof[(ak + q - 2 + 8) & 7];
                            u64 v = SDX(s * NDIR + d, nyl, nxl);
                            if (v == INF_PACK) continue;
                            u64 cand = pack(pdist(v) + (lc + bendc[q] + ex), (uint32_t)(nl * NDIR + d));
                            if (cand < bv) bv = cand;
                        }
                        if ((SM[s][nyl][nxl] >> k) & 1) {
                            u64 v = SDX(s * NDIR + 8, nyl, nxl);
                            if (v != INF_PACK) {
                                u64 cand = pack(pdist(v) + (lc + (k >= 4 ? bexit : 0.f) + ex), (uint32_t)(nl * NDIR + 8));
                                if (cand < bv) bv = cand;
                            }
                        }
                        if (bv < cur && pdist(bv) + hcell <= prune_lim) {
                            SDX(s * NDIR + k, ly + 1, lx + 1) = bv;
                            changed |= 1ULL << (s * NDIR + k);
                            my_ch |= sbit;
                        }
                    }
                }
                const uint8_t d_cur = d_self | my_ch;
                if (d_cur & ~sbit) {
                    const int ls = J.state_layer[s];
                    for (int d = 0; d < NDIR; ++d) {
                        u64 cur = SDX(s * NDIR + d, ly + 1, lx + 1), bv = cur;
                        const float cur_d = pdist(cur);
                        for (int t = 0; t < nrot; ++t) {
                            if (t == s || !((d_cur >> t) & 1)) continue;
                            const int lt = J.state_layer[t];
                            if (lt == ls) {
                                u64 v = SDX(t * NDIR + d, ly + 1, lx + 1);
                                if (v == INF_PACK) continue;
                                float nd = pdist(v) + J.wchange;
                                if (J.wchange == 0.f && !(nd < cur_d)) continue;
                                u64 cand = pack(nd, (uint32_t)((t * psz + cell) * NDIR + d));
                                if (cand < bv) bv = cand;
                            } else {
                                float vc = pth_portal ? (((s % nv) != (t % nv)) ? J.wchange : 0.f)
                                                      : best_via_layers(J, V_self, lt, ls);
                                if (vc != INFINITY) {
                                    if (via_head && !pth_portal) {
                                        u64 v = SDX(t * NDIR + d, ly + 1, lx + 1);
                                        if (v != INF_PACK) {
                                            float nd = pdist(v) + vc;
                                            if (vc > 0.f || nd < cur_d) {
                                                u64 cand = pack(nd, (uint32_t)((t * psz + cell) * NDIR + d));
                                                if (cand < bv) bv = cand;
                                            }
                                        }
                                    } else if (d == 8) {
                                        for (int e = 0; e < NDIR; ++e) {
                                            u64 v = SDX(t * NDIR + e, ly + 1, lx + 1);
                                            if (v == INF_PACK) continue;
                                            float nd = pdist(v) + vc;
                                            if (vc == 0.f && !(nd < cur_d)) continue;
                                            u64 cand = pack(nd, (uint32_t)((t * psz + cell) * NDIR + e));
                                            if (cand < bv) bv = cand;
                                        }
                                    }
                                }
                            }
                        }
                        if (bv < cur && pdist(bv) + hcell <= prune_lim) {
                            SDX(s * NDIR + d, ly + 1, lx + 1) = bv;
                            changed |= 1ULL << (s * NDIR + d);
                            my_ch |= sbit;
                        }
                    }
                }
            }
        }
        if (!__syncthreads_or(my_ch != 0)) { capped = false; break; }
        if (it == 0) {
            for (int k = threadIdx.x; k < HH * HH; k += TD * TD) dirty[k / HH][k % HH] = 0;
            __syncthreads();
        }
        dirty[ly + 1][lx + 1] = my_ch;
        __syncthreads();
    }
    if (capped && threadIdx.x == 0) atomicMin(&tkey[J.tile_off + tile], 0u);
    if (in) {
        if (changed) {
            float kmin = INFINITY;
            for (int sd = 0; sd < nrot * NDIR; ++sd) {
                if (!((changed >> sd) & 1ULL)) continue;
                const int s = sd / NDIR, d = sd % NDIR;
                u64 v = SDX(sd, ly + 1, lx + 1);
                kmin = fminf(kmin, pdist(v) + hcell);
                const int64_t L = (s * psz + cell) * NDIR + d;
                jst[L] = v;
                bool is_t = (TG_self[s] & 1) && (d == 8 || ((TM_self[s] >> d) & 1));
                if (is_t) atomicMin(&best[jb], (v & 0xffffffff00000000ULL) | (uint32_t)L);
            }
            int ex = lx == 0 ? 0 : (lx == TD - 1 ? 2 : 1), ey = ly == 0 ? 0 : (ly == TD - 1 ? 2 : 1);
            if (ex != 1 || ey != 1) {
                for (int oy = -1; oy <= 1; ++oy)
                    for (int ox = -1; ox <= 1; ++ox) {
                        if (ox == 0 && oy == 0) continue;
                        bool sees = (ox == -1 ? ex == 0 : ox == 1 ? ex == 2 : true) &&
                                    (oy == -1 ? ey == 0 : oy == 1 ? ey == 2 : true);
                        if (sees) atomicMin(&edge[(oy + 1) * 3 + (ox + 1)], __float_as_uint(kmin));
                    }
            }
        }
        if (plane_s >= 0 && J.plane_off >= 0 && PL_self != 0u) {
            const int64_t pl_L = (plane_s * psz + cell) * NDIR + 8;
            u64 cur = jst[pl_L], bv = cur;
            for (int t = 0; t < nrot; ++t) {
                float tc = ((PL_self >> J.state_phys[t]) & 1u) ? J.wchange
                         : (pth_portal ? 0.f : best_via_plane(J, V_self, J.state_layer[t], J.state_phys[t], PL_self));
                if (tc == INFINITY) continue;
                for (int d = 0; d < NDIR; ++d) {
                    u64 v = SDX(t * NDIR + d, ly + 1, lx + 1);
                    if (v == INF_PACK) continue;
                    u64 cand = pack(pdist(v) + tc, (uint32_t)((t * psz + cell) * NDIR + d));
                    if (cand < bv) bv = cand;
                }
            }
            if (bv < cur && pdist(bv) + hcell <= prune_lim) {
                jst[pl_L] = bv;
                atomicMin(&best[jb], (bv & 0xffffffff00000000ULL) | (uint32_t)pl_L);
            }
        }
    }
#undef SDX
    __syncthreads();
    if (threadIdx.x < 9 && threadIdx.x != 4 && edge[threadIdx.x] != KINF) {
        int ox = (int)threadIdx.x % 3 - 1, oy = (int)threadIdx.x / 3 - 1;
        int tx = tile % J.tiles_x + ox, ty = tile / J.tiles_x + oy;
        if (tx >= 0 && tx < J.tiles_x && ty >= 0 && ty < J.tiles_y)
            atomicMin(&tkey[J.tile_off + ty * J.tiles_x + tx], edge[threadIdx.x]);
    }
}

// High-layer direction-aware tile relaxation (supports up to NSMAX = 49 = 24 routable layers, < 1 KB shared memory).
__device__ void relax_tile_dir_gmem(int jb, int tile, const Job* __restrict__ jobs,
        const int32_t* __restrict__ own_trk, const int32_t* __restrict__ cnt_trk, const float* __restrict__ hist_trk,
        const int32_t* __restrict__ own_via, const int32_t* __restrict__ cnt_via, const uint32_t* __restrict__ plane,
        const uint8_t* __restrict__ vb, u64* st, const uint8_t* __restrict__ tg, const uint8_t* __restrict__ sm,
        const uint8_t* __restrict__ tm, uint32_t* tkey, u64* best, int nx, float b45, float b90, float bexit,
        int via_head) {
    __shared__ uint64_t dirty[TD + 2][TD + 2];
    __shared__ uint32_t edge[9];
    const int HH = TD + 2;
    const Job& J = jobs[jb];
    const int ns = J.ns, w = J.w, h = J.h;
    int plane_s = -1;
    for (int s = 0; s < ns; ++s) if (J.state_layer[s] < 0) plane_s = s;
    const int nrot = plane_s >= 0 ? plane_s : ns;
    const int tx0 = (tile % J.tiles_x) * TD, ty0 = (tile / J.tiles_x) * TD;
    const int lx = threadIdx.x % TD, ly = threadIdx.x / TD;
    const int x = tx0 + lx, y = ty0 + ly;
    const bool in = x < w && y < h;
    const int64_t psz = (int64_t)w * h;
    u64* jst = st + J.st_off;
    const uint8_t* jtg = tg + J.tgt_off;
    const uint8_t* jsm = sm + J.tgt_off;
    const uint8_t* jtm = tm + J.tgt_off;
    const float bestd = pdist(best[jb]);
    if (threadIdx.x < 9) edge[threadIdx.x] = KINF;
    for (int k = threadIdx.x; k < HH * HH; k += TD * TD) {
        int hx = k % HH, hy = k / HH;
        int gx = tx0 + hx - 1, gy = ty0 + hy - 1;
        bool ok = gx >= 0 && gx < w && gy >= 0 && gy < h;
        int64_t ccell = (int64_t)gy * w + gx;
        uint64_t dm = 0ULL;
        if (ok) {
            for (int s = 0; s < nrot; ++s) {
                const int64_t base_l = (s * psz + ccell) * NDIR;
                for (int d = 0; d < NDIR; ++d) {
                    if (jst[base_l + d] != INF_PACK) { dm |= (1ULL << s); break; }
                }
            }
        }
        dirty[hy][hx] = dm;
    }
    float C_self[NSMAX];
    float V_self[MAX_VT];
    uint32_t PL_self = 0u;
    bool pth_portal = false;
    const int nv = (nrot >= 2 && J.state_layer[0] == J.state_layer[1]) ? 2 : 1;
    const int64_t cell = (int64_t)y * w + x;
    if (in) {
        const int64_t bidx = (int64_t)(J.j0 + y) * nx + (J.i0 + x);
        for (int s = 0; s < nrot; ++s) {
            float c = INFINITY;
            if (J.own_off[s] >= 0 && legal(own_trk[J.own_off[s] + bidx], J.net)) {
                const int cn = cnt_trk[J.cnt_off[s] + bidx];
                if (cn <= 0) c = J.factor[s] * (1.f + hist_trk[J.hist_off[s] + bidx]);
                else if (J.pres > 0) c = J.factor[s] * (1.f + hist_trk[J.hist_off[s] + bidx]) * (1.f + J.pres * (float)cn);
            }
            C_self[s] = c;
        }
        pth_portal = (J.vblock_off >= 0 && J.vblock_nvt > 0 && vb[J.vblock_off + cell] == 255);
        for (int vt = 0; vt < J.nvt; ++vt) {
            if (pth_portal) { V_self[vt] = INFINITY; continue; }
            const int cvn = cnt_via[J.vt_cnt_off[vt] + bidx];
            const uint8_t vbb = (J.vblock_off >= 0 && J.vblock_nvt > 0)
                                    ? vb[J.vblock_off + (J.vblock_nvt > 1 ? (int64_t)vt * psz : 0) + cell] : 0;
            bool vok = legal(own_via[J.vt_own_off[vt] + bidx], J.net) && (cvn <= 0 || J.pres > 0) && vbb != 1;
            V_self[vt] = vok ? J.vt_cost[vt] * (cvn > 0 ? 1.f + J.pres * (float)cvn : 1.f)
                               + ((vbb >= 2 && vbb < 255) ? 0.5f * (float)(vbb - 1) : 0.f) : INFINITY;
        }
        PL_self = (J.plane_off >= 0) ? plane[J.plane_off + bidx] : 0u;
    } else {
        for (int s = 0; s < nrot; ++s) C_self[s] = INFINITY;
        for (int vt = 0; vt < J.nvt; ++vt) V_self[vt] = INFINITY;
    }
    __syncthreads();
    const float g = J.g, gd = J.g * 1.41421356f;
    const int dcls[8] = {0, 0, 1, 1, 2, 2, 2, 2};
    float hcell = 0.f;
    if (J.tbox[0] <= J.tbox[2]) {
        int bi = J.i0 + x, bj = J.j0 + y;
        int dx = max(0, max(J.tbox[0] - bi, bi - J.tbox[2])), dy = max(0, max(J.tbox[1] - bj, bj - J.tbox[3]));
        float mx_ = INFINITY, my_ = INFINITY, md_ = INFINITY;
        for (int s = 0; s < nrot; ++s) {
            mx_ = fminf(mx_, J.factor[s] * J.dirf[s][0]);
            my_ = fminf(my_, J.factor[s] * J.dirf[s][1]);
            md_ = fminf(md_, J.factor[s] * J.dirf[s][2]);
        }
        const float hx = g * mx_, hy = g * my_, hd = fminf(g * 1.41421356f * md_, hx + hy);
        int mn = min(dx, dy);
        hcell = (float)mn * hd + (float)(dx - mn) * hx + (float)(dy - mn) * hy;
    }
    const float prune_lim = bestd * PRUNE_TOL;
    const float bendc[5] = {b90, b45, 0.f, b45, b90};
    bool any_changed = false;
    float kmin = INFINITY;
    bool capped = true;
    const int max_it = 32 * TD * max(2, (nrot + 3) / 4);
    for (int it = 0; it < max_it; ++it) {
        uint64_t my_ch = 0ULL;
        uint64_t d_nb[8], d_any_nb = 0ULL, d_self = 0ULL;
        if (in) {
            d_nb[0] = dirty[ly + 1][lx];     d_nb[1] = dirty[ly + 1][lx + 2];
            d_nb[2] = dirty[ly][lx + 1];     d_nb[3] = dirty[ly + 2][lx + 1];
            d_nb[4] = dirty[ly][lx];         d_nb[5] = dirty[ly + 2][lx];
            d_nb[6] = dirty[ly][lx + 2];     d_nb[7] = dirty[ly + 2][lx + 2];
            d_any_nb = d_nb[0] | d_nb[1] | d_nb[2] | d_nb[3] | d_nb[4] | d_nb[5] | d_nb[6] | d_nb[7];
            d_self = dirty[ly + 1][lx + 1];
        }
        // two-phase per state s so reads/writes on jst never alias across neighbour threads
        for (int s = 0; s < nrot; ++s) {
            u64 next_d[NDIR];
            uint16_t ch_d = 0;
            if (in) {
                const float c = C_self[s];
                if (c != INFINITY) {
                    const uint64_t sbit = 1ULL << s;
                    const uint8_t tgs = jtg[s * psz + cell];
                    const uint8_t tms = jtm[s * psz + cell];
                    const float bt = (tgs & 1) ? bexit : 0.f;
                    const int64_t base_s = (s * psz + cell) * NDIR;
                    for (int d = 0; d < NDIR; ++d) next_d[d] = jst[base_s + d];
                    if (d_any_nb & sbit) {
                        const float sc[3] = {g * J.dirf[s][0] * c, g * J.dirf[s][1] * c, gd * J.dirf[s][2] * c};
                        for (int k = 0; k < 8; ++k) {
                            if (!(d_nb[k] & sbit)) continue;
                            const int gnx = x - c_di[k], gny = y - c_dj[k];
                            if (gnx < 0 || gnx >= w || gny < 0 || gny >= h) continue;
                            const float lc = sc[dcls[k]];
                            const float ex = k >= 4 ? bt : 0.f;
                            u64 cur = next_d[k], bv = cur;
                            const int64_t nl = s * psz + (int64_t)gny * w + gnx;
                            const int ak = c_ang[k];
                            for (int q = 0; q < 5; ++q) {
                                const int d = c_kof[(ak + q - 2 + 8) & 7];
                                u64 v = jst[nl * NDIR + d];
                                if (v == INF_PACK) continue;
                                u64 cand = pack(pdist(v) + (lc + bendc[q] + ex), (uint32_t)(nl * NDIR + d));
                                if (cand < bv) bv = cand;
                            }
                            if ((jsm[nl] >> k) & 1) {
                                u64 v = jst[nl * NDIR + 8];
                                if (v != INF_PACK) {
                                    u64 cand = pack(pdist(v) + (lc + (k >= 4 ? bexit : 0.f) + ex), (uint32_t)(nl * NDIR + 8));
                                    if (cand < bv) bv = cand;
                                }
                            }
                            if (bv < cur && pdist(bv) + hcell <= prune_lim) {
                                next_d[k] = bv;
                                ch_d |= (uint16_t)(1u << k);
                            }
                        }
                    }
                    const uint64_t d_cur = d_self | my_ch;
                    if (d_cur & ~sbit) {
                        const int ls = J.state_layer[s];
                        for (int d = 0; d < NDIR; ++d) {
                            u64 cur = next_d[d], bv = cur;
                            const float cur_d = pdist(cur);
                            for (int t = 0; t < nrot; ++t) {
                                if (t == s || !((d_cur >> t) & 1ULL)) continue;
                                const int lt = J.state_layer[t];
                                const int64_t base_t = (t * psz + cell) * NDIR;
                                if (lt == ls) {
                                    u64 v = jst[base_t + d];
                                    if (v == INF_PACK) continue;
                                    float nd = pdist(v) + J.wchange;
                                    if (J.wchange == 0.f && !(nd < cur_d)) continue;
                                    u64 cand = pack(nd, (uint32_t)(base_t + d));
                                    if (cand < bv) bv = cand;
                                } else {
                                    float vc = pth_portal ? (((s % nv) != (t % nv)) ? J.wchange : 0.f)
                                                          : best_via_layers(J, V_self, lt, ls);
                                    if (vc != INFINITY) {
                                        if (via_head && !pth_portal) {
                                            u64 v = jst[base_t + d];
                                            if (v != INF_PACK) {
                                                float nd = pdist(v) + vc;
                                                if (vc > 0.f || nd < cur_d) {
                                                    u64 cand = pack(nd, (uint32_t)(base_t + d));
                                                    if (cand < bv) bv = cand;
                                                }
                                            }
                                        } else if (d == 8) {
                                            for (int e = 0; e < NDIR; ++e) {
                                                u64 v = jst[base_t + e];
                                                if (v == INF_PACK) continue;
                                                float nd = pdist(v) + vc;
                                                if (vc == 0.f && !(nd < cur_d)) continue;
                                                u64 cand = pack(nd, (uint32_t)(base_t + e));
                                                if (cand < bv) bv = cand;
                                            }
                                        }
                                    }
                                }
                            }
                            if (bv < cur && pdist(bv) + hcell <= prune_lim) {
                                next_d[d] = bv;
                                ch_d |= (uint16_t)(1u << d);
                            }
                        }
                    }
                    if (ch_d) {
                        my_ch |= sbit;
                        any_changed = true;
                        for (int d = 0; d < NDIR; ++d) {
                            if (!((ch_d >> d) & 1u)) continue;
                            u64 v = next_d[d];
                            kmin = fminf(kmin, pdist(v) + hcell);
                            bool is_t = (tgs & 1) && (d == 8 || ((tms >> d) & 1));
                            if (is_t) atomicMin(&best[jb], (v & 0xffffffff00000000ULL) | (uint32_t)(base_s + d));
                        }
                    }
                }
            }
            __syncthreads();
            if (in && ch_d) {
                const int64_t base_s = (s * psz + cell) * NDIR;
                for (int d = 0; d < NDIR; ++d) {
                    if ((ch_d >> d) & 1u) jst[base_s + d] = next_d[d];
                }
            }
            __syncthreads();
        }
        if (!__syncthreads_or(my_ch != 0ULL)) { capped = false; break; }
        if (it == 0) {
            for (int k = threadIdx.x; k < HH * HH; k += TD * TD) dirty[k / HH][k % HH] = 0ULL;
            __syncthreads();
        }
        dirty[ly + 1][lx + 1] = my_ch;
        __syncthreads();
    }
    if (capped && threadIdx.x == 0) atomicMin(&tkey[J.tile_off + tile], 0u);
    if (in) {
        if (any_changed) {
            int ex = lx == 0 ? 0 : (lx == TD - 1 ? 2 : 1), ey = ly == 0 ? 0 : (ly == TD - 1 ? 2 : 1);
            if (ex != 1 || ey != 1) {
                for (int oy = -1; oy <= 1; ++oy)
                    for (int ox = -1; ox <= 1; ++ox) {
                        if (ox == 0 && oy == 0) continue;
                        bool sees = (ox == -1 ? ex == 0 : ox == 1 ? ex == 2 : true) &&
                                    (oy == -1 ? ey == 0 : oy == 1 ? ey == 2 : true);
                        if (sees) atomicMin(&edge[(oy + 1) * 3 + (ox + 1)], __float_as_uint(kmin));
                    }
            }
        }
        if (plane_s >= 0 && J.plane_off >= 0 && PL_self != 0u) {
            const int64_t pl_L = (plane_s * psz + cell) * NDIR + 8;
            u64 cur = jst[pl_L], bv = cur;
            for (int t = 0; t < nrot; ++t) {
                float tc = ((PL_self >> J.state_phys[t]) & 1u) ? J.wchange
                         : (pth_portal ? 0.f : best_via_plane(J, V_self, J.state_layer[t], J.state_phys[t], PL_self));
                if (tc == INFINITY) continue;
                const int64_t base_t = (t * psz + cell) * NDIR;
                for (int d = 0; d < NDIR; ++d) {
                    u64 v = jst[base_t + d];
                    if (v == INF_PACK) continue;
                    u64 cand = pack(pdist(v) + tc, (uint32_t)(base_t + d));
                    if (cand < bv) bv = cand;
                }
            }
            if (bv < cur && pdist(bv) + hcell <= prune_lim) {
                jst[pl_L] = bv;
                atomicMin(&best[jb], (bv & 0xffffffff00000000ULL) | (uint32_t)pl_L);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 9 && threadIdx.x != 4 && edge[threadIdx.x] != KINF) {
        int ox = (int)threadIdx.x % 3 - 1, oy = (int)threadIdx.x / 3 - 1;
        int tx = tile % J.tiles_x + ox, ty = tile / J.tiles_x + oy;
        if (tx >= 0 && tx < J.tiles_x && ty >= 0 && ty < J.tiles_y)
            atomicMin(&tkey[J.tile_off + ty * J.tiles_x + tx], edge[threadIdx.x]);
    }
}

__global__ void __launch_bounds__(TD * TD) k_relax_dir(const Job* __restrict__ jobs, const int32_t* __restrict__ act,
        const int32_t* __restrict__ nact, const int32_t* __restrict__ own_trk, const int32_t* __restrict__ cnt_trk,
        const float* __restrict__ hist_trk, const int32_t* __restrict__ own_via, const int32_t* __restrict__ cnt_via,
        const uint32_t* __restrict__ plane, const uint8_t* __restrict__ vb, u64* st, const uint8_t* __restrict__ tg,
        const uint8_t* __restrict__ sm, const uint8_t* __restrict__ tm, uint32_t* tkey, u64* best, int nx,
        float b45, float b90, float bexit, int via_head) {
    const int na = *nact;
    for (int k = blockIdx.x; k < na; k += gridDim.x) {
        relax_tile_dir_shm(act[2 * k], act[2 * k + 1], jobs, own_trk, cnt_trk, hist_trk, own_via, cnt_via, plane, vb, st,
                           tg, sm, tm, tkey, best, nx, b45, b90, bexit, via_head);
        __syncthreads();
    }
}

__global__ void __launch_bounds__(TD * TD) k_relax_dir_gmem(const Job* __restrict__ jobs, const int32_t* __restrict__ act,
        const int32_t* __restrict__ nact, const int32_t* __restrict__ own_trk, const int32_t* __restrict__ cnt_trk,
        const float* __restrict__ hist_trk, const int32_t* __restrict__ own_via, const int32_t* __restrict__ cnt_via,
        const uint32_t* __restrict__ plane, const uint8_t* __restrict__ vb, u64* st, const uint8_t* __restrict__ tg,
        const uint8_t* __restrict__ sm, const uint8_t* __restrict__ tm, uint32_t* tkey, u64* best, int nx,
        float b45, float b90, float bexit, int via_head) {
    const int na = *nact;
    for (int k = blockIdx.x; k < na; k += gridDim.x) {
        relax_tile_dir_gmem(act[2 * k], act[2 * k + 1], jobs, own_trk, cnt_trk, hist_trk, own_via, cnt_via, plane, vb, st,
                            tg, sm, tm, tkey, best, nx, b45, b90, bexit, via_head);
        __syncthreads();
    }
}

__global__ void k_init_src_dir(u64* st, const int64_t* idx, const int64_t* midx, const int32_t* job, int64_t n,
                               const uint8_t* tg, const Job* jobs, u64* best) {
    int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (k >= n) return;
    st[idx[k]] = pack(0.f, 0xffffffffu);
    if (tg[midx[k]] & 1) atomicMin(&best[job[k]], pack(0.f, (uint32_t)(idx[k] - jobs[job[k]].st_off)));
}
__global__ void k_set_vals(uint8_t* a, const int64_t* idx, const uint8_t* val, int64_t n) {
    int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (k < n) a[idx[k]] = val ? val[k] : 1;
}

__global__ void k_paths_dir(const Job* jobs, int njobs, const u64* st, const u64* best, int64_t* path, int cap,
                            int32_t* plen, int nx, int ny) {
    int jb = blockIdx.x * blockDim.x + threadIdx.x;
    if (jb >= njobs) return;
    const Job& J = jobs[jb];
    u64 b = best[jb];
    if (pdist(b) == INFINITY) { plen[jb] = 0; return; }
    const int64_t psz = (int64_t)J.w * J.h, bplane = (int64_t)nx * ny;
    uint32_t L = (uint32_t)(b & 0xffffffffu);
    int n = 0;
    while (L != 0xffffffffu) {
        if (n >= cap) { plen[jb] = -1; return; }
        int64_t l = L / NDIR;
        int s = (int)(l / psz); int64_t r = l % psz;
        int y = (int)(r / J.w), x = (int)(r % J.w);
        path[(int64_t)jb * cap + n++] = s * bplane + (int64_t)(J.j0 + y) * nx + (J.i0 + x);
        L = (uint32_t)(st[J.st_off + L] & 0xffffffffu);
    }
    plen[jb] = n;
}

static void free_static_maps() {
    dfree(D.own_trk); dfree(D.cnt_trk); dfree(D.own_via); dfree(D.cnt_via);
    dfree(D.hist_trk); dfree(D.hist_via); dfree(D.plane); dfree(D.nact);
    D.nx = D.ny = 0;
    D.n_trk = D.n_via = D.n_hist = D.n_hist_via = D.n_plane = 0;
}

static void free_all_device() {
    free_static_maps();
    dfree_cap(D.st, D.st_cap); dfree_cap(D.tgt, D.tgt_cap); dfree_cap(D.vb, D.vb_cap);
    dfree_cap(D.tkey, D.tkey_cap); dfree_cap(D.thr, D.thr_cap); dfree_cap(D.jact, D.jact_cap);
    dfree_cap(D.jmin, D.jmin_cap); dfree_cap(D.act, D.act_cap); dfree_cap(D.jobs, D.jobs_cap);
    dfree_cap(D.best, D.best_cap); dfree_cap(D.idx, D.idx_cap); dfree_cap(D.path, D.path_cap);
    dfree_cap(D.plen, D.plen_cap); dfree_cap(D.sjob, D.sjob_cap); dfree_cap(D.spans, D.spans_cap);
    dfree_cap(D.counts, D.counts_cap); dfree_cap(D.osub, D.osub_cap); dfree_cap(D.fbuf, D.fbuf_cap);
    dfree_cap(D.dsm, D.dsm_cap); dfree_cap(D.dtm, D.dtm_cap); dfree_cap(D.u8a, D.u8a_cap);
    dfree_cap(D.idx2, D.idx2_cap);
    D.rgrid_max = 0; D.rgrid_shm = 0; D.rgrid_gmem = 0;
    D.rgrid_dir = 0; D.rgrid_dir_shm = 0; D.rgrid_dir_gmem = 0;
    D.max_shm = 0;
}

static size_t query_max_shm() {
    if (D.max_shm == 0) {
        int dv = 0, lim = 49152;
        (void)gpuGetDevice(&dv);
        (void)gpuDeviceGetAttribute(&lim, gpuDevAttrMaxSharedMemoryPerBlock, dv);
        D.max_shm = (size_t)std::max(16384, lim);
    }
    return D.max_shm;
}

extern "C" {

int grc_version() { return 2; }

const char* grc_backend() { return GPU_BACKEND_NAME; }

int grc_device_count() {
    int n = 0;
    if (gpuGetDeviceCount(&n) != gpuSuccess) return 0;
    return n;
}

int grc_cleanup() {
    free_all_device();
    return 0;
}

int grc_set_device(int dev) {
    int cur = -1;
    if (gpuGetDevice(&cur) == gpuSuccess && cur != dev) free_all_device();
    CK(gpuSetDevice(dev));
    D.rgrid_max = 0; D.rgrid_shm = 0; D.rgrid_gmem = 0;
    D.rgrid_dir = 0; D.rgrid_dir_shm = 0; D.rgrid_dir_gmem = 0;
    D.max_shm = 0;
    return 0;
}

int grc_device_info(char* buf, int n) {
    gpuDeviceProp_t p;
    int dev = 0;
    CK(gpuGetDevice(&dev));
    CK(gpuGetDeviceProperties(&p, dev));
    char arch[64];
    GPU_ARCH_NAME(p, arch, sizeof arch);
    snprintf(buf, n, "%s %s %zu MB (%s device %d, PCI %02x:%02x)", p.name, arch, (size_t)(p.totalGlobalMem >> 20),
             GPU_BACKEND_NAME, dev, p.pciBusID, p.pciDeviceID);
    return 0;
}

int grc_init(int nx, int ny, const int32_t* own_trk, size_t n_trk, const int32_t* own_via, size_t n_via,
             size_t n_hist, size_t n_hist_via, const uint32_t* plane, size_t n_plane) {
    free_static_maps();
    D.nx = nx; D.ny = ny; D.n_trk = n_trk; D.n_via = n_via;
    D.n_hist = n_hist; D.n_hist_via = n_hist_via; D.n_plane = n_plane;
    CK(gpuMalloc(&D.own_trk, n_trk * 4)); CK(gpuMalloc(&D.cnt_trk, n_trk * 4));
    CK(gpuMalloc(&D.own_via, n_via * 4)); CK(gpuMalloc(&D.cnt_via, n_via * 4));
    CK(gpuMalloc(&D.hist_trk, n_hist * 4)); CK(gpuMalloc(&D.hist_via, std::max<size_t>(1, n_hist_via) * 4));
    CK(gpuMalloc(&D.plane, std::max<size_t>(1, n_plane) * 4));
    CK(gpuMemcpy(D.own_trk, own_trk, n_trk * 4, gpuMemcpyHostToDevice));
    CK(gpuMemcpy(D.own_via, own_via, n_via * 4, gpuMemcpyHostToDevice));
    if (n_plane) CK(gpuMemcpy(D.plane, plane, n_plane * 4, gpuMemcpyHostToDevice));
    CK(gpuMemset(D.cnt_trk, 0, n_trk * 4)); CK(gpuMemset(D.cnt_via, 0, n_via * 4));
    CK(gpuMemset(D.hist_trk, 0, n_hist * 4)); CK(gpuMemset(D.hist_via, 0, std::max<size_t>(1, n_hist_via) * 4));
    CK(gpuMalloc(&D.nact, 4));
    return 0;
}

int grc_scatter_add(int which, const int64_t* idx, int64_t n, int32_t delta) {
    if (n <= 0) return 0;
    if (grow(D.idx, D.idx_cap, (size_t)n)) return -1;
    CK(gpuMemcpy(D.idx, idx, n * 8, gpuMemcpyHostToDevice));
    k_scatter_add<<<(unsigned)((n + 255) / 256), 256>>>(which == 0 ? D.cnt_trk : D.cnt_via, D.idx, n, delta);
    CK(gpuGetLastError());
    return 0;
}

int grc_span_add(int which, int64_t off, int nx, const int32_t* spans, int64_t n, int32_t delta) {
    if (n <= 0) return 0;
    if (grow(D.spans, D.spans_cap, (size_t)n * 3)) return -1;
    CK(gpuMemcpy(D.spans, spans, n * 12, gpuMemcpyHostToDevice));
    k_span_add<<<(unsigned)n, 64>>>(which == 0 ? D.cnt_trk : D.cnt_via, off, nx, D.spans, n, delta);
    CK(gpuGetLastError());
    return 0;
}

int grc_span_add4(int ntrk, const int32_t* spans, int64_t n, int32_t delta) {
    if (n <= 0) return 0;
    if (grow(D.spans, D.spans_cap, (size_t)n * 4)) return -1;
    CK(gpuMemcpy(D.spans, spans, n * 16, gpuMemcpyHostToDevice));
    k_span_add4<<<(unsigned)n, 64>>>(D.cnt_trk, D.cnt_via, ntrk, (int64_t)D.nx * D.ny, D.nx, D.spans, n, delta);
    CK(gpuGetLastError());
    return 0;
}

int grc_upload_hist(const float* hist_trk, const float* hist_via) {
    CK(gpuMemcpy(D.hist_trk, hist_trk, D.n_hist * 4, gpuMemcpyHostToDevice));
    if (D.n_hist_via) CK(gpuMemcpy(D.hist_via, hist_via, D.n_hist_via * 4, gpuMemcpyHostToDevice));
    return 0;
}

int grc_upload_counts(const int32_t* cnt_trk, const int32_t* cnt_via) {
    CK(gpuMemcpy(D.cnt_trk, cnt_trk, D.n_trk * 4, gpuMemcpyHostToDevice));
    CK(gpuMemcpy(D.cnt_via, cnt_via, D.n_via * 4, gpuMemcpyHostToDevice));
    return 0;
}

int grc_download_counts(int32_t* cnt_trk, int32_t* cnt_via) {
    CK(gpuMemcpy(cnt_trk, D.cnt_trk, D.n_trk * 4, gpuMemcpyDeviceToHost));
    CK(gpuMemcpy(cnt_via, D.cnt_via, D.n_via * 4, gpuMemcpyDeviceToHost));
    return 0;
}

int grc_search_batch(int njobs, const Job* jobs, int64_t st_total, int64_t tile_total,
                     int64_t nsrc, const int64_t* src_idx, const int32_t* src_job, int64_t ntgt,
                     const int64_t* tgt_idx,
                     int64_t vb_total, const uint8_t* vblock, int64_t os_total, const uint8_t* osub,
                     const int64_t* init_tiles, int64_t ninit,
                     int cap, int64_t* path_out, int32_t* plen_out, float* best_out, int64_t* stats, float delta) {
    if (njobs <= 0) return 0;
    auto now = [] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t_a = now();
    if (grow(D.st, D.st_cap, (size_t)st_total) || grow(D.tgt, D.tgt_cap, (size_t)st_total) ||
        grow(D.tkey, D.tkey_cap, (size_t)tile_total) || grow(D.jobs, D.jobs_cap, (size_t)njobs) ||
        grow(D.thr, D.thr_cap, (size_t)njobs) || grow(D.jact, D.jact_cap, (size_t)njobs) ||
        grow(D.jmin, D.jmin_cap, (size_t)njobs) ||
        grow(D.best, D.best_cap, (size_t)njobs) || grow(D.plen, D.plen_cap, (size_t)njobs) ||
        grow(D.path, D.path_cap, (size_t)njobs * cap))
        return -1;
    if (vb_total > 0 && grow(D.vb, D.vb_cap, (size_t)vb_total)) return -1;
    if (os_total > 0) {
        if (grow(D.osub, D.osub_cap, (size_t)os_total)) return -1;
        CK(gpuMemcpy(D.osub, osub, os_total, gpuMemcpyHostToDevice));
    }
    CK(gpuMemcpy(D.jobs, jobs, njobs * sizeof(Job), gpuMemcpyHostToDevice));
    k_fill<<<(unsigned)((st_total + 255) / 256), 256>>>(D.st, (size_t)st_total, INF_PACK);
    CK(gpuMemset(D.tgt, 0, st_total));
    k_fill_u32<<<(unsigned)((tile_total + 255) / 256), 256>>>(D.tkey, (size_t)tile_total, KINF);
    k_init_jobs<<<(unsigned)((njobs + 63) / 64), 64>>>(njobs, D.thr, delta, D.best, D.jact, D.jmin);
    if (vb_total > 0) CK(gpuMemcpy(D.vb, vblock, vb_total, gpuMemcpyHostToDevice));
    int64_t nidx = std::max(nsrc, std::max(ntgt, ninit));
    if (grow(D.idx, D.idx_cap, (size_t)nidx + 1)) return -1;
    if (ntgt) {
        CK(gpuMemcpy(D.idx, tgt_idx, ntgt * 8, gpuMemcpyHostToDevice));
        k_set_u8<<<(unsigned)((ntgt + 255) / 256), 256>>>(D.tgt, D.idx, ntgt);
    }
    if (nsrc) {
        if (grow(D.sjob, D.sjob_cap, (size_t)nsrc)) return -1;
        CK(gpuMemcpy(D.idx, src_idx, nsrc * 8, gpuMemcpyHostToDevice));
        CK(gpuMemcpy(D.sjob, src_job, nsrc * 4, gpuMemcpyHostToDevice));
        k_init_src<<<(unsigned)((nsrc + 255) / 256), 256>>>(D.st, D.idx, D.sjob, nsrc, D.tgt, D.jobs, D.best);
    }
    if (ninit) {
        CK(gpuMemcpy(D.idx, init_tiles, ninit * 8, gpuMemcpyHostToDevice));
        k_set_key0<<<(unsigned)((ninit + 255) / 256), 256>>>(D.tkey, D.idx, ninit);
    }
    if (grow(D.act, D.act_cap, (size_t)2 * tile_total + 2)) return -1;
    double t_b = now();
    int64_t sweeps = 0, relax = 0;
    int maxtiles = 0, max_nrot = 0;
    for (int k = 0; k < njobs; ++k) {
        if (jobs[k].ns > NSMAX || jobs[k].nvt <= 0 || jobs[k].nvt > MAX_VT) return -2;
        maxtiles = std::max(maxtiles, jobs[k].tiles_x * jobs[k].tiles_y);
        int nr = jobs[k].ns;
        for (int s = 0; s < jobs[k].ns; ++s) if (jobs[k].state_layer[s] < 0) nr = s;
        max_nrot = std::max(max_nrot, nr);
    }
    const size_t shm = (size_t)std::max(1, max_nrot) * (T + 2) * (T + 2) * sizeof(u64);
    const size_t static_shm = (T + 2) * (T + 2) * sizeof(uint64_t) + 9 * sizeof(uint32_t) + 256;
    const bool use_shm = (shm + static_shm) <= query_max_shm();
    static const char* ev = getenv("GPUROUTE_GPU_STEPS");
    static const char* evf = getenv("GPUROUTE_GPU_FUSED");
    const int K = ev ? std::max(1, atoi(ev)) : 8, MAXSTEPS = 1 << 16;
    const bool fused = !(evf && evf[0] == '0');
    if (grow(D.counts, D.counts_cap, (size_t)MAXSTEPS)) return -1;
    int rgrid_lim;
    if (use_shm) {
        if (D.rgrid_max == 0 || D.rgrid_shm != shm) {
            int sms = 0, per = 0, dv = 0;
            (void)gpuGetDevice(&dv);
            (void)gpuDeviceGetAttribute(&sms, gpuDevAttrMultiProcessorCount, dv);
            (void)gpuOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_relax, T * T, shm);
            D.rgrid_max = std::max(1, sms * std::max(1, per));
            D.rgrid_shm = shm;
        }
        rgrid_lim = D.rgrid_max;
    } else {
        if (D.rgrid_gmem == 0) {
            int sms = 0, per = 0, dv = 0;
            (void)gpuGetDevice(&dv);
            (void)gpuDeviceGetAttribute(&sms, gpuDevAttrMultiProcessorCount, dv);
            (void)gpuOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_relax_gmem, T * T, 0);
            D.rgrid_gmem = std::max(1, sms * std::max(1, per));
        }
        rgrid_lim = D.rgrid_gmem;
    }
    int rgrid = (int)std::min<int64_t>(tile_total, rgrid_lim);
    int step = 0;
    bool done = false;
    while (step + K < MAXSTEPS) {
        CK(gpuMemset(D.counts + step, 0, (size_t)K * 4));
        for (int k = 0; k < K; ++k, ++step) {
            if (fused) {
                k_compact_fused<<<(unsigned)njobs, 256>>>(D.jobs, njobs, D.tkey, D.thr, D.best, D.act, D.counts + step,
                                                          D.act_cap / 2, delta);
            } else {
                dim3 cg((unsigned)std::min(64, (maxtiles + 255) / 256), (unsigned)njobs);
                k_compact<<<cg, 256>>>(D.jobs, njobs, D.tkey, D.thr, D.best, D.act, D.counts + step, D.act_cap / 2,
                                       D.jact, D.jmin);
            }
            if (use_shm) {
                k_relax<<<rgrid, T * T, shm>>>(D.jobs, D.act, D.counts + step, D.own_trk, D.cnt_trk, D.hist_trk, D.own_via,
                                               D.cnt_via, D.hist_via, D.plane, D.vb, D.st, D.tgt, D.tkey, D.best, D.nx,
                                               D.osub);
            } else {
                k_relax_gmem<<<rgrid, T * T>>>(D.jobs, D.act, D.counts + step, D.own_trk, D.cnt_trk, D.hist_trk, D.own_via,
                                               D.cnt_via, D.hist_via, D.plane, D.vb, D.st, D.tgt, D.tkey, D.best, D.nx,
                                               D.osub);
            }
            if (!fused) k_thresh<<<(njobs + 127) / 128, 128>>>(njobs, D.thr, D.jact, D.jmin, delta, D.counts + step);
        }
        CK(gpuGetLastError());
        int32_t na = 0;
        CK(gpuMemcpy(&na, D.counts + step - 1, 4, gpuMemcpyDeviceToHost));
        if (na == 0) { done = true; break; }
    }
    if (!done) return -3;
    {
        std::vector<int32_t> cnt(step);
        CK(gpuMemcpy(cnt.data(), D.counts, step * 4, gpuMemcpyDeviceToHost));
        for (int k = 0; k < step; ++k) { if (cnt[k]) ++sweeps; relax += cnt[k]; }
    }
    double t_c = now();
    k_paths<<<(njobs + 63) / 64, 64>>>(D.jobs, njobs, D.st, D.best, D.path, cap, D.plen, D.nx, D.ny);
    CK(gpuGetLastError());
    CK(gpuMemcpy(plen_out, D.plen, njobs * 4, gpuMemcpyDeviceToHost));
    if (njobs == 1) {
        if (plen_out[0] > 0) CK(gpuMemcpy(path_out, D.path, (size_t)plen_out[0] * 8, gpuMemcpyDeviceToHost));
    } else {
        bool any = false;
        for (int k = 0; k < njobs; ++k) if (plen_out[k] > 0) { any = true; break; }
        if (any) CK(gpuMemcpy(path_out, D.path, (size_t)njobs * cap * 8, gpuMemcpyDeviceToHost));
    }
    std::vector<u64> b(njobs);
    CK(gpuMemcpy(b.data(), D.best, njobs * 8, gpuMemcpyDeviceToHost));
    for (int k = 0; k < njobs; ++k) { uint32_t hi = (uint32_t)(b[k] >> 32); float f; memcpy(&f, &hi, 4); best_out[k] = f; }
    double t_d = now();
    stats[0] = sweeps; stats[1] = relax;
    stats[2] = (int64_t)(t_b - t_a); stats[3] = (int64_t)(t_c - t_b); stats[4] = (int64_t)(t_d - t_c);
    return 0;
}

int grc_search_dir_batch(int njobs, const Job* jobs, int64_t st_total, int64_t m_total, int64_t tile_total,
                         int64_t nsrc, const int64_t* src_st, const int64_t* src_m, const uint8_t* src_mask,
                         const int32_t* src_job, int64_t ntgt, const int64_t* tgt_m, const uint8_t* tgt_mask,
                         int64_t vb_total, const uint8_t* vblock, const int64_t* init_tiles, int64_t ninit,
                         int cap, int64_t* path_out, int32_t* plen_out, float* best_out, int64_t* stats, float delta,
                         float b45, float b90, float bexit, int via_head) {
    if (njobs <= 0) return 0;
    auto now = [] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t_a = now();
    int max_nrot = 0;
    for (int k = 0; k < njobs; ++k) {
        if (jobs[k].ns > NSMAX || jobs[k].nvt <= 0 || jobs[k].nvt > MAX_VT) return -2;
        int nr = jobs[k].ns;
        for (int s = 0; s < jobs[k].ns; ++s) if (jobs[k].state_layer[s] < 0) nr = s;
        max_nrot = std::max(max_nrot, nr);
    }
    if (grow(D.st, D.st_cap, (size_t)st_total) || grow(D.tgt, D.tgt_cap, (size_t)m_total) ||
        grow(D.dsm, D.dsm_cap, (size_t)m_total) || grow(D.dtm, D.dtm_cap, (size_t)m_total) ||
        grow(D.tkey, D.tkey_cap, (size_t)tile_total) || grow(D.jobs, D.jobs_cap, (size_t)njobs) ||
        grow(D.thr, D.thr_cap, (size_t)njobs) || grow(D.best, D.best_cap, (size_t)njobs) ||
        grow(D.plen, D.plen_cap, (size_t)njobs) || grow(D.path, D.path_cap, (size_t)njobs * cap) ||
        grow(D.u8a, D.u8a_cap, (size_t)std::max(nsrc, ntgt) + 1) || grow(D.idx2, D.idx2_cap, (size_t)std::max(nsrc, ntgt) + 1))
        return -1;
    if (vb_total > 0) {
        if (grow(D.vb, D.vb_cap, (size_t)vb_total)) return -1;
        CK(gpuMemcpy(D.vb, vblock, vb_total, gpuMemcpyHostToDevice));
    }
    CK(gpuMemcpy(D.jobs, jobs, njobs * sizeof(Job), gpuMemcpyHostToDevice));
    k_fill<<<(unsigned)((st_total + 255) / 256), 256>>>(D.st, (size_t)st_total, INF_PACK);
    CK(gpuMemset(D.tgt, 0, m_total));
    CK(gpuMemset(D.dsm, 0xff, m_total));
    CK(gpuMemset(D.dtm, 0xff, m_total));
    k_fill_u32<<<(unsigned)((tile_total + 255) / 256), 256>>>(D.tkey, (size_t)tile_total, KINF);
    k_init_jobs<<<(unsigned)((njobs + 63) / 64), 64>>>(njobs, D.thr, delta, D.best, nullptr, nullptr);
    int64_t nidx = std::max(nsrc, std::max(ntgt, ninit));
    if (grow(D.idx, D.idx_cap, (size_t)nidx + 1)) return -1;
    if (ntgt) {
        CK(gpuMemcpy(D.idx, tgt_m, ntgt * 8, gpuMemcpyHostToDevice));
        k_set_vals<<<(unsigned)((ntgt + 255) / 256), 256>>>(D.tgt, D.idx, nullptr, ntgt);
        CK(gpuMemcpy(D.u8a, tgt_mask, ntgt, gpuMemcpyHostToDevice));
        k_set_vals<<<(unsigned)((ntgt + 255) / 256), 256>>>(D.dtm, D.idx, D.u8a, ntgt);
    }
    if (nsrc) {
        if (grow(D.sjob, D.sjob_cap, (size_t)nsrc)) return -1;
        CK(gpuMemcpy(D.idx, src_m, nsrc * 8, gpuMemcpyHostToDevice));
        CK(gpuMemcpy(D.u8a, src_mask, nsrc, gpuMemcpyHostToDevice));
        k_set_vals<<<(unsigned)((nsrc + 255) / 256), 256>>>(D.dsm, D.idx, D.u8a, nsrc);
        CK(gpuMemcpy(D.idx2, src_st, nsrc * 8, gpuMemcpyHostToDevice));
        CK(gpuMemcpy(D.sjob, src_job, nsrc * 4, gpuMemcpyHostToDevice));
        k_init_src_dir<<<(unsigned)((nsrc + 255) / 256), 256>>>(D.st, D.idx2, D.idx, D.sjob, nsrc, D.tgt, D.jobs, D.best);
    }
    if (ninit) {
        CK(gpuMemcpy(D.idx, init_tiles, ninit * 8, gpuMemcpyHostToDevice));
        k_set_key0<<<(unsigned)((ninit + 255) / 256), 256>>>(D.tkey, D.idx, ninit);
    }
    if (grow(D.act, D.act_cap, (size_t)2 * tile_total + 2)) return -1;
    double t_b = now();
    static const char* ev = getenv("GPUROUTE_GPU_STEPS");
    const int K = ev ? std::max(1, atoi(ev)) : 8, MAXSTEPS = 1 << 18;
    if (grow(D.counts, D.counts_cap, (size_t)MAXSTEPS)) return -1;
    const size_t shm = (size_t)std::max(1, max_nrot) * NDIR * (TD + 2) * (TD + 2) * sizeof(u64);
    const size_t static_dir_shm = (size_t)(NROT_DIR_SHM + 1) * (TD + 2) * (TD + 2) + 9 * sizeof(uint32_t) + 256;
    const bool use_shm = (max_nrot <= NROT_DIR_SHM) && ((shm + static_dir_shm) <= query_max_shm());
    int rgrid_lim;
    if (use_shm) {
        if (D.rgrid_dir == 0 || D.rgrid_dir_shm != shm) {
            int sms = 0, per = 0, dv = 0;
            (void)gpuGetDevice(&dv);
            (void)gpuDeviceGetAttribute(&sms, gpuDevAttrMultiProcessorCount, dv);
            (void)gpuOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_relax_dir, TD * TD, shm);
            D.rgrid_dir = std::max(1, sms * std::max(1, per));
            D.rgrid_dir_shm = shm;
        }
        rgrid_lim = D.rgrid_dir;
    } else {
        if (D.rgrid_dir_gmem == 0) {
            int sms = 0, per = 0, dv = 0;
            (void)gpuGetDevice(&dv);
            (void)gpuDeviceGetAttribute(&sms, gpuDevAttrMultiProcessorCount, dv);
            (void)gpuOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_relax_dir_gmem, TD * TD, 0);
            D.rgrid_dir_gmem = std::max(1, sms * std::max(1, per));
        }
        rgrid_lim = D.rgrid_dir_gmem;
    }
    int rgrid = (int)std::min<int64_t>(tile_total, rgrid_lim);
    int step = 0;
    int64_t sweeps = 0, relax = 0;
    bool done = false;
    while (step + K < MAXSTEPS) {
        CK(gpuMemset(D.counts + step, 0, (size_t)K * 4));
        for (int k = 0; k < K; ++k, ++step) {
            k_compact_fused<<<(unsigned)njobs, 256>>>(D.jobs, njobs, D.tkey, D.thr, D.best, D.act, D.counts + step,
                                                      D.act_cap / 2, delta);
            if (use_shm) {
                k_relax_dir<<<rgrid, TD * TD, shm>>>(D.jobs, D.act, D.counts + step, D.own_trk, D.cnt_trk, D.hist_trk,
                                                     D.own_via, D.cnt_via, D.plane, D.vb, D.st, D.tgt, D.dsm, D.dtm,
                                                     D.tkey, D.best, D.nx, b45, b90, bexit, via_head);
            } else {
                k_relax_dir_gmem<<<rgrid, TD * TD>>>(D.jobs, D.act, D.counts + step, D.own_trk, D.cnt_trk, D.hist_trk,
                                                     D.own_via, D.cnt_via, D.plane, D.vb, D.st, D.tgt, D.dsm, D.dtm,
                                                     D.tkey, D.best, D.nx, b45, b90, bexit, via_head);
            }
        }
        CK(gpuGetLastError());
        int32_t na = 0;
        CK(gpuMemcpy(&na, D.counts + step - 1, 4, gpuMemcpyDeviceToHost));
        if (na == 0) { done = true; break; }
    }
    if (!done) return -3;
    {
        std::vector<int32_t> cnt(step);
        CK(gpuMemcpy(cnt.data(), D.counts, step * 4, gpuMemcpyDeviceToHost));
        for (int k = 0; k < step; ++k) { if (cnt[k]) ++sweeps; relax += cnt[k]; }
    }
    double t_c = now();
    k_paths_dir<<<(njobs + 63) / 64, 64>>>(D.jobs, njobs, D.st, D.best, D.path, cap, D.plen, D.nx, D.ny);
    CK(gpuGetLastError());
    CK(gpuMemcpy(plen_out, D.plen, njobs * 4, gpuMemcpyDeviceToHost));
    if (njobs == 1) {
        if (plen_out[0] > 0) CK(gpuMemcpy(path_out, D.path, (size_t)plen_out[0] * 8, gpuMemcpyDeviceToHost));
    } else {
        bool any = false;
        for (int k = 0; k < njobs; ++k) if (plen_out[k] > 0) { any = true; break; }
        if (any) CK(gpuMemcpy(path_out, D.path, (size_t)njobs * cap * 8, gpuMemcpyDeviceToHost));
    }
    std::vector<u64> b(njobs);
    CK(gpuMemcpy(b.data(), D.best, njobs * 8, gpuMemcpyDeviceToHost));
    for (int k = 0; k < njobs; ++k) { uint32_t hi = (uint32_t)(b[k] >> 32); float f; memcpy(&f, &hi, 4); best_out[k] = f; }
    double t_d = now();
    stats[0] = sweeps; stats[1] = relax;
    stats[2] = (int64_t)(t_b - t_a); stats[3] = (int64_t)(t_c - t_b); stats[4] = (int64_t)(t_d - t_c);
    return 0;
}

}  // extern "C"
