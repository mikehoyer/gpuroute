// gpuroute GPU core (C ABI via ctypes), one source for CUDA (nvcc) and HIP/ROCm (hipcc) through gpu_runtime.h.
// Same cost model as cpu_core.cpp (see the header comment there).
//
// Batched shortest-path search: every job (one connection search in its ROI) owns a packed state array
// st[s][y][x] = (float_bits(dist) << 32) | parent, parent = local state index of the predecessor (0xffffffff =
// source / none). Distances only decrease. The ROI is cut into TxT tiles; one block relaxes one active tile of one job
// to local convergence in shared memory (pull updates from the 8 neighbours of the same state layer and from the
// other state layers of the same cell), writes changed cells back and activates the neighbour tiles whose halo it
// changed. The host repeats sweeps over the active tile list until it is empty. A cell is only updated to a value
// below the job's best target found so far (Dijkstra-like pruning), so the search stops near the target radius.
// No network, no file I/O.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>
#include <cstdlib>
#include "gpu_runtime.h"

#define NSMAX 8
#define T 16

#define CK(x) do { gpuError_t e = (x); if (e != gpuSuccess) { \
    fprintf(stderr, GPU_BACKEND_NAME " %s at %s:%d\n", gpuGetErrorString(e), __FILE__, __LINE__); return -100; } } while (0)

typedef unsigned long long u64;

struct Job {                       // must match gpuroute/gpu.py
    int32_t i0, j0, w, h;          // ROI on the board grid
    int32_t net, ns, tiles_x, tiles_y;
    int64_t own_off[NSMAX];        // element offsets into own_trk / cnt_trk (-1 = plane state)
    int64_t cnt_off[NSMAX];
    int64_t hist_off[NSMAX];       // into hist_trk
    int32_t state_layer[NSMAX];
    float factor[NSMAX];
    float dirf[NSMAX][3];          // per-state direction factor: along x, along y, diagonal (>= 1)
    int64_t own_via_off, cnt_via_off;
    int64_t plane_off;             // into plane_site, -1 = none
    int64_t vblock_off;            // into the per-batch via-block pool (w*h bytes), -1 = none
    int64_t st_off;                // into the state pool (ns*w*h u64)
    int64_t tgt_off;               // into the target-flag pool (ns*w*h bytes)
    int64_t tile_off;              // into the tile flag pools (tiles_x*tiles_y bytes)
    float pres, via_cost, wchange, g;
    int32_t tbox[4];               // targets' bounding box on the board grid (A* bound); tbox[0] > tbox[2] = none
    int64_t osub_off;              // into the own-stamp pool (ns*w*h bytes, slot ns-1 = via map), -1 = none
};

struct Dev {
    int nx = 0, ny = 0;
    int32_t *own_trk = nullptr, *cnt_trk = nullptr, *own_via = nullptr, *cnt_via = nullptr;
    float *hist_trk = nullptr, *hist_via = nullptr;
    uint8_t *plane = nullptr;
    size_t n_trk = 0, n_via = 0, n_hist = 0, n_plane = 0;
    // batch pools (grown on demand)
    u64 *st = nullptr; size_t st_cap = 0;
    uint8_t *tgt = nullptr; size_t tgt_cap = 0;
    uint8_t *vb = nullptr; size_t vb_cap = 0;
    uint32_t *tkey = nullptr; size_t tkey_cap = 0;
    float *thr = nullptr; size_t thr_cap = 0;
    int32_t *jact = nullptr; size_t jact_cap = 0;
    uint32_t *jmin = nullptr; size_t jmin_cap = 0;
    int32_t *act = nullptr; size_t act_cap = 0;     // active list: (job, tile) pairs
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
    uint8_t *osub = nullptr; size_t osub_cap = 0;
    float *fbuf = nullptr; size_t fbuf_cap = 0;
    uint8_t *dsm = nullptr; size_t dsm_cap = 0;     // direction-aware search: first-move / arrival masks
    uint8_t *dtm = nullptr; size_t dtm_cap = 0;
    uint8_t *u8a = nullptr; size_t u8a_cap = 0;
    int64_t *idx2 = nullptr; size_t idx2_cap = 0;
    int rgrid_dir = 0;
};
static Dev D;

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

__global__ void k_fill(u64* p, size_t n, u64 v) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}

__global__ void k_scatter_add(int32_t* a, const int64_t* idx, int64_t n, int32_t d) {
    int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (k < n) a[idx[k]] += d;        // indices are unique per call
}

// one block per span: a[off + j*nx + i] += d for i in [i0, i1]
__global__ void k_span_add(int32_t* a, int64_t off, int nx, const int32_t* sp, int64_t n, int32_t d) {
    int64_t k = blockIdx.x;
    if (k >= n) return;
    int64_t row = off + (int64_t)sp[3 * k] * nx;
    for (int i = sp[3 * k + 1] + threadIdx.x; i <= sp[3 * k + 2]; i += blockDim.x) a[row + i] += d;
}

// one block per span (map, j, i0, i1) from gr_stamp: map < ntrk -> cnt_trk plane map, else cnt_via plane map - ntrk
__global__ void k_span_add4(int32_t* trk, int32_t* via, int ntrk, int64_t N, int nx, const int32_t* sp, int64_t n,
                            int32_t d) {
    int64_t k = blockIdx.x;
    if (k >= n) return;
    const int32_t* q = sp + 4 * k;
    int32_t* row = (q[0] < ntrk ? trk + (int64_t)q[0] * N : via + (int64_t)(q[0] - ntrk) * N) + (int64_t)q[1] * nx;
    for (int i = q[2] + threadIdx.x; i <= q[3]; i += blockDim.x) row[i] += d;
}

// sources: st[idx] = (0, none); a source that is also a target ends its job at cost 0 (targets are set first)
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

// Delta-stepping over tiles: tkey[tile] = min key (d + h, float bits) of pending work, INF = none.
// A step takes every pending tile whose key is below its job's threshold; tiles that cannot beat the job's best
// target are dropped (consistent heuristic: nothing they produce could). Jobs with pending work but nothing below
// the threshold get thr = min pending key + delta in k_thresh.
#define KINF 0x7f800000u
// A* pruning keeps every state within a relative 1e-4 of the best target found so far. Along an optimal path d + h is
// mathematically <= the target cost but its float value can exceed it by rounding; with a tolerance-free test such
// states were dropped or kept depending on which of two equal-cost paths reached a target first, and equal-cost
// ties came out differently from run to run. With the band every state an optimal path can use is always explored,
// so ties resolve by the packed (dist, parent) minimum of a unique fixpoint: identical paths on every run.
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

// Fused compaction + threshold step, one block per job: take the tiles below the job's threshold; if there are none
// but work is pending, raise the threshold to (min pending key + delta) and take again in the same launch (the
// separate k_compact / k_thresh pair spent a whole step on the raise).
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
    if (k < n) tkey[idx[k]] = 0;           // key 0: taken in the first step
}

__device__ __forceinline__ bool legal(int32_t o, int net) { return o == -1 || o == net; }

__device__ void relax_tile(int jb, int tile, const Job* __restrict__ jobs,
        const int32_t* __restrict__ own_trk, const int32_t* __restrict__ cnt_trk,
        const float* __restrict__ hist_trk, const int32_t* __restrict__ own_via, const int32_t* __restrict__ cnt_via,
        const float* __restrict__ hist_via, const uint8_t* __restrict__ plane, const uint8_t* __restrict__ vb,
        u64* st, const uint8_t* __restrict__ tgt, uint32_t* tkey, u64* best, int nx,
        const uint8_t* __restrict__ osub) {
    __shared__ u64 S[NSMAX][T + 2][T + 2];
    __shared__ float C[NSMAX][T][T];       // entry cost multiplier per cell (inf = illegal)
    __shared__ float V[T][T];              // via cost at the cell (inf = no via)
    __shared__ uint8_t PL[T][T];
    __shared__ uint32_t edge[9];             // min key of changed cells seen by each neighbour tile
    const Job& J = jobs[jb];
    const int ns = J.ns, w = J.w, h = J.h;
    const int tx0 = (tile % J.tiles_x) * T, ty0 = (tile / J.tiles_x) * T;
    const int lx = threadIdx.x % T, ly = threadIdx.x / T;
    const int x = tx0 + lx, y = ty0 + ly;
    const bool in = x < w && y < h;
    const int64_t plane_sz = (int64_t)w * h;
    u64* jst = st + J.st_off;
    const float bestd = pdist(best[jb]);
    if (threadIdx.x < 9) edge[threadIdx.x] = KINF;
    // load halo + interior
    for (int k = threadIdx.x; k < (T + 2) * (T + 2); k += T * T) {
        int hx = k % (T + 2), hy = k / (T + 2);
        int gx = tx0 + hx - 1, gy = ty0 + hy - 1;
        bool ok = gx >= 0 && gx < w && gy >= 0 && gy < h;
        for (int s = 0; s < ns; ++s)
            S[s][hy][hx] = ok ? jst[s * plane_sz + (int64_t)gy * w + gx] : INF_PACK;
    }
    int64_t bidx = 0;
    if (in) {
        bidx = (int64_t)(J.j0 + y) * nx + (J.i0 + x);
        for (int s = 0; s < ns; ++s) {
            float c = INFINITY;
            if (J.own_off[s] >= 0 && legal(own_trk[J.own_off[s] + bidx], J.net)) {
                int cn = cnt_trk[J.cnt_off[s] + bidx] - (J.osub_off >= 0 ? osub[J.osub_off + s * plane_sz + (int64_t)y * w + x] : 0);
                c = J.factor[s] * (1.f + hist_trk[J.hist_off[s] + bidx]) * (1.f + J.pres * (float)cn);
            }
            C[s][ly][lx] = c;
        }
        const uint8_t vbb = J.vblock_off >= 0 ? vb[J.vblock_off + (int64_t)y * w + x] : 0;   // 0 / 1 no via / >= 2 surcharge
        bool vok = legal(own_via[J.own_via_off + bidx], J.net) && vbb != 1;
        int cv = cnt_via[J.cnt_via_off + bidx] -
                 (J.osub_off >= 0 ? osub[J.osub_off + (ns - 1) * plane_sz + (int64_t)y * w + x] : 0);
        V[ly][lx] = vok ? J.via_cost * (1.f + hist_via[bidx]) * (1.f + J.pres * (float)cv) + (vbb >= 2 ? 0.5f * (float)(vbb - 1) : 0.f)
                        : INFINITY;
        PL[ly][lx] = (J.plane_off >= 0) ? plane[J.plane_off + bidx] : 0;
    } else {
        for (int s = 0; s < ns; ++s) C[s][ly][lx] = INFINITY;
        V[ly][lx] = INFINITY;
        PL[ly][lx] = 0;
    }
    __syncthreads();
    const int di[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const float g = J.g, gd = J.g * 1.41421356f;
    const int dcls[8] = {0, 0, 1, 1, 2, 2, 2, 2};
    float hcell = 0.f;                     // A* bound: no update can lead to a target cheaper than d + h
    if (J.tbox[0] <= J.tbox[2]) {
        int bi = J.i0 + x, bj = J.j0 + y;
        int dx = max(0, max(J.tbox[0] - bi, bi - J.tbox[2])), dy = max(0, max(J.tbox[1] - bj, bj - J.tbox[3]));
        // same bound as cpu_core.cpp astar_coef / astar_h
        float mx_ = INFINITY, my_ = INFINITY, md_ = INFINITY;
        for (int s = 0; s < ns; ++s) {
            if (J.state_layer[s] < 0) continue;
            mx_ = fminf(mx_, J.factor[s] * J.dirf[s][0]);
            my_ = fminf(my_, J.factor[s] * J.dirf[s][1]);
            md_ = fminf(md_, J.factor[s] * J.dirf[s][2]);
        }
        const float hx = g * mx_, hy = g * my_, hd = fminf(g * 1.41421356f * md_, hx + hy);
        int mn = min(dx, dy);
        hcell = (float)mn * hd + (float)(dx - mn) * hx + (float)(dy - mn) * hy;
    }
    bool mine_changed[NSMAX];
    for (int s = 0; s < ns; ++s) mine_changed[s] = false;
    bool capped = true;
    for (int it = 0; it < 4 * T * NSMAX; ++it) {
        bool ch = false;
        if (in) {
            for (int s = 0; s < ns; ++s) {
                u64 cur = S[s][ly + 1][lx + 1];
                u64 bestv = cur;
                const bool sp = J.state_layer[s] < 0;
                if (!sp) {
                    float c = C[s][ly][lx];
                    if (c < INFINITY) {
                        for (int k = 0; k < 8; ++k) {
                            u64 nv = S[s][ly + 1 + dj[k]][lx + 1 + di[k]];
                            float nd = pdist(nv);
                            if (nd == INFINITY) continue;
                            float d = nd + (k < 4 ? g : gd) * J.dirf[s][dcls[k]] * c;
                            int nxl = x + di[k], nyl = y + dj[k];
                            uint32_t par = (uint32_t)(s * plane_sz + (int64_t)nyl * w + nxl);
                            u64 cand = pack(d, par);
                            if (cand < bestv) bestv = cand;
                        }
                    }
                }
                // transitions from other state layers at this cell
                for (int t = 0; t < ns; ++t) {
                    if (t == s) continue;
                    const bool tp = J.state_layer[t] < 0;
                    if (tp) continue;                               // the plane is terminal
                    u64 tv = S[t][ly + 1][lx + 1];
                    float td = pdist(tv);
                    if (td == INFINITY) continue;
                    float c;
                    if (sp) {
                        const uint8_t pl = PL[ly][lx];
                        if ((pl >> (1 + J.state_layer[t])) & 1) c = J.wchange;   // pour on that layer: no via
                        else if (pl & 1) c = V[ly][lx];                        // inner plane through a via
                        else continue;
                    }
                    else if (C[s][ly][lx] == INFINITY) continue;
                    else if (J.state_layer[t] == J.state_layer[s]) c = J.wchange;
                    else c = V[ly][lx];
                    if (c == INFINITY) continue;
                    u64 cand = pack(td + c, (uint32_t)(t * plane_sz + (int64_t)y * w + x));
                    if (cand < bestv) bestv = cand;
                }
                if (bestv < cur && pdist(bestv) + hcell <= bestd * PRUNE_TOL) {
                    S[s][ly + 1][lx + 1] = bestv;
                    mine_changed[s] = true;
                    ch = true;
                }
            }
        }
        if (!__syncthreads_or(ch)) { capped = false; break; }
    }
    if (capped && threadIdx.x == 0) atomicMin(&tkey[J.tile_off + tile], 0u);   // not converged: run again
    // write back, record targets, flag edges
    if (in) {
        bool any = false;
        float kmin = INFINITY;
        for (int s = 0; s < ns; ++s) {
            if (!mine_changed[s]) continue;
            any = true;
            u64 v = S[s][ly + 1][lx + 1];
            kmin = fminf(kmin, pdist(v) + hcell);
            int64_t l = s * plane_sz + (int64_t)y * w + x;
            jst[l] = v;
            bool is_t = tgt[J.tgt_off + l] || (J.state_layer[s] < 0 && J.plane_off >= 0);
            if (is_t) atomicMin(&best[jb], (v & 0xffffffff00000000ULL) | (uint32_t)l);
        }
        if (any) {
            int ex = lx == 0 ? 0 : (lx == T - 1 ? 2 : 1), ey = ly == 0 ? 0 : (ly == T - 1 ? 2 : 1);
            if (ex != 1 || ey != 1) {
                // a boundary cell changed: neighbours that see it in their halo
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
        const float* __restrict__ hist_via, const uint8_t* __restrict__ plane, const uint8_t* __restrict__ vb,
        u64* st, const uint8_t* __restrict__ tgt, uint32_t* tkey, u64* best, int nx,
        const uint8_t* __restrict__ osub) {
    const int na = *nact;
    for (int k = blockIdx.x; k < na; k += gridDim.x) {
        relax_tile(act[2 * k], act[2 * k + 1], jobs, own_trk, cnt_trk, hist_trk, own_via, cnt_via, hist_via, plane,
                   vb, st, tgt, tkey, best, nx, osub);
        __syncthreads();
    }
}

// walk parents from the best target (one thread per job); path in board-global state indices, target first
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
// Direction-aware search (polish pass): GPU twin of cpu_core.cpp gr_search_dir (same states, costs and targets; see
// the header comment there). State (s, cell, heading d), d = 0..7 the direction of the step that entered the cell,
// 8 = free (a source, after a via, at the plane); per job st[(s * w * h + cell) * 9 + d] = (dist, parent) packed as
// in the negotiation search. Per (s, cell) byte pools: tg (bit 0 = target), sm (allowed first moves out of a free
// state), tm (arrival headings that count at a target). Hard occupancy: a cell is legal iff own in {-1, net} and
// cnt == 0. Tiles are TD x TD (8 x 8: ns * 9 heading states per cell in shared memory); scheduling, pruning and the
// A* bound are those of the negotiation search.
#define TD 8
#define NDIR 9
#define NSDIR 5          // state layers supported here (2 routable layers x 2 widths + plane); else the CPU search

__constant__ int c_di[8] = {1, -1, 0, 0, 1, 1, -1, -1};
__constant__ int c_dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
__constant__ int c_ang[8] = {0, 4, 2, 6, 1, 7, 3, 5};      // heading in units of 45 degrees
__constant__ int c_kof[8] = {0, 4, 2, 6, 1, 7, 3, 5};      // inverse: angle -> k (the table is an involution)

__device__ void relax_tile_dir(int jb, int tile, const Job* __restrict__ jobs,
        const int32_t* __restrict__ own_trk, const int32_t* __restrict__ cnt_trk, const float* __restrict__ hist_trk,
        const int32_t* __restrict__ own_via, const int32_t* __restrict__ cnt_via, const uint8_t* __restrict__ plane,
        const uint8_t* __restrict__ vb, u64* st, const uint8_t* __restrict__ tg, const uint8_t* __restrict__ sm,
        const uint8_t* __restrict__ tm, uint32_t* tkey, u64* best, int nx, float b45, float b90, float bexit,
        int via_head) {
    extern __shared__ u64 SD[];                    // [ns * 9][TD + 2][TD + 2]
    __shared__ float C[NSDIR][TD][TD];
    __shared__ float V[TD][TD];
    __shared__ uint8_t PL[TD][TD], TG[NSDIR][TD][TD], TM[NSDIR][TD][TD], SM[NSDIR][TD + 2][TD + 2];
    __shared__ uint32_t edge[9];
    const int HH = TD + 2;
    const Job& J = jobs[jb];
    const int ns = J.ns, w = J.w, h = J.h;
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
        int64_t cell = (int64_t)gy * w + gx;
        for (int s = 0; s < ns; ++s) {
            SM[s][hy][hx] = ok ? jsm[s * psz + cell] : 0;
            for (int d = 0; d < NDIR; ++d)
                SDX(s * NDIR + d, hy, hx) = ok ? jst[(s * psz + cell) * NDIR + d] : INF_PACK;
        }
    }
    const int64_t cell = (int64_t)y * w + x;
    if (in) {
        const int64_t bidx = (int64_t)(J.j0 + y) * nx + (J.i0 + x);
        for (int s = 0; s < ns; ++s) {
            float c = INFINITY;
            if (J.own_off[s] >= 0 && legal(own_trk[J.own_off[s] + bidx], J.net)) {
                const int cn = cnt_trk[J.cnt_off[s] + bidx];
                if (cn <= 0) c = J.factor[s] * (1.f + hist_trk[J.hist_off[s] + bidx]);
                else if (J.pres > 0) c = J.factor[s] * (1.f + hist_trk[J.hist_off[s] + bidx]) * (1.f + J.pres * (float)cn);
            }
            C[s][ly][lx] = c;
            TG[s][ly][lx] = jtg[s * psz + cell];
            TM[s][ly][lx] = jtm[s * psz + cell];
        }
        const int cvn = cnt_via[J.cnt_via_off + bidx];
        // via_block byte: 0 free, 1 no via, b >= 2 via at + (b - 1) * 0.5 mm (cpu_core.cpp via_surcharge)
        const uint8_t vbb = J.vblock_off >= 0 ? vb[J.vblock_off + cell] : 0;
        bool vok = legal(own_via[J.own_via_off + bidx], J.net) && (cvn <= 0 || J.pres > 0) && vbb != 1;
        V[ly][lx] = vok ? J.via_cost * (cvn > 0 ? 1.f + J.pres * (float)cvn : 1.f) + (vbb >= 2 ? 0.5f * (float)(vbb - 1) : 0.f)
                        : INFINITY;
        PL[ly][lx] = (J.plane_off >= 0) ? plane[J.plane_off + bidx] : 0;
    } else {
        for (int s = 0; s < ns; ++s) { C[s][ly][lx] = INFINITY; TG[s][ly][lx] = 0; TM[s][ly][lx] = 0; }
        V[ly][lx] = INFINITY;
        PL[ly][lx] = 0;
    }
    __syncthreads();
    const float g = J.g, gd = J.g * 1.41421356f;
    const int dcls[8] = {0, 0, 1, 1, 2, 2, 2, 2};
    float hcell = 0.f;
    if (J.tbox[0] <= J.tbox[2]) {
        int bi = J.i0 + x, bj = J.j0 + y;
        int dx = max(0, max(J.tbox[0] - bi, bi - J.tbox[2])), dy = max(0, max(J.tbox[1] - bj, bj - J.tbox[3]));
        float mx_ = INFINITY, my_ = INFINITY, md_ = INFINITY;
        for (int s = 0; s < ns; ++s) {
            if (J.state_layer[s] < 0) continue;
            mx_ = fminf(mx_, J.factor[s] * J.dirf[s][0]);
            my_ = fminf(my_, J.factor[s] * J.dirf[s][1]);
            md_ = fminf(md_, J.factor[s] * J.dirf[s][2]);
        }
        const float hx = g * mx_, hy = g * my_, hd = fminf(g * 1.41421356f * md_, hx + hy);
        int mn = min(dx, dy);
        hcell = (float)mn * hd + (float)(dx - mn) * hx + (float)(dy - mn) * hy;
    }
    const float bendc[5] = {b90, b45, 0.f, b45, b90};
    unsigned long long changed = 0ULL;
    bool capped = true;
    for (int it = 0; it < 64 * TD; ++it) {
        bool ch = false;
        if (in) {
            for (int s = 0; s < ns; ++s) {
                const bool sp = J.state_layer[s] < 0;
                if (sp) {
                    if (J.plane_off < 0) continue;
                    // into the plane (terminal): a pour on that layer (no via) or an inner plane through a via
                    u64 cur = SDX(s * NDIR + 8, ly + 1, lx + 1), bv = cur;
                    const uint8_t pl = PL[ly][lx];
                    for (int t = 0; t < ns; ++t) {
                        if (J.state_layer[t] < 0) continue;
                        float c = ((pl >> (1 + J.state_layer[t])) & 1) ? J.wchange : ((pl & 1) ? V[ly][lx] : INFINITY);
                        if (c == INFINITY) continue;
                        for (int d = 0; d < NDIR; ++d) {
                            u64 v = SDX(t * NDIR + d, ly + 1, lx + 1);
                            float vd = pdist(v);
                            if (vd == INFINITY) continue;
                            u64 cand = pack(vd + c, (uint32_t)((t * psz + cell) * NDIR + d));
                            if (cand < bv) bv = cand;
                        }
                    }
                    if (bv < cur && pdist(bv) + hcell <= bestd * PRUNE_TOL) {
                        SDX(s * NDIR + 8, ly + 1, lx + 1) = bv; changed |= 1ULL << (s * NDIR + 8); ch = true;
                    }
                    continue;
                }
                const float c = C[s][ly][lx];
                if (c == INFINITY) continue;
                const float bt = (TG[s][ly][lx] & 1) ? bexit : 0.f;
                // lateral steps k into this cell: from the neighbour behind, any heading within 90 degrees, or free
                for (int k = 0; k < 8; ++k) {
                    const int nxl = lx + 1 - c_di[k], nyl = ly + 1 - c_dj[k];
                    const int gnx = x - c_di[k], gny = y - c_dj[k];
                    const float lc = (k < 4 ? g : gd) * J.dirf[s][dcls[k]] * c;
                    const float ex = k >= 4 ? bt : 0.f;
                    u64 cur = SDX(s * NDIR + k, ly + 1, lx + 1), bv = cur;
                    const int64_t nl = s * psz + (int64_t)gny * w + gnx;
                    for (int q = 0; q < 5; ++q) {
                        const int d = c_kof[(c_ang[k] + q - 2 + 8) & 7];
                        u64 v = SDX(s * NDIR + d, nyl, nxl);
                        float vd = pdist(v);
                        if (vd == INFINITY) continue;
                        u64 cand = pack(vd + (lc + bendc[q] + ex), (uint32_t)(nl * NDIR + d));
                        if (cand < bv) bv = cand;
                    }
                    if ((SM[s][nyl][nxl] >> k) & 1) {
                        u64 v = SDX(s * NDIR + 8, nyl, nxl);
                        float vd = pdist(v);
                        if (vd != INFINITY) {
                            u64 cand = pack(vd + (lc + (k >= 4 ? bexit : 0.f) + ex), (uint32_t)(nl * NDIR + 8));
                            if (cand < bv) bv = cand;
                        }
                    }
                    if (bv < cur && pdist(bv) + hcell <= bestd * PRUNE_TOL) {
                        SDX(s * NDIR + k, ly + 1, lx + 1) = bv; changed |= 1ULL << (s * NDIR + k); ch = true;
                    }
                }
                // transitions at this cell: width change keeps the heading, a via frees it
                for (int d = 0; d < NDIR; ++d) {
                    u64 cur = SDX(s * NDIR + d, ly + 1, lx + 1), bv = cur;
                    for (int t = 0; t < ns; ++t) {
                        if (t == s || J.state_layer[t] < 0) continue;
                        if (J.state_layer[t] == J.state_layer[s]) {
                            u64 v = SDX(t * NDIR + d, ly + 1, lx + 1);
                            float vd = pdist(v);
                            if (vd == INFINITY) continue;
                            u64 cand = pack(vd + J.wchange, (uint32_t)((t * psz + cell) * NDIR + d));
                            if (cand < bv) bv = cand;
                        } else if (V[ly][lx] != INFINITY && (via_head ? true : d == 8)) {
                            // via: free heading after it (any arriving heading e), or with via_head the arriving
                            // heading carries through (state d <- d; the free state only from free states)
                            const int e0 = via_head ? (d == 8 ? 8 : d) : 0, e1 = via_head ? e0 : NDIR - 1;
                            for (int e = e0; e <= e1; ++e) {
                                u64 v = SDX(t * NDIR + e, ly + 1, lx + 1);
                                float vd = pdist(v);
                                if (vd == INFINITY) continue;
                                u64 cand = pack(vd + V[ly][lx], (uint32_t)((t * psz + cell) * NDIR + e));
                                if (cand < bv) bv = cand;
                            }
                        }
                    }
                    if (bv < cur && pdist(bv) + hcell <= bestd * PRUNE_TOL) {
                        SDX(s * NDIR + d, ly + 1, lx + 1) = bv; changed |= 1ULL << (s * NDIR + d); ch = true;
                    }
                }
            }
        }
        if (!__syncthreads_or(ch)) { capped = false; break; }
    }
    if (capped && threadIdx.x == 0) atomicMin(&tkey[J.tile_off + tile], 0u);
    if (in && changed) {
        float kmin = INFINITY;
        for (int sd = 0; sd < ns * NDIR; ++sd) {
            if (!((changed >> sd) & 1)) continue;
            const int s = sd / NDIR, d = sd % NDIR;
            u64 v = SDX(sd, ly + 1, lx + 1);
            kmin = fminf(kmin, pdist(v) + hcell);
            const int64_t L = (s * psz + cell) * NDIR + d;
            jst[L] = v;
            bool is_t = (J.state_layer[s] < 0) ? (J.plane_off >= 0)
                                                 : ((TG[s][ly][lx] & 1) && (d == 8 || ((TM[s][ly][lx] >> d) & 1)));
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
#undef SDX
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
        const uint8_t* __restrict__ plane, const uint8_t* __restrict__ vb, u64* st, const uint8_t* __restrict__ tg,
        const uint8_t* __restrict__ sm, const uint8_t* __restrict__ tm, uint32_t* tkey, u64* best, int nx,
        float b45, float b90, float bexit, int via_head) {
    const int na = *nact;
    for (int k = blockIdx.x; k < na; k += gridDim.x) {
        relax_tile_dir(act[2 * k], act[2 * k + 1], jobs, own_trk, cnt_trk, hist_trk, own_via, cnt_via, plane, vb, st,
                       tg, sm, tm, tkey, best, nx, b45, b90, bexit, via_head);
        __syncthreads();
    }
}

// sources: free-heading states st[idx] = (0, none); src_m: their (s, cell) mask-pool index; a source on a target
// cell ends its job at cost 0 (heading 8 always counts)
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

extern "C" {

int grc_version() { return 1; }

const char* grc_backend() { return GPU_BACKEND_NAME; }

int grc_device_count() {
    int n = 0;
    if (gpuGetDeviceCount(&n) != gpuSuccess) return 0;
    return n;
}

// select the device (index among the visible ones) before grc_init
int grc_set_device(int dev) {
    CK(gpuSetDevice(dev));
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
             size_t n_hist, const uint8_t* plane, size_t n_plane) {
    D.nx = nx; D.ny = ny; D.n_trk = n_trk; D.n_via = n_via; D.n_hist = n_hist; D.n_plane = n_plane;
    CK(gpuMalloc(&D.own_trk, n_trk * 4)); CK(gpuMalloc(&D.cnt_trk, n_trk * 4));
    CK(gpuMalloc(&D.own_via, n_via * 4)); CK(gpuMalloc(&D.cnt_via, n_via * 4));
    CK(gpuMalloc(&D.hist_trk, n_hist * 4)); CK(gpuMalloc(&D.hist_via, (size_t)nx * ny * 4));
    CK(gpuMalloc(&D.plane, n_plane ? n_plane : 1));
    CK(gpuMemcpy(D.own_trk, own_trk, n_trk * 4, gpuMemcpyHostToDevice));
    CK(gpuMemcpy(D.own_via, own_via, n_via * 4, gpuMemcpyHostToDevice));
    if (n_plane) CK(gpuMemcpy(D.plane, plane, n_plane, gpuMemcpyHostToDevice));
    CK(gpuMemset(D.cnt_trk, 0, n_trk * 4)); CK(gpuMemset(D.cnt_via, 0, n_via * 4));
    CK(gpuMemset(D.hist_trk, 0, n_hist * 4)); CK(gpuMemset(D.hist_via, 0, (size_t)nx * ny * 4));
    CK(gpuMalloc(&D.nact, 4));
    return 0;
}

// which: 0 cnt_trk, 1 cnt_via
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
    CK(gpuMemcpy(D.hist_via, hist_via, (size_t)D.nx * D.ny * 4, gpuMemcpyHostToDevice));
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

// Run a batch of searches. jobs: host Job array with st_off/tgt_off/tile_off/vblock_off filled by the caller
// (pool offsets). src_idx/tgt_idx: job-local state indices into the pools (already offset by st_off/tgt_off).
// vblock: concatenated per-job via-block bytes (pool layout). path_out: njobs*cap. stats[0] = sweeps,
// stats[1] = tile relaxations.
int grc_search_batch(int njobs, const Job* jobs, int64_t st_total, int64_t tile_total,
                     int64_t nsrc, const int64_t* src_idx, const int32_t* src_job, int64_t ntgt,
                     const int64_t* tgt_idx,
                     int64_t vb_total, const uint8_t* vblock, int64_t os_total, const uint8_t* osub,
                     const int64_t* init_tiles, int64_t ninit,
                     int cap, int64_t* path_out, int32_t* plen_out, float* best_out, int64_t* stats, float delta) {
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
    {
        std::vector<uint32_t> kinf(tile_total, KINF);
        CK(gpuMemcpy(D.tkey, kinf.data(), tile_total * 4, gpuMemcpyHostToDevice));
        std::vector<float> th(njobs, delta);
        CK(gpuMemcpy(D.thr, th.data(), njobs * 4, gpuMemcpyHostToDevice));
        CK(gpuMemset(D.jact, 0, njobs * 4));
        std::vector<uint32_t> jm(njobs, KINF);
        CK(gpuMemcpy(D.jmin, jm.data(), njobs * 4, gpuMemcpyHostToDevice));
    }
    std::vector<u64> binit(njobs, INF_PACK);
    CK(gpuMemcpy(D.best, binit.data(), njobs * 8, gpuMemcpyHostToDevice));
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
    CK(gpuDeviceSynchronize());
    double t_b = now();
    int64_t sweeps = 0, relax = 0;
    int maxtiles = 0;
    for (int k = 0; k < njobs; ++k) maxtiles = std::max(maxtiles, jobs[k].tiles_x * jobs[k].tiles_y);
    // device-side sweep loop: K (compact, relax) steps per host check; step k counts into counts[k]
    static const char* ev = getenv("GPUROUTE_GPU_STEPS");     // steps per host check (default 8)
    static const char* evf = getenv("GPUROUTE_GPU_FUSED");    // 0 = separate compact / threshold kernels
    const int K = ev ? std::max(1, atoi(ev)) : 8, MAXSTEPS = 1 << 16;
    const bool fused = !(evf && evf[0] == '0');
    if (grow(D.counts, D.counts_cap, (size_t)MAXSTEPS)) return -1;
    CK(gpuMemset(D.counts, 0, MAXSTEPS * 4));
    if (D.rgrid_max == 0) {                 // resident relax blocks on this device (grid-stride beyond that)
        int sms = 0, per = 0;
        { int dv = 0; (void)gpuGetDevice(&dv); (void)gpuDeviceGetAttribute(&sms, gpuDevAttrMultiProcessorCount, dv); }
        (void)gpuOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_relax, T * T, 0);
        D.rgrid_max = std::max(1, sms * std::max(1, per));
    }
    int rgrid = (int)std::min<int64_t>(tile_total, D.rgrid_max);
    int step = 0;
    while (step + K < MAXSTEPS) {
        for (int k = 0; k < K; ++k, ++step) {
            if (fused) {
                k_compact_fused<<<(unsigned)njobs, 256>>>(D.jobs, njobs, D.tkey, D.thr, D.best, D.act, D.counts + step,
                                                          D.act_cap / 2, delta);
            } else {
                dim3 cg((unsigned)std::min(64, (maxtiles + 255) / 256), (unsigned)njobs);
                k_compact<<<cg, 256>>>(D.jobs, njobs, D.tkey, D.thr, D.best, D.act, D.counts + step, D.act_cap / 2,
                                       D.jact, D.jmin);
            }
            k_relax<<<rgrid, T * T>>>(D.jobs, D.act, D.counts + step, D.own_trk, D.cnt_trk, D.hist_trk, D.own_via,
                                      D.cnt_via, D.hist_via, D.plane, D.vb, D.st, D.tgt, D.tkey, D.best, D.nx,
                                      D.osub);
            if (!fused) k_thresh<<<(njobs + 127) / 128, 128>>>(njobs, D.thr, D.jact, D.jmin, delta, D.counts + step);
        }
        CK(gpuGetLastError());
        int32_t na = 0;
        CK(gpuMemcpy(&na, D.counts + step - 1, 4, gpuMemcpyDeviceToHost));
        if (na == 0) break;
    }
    {
        std::vector<int32_t> cnt(step);
        CK(gpuMemcpy(cnt.data(), D.counts, step * 4, gpuMemcpyDeviceToHost));
        for (int k = 0; k < step; ++k) { if (cnt[k]) ++sweeps; relax += cnt[k]; }
    }
    double t_c = now();
    k_paths<<<(njobs + 63) / 64, 64>>>(D.jobs, njobs, D.st, D.best, D.path, cap, D.plen, D.nx, D.ny);
    CK(gpuGetLastError());
    CK(gpuMemcpy(plen_out, D.plen, njobs * 4, gpuMemcpyDeviceToHost));
    CK(gpuMemcpy(path_out, D.path, (size_t)njobs * cap * 8, gpuMemcpyDeviceToHost));
    std::vector<u64> b(njobs);
    CK(gpuMemcpy(b.data(), D.best, njobs * 8, gpuMemcpyDeviceToHost));
    for (int k = 0; k < njobs; ++k) { uint32_t hi = (uint32_t)(b[k] >> 32); float f; memcpy(&f, &hi, 4); best_out[k] = f; }
    double t_d = now();
    stats[0] = sweeps; stats[1] = relax;
    stats[2] = (int64_t)(t_b - t_a); stats[3] = (int64_t)(t_c - t_b); stats[4] = (int64_t)(t_d - t_c);
    return 0;
}

// Batch of direction-aware searches (polish). jobs: st_off into the (ns * 9 * w * h) state pool, tgt_off into the
// (ns * w * h) mask pools, tile_off into the tile pool (TD x TD tiles). src_st / src_m / src_mask: per source its
// free-heading state index (pool), its mask-pool index and its first-move mask; tgt_m / tgt_mask likewise for
// targets (arrival headings). stats as grc_search_batch.
int grc_search_dir_batch(int njobs, const Job* jobs, int64_t st_total, int64_t m_total, int64_t tile_total,
                         int64_t nsrc, const int64_t* src_st, const int64_t* src_m, const uint8_t* src_mask,
                         const int32_t* src_job, int64_t ntgt, const int64_t* tgt_m, const uint8_t* tgt_mask,
                         int64_t vb_total, const uint8_t* vblock, const int64_t* init_tiles, int64_t ninit,
                         int cap, int64_t* path_out, int32_t* plen_out, float* best_out, int64_t* stats, float delta,
                         float b45, float b90, float bexit, int via_head) {
    auto now = [] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t_a = now();
    for (int k = 0; k < njobs; ++k) if (jobs[k].ns > NSDIR) return -2;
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
    {
        std::vector<uint32_t> kinf(tile_total, KINF);
        CK(gpuMemcpy(D.tkey, kinf.data(), tile_total * 4, gpuMemcpyHostToDevice));
        std::vector<float> th(njobs, delta);
        CK(gpuMemcpy(D.thr, th.data(), njobs * 4, gpuMemcpyHostToDevice));
    }
    std::vector<u64> binit(njobs, INF_PACK);
    CK(gpuMemcpy(D.best, binit.data(), njobs * 8, gpuMemcpyHostToDevice));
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
    CK(gpuDeviceSynchronize());
    double t_b = now();
    static const char* ev = getenv("GPUROUTE_GPU_STEPS");
    const int K = ev ? std::max(1, atoi(ev)) : 8, MAXSTEPS = 1 << 18;
    if (grow(D.counts, D.counts_cap, (size_t)MAXSTEPS)) return -1;
    CK(gpuMemset(D.counts, 0, MAXSTEPS * 4));
    int ns = 0;
    for (int k = 0; k < njobs; ++k) ns = std::max(ns, (int)jobs[k].ns);
    const size_t shm = (size_t)ns * NDIR * (TD + 2) * (TD + 2) * sizeof(u64);
    if (D.rgrid_dir == 0) {
        int sms = 0, per = 0, dv = 0;
        (void)gpuGetDevice(&dv);
        (void)gpuDeviceGetAttribute(&sms, gpuDevAttrMultiProcessorCount, dv);
        (void)gpuOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_relax_dir, TD * TD,
                                                            NSDIR * NDIR * (TD + 2) * (TD + 2) * sizeof(u64));
        D.rgrid_dir = std::max(1, sms * std::max(1, per));
    }
    int rgrid = (int)std::min<int64_t>(tile_total, D.rgrid_dir);
    int step = 0;
    int64_t sweeps = 0, relax = 0;
    bool done = false;
    while (step + K < MAXSTEPS) {
        for (int k = 0; k < K; ++k, ++step) {
            k_compact_fused<<<(unsigned)njobs, 256>>>(D.jobs, njobs, D.tkey, D.thr, D.best, D.act, D.counts + step,
                                                      D.act_cap / 2, delta);
            k_relax_dir<<<rgrid, TD * TD, shm>>>(D.jobs, D.act, D.counts + step, D.own_trk, D.cnt_trk, D.hist_trk,
                                                 D.own_via, D.cnt_via, D.plane, D.vb, D.st, D.tgt, D.dsm, D.dtm,
                                                 D.tkey, D.best, D.nx, b45, b90, bexit, via_head);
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
    CK(gpuMemcpy(path_out, D.path, (size_t)njobs * cap * 8, gpuMemcpyDeviceToHost));
    std::vector<u64> b(njobs);
    CK(gpuMemcpy(b.data(), D.best, njobs * 8, gpuMemcpyDeviceToHost));
    for (int k = 0; k < njobs; ++k) { uint32_t hi = (uint32_t)(b[k] >> 32); float f; memcpy(&f, &hi, 4); best_out[k] = f; }
    double t_d = now();
    stats[0] = sweeps; stats[1] = relax;
    stats[2] = (int64_t)(t_b - t_a); stats[3] = (int64_t)(t_c - t_b); stats[4] = (int64_t)(t_d - t_c);
    return 0;
}

}  // extern "C"
