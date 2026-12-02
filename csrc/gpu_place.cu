// gpuroute placement demand maps (C ABI via ctypes), CUDA or HIP through gpu_runtime.h. A separate library from the
// router core: the placer's global-routing estimate never touches the routing kernels.
//
// Two accumulations on a uniform bin grid (ny x nx, row-major), both in 64-bit fixed point so the sums are exact and
// independent of the order the atomics land in (the result repeats bit for bit and equals the numpy reference):
//   gpl_boxes: RUDY - every box (i0, j0, i1, j1, w) adds w to each bin of [i0, i1) x [j0, j1)   -> out[ny * nx]
//   gpl_segs : probabilistic L-routes - every axis-aligned run (axis, k, a0, a1, w) adds w to bins a0..a1-1 of row
//              (axis 0: horizontal demand map H, row k) or column (axis 1: vertical map V, column k)
// No network, no file I/O.
#include <cstdint>
#include <cstdio>
#include "gpu_runtime.h"

#define CKP(x) do { gpuError_t e = (x); if (e != gpuSuccess) { \
    fprintf(stderr, GPU_BACKEND_NAME " %s at %s:%d\n", gpuGetErrorString(e), __FILE__, __LINE__); return -100; } } while (0)

__global__ void k_boxes(int nb, const int32_t* __restrict__ box, const long long* __restrict__ w, int nx, int ny,
                        unsigned long long* __restrict__ out) {
    int b = blockIdx.x;
    if (b >= nb) return;
    int i0 = max(0, box[4 * b]), j0 = max(0, box[4 * b + 1]);
    int i1 = min(nx, box[4 * b + 2]), j1 = min(ny, box[4 * b + 3]);
    int bw = i1 - i0, bh = j1 - j0;
    if (bw <= 0 || bh <= 0) return;
    unsigned long long v = (unsigned long long)w[b];
    for (int t = threadIdx.x; t < bw * bh; t += blockDim.x) {
        int j = j0 + t / bw, i = i0 + t % bw;
        atomicAdd(&out[(int64_t)j * nx + i], v);
    }
}

__global__ void k_segs(int ns, const int32_t* __restrict__ seg, const long long* __restrict__ w, int nx, int ny,
                       unsigned long long* __restrict__ H, unsigned long long* __restrict__ V) {
    int s = blockIdx.x;
    if (s >= ns) return;
    int axis = seg[4 * s], k = seg[4 * s + 1], a0 = seg[4 * s + 2], a1 = seg[4 * s + 3];
    unsigned long long v = (unsigned long long)w[s];
    if (axis == 0) {
        if (k < 0 || k >= ny) return;
        a0 = max(0, a0); a1 = min(nx, a1);
        for (int a = a0 + threadIdx.x; a < a1; a += blockDim.x) atomicAdd(&H[(int64_t)k * nx + a], v);
    } else {
        if (k < 0 || k >= nx) return;
        a0 = max(0, a0); a1 = min(ny, a1);
        for (int a = a0 + threadIdx.x; a < a1; a += blockDim.x) atomicAdd(&V[(int64_t)a * nx + k], v);
    }
}

struct PlacePool {
    int32_t* dbox = nullptr; size_t box_cap = 0;
    long long* dw = nullptr; size_t w_cap = 0;
    unsigned long long *dout = nullptr, *dH = nullptr, *dV = nullptr;
    size_t grid_cap = 0;
    int dev = -1;
};
static PlacePool PP;

static void pp_free() {
    if (PP.dbox) (void)gpuFree(PP.dbox);
    if (PP.dw) (void)gpuFree(PP.dw);
    if (PP.dout) (void)gpuFree(PP.dout);
    if (PP.dH) (void)gpuFree(PP.dH);
    if (PP.dV) (void)gpuFree(PP.dV);
    PP = PlacePool{};
}

template <class T> static int pp_grow(T*& p, size_t& cap, size_t need) {
    if (need <= cap) return 0;
    if (p) (void)gpuFree(p);
    size_t m = need + need / 2 + 256;
    if (gpuMalloc((void**)&p, m * sizeof(T)) != gpuSuccess) { p = nullptr; cap = 0; return -1; }
    cap = m;
    return 0;
}

extern "C" {

int gpl_device_count() { int n = 0; return gpuGetDeviceCount(&n) == gpuSuccess ? n : 0; }
int gpl_set_device(int d) {
    if (PP.dev != -1 && PP.dev != d) pp_free();
    int r = gpuSetDevice(d) == gpuSuccess ? 0 : -1;
    if (r == 0) PP.dev = d;
    return r;
}

// out (ny * nx int64) is ADDED to (the caller zeroes it for a fresh map)
int gpl_boxes(int nb, const int32_t* box, const long long* w, int nx, int ny, long long* out) {
    int64_t n = (int64_t)nx * ny;
    if (n <= 0) return 0;
    size_t nitems = (size_t)(nb > 0 ? nb : 1);
    if (pp_grow(PP.dbox, PP.box_cap, 4 * nitems) || pp_grow(PP.dw, PP.w_cap, nitems)) return -1;
    if ((size_t)n > PP.grid_cap) {
        if (PP.dout) (void)gpuFree(PP.dout);
        if (PP.dH) (void)gpuFree(PP.dH);
        if (PP.dV) (void)gpuFree(PP.dV);
        PP.dout = PP.dH = PP.dV = nullptr; PP.grid_cap = 0;
        size_t m = (size_t)n + (size_t)n / 2 + 256;
        if (gpuMalloc((void**)&PP.dout, m * sizeof(unsigned long long)) != gpuSuccess ||
            gpuMalloc((void**)&PP.dH, m * sizeof(unsigned long long)) != gpuSuccess ||
            gpuMalloc((void**)&PP.dV, m * sizeof(unsigned long long)) != gpuSuccess) {
            pp_free();
            return -1;
        }
        PP.grid_cap = m;
    }
    if (nb > 0) {
        CKP(gpuMemcpy(PP.dbox, box, sizeof(int32_t) * 4 * nb, gpuMemcpyHostToDevice));
        CKP(gpuMemcpy(PP.dw, w, sizeof(long long) * nb, gpuMemcpyHostToDevice));
    }
    CKP(gpuMemcpy(PP.dout, out, sizeof(long long) * n, gpuMemcpyHostToDevice));
    if (nb > 0) {
        k_boxes<<<nb, 256>>>(nb, PP.dbox, PP.dw, nx, ny, PP.dout);
        CKP(gpuGetLastError());
    }
    CKP(gpuMemcpy(out, PP.dout, sizeof(long long) * n, gpuMemcpyDeviceToHost));
    return 0;
}

int gpl_segs(int ns, const int32_t* seg, const long long* w, int nx, int ny, long long* H, long long* V) {
    int64_t n = (int64_t)nx * ny;
    if (n <= 0) return 0;
    size_t nitems = (size_t)(ns > 0 ? ns : 1);
    if (pp_grow(PP.dbox, PP.box_cap, 4 * nitems) || pp_grow(PP.dw, PP.w_cap, nitems)) return -1;
    if ((size_t)n > PP.grid_cap) {
        if (PP.dout) (void)gpuFree(PP.dout);
        if (PP.dH) (void)gpuFree(PP.dH);
        if (PP.dV) (void)gpuFree(PP.dV);
        PP.dout = PP.dH = PP.dV = nullptr; PP.grid_cap = 0;
        size_t m = (size_t)n + (size_t)n / 2 + 256;
        if (gpuMalloc((void**)&PP.dout, m * sizeof(unsigned long long)) != gpuSuccess ||
            gpuMalloc((void**)&PP.dH, m * sizeof(unsigned long long)) != gpuSuccess ||
            gpuMalloc((void**)&PP.dV, m * sizeof(unsigned long long)) != gpuSuccess) {
            pp_free();
            return -1;
        }
        PP.grid_cap = m;
    }
    if (ns > 0) {
        CKP(gpuMemcpy(PP.dbox, seg, sizeof(int32_t) * 4 * ns, gpuMemcpyHostToDevice));
        CKP(gpuMemcpy(PP.dw, w, sizeof(long long) * ns, gpuMemcpyHostToDevice));
    }
    CKP(gpuMemcpy(PP.dH, H, sizeof(long long) * n, gpuMemcpyHostToDevice));
    CKP(gpuMemcpy(PP.dV, V, sizeof(long long) * n, gpuMemcpyHostToDevice));
    if (ns > 0) {
        k_segs<<<ns, 128>>>(ns, PP.dbox, PP.dw, nx, ny, PP.dH, PP.dV);
        CKP(gpuGetLastError());
    }
    CKP(gpuMemcpy(H, PP.dH, sizeof(long long) * n, gpuMemcpyDeviceToHost));
    CKP(gpuMemcpy(V, PP.dV, sizeof(long long) * n, gpuMemcpyDeviceToHost));
    return 0;
}

}  // extern "C"
