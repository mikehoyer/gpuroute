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

extern "C" {

int gpl_device_count() { int n = 0; return gpuGetDeviceCount(&n) == gpuSuccess ? n : 0; }
int gpl_set_device(int d) { return gpuSetDevice(d) == gpuSuccess ? 0 : -1; }

// out (ny * nx int64) is ADDED to (the caller zeroes it for a fresh map)
int gpl_boxes(int nb, const int32_t* box, const long long* w, int nx, int ny, long long* out) {
    int64_t n = (int64_t)nx * ny;
    int32_t* dbox = nullptr; long long* dw = nullptr; unsigned long long* dout = nullptr;
    CKP(gpuMalloc(&dbox, sizeof(int32_t) * 4 * (nb > 0 ? nb : 1)));
    CKP(gpuMalloc(&dw, sizeof(long long) * (nb > 0 ? nb : 1)));
    CKP(gpuMalloc(&dout, sizeof(long long) * n));
    if (nb > 0) {
        CKP(gpuMemcpy(dbox, box, sizeof(int32_t) * 4 * nb, gpuMemcpyHostToDevice));
        CKP(gpuMemcpy(dw, w, sizeof(long long) * nb, gpuMemcpyHostToDevice));
    }
    CKP(gpuMemcpy(dout, out, sizeof(long long) * n, gpuMemcpyHostToDevice));
    if (nb > 0) {
        k_boxes<<<nb, 256>>>(nb, dbox, dw, nx, ny, dout);
        CKP(gpuGetLastError());
    }
    CKP(gpuMemcpy(out, dout, sizeof(long long) * n, gpuMemcpyDeviceToHost));
    (void)gpuFree(dbox); (void)gpuFree(dw); (void)gpuFree(dout);
    return 0;
}

int gpl_segs(int ns, const int32_t* seg, const long long* w, int nx, int ny, long long* H, long long* V) {
    int64_t n = (int64_t)nx * ny;
    int32_t* dseg = nullptr; long long* dw = nullptr; unsigned long long *dH = nullptr, *dV = nullptr;
    CKP(gpuMalloc(&dseg, sizeof(int32_t) * 4 * (ns > 0 ? ns : 1)));
    CKP(gpuMalloc(&dw, sizeof(long long) * (ns > 0 ? ns : 1)));
    CKP(gpuMalloc(&dH, sizeof(long long) * n));
    CKP(gpuMalloc(&dV, sizeof(long long) * n));
    if (ns > 0) {
        CKP(gpuMemcpy(dseg, seg, sizeof(int32_t) * 4 * ns, gpuMemcpyHostToDevice));
        CKP(gpuMemcpy(dw, w, sizeof(long long) * ns, gpuMemcpyHostToDevice));
    }
    CKP(gpuMemcpy(dH, H, sizeof(long long) * n, gpuMemcpyHostToDevice));
    CKP(gpuMemcpy(dV, V, sizeof(long long) * n, gpuMemcpyHostToDevice));
    if (ns > 0) {
        k_segs<<<ns, 128>>>(ns, dseg, dw, nx, ny, dH, dV);
        CKP(gpuGetLastError());
    }
    CKP(gpuMemcpy(H, dH, sizeof(long long) * n, gpuMemcpyDeviceToHost));
    CKP(gpuMemcpy(V, dV, sizeof(long long) * n, gpuMemcpyDeviceToHost));
    (void)gpuFree(dseg); (void)gpuFree(dw); (void)gpuFree(dH); (void)gpuFree(dV);
    return 0;
}

}  // extern "C"
