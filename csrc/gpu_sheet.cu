// gpuroute sheet-network solver (C ABI via ctypes), CUDA or HIP through gpu_runtime.h. A separate library from the
// router core (gpu_core.cu), so the physics checks never touch the routing kernels.
//
// Unknown x per (layer l, row j, column i) of a structured multilayer grid. Conductances: gx[l][j][i] between (i, j)
// and (i+1, j), gy[l][j][i] between (i, j) and (i, j+1), gz[l][j][i] between layers l and l+1 at (i, j), gd[l][j][i]
// to the reference (x = 0). Row of A at an active cell c: (sum of every conductance at c + gd_c) x_c - sum over the
// ACTIVE neighbours g x_n. Inactive cells are held at 0 (Dirichlet when they are linked to active cells). A x = b is
// solved by Jacobi-preconditioned conjugate gradients in double precision. Reductions are two-pass (fixed block
// partials, then one block in fixed order), so a run repeats bit for bit on the same device and launch size.
// No network, no file I/O.
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <vector>
#include "gpu_runtime.h"

#define CKS(x) do { gpuError_t e = (x); if (e != gpuSuccess) { \
    fprintf(stderr, GPU_BACKEND_NAME " %s at %s:%d\n", gpuGetErrorString(e), __FILE__, __LINE__); return -100; } } while (0)

#define BS 256
#define NBLK 1024

struct Grid3 { int L, ny, nx; int64_t n, plane; };

__device__ __forceinline__ double apply_at(const Grid3 g, int64_t c, const double* __restrict__ x,
        const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
        const double* __restrict__ gd, const uint8_t* __restrict__ act) {
    int64_t l = c / g.plane, r = c % g.plane;
    int j = (int)(r / g.nx), i = (int)(r % g.nx);
    double xc = x[c];
    double y = gd[c] * xc;
    double gg;
    if (i + 1 < g.nx) { gg = gx[c]; if (gg != 0.0) y += gg * (xc - (act[c + 1] ? x[c + 1] : 0.0)); }
    if (i > 0)        { gg = gx[c - 1]; if (gg != 0.0) y += gg * (xc - (act[c - 1] ? x[c - 1] : 0.0)); }
    if (j + 1 < g.ny) { gg = gy[c]; if (gg != 0.0) y += gg * (xc - (act[c + g.nx] ? x[c + g.nx] : 0.0)); }
    if (j > 0)        { gg = gy[c - g.nx]; if (gg != 0.0) y += gg * (xc - (act[c - g.nx] ? x[c - g.nx] : 0.0)); }
    if (l + 1 < g.L)  { gg = gz[c]; if (gg != 0.0) y += gg * (xc - (act[c + g.plane] ? x[c + g.plane] : 0.0)); }
    if (l > 0)        { gg = gz[c - g.plane]; if (gg != 0.0) y += gg * (xc - (act[c - g.plane] ? x[c - g.plane] : 0.0)); }
    return y;
}

__device__ __forceinline__ void block_sum(double v, double* sh, double* out) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = BS / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = sh[0];
}

// q = A p (active cells), partial sums of p.q
__global__ void k_apply(const Grid3 g, const double* __restrict__ p, double* __restrict__ q,
                        const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                        const double* __restrict__ gd, const uint8_t* __restrict__ act, double* __restrict__ part) {
    __shared__ double sh[BS];
    double acc = 0.0;
    for (int64_t c = (int64_t)blockIdx.x * BS + threadIdx.x; c < g.n; c += (int64_t)gridDim.x * BS) {
        double v = 0.0;
        if (act[c]) { v = apply_at(g, c, p, gx, gy, gz, gd, act); acc += p[c] * v; }
        q[c] = v;
    }
    block_sum(acc, sh, part + blockIdx.x);
}

// r = b - A x, z = r / diag, partials of r.z and r.r and b.b
__global__ void k_init(const Grid3 g, const double* __restrict__ x, const double* __restrict__ b, double* __restrict__ r,
                       double* __restrict__ z, double* __restrict__ p, const double* __restrict__ invd,
                       const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                       const double* __restrict__ gd, const uint8_t* __restrict__ act, double* __restrict__ part) {
    __shared__ double sh[BS];
    double a0 = 0.0, a1 = 0.0, a2 = 0.0;
    for (int64_t c = (int64_t)blockIdx.x * BS + threadIdx.x; c < g.n; c += (int64_t)gridDim.x * BS) {
        double rv = 0.0, zv = 0.0;
        if (act[c]) {
            rv = b[c] - apply_at(g, c, x, gx, gy, gz, gd, act);
            zv = rv * invd[c];
            a0 += rv * zv; a1 += rv * rv; a2 += b[c] * b[c];
        }
        r[c] = rv; z[c] = zv; p[c] = zv;
    }
    block_sum(a0, sh, part + blockIdx.x);
    __syncthreads();
    block_sum(a1, sh, part + NBLK + blockIdx.x);
    __syncthreads();
    block_sum(a2, sh, part + 2 * NBLK + blockIdx.x);
}

// x += alpha p, r -= alpha q, z = r / diag, partials of r.z and r.r
__global__ void k_update(const Grid3 g, double alpha, double* __restrict__ x, double* __restrict__ r,
                         double* __restrict__ z, const double* __restrict__ p, const double* __restrict__ q,
                         const double* __restrict__ invd, const uint8_t* __restrict__ act, double* __restrict__ part) {
    __shared__ double sh[BS];
    double a0 = 0.0, a1 = 0.0;
    for (int64_t c = (int64_t)blockIdx.x * BS + threadIdx.x; c < g.n; c += (int64_t)gridDim.x * BS) {
        if (!act[c]) continue;
        x[c] += alpha * p[c];
        double rv = r[c] - alpha * q[c];
        r[c] = rv;
        double zv = rv * invd[c];
        z[c] = zv;
        a0 += rv * zv; a1 += rv * rv;
    }
    block_sum(a0, sh, part + blockIdx.x);
    __syncthreads();
    block_sum(a1, sh, part + NBLK + blockIdx.x);
}

__global__ void k_dir(const Grid3 g, double beta, double* __restrict__ p, const double* __restrict__ z,
                      const uint8_t* __restrict__ act) {
    for (int64_t c = (int64_t)blockIdx.x * BS + threadIdx.x; c < g.n; c += (int64_t)gridDim.x * BS)
        if (act[c]) p[c] = z[c] + beta * p[c];
}

// one block: out[k] = sum of part[k * NBLK .. + nb) in a fixed order
__global__ void k_reduce(const double* __restrict__ part, int nb, int nk, double* __restrict__ out) {
    __shared__ double sh[BS];
    for (int k = 0; k < nk; ++k) {
        double a = 0.0;
        for (int t = threadIdx.x; t < nb; t += BS) a += part[k * NBLK + t];
        block_sum(a, sh, out + k);
        __syncthreads();
    }
}

struct SheetPool {
    double *dgx = nullptr, *dgy = nullptr, *dgz = nullptr, *dgd = nullptr, *db = nullptr, *dx = nullptr,
           *dr = nullptr, *dz = nullptr, *dp = nullptr, *dq = nullptr, *dinv = nullptr,
           *part = nullptr, *red = nullptr;
    uint8_t *dact = nullptr;
    size_t cap = 0;
    int dev = -1;
};
static SheetPool SP;

static void sp_free() {
    double* fr[] = {SP.dgx, SP.dgy, SP.dgz, SP.dgd, SP.db, SP.dx, SP.dr, SP.dz, SP.dp, SP.dq, SP.dinv, SP.part, SP.red};
    for (double* f : fr) if (f) (void)gpuFree(f);
    if (SP.dact) (void)gpuFree(SP.dact);
    SP = SheetPool{};
}

static int sp_ensure(size_t n) {
    if (n <= SP.cap && SP.part && SP.red) return 0;
    sp_free();
    size_t m = n + n / 4 + 256;
    double** ptrs[] = {&SP.dgx, &SP.dgy, &SP.dgz, &SP.dgd, &SP.db, &SP.dx, &SP.dr, &SP.dz, &SP.dp, &SP.dq, &SP.dinv};
    for (double** pp : ptrs) {
        if (gpuMalloc((void**)pp, m * 8) != gpuSuccess) { sp_free(); return -1; }
    }
    if (gpuMalloc((void**)&SP.part, 3 * NBLK * 8) != gpuSuccess ||
        gpuMalloc((void**)&SP.red, 4 * 8) != gpuSuccess ||
        gpuMalloc((void**)&SP.dact, m) != gpuSuccess) {
        sp_free();
        return -1;
    }
    SP.cap = m;
    (void)gpuGetDevice(&SP.dev);
    return 0;
}

extern "C" {

int gsh_device_count() { int n = 0; return gpuGetDeviceCount(&n) == gpuSuccess ? n : 0; }
int gsh_set_device(int d) {
    if (SP.dev != -1 && SP.dev != d) sp_free();
    return gpuSetDevice(d) == gpuSuccess ? 0 : -1;
}

// x: in = initial guess, out = solution. info[0] = iterations, info[1] = final relative residual ||r|| / ||b||.
int gsh_solve(int L, int ny, int nx, const double* gx, const double* gy, const double* gz, const double* gd,
              const double* b, const uint8_t* act, const double* invd, double* x, double tol, int maxit,
              double* info) {
    Grid3 g{L, ny, nx, (int64_t)L * ny * nx, (int64_t)ny * nx};
    size_t n = (size_t)g.n;
    if (n == 0) { info[0] = 0; info[1] = 0.0; return 0; }
    if (sp_ensure(n)) return -1;
    CKS(gpuMemcpy(SP.dgx, gx, n * 8, gpuMemcpyHostToDevice));
    CKS(gpuMemcpy(SP.dgy, gy, n * 8, gpuMemcpyHostToDevice));
    CKS(gpuMemcpy(SP.dgz, gz, n * 8, gpuMemcpyHostToDevice));
    CKS(gpuMemcpy(SP.dgd, gd, n * 8, gpuMemcpyHostToDevice));
    CKS(gpuMemcpy(SP.db, b, n * 8, gpuMemcpyHostToDevice));
    CKS(gpuMemcpy(SP.dx, x, n * 8, gpuMemcpyHostToDevice));
    CKS(gpuMemcpy(SP.dinv, invd, n * 8, gpuMemcpyHostToDevice));
    CKS(gpuMemcpy(SP.dact, act, n, gpuMemcpyHostToDevice));
    int nb = (int)std::min<int64_t>(NBLK, (g.n + BS - 1) / BS);
    double h[4];
    k_init<<<nb, BS>>>(g, SP.dx, SP.db, SP.dr, SP.dz, SP.dp, SP.dinv, SP.dgx, SP.dgy, SP.dgz, SP.dgd, SP.dact, SP.part);
    k_reduce<<<1, BS>>>(SP.part, nb, 3, SP.red);
    CKS(gpuGetLastError());
    CKS(gpuMemcpy(h, SP.red, 3 * 8, gpuMemcpyDeviceToHost));
    double rz = h[0], rr = h[1], bb = h[2];
    double bn = sqrt(bb > 0 ? bb : 1.0);
    int it = 0;
    double rel = sqrt(rr) / bn;
    while (it < maxit && rel > tol) {
        k_apply<<<nb, BS>>>(g, SP.dp, SP.dq, SP.dgx, SP.dgy, SP.dgz, SP.dgd, SP.dact, SP.part);
        k_reduce<<<1, BS>>>(SP.part, nb, 1, SP.red);
        CKS(gpuMemcpy(h, SP.red, 8, gpuMemcpyDeviceToHost));
        double pq = h[0];
        if (!(pq > 0) || rz == 0.0) break;
        double alpha = rz / pq;
        k_update<<<nb, BS>>>(g, alpha, SP.dx, SP.dr, SP.dz, SP.dp, SP.dq, SP.dinv, SP.dact, SP.part);
        k_reduce<<<1, BS>>>(SP.part, nb, 2, SP.red);
        CKS(gpuMemcpy(h, SP.red, 16, gpuMemcpyDeviceToHost));
        double rz2 = h[0];
        rel = sqrt(h[1] > 0 ? h[1] : 0.0) / bn;
        double beta = rz2 / rz;
        rz = rz2;
        k_dir<<<nb, BS>>>(g, beta, SP.dp, SP.dz, SP.dact);
        ++it;
    }
    CKS(gpuGetLastError());
    CKS(gpuMemcpy(x, SP.dx, n * 8, gpuMemcpyDeviceToHost));
    info[0] = it; info[1] = rel;
    return 0;
}

}  // extern "C"
