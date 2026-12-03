// gpuroute GPU portability layer: csrc/gpu_core.cu is compiled as CUDA by nvcc or as HIP by hipcc (ROCm) and uses
// only the neutral gpu* names below (same scheme as openEMS-GPU's FDTD/gpu/gpu_runtime.h). Device intrinsics used
// by the kernels (__syncthreads_or, __float_as_uint, __uint_as_float, atomicMin/atomicAdd on 32/64-bit unsigned)
// exist under the same names in both, so only the runtime API is mapped here.
#ifndef GPUROUTE_GPU_RUNTIME_H
#define GPUROUTE_GPU_RUNTIME_H

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

#include <hip/hip_runtime.h>

#define GPU_BACKEND_NAME "hip"
typedef hipError_t gpuError_t;
typedef hipDeviceProp_t gpuDeviceProp_t;
#define gpuSuccess                 hipSuccess
#define gpuMalloc                  hipMalloc
#define gpuFree                    hipFree
#define gpuMemcpy                  hipMemcpy
#define gpuMemcpyHostToDevice      hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost      hipMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice    hipMemcpyDeviceToDevice
#define gpuMemset                  hipMemset
#define gpuDeviceSynchronize       hipDeviceSynchronize
#define gpuGetLastError            hipGetLastError
#define gpuGetErrorString          hipGetErrorString
#define gpuGetDeviceCount          hipGetDeviceCount
#define gpuSetDevice               hipSetDevice
#define gpuGetDevice               hipGetDevice
#define gpuGetDeviceProperties     hipGetDeviceProperties
#define gpuDeviceGetAttribute      hipDeviceGetAttribute
#define gpuDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define gpuDevAttrMaxSharedMemoryPerBlock hipDeviceAttributeMaxSharedMemoryPerBlock
#define gpuOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
// "AMD Radeon RX 7900 XTX gfx1100"
#define GPU_ARCH_NAME(prop, buf, len) snprintf((buf), (len), "%s", (prop).gcnArchName)

#else

#include <cuda_runtime.h>

#define GPU_BACKEND_NAME "cuda"
typedef cudaError_t gpuError_t;
typedef cudaDeviceProp gpuDeviceProp_t;
#define gpuSuccess                 cudaSuccess
#define gpuMalloc                  cudaMalloc
#define gpuFree                    cudaFree
#define gpuMemcpy                  cudaMemcpy
#define gpuMemcpyHostToDevice      cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost      cudaMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice    cudaMemcpyDeviceToDevice
#define gpuMemset                  cudaMemset
#define gpuDeviceSynchronize       cudaDeviceSynchronize
#define gpuGetLastError            cudaGetLastError
#define gpuGetErrorString          cudaGetErrorString
#define gpuGetDeviceCount          cudaGetDeviceCount
#define gpuSetDevice               cudaSetDevice
#define gpuGetDevice               cudaGetDevice
#define gpuGetDeviceProperties     cudaGetDeviceProperties
#define gpuDeviceGetAttribute      cudaDeviceGetAttribute
#define gpuDevAttrMultiProcessorCount cudaDevAttrMultiProcessorCount
#define gpuDevAttrMaxSharedMemoryPerBlock cudaDevAttrMaxSharedMemoryPerBlock
#define gpuOccupancyMaxActiveBlocksPerMultiprocessor cudaOccupancyMaxActiveBlocksPerMultiprocessor
#define GPU_ARCH_NAME(prop, buf, len) snprintf((buf), (len), "sm_%d%d", (prop).major, (prop).minor)

#endif

#endif  // GPUROUTE_GPU_RUNTIME_H
