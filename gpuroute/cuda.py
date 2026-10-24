"""Compatibility alias: the GPU binding moved to gpuroute/gpu.py (CUDA and HIP from one source)."""
from .gpu import CudaCore, GpuCore, HipCore, build_cuda, build_gpu  # noqa: F401
