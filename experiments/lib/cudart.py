"""Minimal NVRTC + CUDA driver-API bridge (ctypes) so that hand-written kernels run hand-written CUDA kernels on
torch-owned memory without nvcc/cupy. Uses the NVRTC library shipped with the torch wheel (Windows and Linux)."""
import ctypes
import glob
import ctypes.util
import hashlib
import os
import sys

import torch

_TORCH_LIB = os.path.join(os.path.dirname(torch.__file__), "lib")
_WIN = sys.platform.startswith("win")


def _nvrtc_candidates():
    """Windows: nvrtc64_*.dll next to torch.  Linux: libnvrtc.so* in the torch package, in site-packages/nvidia/*/lib,
    and finally wherever the dynamic loader finds it."""
    if _WIN:
        return [c for c in sorted(glob.glob(os.path.join(_TORCH_LIB, "nvrtc64_*.dll"))) if "builtins" not in c]
    c = []
    roots = [_TORCH_LIB] + [os.path.join(p, "nvidia") for p in sys.path if p]
    for r in roots:
        c += sorted(glob.glob(os.path.join(r, "**", "libnvrtc.so*"), recursive=True))
    c = [x for x in c if "builtins" not in x]
    found = ctypes.util.find_library("nvrtc")
    return c + ([found] if found else [])


def _load_nvrtc():
    last = None
    for c in _nvrtc_candidates():
        try:
            return ctypes.WinDLL(c) if _WIN else ctypes.CDLL(c)
        except OSError as e:
            last = e
    raise RuntimeError("NVRTC (the CUDA runtime compiler) was not found. On Linux install a PyTorch build with CUDA (it ships "
                       "libnvrtc) or the pip package nvidia-cuda-nvrtc-cu12, or put libnvrtc.so on LD_LIBRARY_PATH. "
                       f"Last error: {last}")


def _load_driver():
    try:
        return ctypes.WinDLL("nvcuda.dll") if _WIN else ctypes.CDLL("libcuda.so.1")
    except OSError as e:
        raise RuntimeError("The CUDA driver library (nvcuda.dll / libcuda.so.1) could not be loaded; the GPU simulators need an "
                           f"NVIDIA driver. Error: {e}")


_nvrtc = _cu = None
if torch.cuda.is_available():  # with CUDA_VISIBLE_DEVICES=-1 the module imports on CPU (analysis/figures only)
    _nvrtc = _load_nvrtc()
    _cu = _load_driver()
    torch.zeros(1, device="cuda")  # make sure torch's primary context exists and is current
    _cu.cuInit(0)


def _chk_cu(r, what):
    if r != 0:
        s = ctypes.c_char_p()
        _cu.cuGetErrorString(r, ctypes.byref(s))
        raise RuntimeError(f"CUDA driver error {r} in {what}: {s.value}")


def _chk_nv(r, what, prog=None):
    if r != 0:
        log = ""
        if prog is not None:
            n = ctypes.c_size_t()
            _nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
            buf = ctypes.create_string_buffer(n.value)
            _nvrtc.nvrtcGetProgramLog(prog, buf)
            log = buf.value.decode(errors="replace")
        raise RuntimeError(f"NVRTC error {r} in {what}\n{log}")


_cache = {}


class Kernel:
    def __init__(self, fn, mod):
        self.fn, self.mod = fn, mod

    def __call__(self, grid, block, args, shmem=0):
        """args: list of ctypes scalars or torch tensors (passed as device pointers) or ('ptr', int)."""
        holders = []
        for a in args:
            if isinstance(a, torch.Tensor):
                holders.append(ctypes.c_void_p(a.data_ptr()))
            elif isinstance(a, tuple) and a[0] == "ptr":
                holders.append(ctypes.c_void_p(a[1]))
            else:
                holders.append(a)
        arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.pointer(h), ctypes.c_void_p) for h in holders])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        g = grid if isinstance(grid, tuple) else (grid, 1, 1)
        b = block if isinstance(block, tuple) else (block, 1, 1)
        _chk_cu(_cu.cuLaunchKernel(self.fn, g[0], g[1], g[2], b[0], b[1], b[2], shmem, stream, arr, None),
                "cuLaunchKernel")


def compile_kernels(src, names, arch="compute_86"):
    key = hashlib.sha1((src + "|".join(names)).encode()).hexdigest()
    if key in _cache:
        return _cache[key]
    prog = ctypes.c_void_p()
    _chk_nv(_nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"k.cu", 0, None, None), "create")
    opts = [f"--gpu-architecture={arch}".encode(), b"--std=c++14", b"-default-device"]
    copts = (ctypes.c_char_p * len(opts))(*opts)
    r = _nvrtc.nvrtcCompileProgram(prog, len(opts), copts)
    _chk_nv(r, "compile", prog)
    n = ctypes.c_size_t()
    _chk_nv(_nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(n)), "ptxsize")
    ptx = ctypes.create_string_buffer(n.value)
    _chk_nv(_nvrtc.nvrtcGetPTX(prog, ptx), "ptx")
    _nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    mod = ctypes.c_void_p()
    _chk_cu(_cu.cuModuleLoadData(ctypes.byref(mod), ptx), "moduleLoad")
    out = {}
    for nm in names:
        fn = ctypes.c_void_p()
        _chk_cu(_cu.cuModuleGetFunction(ctypes.byref(fn), mod, nm.encode()), f"getFunction {nm}")
        out[nm] = Kernel(fn, mod)
    _cache[key] = out
    return out
