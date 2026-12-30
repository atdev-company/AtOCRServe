"""Python side of the hand-built prefill kernels: library loading, tile layout conversion (reference code, only for tests), timing."""
import ctypes, os, subprocess, torch
from pathlib import Path
D = Path(__file__).resolve().parent


def up(t):
    """host tensor -> GPU through pinned memory without waiting: the copy is queued behind the kernels already launched on this stream, so the next batch can be prepared while the GPU still computes the last one"""
    if t.is_cuda: return t
    if t.dtype == torch.bfloat16: return t.contiguous().pin_memory().cuda(non_blocking=True)   # NumPy has no bf16; not used for large tensors
    if not t.is_pinned():   # copied by NumPy: torch would split any copy of 32,768 elements or more over all its CPU threads, and on a busy machine such a region waits for the slowest of them
        p = torch.empty(t.shape, dtype=t.dtype, pin_memory=True); p.numpy()[...] = t.numpy(); t = p
    return t.cuda(non_blocking=True)


def lib(name, src=None, flags=()):
    so, cu = D/'build'/f'lib{name}.so', D/(src or f'{name}.cu')
    if not so.exists() or max(f.stat().st_mtime for f in (cu, *D.glob('*.h'))) > so.stat().st_mtime:
        subprocess.run(['nice', 'nvcc', '-O3', '-std=c++20', '-use_fast_math', '-arch=sm_80', '-shared', '-Xcompiler', '-fPIC', *flags, '-o', f'{so}.{os.getpid()}', str(cu)], check=True); os.replace(f'{so}.{os.getpid()}', so)   # never write into a library another process may have mapped
    return ctypes.CDLL(str(so))


def hostlib(name):
    """host code (NAME.cpp), compiled for the CPU"""
    so, src = D/'build'/f'lib{name}.so', D/f'{name}.cpp'
    if not so.exists() or src.exists() and src.stat().st_mtime > so.stat().st_mtime: subprocess.run(['nice', 'g++', '-O3', '-std=c++20', '-shared', '-fPIC', '-o', f'{so}.{os.getpid()}', str(src)], check=True); os.replace(f'{so}.{os.getpid()}', so)
    return ctypes.CDLL(str(so))


I8W = ('i8_gptq.pt', '4b89925d8e5ecf4b')   # calibrated weights of the int8 option {(layer, HF module name): (integers int8 [N, K], scale per output [N], constant per input channel [K])}, gemm area
I8WO = ('i8_gptq_od.pt', '2d42fb75c1136ba2')   # the same for out_proj / o_proj and down_proj of the text model (modes 2 and 4 of NativeLM.set_int8)
_c = {}


def constants(name, sha):
    """channel constants of the int8 option: a copy next to this file if there is one, else the gemm area's file. The hash belongs to the release: other constants are other results, so a changed file is an error"""
    if name in _c: return _c[name]
    import hashlib, io; f = next(p for p in (D/name, D/name) if p.exists()); b = f.read_bytes(); assert hashlib.sha256(b).hexdigest().startswith(sha), f'{f}: not the constants this release was tested with'
    _c[name] = torch.load(io.BytesIO(b), map_location='cpu', weights_only=False); return _c[name]


def P(t): return ctypes.c_void_p(None if t is None else t.data_ptr())
def ST(): return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
F, I = ctypes.c_float, ctypes.c_int


def pad16(n): return (n + 15) // 16 * 16


def tile(x, b=False):
    """x [..., R, C] (multiples of 16) -> A tiles (b=False) or B tiles (b=True) [..., R/16, C/16, 256] same dtype."""
    *L, R, C = x.shape; n = len(L); y = x.reshape(*L, R // 16, 2, 8, C // 16, 2, 4, 2)          # r16 rb g c16 kb j kk
    o = (0, 3, 2, 5, 1, 4, 6) if b else (0, 3, 2, 5, 4, 1, 6); return y.permute(*range(n), *(n + i for i in o)).reshape(*L, R // 16, C // 16, 256)


def untile(t, b=False):
    *L, r, c, _ = t.shape; n = len(L); y = t.reshape(*L, r, c, 8, 4, 2, 2, 2)                     # r16 c16 g j (kb rb | rb kb) kk
    o = (0, 4, 2, 1, 5, 3, 6) if b else (0, 5, 2, 1, 4, 3, 6); return y.permute(*range(n), *(n + i for i in o)).reshape(*L, r * 16, c * 16)


_nv = None
def clock():
    """SM clock (MHz) of physical GPU1 from NVML."""
    global _nv
    if _nv is None: import pynvml; pynvml.nvmlInit(); _nv = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(1))
    return _nv[0].nvmlDeviceGetClockInfo(_nv[1], _nv[0].NVML_CLOCK_SM)


def warm(sec=2.0):
    """Get the GPU out of its 1140 MHz application clock (it only boosts to 1410 MHz after sustained load)."""
    import time
    x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16); t = time.time()
    while time.time() - t < sec:
        for _ in range(40): x @ x
        torch.cuda.synchronize()
    return clock()


_cl = None
def btime(f, rep=4, warmup=2, budget=6.):
    """ms per call of f() on a GPU that other people may be using. A sample (>= 1.5 ms of work) counts only if the reference GEMM right before and after it runs at its clean speed
    (src/zb/system/cleantime.py). Without any clean sample the value is scaled by the slowdown of the reference and flagged with a '~' (good for ratios only)."""
    global _cl
    import sys, math, time
    if os.environ.get('ZB_KT'):   # foreign load on the card: sum of per-kernel minima from CUPTI time stamps (bench/zb_ktime.py), no host gaps
        sys.path.insert(0, str(D)); from zb_ktime import ktime as kt; return kt(f, int(os.environ['ZB_KT']))[0]
    if _cl is None:
        sys.path.insert(0, str(D)); from cleantime import Clean; _cl = Clean()
    for _ in range(warmup): f()
    torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); n = max(1, math.ceil(1.5e-3 / max(time.perf_counter() - t, 1e-6)))
    v, ok, tried = _cl.ms(f, reps=n, want=rep, tries=60, budget=budget)
    if v is not None: return v
    from cleantime import REF_MS
    best = 1e9
    for _ in range(12):
        a = _cl.ref(); torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); d = (time.perf_counter() - t) / n * 1e3; b = _cl.ref(); best = min(best, d * REF_MS / (.5 * (a + b)))
    print('~', end=''); return best


def ktime(f, reps=12, top=20, per=1, show=True):
    """Kernel time of the launch sequence f() that is robust against other processes on the GPU: profile reps runs, take the minimum over the runs for every kernel position, add up.
    Prints ms per `per` pages by kernel name; returns the total."""
    import collections
    from torch.profiler import profile, ProfilerActivity
    f(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(reps): f()
        torch.cuda.synchronize()
    ev = sorted((e for e in p.events() if e.device_type.name == 'CUDA' and not e.name.startswith(('Memcpy', 'Memset'))), key=lambda e: e.time_range.start); K = len(ev) // reps; assert K * reps == len(ev), (K, reps, len(ev))
    c, n, tot, med = collections.Counter(), collections.Counter(), 0, 0
    for i in range(K):
        d = sorted(ev[i + r * K].device_time for r in range(reps)); nm = ev[i].name.split('(')[0].replace('void ', ''); c[nm] += d[0]; n[nm] += 1; tot += d[0]; med += d[reps // 2]
    if show:
        print(f'   sum of per-kernel minima {tot/1e3/per:.2f} ms/page (medians {med/1e3/per:.2f}), {K} kernels')
        for k, t in (c.most_common(top) if top else []): print(f'   {t/1e3/per:7.3f} ms/page  n {n[k]:3d}  {k}')
    return tot / 1e3 / per
