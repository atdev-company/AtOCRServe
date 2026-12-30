"""Tiny build helper of the gemm area: nvcc -> shared library with a C ABI, called through ctypes (no torch headers, compiles in seconds)."""
import ctypes, hashlib, os, subprocess, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'build'); NVCC = '/usr/local/cuda/bin/nvcc'


def lib(name, defs=(), extra=(), verbose=False):
    """Compile src/zb/gemm/<name>.cu (cached by content hash of every .cu/.cuh here plus the flags) and return the ctypes library."""
    os.makedirs(OUT, exist_ok=True); h = hashlib.sha1()
    for f in sorted(os.listdir(HERE)):
        if f == name + '.cu' or f.endswith('.cuh'): h.update(open(os.path.join(HERE, f), 'rb').read())
    fl = [f'-D{d}' for d in defs] + list(extra); h.update(' '.join(fl).encode()); so = os.path.join(OUT, f'{name}_{h.hexdigest()[:12]}.so')
    if not os.path.exists(so):
        cmd = [NVCC, '-O3', '-std=c++17', '--use_fast_math', '-shared', '-Xcompiler', '-fPIC', '-gencode', 'arch=compute_80,code=sm_80', *fl, os.path.join(HERE, name + '.cu'), '-o', so + '.tmp']
        if verbose: cmd[1:1] = ['-Xptxas', '-v']
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode: raise RuntimeError(' '.join(cmd) + '\n' + r.stdout + r.stderr)
        if verbose: print(r.stderr)
        os.replace(so + '.tmp', so)
    return ctypes.CDLL(so)


P = lambda t: ctypes.c_void_p(t.data_ptr() if t is not None else 0)
S = lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


class T(float):   # a time in us that remembers how many clean samples stand behind it
    def __new__(c, v, ok): o = float.__new__(c, v); o.ok = ok; return o
    def __format__(s, f): return float.__format__(s, f) + ('' if s.ok else '?')


_C = None


def tm(f, n=0, rep=0, reps=20):
    """us per call of f: sum of per-kernel minima of CUPTI times (bench/zb_ktime.py), robust against foreign load."""
    sys.path.insert(0, os.path.join(HERE, '../../../bench')); from zb_ktime import ktime; return T(ktime(f, reps)[0] * 1e3, 1), 1


def tm_wall(f, n=8, rep=6, warm=2, graph=True, budget=5.):
    """us per call of f, n calls captured in one CUDA graph (no launch cost on the busy host). Foreign jobs use this GPU: a sample counts only when the
    reference GEMM right before and right after it runs at its clean speed (src/zb/system/cleantime.py). No clean sample: plain minimum, printed with '?'."""
    global _C
    import time
    if _C is None: sys.path.insert(0, os.path.join(HERE, '../system')); from cleantime import Clean, REF_MS; _C = Clean(); _C.lim = REF_MS * _C.tol
    for _ in range(warm): f()
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(n): f()
        run = g.replay
    else:
        def run():
            for _ in range(n): f()
    run(); good, bad = [], []; t0 = time.perf_counter(); p = _C.ref(4)
    while len(good) < rep and time.perf_counter() - t0 < budget:
        torch.cuda.synchronize(); t = time.perf_counter(); run(); torch.cuda.synchronize(); v = (time.perf_counter() - t) / n * 1e6; q = _C.ref(4); (good if max(p, q) <= _C.lim else bad).append(v); p = q
    r = good or bad; return T(min(r), len(good)), len(good)


if __name__ == '__main__':   # python build.py <name> ... : build on the CPU before a GPU job is queued; prints register use; exit code 1 on any error
    import re, sys
    for n in sys.argv[1:]:
        import io, contextlib; f = io.StringIO()
        with contextlib.redirect_stdout(f): L = lib(n, verbose=True)
        fn = None
        for l in f.getvalue().split('\n'):
            if "Compiling entry function" in l: fn = l.split("'")[1]
            m = re.search(r'Used (\d+) registers', l); sp = re.search(r'(\d+) bytes spill stores', l)
            if sp: sps = sp.group(1)
            if m: print(f'  {fn[:70]:70s} regs {m.group(1)} spill {sps}')
        print(n, 'OK', L._name)
