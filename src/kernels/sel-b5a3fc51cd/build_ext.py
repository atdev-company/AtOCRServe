"""build / load the small CUDA extensions of the drafting study: get('sel'), get('top8'), get('copym'), get('pairsel').
A finished build is loaded directly (no ninja, no compiler).  If the source is newer, get() compiles, unless ZB_NOBUILD is set: then it raises, so that nothing ever compiles inside a timed run."""
import os, importlib.util
from pathlib import Path
D = Path(__file__).resolve().parent
def so(n): return D/'build'/(f'zb{n}.so' if n == 'copym' else f'{n}/zb{n}.so')
def get(n):
    import torch; f, src = so(n), D/f'{n}.cu'
    if not f.exists() or f.stat().st_mtime < src.stat().st_mtime:
        if os.environ.get('ZB_NOBUILD'): raise RuntimeError(f'{f} is missing or older than {src}: run python {__file__} {n}')
        os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0'; from torch.utils.cpp_extension import load; f.parent.mkdir(parents=True, exist_ok=True)
        return load('zb' + n, [str(src)], build_directory=str(f.parent), extra_cuda_cflags=['-O3', '-std=c++20'], extra_cflags=['-O2', '-std=c++20'])
    spec = importlib.util.spec_from_file_location('zb' + n, str(f)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
if __name__ == '__main__':
    import sys
    for n in sys.argv[1:] or ('sel', 'top8'): get(n); print('built', so(n))
