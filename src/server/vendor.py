"""Frozen copies of kernels from other work areas, so that a test or an accuracy run is tied to exact files and cannot change (or crash) while their authors keep editing.
  python vendor.py pk|gdn|head|attn|sel|gemm|metal|stu [source dir]     copy e.g. src/zb/prefill-kernels to src/zb/system/vendor/pk-<hash> and make it current
  python vendor.py pk --only                    freeze, but leave the current version as it is (queued runs keep theirs); select it for one run with the environment variable ZBV_pk=pk-<hash>
  vendor.path('pk')                    directory of the current copy;  vendor.check(dir) raises if a file was changed since"""
import hashlib, json, os, shutil, sys, time
from pathlib import Path
V = Path(__file__).resolve().parents[2]/'src/kernels'; R = Path(__file__).resolve().parents[2]; SRC = dict(pk=R/'src/zb/prefill-kernels', gdn=R/'src/zb/gdn-decode', head=R/'src/zb/head', attn=R/'src/zb/attn-decode', sel=R/'src/zb/drafting', gemm=R/'src/zb/gemm/release', metal=R/'src/zb/metal', stu=R/'src/zb/prefill-kernels')
PAT = dict(stu=(('*.py', '*.cu', '*.h', 'student/*.py', 'student/*.cu', 'student/*.h', 'student/*.cpp', 'student/build/lib*.so'), 'lib*.so'), gemm=(('*.py', '*.cu', '*.cuh', 'choice*.json', 'i8_constants.pt'), '*.so'), metal=(('draft.py', 'draft.cu', 'prim.h'), 'libdraft.so'), sel=(('hook.py', 'select_gpu.py', 'build_ext.py', 'top8.cu', 'sel.cu', 'sel2.cu'), '*/zb[st]*.so'), pk=(('*.py', '*.cu', '*.h'), 'lib*.so'), gdn=(('gdnz2.py', 'gdnz2_core.cuh', 'gdnz2_lib.cu', 'gdnz2_long.cuh', 'gdnz3.py', 'gdnz5.py', 'gdnz5_core.cuh', 'gdnz5_lib.cu', 'gdnz6.py', 'gdnz6_core.cuh', 'gdnz6_lib.cu', 'gdnz7.py', 'gdnz7_core.cuh', 'gdnz7_lib.cu', 'gdnz9.py', 'gdnz9_core.cuh', 'gdnz9_lib.cu'), 'gdnz[25679]_lib.so'), attn=(('attnz.py', 'attnz2_core.cuh', 'attnz2_lib.cu', 'attnz3_core.cuh', 'attnz4_core.cuh', 'attnz4*_lib.cu', 'attnx.py', 'attnx_core.cuh', 'attnx_lib.cu', 'attnf.py', 'attnf2_core.cuh', 'attnf2_lib.cu', 'attnf_core.cuh', 'attnf_lib.cu'), 'attn[zxf][24_]*lib.so'), head=(('head.py', 'kern.py', 'plug.py', 'calib.py', '*.cu', '*.cuh', '*.h'), 'lib*.so'))
EXTRA = dict(attn=tuple(f'src/zb/metal/attn/{x}' for n in ('attnz7', 'attnz8') for x in (f'{n}_core.cuh', f'{n}_lib.cu', f'build/{n}_lib.so')), head=('results/ZB/head/calib.pt',), sel=('results/ZB/drafting/sel_w.pt', 'results/ZB/drafting/sel_w2.pt', 'results/ZB/drafting/sel_pairs.npz'))      # data the kernels depend on: frozen and hashed with the code (2026-12-22: the live file held other maps for 23 minutes while runs were loading it)
def digest(d): return {str(f.relative_to(d)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.rglob('*')) if f.is_file() and f.name != 'MANIFEST.json' and '__pycache__' not in f.parts}
def freeze(name, src=None, activate=True):
    src = Path(src or SRC[name]); V.mkdir(exist_ok=True); tmp = V/f'.{name}-tmp'; shutil.rmtree(tmp, ignore_errors=True); (tmp/'build').mkdir(parents=True); a = {}
    files = [f for p in PAT[name][0] for f in src.glob(p)] + list((src/'build').glob(PAT[name][1])); assert any(f.suffix == '.so' for f in files), 'no library'
    for f in files: a[f] = hashlib.sha256(f.read_bytes()).hexdigest(); (tmp/f.relative_to(src)).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, tmp/f.relative_to(src))
    for f in [src/Path(x).name if (src/Path(x).name).exists() else R/x for x in EXTRA.get(name, ())]: a[f] = hashlib.sha256(f.read_bytes()).hexdigest(); shutil.copy2(f, tmp/'build'/f.name if f.suffix == '.so' else tmp/f.name)
    time.sleep(3)      # a copy taken in the middle of somebody's update would be worthless: nothing may have moved meanwhile
    for f, h in a.items(): assert hashlib.sha256(f.read_bytes()).hexdigest() == h, f'{f} changed while it was copied: try again'
    for so in (tmp/'build').glob('lib*.so'):
        cu = tmp/(so.stem[3:] + '.cu')
        if cu.exists(): assert so.stat().st_mtime >= cu.stat().st_mtime, f'{so.name} is older than {cu.name}: it would be rebuilt on load'
    w = json.loads((src/'MANIFEST.json').read_text()).get('weights') if (src/'MANIFEST.json').exists() else None      # checksums of large weight files that stay outside the copy; the module itself compares them when it loads
    m = digest(tmp); h = hashlib.sha256(json.dumps(m).encode()).hexdigest()[:10]; dst = V/f'{name}-{h}'
    if dst.exists(): shutil.rmtree(tmp)
    else: tmp.rename(dst); (dst/'MANIFEST.json').write_text(json.dumps(dict(source=str(src), taken=time.strftime('%F %T'), files=m, **(dict(weights=w) if w else {})), indent=1))
    if activate: (V/f'{name}.current').write_text(dst.name)
    return dst
PIN = {'pk': 'pk-9d263a20a9', 'gemm': 'gemm-e00f06920e', 'gdn': 'gdn-9dc43ad308', 'attn': 'attn-ab8e495e87', 'head': 'head-93048e2e07', 'sel': 'sel-b5a3fc51cd', 'metal': 'metal-ac56969816'}
def path(name): return V/PIN[name]
def check(d):
    m = json.loads((d/'MANIFEST.json').read_text())['files']; n = digest(d); bad = [k for k in m if n.get(k) != m[k]]; assert not bad, f'frozen copy {d} was modified: {bad}'; return d.name
if __name__ == '__main__': av = [x for x in sys.argv[1:] if x != '--only']; print('frozen', freeze(*av, activate='--only' not in sys.argv))
