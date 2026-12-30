"""The kernel folders in src/kernels. The number in a folder's name is its version; check() compares its files with their checksums before the server uses them."""
import hashlib, json
from pathlib import Path
V = Path(__file__).resolve().parents[1]/'kernels'
PIN = {'pk': 'pk-9d263a20a9', 'gemm': 'gemm-e00f06920e', 'gdn': 'gdn-9dc43ad308', 'attn': 'attn-ab8e495e87', 'head': 'head-93048e2e07', 'sel': 'sel-b5a3fc51cd', 'metal': 'metal-ac56969816'}


def digest(d): return {str(f.relative_to(d)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.rglob('*')) if f.is_file() and f.name != 'MANIFEST.json' and '__pycache__' not in f.parts}
def path(name): return V/PIN[name]
def check(d):
    m = json.loads((d/'MANIFEST.json').read_text())['files']; n = digest(d); bad = [k for k in m if n.get(k) != m[k]]; assert not bad, f'kernel folder {d} was modified: {bad}'; return d.name
