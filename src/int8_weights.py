"""Reads the INT8 weights of the model: one safetensors file, <MODEL_DIR>/int8/atocr-int8.safetensors, or the file named in INT8_FILE.

Tensors  text.<layer>.<module>.q  int8 [N, K]    integers, chosen with calibration (GPTQ)
                               .s  [N]           scale per output channel
                               .c  [K]           constant per input channel; alone for the products that stay in bf16
         vision.<layer>.<module>.q/.s/.c         the same for the vision part
with     W ~ q * s[:, None] / c                  and activations a / c in int8, one scale per row
The file belongs to one set of original weights, which is still needed for everything that stays in bf16."""
import functools, os
from pathlib import Path


@functools.lru_cache(None)
def tensors():
    from safetensors import safe_open; from engine import MODEL
    f = Path(os.environ.get('INT8_FILE') or Path(MODEL)/'int8/atocr-int8.safetensors')
    if not f.exists(): raise SystemExit(f'INT8 weights not found: {f}\nThey are part of the model download (hf download atdev-company/AtOCR).')
    with safe_open(f, 'pt') as h: t = {k: h.get_tensor(k) for k in h.keys()}
    n = 'text.0.mlp.gate_proj'; w = t[n + '.q'].float() * t[n + '.s'][:, None] / t[n + '.c']      # do both files belong together?
    with safe_open(Path(MODEL)/'model.safetensors', 'pt') as h: r = h.get_tensor('model.language_model.layers.0.mlp.gate_proj.weight').float()
    if (w - r).norm() > .03 * r.norm(): raise SystemExit(f'{f} was made for other weights than {MODEL}/model.safetensors')
    print('int8 weights:', f, flush=True); return t


def _split(k): p, l, m = k.split('.', 2); return p, int(l), m.rsplit('.', 1)[0]


@functools.lru_cache(None)
def calibrated():      # {(layer, module): (q, s, c)}
    t = tensors(); return {_split(k)[1:]: (t[k], t[k[:-1] + 's'], t[k[:-1] + 'c']) for k in t if k.endswith('.q')}


def _constants(part, names):      # {(layer, name): c}, names: module -> name
    t = tensors(); return {(l, names[m]): t[k] for k in t if k.endswith('.c') for p, l, m in [_split(k)] if p == part and m in names}


@functools.lru_cache(None)
def text(): return _constants('text', {'linear_attn.in_proj_qkv': 'in', 'self_attn.q_proj': 'in', 'mlp.gate_proj': 'up', 'linear_attn.out_proj': 'out', 'self_attn.o_proj': 'out', 'mlp.down_proj': 'down'})
@functools.lru_cache(None)
def vision(): return _constants('vision', {'attn.qkv': 'qkv', 'mlp.linear_fc1': 'fc1', 'attn.proj': 'proj', 'mlp.linear_fc2': 'fc2'})
@functools.lru_cache(None)
def decode():      # {(product, layer): c} for the decode step
    n = {'linear_attn.in_proj_qkv': 'in', 'self_attn.q_proj': 'attn', 'mlp.gate_proj': 'mlp', 'linear_attn.out_proj': 'gout', 'self_attn.o_proj': 'aout', 'mlp.down_proj': 'down'}; return {(u, l): c for (l, u), c in _constants('text', n).items()}
