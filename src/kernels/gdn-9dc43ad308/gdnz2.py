"""gdnz: GDN mixer for speculative decoding in one kernel, no commit pass (gdnz2_core.cuh). Python side: state buffers, layout conversion.

    z = GdnzState(B, T, pos=engine.len)           # pos: int32 [B], committed tokens per slot = the engine's own length counter (shared, not copied)
    y = z.layer(cw, A, dt, gn)                    # one per GDN layer: buffers + parameters
    z.load(y, b, S, conv, n)                      # slot b gets a prefilled state: S [16, 128 (key), 128 (value)], conv [6144, 3], n = committed tokens
    z.verify(y, x, O)                             # x [B*T, 8224] bf16 (in_proj output) -> O [B*T, 2048] bf16;  commit = the caller adds the accepted count to pos
"""
import ctypes, torch
from pathlib import Path
HERE = Path(__file__).resolve().parent
bf, f32, f16 = torch.bfloat16, torch.float32, torch.float16


def _tile_index():
    """flat index (key * 128 + value channel) of every element of S in tile order [64 tiles, 32 lanes, 8 halves]"""
    w, mt, kt, ln, rg, hb = torch.meshgrid(*(torch.arange(n) for n in (4, 2, 8, 32, 4, 2)), indexing='ij')
    g, q = ln // 4, ln % 4; key = 32 * (kt // 2) + 8 * q + 4 * (kt % 2) + 2 * (rg // 2) + hb; ch = 32 * w + 4 * g + 2 * mt + rg % 2
    return (key * 128 + ch).reshape(64, 32, 8)


IDX = _tile_index(); INV = torch.empty(16384, dtype=torch.long); INV[IDX.flatten()] = torch.arange(16384)
_idx = {}


def index_on(dev, inverse=False):
    """index table on the device; copied from the host once per process and device (GdnzState does it when it is built), so that loaders never wait for the GPU"""
    k = (dev, inverse)
    if k not in _idx: _idx[k] = (INV if inverse else IDX.flatten()).to(dev)
    return _idx[k]


def tiles(S):      # [..., 128, 128] -> [..., 64, 32, 8]
    return S.flatten(-2)[..., index_on(S.device)].view(*S.shape[:-2], 64, 32, 8)


def untile(Z):     # inverse
    return Z.flatten(-3)[..., index_on(Z.device, True)].view(*Z.shape[:-3], 128, 128)


class Lib:
    def __init__(s, path=None): s.l = ctypes.CDLL(str(path or HERE / 'build/gdnz2_lib.so'))
    def verify(s, ts, B, T, KL, CR, res, minb):
        p = (ctypes.c_void_p * len(ts))(*[t.data_ptr() if t is not None else None for t in ts])
        rc = s.l.gdnz_verify(p, B, T, KL, CR, int(res), minb, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream if ts[0].is_cuda else None)); assert rc == 0, ('no kernel for' if rc < 0 else f'launch failed, CUDA error {rc - 1000}', T, KL, CR)


class TorchLib:
    """same calls through a torch extension (gdnz_ext.cu), built on first use like engine.ext but in src/zb/gdn-decode/build/ext"""
    def __init__(s):
        import os; os.environ['TORCH_CUDA_ARCH_LIST'] = os.environ.get('OCR_ARCH', '8.0'); from torch.utils.cpp_extension import load
        d = HERE / 'build/ext'; d.mkdir(parents=True, exist_ok=True); s.m = load('gdnz_ext', [str(HERE / 'gdnz_ext.cu')], build_directory=str(d), extra_cuda_cflags=['-O3', '--use_fast_math', '-std=c++20'], extra_cflags=['-O3', '-std=c++20'])
    def verify(s, ts, B, T, KL, CR, res, minb): s.m.verify(*ts, T, minb)


class GdnzState:
    def __init__(s, B, T, KL=32, res=True, minb=4, lib=None, dev='cuda', pos=None, act=None):
        s.dev = dev; s.B, s.T, s.KL, s.res, s.minb, s.lib = B, T, KL, res, minb, lib or Lib(); s.CR = 8 if T <= 4 else 16 if T <= 8 else 32 if T <= 16 else 64
        s.pos = torch.zeros(B, dtype=torch.int32, device=dev) if pos is None else pos; s.act = act; index_on(s.pos.device)

    def layer(s, cw, A, dt, gn):
        B, KL = s.B, s.KL; z = lambda *a, t=f16: torch.zeros(*a, dtype=t, device=s.dev)
        return dict(cw=cw.contiguous(), A=A, dt=dt, gn=gn, SH=z(B * 16, 64, 32, 8), SL=z(B * 16, 64, 32, 8) if s.res else None, LK=z(B * 16, KL, 128), LD=z(B * 16, KL // 2, 128, 2), LW=z(B * 16, KL, 2, t=f32),
                    CV=z(B, s.CR, 6144, t=bf), HB=z(B * 16, 2, t=torch.int32))

    def load(s, y, b, S, conv, n):
        t = tiles(S.float()); h = t.half(); u = slice(b * 16, b * 16 + 16); y['SH'][u] = h; y['HB'][u, 0] = n; y['HB'][u, 1] = 0   # plain fills: no host tensor, no wait
        if s.res: y['SL'][u] = ((t - h.float()) * 4096).half()
        y['CV'][b, (n - 3 + torch.arange(3, device=s.dev)) % s.CR] = conv.T.contiguous()

    def reset(s, b, n): s.pos[b] = n
    def advance(s, nacc): s.pos.add_(nacc)

    def verify(s, y, x, O): s.lib.verify([x, y['cw'], y['A'], y['dt'], y['gn'], y['SH'], y['SL'], y['LK'], y['LD'], y['LW'], y['CV'], y['HB'], s.pos, O, s.act], s.B, s.T, s.KL, s.CR, s.res, s.minb)

    def dense(s, y):
        """effective state [B*16, 128 (key), 128 (value)] fp64 at the committed position"""
        S = untile(y['SH'].double() + (y['SL'].double() / 4096 if s.res else 0)); pos = s.pos.repeat_interleave(16).long(); base, dead = y['HB'].long().unbind(-1); i = torch.arange(s.KL, device=s.dev)
        ok = (i[None] - base[:, None]) % s.KL < (pos - base)[:, None]; L, nk = y['LW'].double().unbind(-1); Lc = torch.where(pos > base, L.gather(1, ((pos - 1) % s.KL)[:, None])[:, 0], 0.)
        W = torch.where(ok, (Lc[:, None] - L).exp() * nk, 0.); D = y['LD'].double().transpose(2, 3).reshape(-1, s.KL, 128); return S * torch.where(dead > 0, 0., Lc.exp())[:, None, None] + torch.einsum('ui,uik,uid->ukd', W, y['LK'].double(), D)
