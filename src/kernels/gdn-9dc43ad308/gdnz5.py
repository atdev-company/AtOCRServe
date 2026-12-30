"""gdnz5: gdnz3 with S as 12-bit codes under row and column scales (gdnz5_core.cuh); a step that does not fold reads 16 KB of S per head instead of 32, a fold moves 48 KB instead of 128. An approximation:
S is read with int8 precision (output error about 4.6e-3; the state itself keeps 12 bits and does not drift). Same calls as gdnz3.GdnzState (T 1..8, prefix, packed rows, move)."""
import torch, gdnz3
from gdnz2 import tiles, untile, HERE, GdnzState as Base
from gdnz3 import Lib, pack
BUFS = ('SH', 'SL', 'LK', 'LD', 'LW', 'CV', 'HB', 'RC')


def encode(S):   # [..., 128 keys, 128 value channels] fp32 -> SH, SL bytes, RC = r, c, m
    r = S.pow(2).mean(-1).sqrt(); r = (r / r.amax(-1, keepdim=True).clamp(min=1e-20)).clamp(min=1e-5); m = (S / r[..., None]).abs().amax(-2); c = m.clamp(min=1e-20) / 127
    Z = tiles((S / (r[..., None] * c[..., None, :]) * 16).round().clamp(-2040, 2039) + 2056).int(); s = S.shape[:-2]; h = (Z >> 4).view(*s, 32, 2, 32, 8).transpose(-3, -2).reshape(*s, 32, 32, 16); l = (Z & 15).view(*s, 16, 4, 32, 8).transpose(-3, -2).reshape(*s, 16, 32, 16, 2)
    return h.to(torch.uint8), (l[..., 0] | l[..., 1] << 4).to(torch.uint8), torch.stack([r, c, m], -2)


def decode(h, l, rc):   # -> S fp64
    s = h.shape[:-3]; h = h.int().view(*s, 32, 32, 2, 8).transpose(-3, -2).reshape(*s, 64, 32, 8); l = torch.stack([l & 15, l >> 4], -1).int().view(*s, 16, 32, 4, 8).transpose(-3, -2).reshape(*s, 64, 32, 8)
    return untile(((h << 4 | l) - 2056).double() / 16) * rc[..., 0, :, None].double() * rc[..., 1, None, :].double()


class GdnzState(gdnz3.GdnzState):
    def __init__(s, B, KL=32, rb=4, minb=4, lib=None, dev='cuda', pos=None, act=None): super().__init__(B, KL, 0, minb, lib or Lib(HERE / 'build/gdnz5_lib.so'), dev, pos, act)

    def layer(s, *a, **k):
        y = super().layer(*a, **k); z = lambda *n, t=torch.uint8: torch.zeros(*n, dtype=t, device=s.dev); y.update(SH=z(s.B * 16, 32, 32, 16), SL=z(s.B * 16, 16, 32, 16), LW=z(s.B * 16, s.KL, 4, t=torch.float32), RC=z(s.B * 16, 3, 128, t=torch.float32)); return y

    def load(s, y, b, S, conv, n):
        u = slice(b * 16, b * 16 + 16); y['SH'][u], y['SL'][u], y['RC'][u] = encode(S.float()); y['HB'][u, 0] = n; y['HB'][u, 1] = 0; y['CV'][b, (n - 3 + torch.arange(3, device=s.dev)) % s.CR] = conv.T.contiguous()

    def dense(s, y): return Base.dense(s, dict(y, SH=tiles(decode(y['SH'], y['SL'], y['RC'])), LW=y['LW'][..., :2]))

    def verify(s, y, x, O, ns=None, n=None, off=None):
        ns = ns or s.B; rows = x.numel() // 8224; T = rows // ns; assert ns <= s.B and O.numel() == rows * 2048 and x.is_contiguous() and O.is_contiguous()
        if n is None: assert rows == ns * T and 1 <= T <= 8
        else: assert off is not None and n.dtype == off.dtype == torch.int32 and min(len(n), len(off)) >= ns
        s.lib.verify([x, y['cw'], y['A'], y['dt'], y['gn'], y['SH'], y['SL'], y['LK'], y['LD'], y['LW'], y['CV'], y['HB'], s.pos, O, s.act, n, off, y['RC']], ns, T, s.KL, s.CR, 0, s.minb)

    def move(s, ys, dst, src):
        for y in ys:
            for k in BUFS: m = 1 if k == 'CV' else 16; y[k][dst * m:dst * m + m] = y[k][src * m:src * m + m]
