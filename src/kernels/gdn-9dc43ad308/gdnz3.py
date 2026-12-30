"""gdnz3 (verified on the GPU, docs/zero/gdn-decode.md section 4): gdnz2 plus packed rows and calls that serve a prefix of the slots.

    z = GdnzState(B, pos=engine.len)              # residual rb = 16 bits per value of S (4 or 8 save memory, not time; 0 drifts on long pages). ONE allocation for the largest rung; ring geometry fixed (KL 32, CR 16), so T, packing and rung may change every step
    z.verify(y, x, O, ns=128)                     # fixed T: slots 0..127, x [128*T, 8224], T = rows / ns (1..8)
    z.verify(y, x, O, ns=256, n=n, off=off)       # packed: slot i owns rows off[i] .. off[i]+n[i]-1 (n int32, 0..8, 0 = slot skipped); rows beyond sum(n) are padding
    off = pack(n)                                 # exclusive prefix sum
Commit as before: the caller adds the accepted count to pos. Slots outside the prefix, or with n = 0, are not touched."""
import ctypes, torch, gdnz2
from gdnz2 import tiles, untile, HERE, bf
BUFS = ('SH', 'SL', 'LK', 'LD', 'LW', 'CV', 'HB')


def pack(n): return (n.cumsum(0) - n).int()


def _last_place(h):   # value of the last place of fp16 numbers
    return torch.ldexp(torch.ones((), dtype=torch.float32, device=h.device), ((h.view(torch.int16).int() >> 10) & 31).clamp(min=1) - 25)


def res_enc(t, h, rb):   # t [..., 32, 8] fp32 (tile order), h = t.half() -> bytes [..., 32, rb], same format as Res<RB> in gdnz3_core.cuh
    if rb == 16: return ((t - h.float()) * 4096).half().view(torch.uint8)
    m = 1 << (rb - 1); q = ((t - h.float()) / _last_place(h) * 2 ** rb).round().clamp(-m, m - 1).int() & (2 ** rb - 1)
    return q.to(torch.uint8) if rb == 8 else (q[..., 0::2] | q[..., 1::2] << 4).to(torch.uint8)


def res_dec(b, h, rb):   # -> fp64 residual [..., 32, 8]
    if rb == 16: return b.view(torch.float16).double() / 4096
    q = b.view(torch.int8).int() if rb == 8 else torch.stack([b.int() & 15, b.int() >> 4], -1).flatten(-2)
    q = q if rb == 8 else torch.where(q > 7, q - 16, q); return q.double() * _last_place(h).double() / 2 ** rb


class Lib:
    def __init__(s, path=None): s.l = ctypes.CDLL(str(path or HERE / 'build/gdnz3_lib.so'))
    def verify(s, ts, ns, T, KL, CR, res, minb):
        p = (ctypes.c_void_p * len(ts))(*[t.data_ptr() if t is not None else None for t in ts])
        rc = s.l.gdnz_verify(p, ns, T, KL, CR, int(res), minb, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream if ts[0].is_cuda else None)); assert rc == 0, ('no kernel for' if rc < 0 else f'launch failed, CUDA error {rc - 1000}', T, KL, CR)


class GdnzState(gdnz2.GdnzState):
    def __init__(s, B, KL=32, rb=16, minb=4, lib=None, dev='cuda', pos=None, act=None): super().__init__(B, 8, KL, False, minb, lib or Lib(), dev, pos, act); s.CR = 16; s.rb = rb

    def layer(s, *a, **k):
        y = super().layer(*a, **k); y['SL'] = torch.zeros(s.B * 16, 64, 32, s.rb, dtype=torch.uint8, device=s.dev) if s.rb else None; return y

    def load(s, y, b, S, conv, n):
        super().load(y, b, S, conv, n); u = slice(b * 16, b * 16 + 16); t = tiles(S.float())
        if s.rb: y['SL'][u] = res_enc(t, t.half(), s.rb)

    def dense(s, y):
        hi = y['SH']; y = dict(y, SH=hi.double() + res_dec(y['SL'], hi, s.rb)) if s.rb else y; return super().dense(y)

    def verify(s, y, x, O, ns=None, n=None, off=None):
        ns = ns or s.B; rows = x.numel() // 8224; T = rows // ns; assert ns <= s.B and O.numel() == rows * 2048 and x.is_contiguous() and O.is_contiguous()
        if n is None: assert rows == ns * T and 1 <= T <= 8
        else: assert off is not None and n.dtype == off.dtype == torch.int32 and min(len(n), len(off)) >= ns
        s.lib.verify([x, y['cw'], y['A'], y['dt'], y['gn'], y['SH'], y['SL'], y['LK'], y['LD'], y['LW'], y['CV'], y['HB'], s.pos, O, s.act, n, off], ns, T, s.KL, s.CR, s.rb, s.minb)

    def move(s, ys, dst, src):
        """copy slot src to slot dst in every layer (to close a hole before stepping down a rung); pos is the caller's"""
        for y in ys:
            for k in BUFS:
                if y[k] is not None: m = 1 if k == 'CV' else 16; y[k][dst * m:dst * m + m] = y[k][src * m:src * m + m]
