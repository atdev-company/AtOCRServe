"""gdnz7: gdnz6 with a fold in one pass (gdnz7_core.cuh), 12 bits only: a fixed number of blocks works through all heads, taken from a queue, and loads the data of the next head while it computes the current one. Same state as gdnz5.
A step that does not fold reads all 12 stored bits of S; error of the state only. Same state format as gdnz5 and gdnz6: they can be exchanged between two steps.

    z.verify(y, x, O, ns=None)             # the same T for all slots: x [ns*T, 8224]
    z.verify(y, x, O, ns=None, off=off)    # uneven rows (docs/zero/rowbudget.md): off [ns+1] int32, slot b owns rows off[b] .. off[b+1]-1, 0 to 8 of them; rows from off[ns] on are padding and never read"""
import torch, gdnz5
from gdnz5 import encode, decode, BUFS, Lib, HERE


def pack(n): return torch.cat([n.new_zeros(1), n.cumsum(0)]).int()   # rows per slot -> off


class GdnzState(gdnz5.GdnzState):
    def __init__(s, B, KL=32, bits=12, minb=3, lib=None, dev='cuda', pos=None, act=None):
        super().__init__(B, KL, 4, minb, lib or Lib(HERE / 'build/gdnz7_lib.so'), dev, pos, act); s.bits = bits; assert B <= 256 and bits == 12
        s.CT = torch.zeros(32 + 16 * 32, dtype=torch.int32, device=dev)   # the work queues: 16 counters and 16 flags (zero between calls), 16 lists. One kernel at a time per state object

    def verify(s, y, x, O, ns=None, off=None):
        ns = ns or s.B; rows = x.numel() // 8224; T = rows // ns; assert ns <= s.B and O.numel() == rows * 2048 and x.is_contiguous() and O.is_contiguous()
        assert (rows == ns * T and 1 <= T <= 8) if off is None else (off.dtype == torch.int32 and len(off) >= ns + 1)
        s.lib.verify([x, y['cw'], y['A'], y['dt'], y['gn'], y['SH'], y['SL'], y['LK'], y['LD'], y['LW'], y['CV'], y['HB'], s.pos, O, s.act, None, off, y['RC'], s.CT], ns, T, s.KL, s.CR, s.bits, s.minb)
