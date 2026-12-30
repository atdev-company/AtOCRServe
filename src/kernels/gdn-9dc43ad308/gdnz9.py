"""gdnz9: the exact GDN kernel gdnz3 as a pipeline (gdnz9_core.cuh). Same state (residual 16 bits), same arithmetic in the same order: outputs and state are bit-identical to gdnz3 (GPU, bench/zb_gdn-decode_same.py: 64 million
outputs, 26,000 folds, T 1 to 8, prefixes of the slots, uneven rows), so the two can be exchanged between any two steps. Loads, moves and buffers of a slot stay as they are; the state object only has the queue CT in addition.
CR (length of the conv ring) must be 16. A fixed number of blocks works through all heads and loads the data of the next head while it computes the current one. One kernel at a time per state object.

    z.verify(y, x, O, ns=None)             # the same T for all slots: x [ns*T, 8224], T 1..8, at most 256 slots
    z.verify(y, x, O, ns=None, off=off)    # uneven rows: off [ns+1] int32, slot b owns rows off[b] .. off[b+1]-1, 0 to 8 of them; rows from off[ns] on are padding and never read (gdnz6.pack)"""
import torch, gdnz3
from gdnz3 import BUFS, Lib
from gdnz2 import HERE


def pack(n): return torch.cat([n.new_zeros(1), n.cumsum(0)]).int()   # rows per slot -> off


class GdnzState(gdnz3.GdnzState):
    def __init__(s, B, KL=32, rb=16, minb=3, lib=None, dev='cuda', pos=None, act=None):
        super().__init__(B, KL, rb, minb, lib or Lib(HERE / 'build/gdnz9_lib.so'), dev, pos, act); assert B <= 256 and rb == 16
        s.CT = torch.zeros(32 + 16 * 32, dtype=torch.int32, device=dev)   # the work queues: 16 counters and 16 flags (zero between calls), 16 lists. One kernel at a time per state object

    def verify(s, y, x, O, ns=None, off=None):
        ns = ns or s.B; rows = x.numel() // 8224; T = rows // ns; assert ns <= s.B and O.numel() == rows * 2048 and x.is_contiguous() and O.is_contiguous()
        assert (rows == ns * T and 1 <= T <= 8) if off is None else (off.dtype == torch.int32 and len(off) >= ns + 1)
        s.lib.verify([x, y['cw'], y['A'], y['dt'], y['gn'], y['SH'], y['SL'], y['LK'], y['LD'], y['LW'], y['CV'], y['HB'], s.pos, O, s.act, None, off, s.CT], ns, T, s.KL, s.CR, s.rb, s.minb)
