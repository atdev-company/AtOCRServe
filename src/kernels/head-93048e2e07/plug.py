"""How ScreenHead plugs into src/spec_engine.py (used by bench/zb_head_engine_run.py without editing that file).
  verify : e.fhead = VerifyHead(...)      -> `yt = s.fhead(n).view(B, T)` already exists in SpecDecoder._verify
  drafter: replace the last lines of _draft_rope
               lg = hid @ s.dhead.t(); s.drafts[:, :s.T - 1].copy_(s.dvid[lg.argmax(-1)])
           by  s.drafts[:, :s.T - 1].copy_(s.dhd(hid.reshape(-1, 1024)).view(B, s.T - 1))"""
import inspect, torch
try: from .head import ScreenHead
except ImportError: from head import ScreenHead


class VerifyHead:
    """rows of slot b: T verify positions; the guess of row j < T - 1 is drafts[b, j], the last row has none. B * T is padded to a multiple of 16 rows with copies of real slots"""
    def __init__(s, e, t, **k):
        s.e, s.n = e, e.B * e.T; s.M = s.n
        while s.M % 16: s.M += e.T
        s.h = ScreenHead(t, s.M, T=e.T, exact=True, **k); s.g = torch.full((s.M // e.T, e.T), -1, dtype=torch.long, device='cuda')
        if s.M > s.n: s.x = torch.zeros(s.M, 1024, device='cuda', dtype=torch.bfloat16); s.ix = torch.arange(s.M, device='cuda') % s.n
    def __call__(s, n):
        s.g[:s.e.B, :-1].copy_(s.e.drafts); n = n.contiguous()
        if s.M > s.n: torch.index_select(n, 0, s.ix, out=s.x); n = s.x                     # copied slots keep guess -1: they only cost time, never a wrong skip
        return s.h(n, s.g.view(-1))[:s.n]


class DraftHead:
    """B * (T - 1) rows, padded to a multiple of 16 by repeating real rows (a zero row has no winner: every token would be in reach and be rescored)"""
    def __init__(s, e, t, **k):
        s.n = e.B * (e.T - 1); s.M = -(-s.n // 16) * 16; s.h = ScreenHead(t, s.M, exact=False, **k)
        if s.M > s.n: s.x = torch.zeros(s.M, 1024, device='cuda', dtype=torch.bfloat16); s.ix = torch.arange(s.M, device='cuda') % s.n
    @torch._dynamo.disable
    def __call__(s, h):
        h = h.contiguous()
        if s.M > s.n: torch.index_select(h, 0, s.ix, out=s.x); h = s.x
        return s.h(h)[:s.n]


def patch_drafter(cls):
    """test harness only: rebuild SpecDecoder._draft_rope with the drafter head replaced"""
    import textwrap; f = cls._draft_rope; src = textwrap.dedent(inspect.getsource(f)); a, b = "lg = hid @ s.dhead.t()", "s.drafts[:, :s.T - 1].copy_(s.dvid[lg.argmax(-1)])"; assert a in src and b in src
    src = src.replace(a, "lg = None").replace(b, "s.drafts[:, :s.T - 1].copy_(s.dhd(hid.reshape(-1, 1024)).view(B, s.T - 1))"); ns = {}; exec(compile(src, 'draft_rope_patched', 'exec'), f.__globals__, ns); cls._draft_rope = ns['_draft_rope']
