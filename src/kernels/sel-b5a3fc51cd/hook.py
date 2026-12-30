"""Plugs the candidate selector into the integrated engine without touching its files (sys.path needs src/zb/drafting): a view's draft head (Rows64, src/zb/system/hooks.py) is replaced by a callable that scans as before, takes the eight best
tokens per row (top8.cu) and walks them with the selector (sel.cu).  Drafts change, the output cannot: every token is still verified.
  from hook import attach;  attach(view, weights)      view: HView with the 'head' hook; hist / hn hold the page's tokens, the last one is the known token"""
import torch, torch.nn.functional as F
from build_ext import get
from select_gpu import Selector
class DraftSelect:
    NC = 32                                                             # winners rescored per row: T8 5.53 against 5.57 with exact lists, 0.09 ms for 1,792 rows (bench/zb_drafting_top8gpu.py)
    def __init__(s, v, w):
        import kern as K; s.v, s.d, s.K = v, v.dhd, K; z = lambda *a, t=torch.float32: torch.zeros(*a, dtype=t, device='cuda'); M = s.d.M; s.t8 = get('top8'); s.I, s.L, s.Z = z(M, 8, t=torch.int32), z(M, 8), z(M); s.sel = Selector(v.B, v.T, w, s.d.h.t['W'])
    @torch._dynamo.disable
    def __call__(s, h):
        d, v = s.d, s.v; h = h.contiguous()
        if d.x is not None: torch.index_select(h, 0, d.ix, out=d.x); h = d.x
        q, t, c, K = d.h, d.h.t, d.h.c, s.K; n = v.B * (v.T - 1); x = F.linear(h, t['Bq'])                       # the head's own query codes and scan, then its last steps are replaced
        if hasattr(q, 'SQ'): QG, R, nw, _ = q.shape; K.preph(x, t['MB'], h, c['mean'], c['n4'], c['n1'], c['D0'], 1 / t['ref'], c['w1'], 0., q.QA, q.SQ, q.RK, q.PQ, q.np); z = (q.QA, q.SQ, q.PQ, t['TB'], t['GG'], q.KQ, q.OUT, nw); K.scan(c['n4'], c['n1'], QG, R, *z) if hasattr(K, 'scan') else K.scan2(c['n4'], c['n1'], QG, R, 0, *z)      # scan: released head (head-93048e2e07 and later); scan2: the same kernel in src/zb/head/exp
        else: QG, U, nw = q.shape; K.preph(x, t['MB'], c['n4'], c['n1'], c['D0'], 1 / t['ref'], c['w1'], q.QA, q.SC, q.RK, q.PW, None); K.scanh(c['n4'], c['n1'], QG, U, q.QA, q.SC, q.PW, t['TB'], t['GG'], q.k4, q.hb, q.OUT, nw)      # releases up to head-c95510e980
        s.t8.top8(q.OUT, t['nt'], t['perm'], h, t['W'], s.I, s.L, s.Z, s.NC); return s.sel(s.I[:n], s.L[:n], s.Z[:n], h, v.hist, v.hn, v.act)[0].view(-1)
def attach(v, w):
    if not isinstance(v.dhd, DraftSelect): v.dhd = DraftSelect(v, w)
    return v.dhd
def view(weights):
    """view class for Ladder(P, kbs, rungs, view=view(weights)): every rung gets the selector before its CUDA graph is captured.  weights: {T: dict}; rungs whose T has no weights keep the plain head"""
    import hooks as H
    class SelView(H.HView):
        def __init__(s, *a, **k):
            super().__init__(*a, **k)
            if s.T in weights and s.dhd is not None: attach(s, weights[s.T])
    return SelView
