"""GPU side of the candidate selector (sel.cu): tables, buffers and the per-step call.
  s = Selector(B, K, export(net), W)          net: Net2 of selector2.py (8 list candidates + 2 page candidates, 18 features, 16 wide); W: head matrix [V, 1024] bf16
  tok, conf = s(I, L, Z, H, hist, n, act)     I, L [B (K-1), 8]: the drafter's best tokens and logit - Z; Z [B (K-1)]: logsumexp of the 12 best logits (all three from top8.cu); H [B (K-1), 1024] bf16 block states;
                                              hist [B, cap] int32, n [B] int32: tokens of the page so far, the last one is the known token (the engine keeps both, hooks.py)
tok [B, K-1] int64 = the draft, conf [B, K-1] = the selector's probability of each choice given that everything before it is right (input of a row scheduler)."""
import numpy as np, torch
V = 248320; MUL = 0x9E3779B97F4A7C15
def export(M):
    """Net2 -> dict of tensors"""
    n = M.net; return dict(lin=M.w.float(), mu=M.mu.float(), isd=1 / M.sd.float(), W0=n[0].weight.detach().clone(), b0=n[0].bias.detach().clone(), W1=n[2].weight.detach().clone(), b1=n[2].bias.detach().clone(), W2=n[4].weight.detach()[0].clone(), b2=float(n[4].bias.detach()))
def pair_table(path=__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'sel_pairs.npz')):
    """open-addressing hash table (prev, next) -> log(count / p(next) + 20)"""
    z = np.load(path); k, c, u = z['k'].astype(np.int64), z['c'].astype(np.float64), z['uni'].astype(np.float64); M = u.sum(); pu = (u + .5) / M; val = np.log(c / pu[k % V] + 20).astype(np.float32); bits = int(np.ceil(np.log2(len(k) * 1.6))); size = 1 << bits; hk = np.full(size, -1, np.int64); hv = np.zeros(size, np.float32)
    h = ((k.astype(np.uint64) * np.uint64(MUL)) >> np.uint64(32)).astype(np.int64) & (size - 1); todo = np.arange(len(k)); d = 0
    while len(todo):                                                    # linear probing, all keys in rounds; the first key in the list wins a free cell
        p = (h[todo] + d) & (size - 1); free = hk[p] < 0; _, first = np.unique(np.where(free, p, -1 - np.arange(len(p))), return_index=True); w = first[free[first]]; hk[p[w]] = k[todo[w]]; hv[p[w]] = val[todo[w]]; m = np.ones(len(todo), bool); m[w] = False; todo = todo[m]; d += 1
    return dict(lu=np.log((u + 1) / M).astype(np.float32), la=np.log(u + 20).astype(np.float32), hk=hk, hv=hv, probes=d)
_pairs = {}
class Selector:
    def __init__(s, B, K, w, W, dev='cuda', kernel='sel'):
        from build_ext import get; s.m = get(kernel); g = lambda x: torch.as_tensor(x).contiguous().to(dev)
        if not _pairs: _pairs.update({k: g(q) for k, q in pair_table().items() if k != 'probes'})
        assert w['lin'].shape == (K - 1, 18), 'selector weights are for another block length'; s.tab = [_pairs[k] for k in ('lu', 'la', 'hk', 'hv')] + [g(w[k]) for k in ('lin', 'mu', 'isd', 'W0', 'b0', 'W1', 'b1', 'W2')]; s.b2, s.W = w['b2'], W; assert W.dtype == torch.bfloat16 and W.is_contiguous()
        s.tok = torch.zeros(B, K - 1, dtype=torch.long, device=dev); s.conf = torch.zeros(B, K - 1, device=dev)
    def __call__(s, I, L, Z, H, hist, n, act=None): s.m.sel(I, L, Z, H, s.W, hist, n, act, s.tab, s.b2, s.tok, s.conf); return s.tok, s.conf
