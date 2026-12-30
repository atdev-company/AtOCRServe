"""Calibration of ScreenHead from hidden states of training-pool pages. Only label-free statistics of h (mean, covariance) shape the codes; the exact argmax of the calibration
rows enters through one scalar, w1 = logits per agreeing bit, |x1| and residual token norm."""
import math, torch


def orth(m, n, g):     # m x n, orthonormal columns in blocks of m
    return torch.cat([torch.linalg.qr(torch.randn(m, m, generator=g))[0][:, :min(m, n - i)] for i in range(0, n, m)], 1)


def fit(W, H, n4=3, n1=3, kap=3., kap_draft=1., slack=.5, seed=1, C=None, tok=None, ns=24000):
    """C: optional (mean, covariance) of H; tok: optional exact argmax of every row of H; ns: rows used for the scalars"""
    d = W.device; Wf = W.float(); U = Wf - Wf.mean(0); H = H.to(d); g = torch.Generator().manual_seed(seed)
    mean = H.float().mean(0) if C is None else C[0]; Cv = sum((c.float() - mean).t() @ (c.float() - mean) for c in H.split(65536)) / len(H) if C is None else C[1]
    e, Q = torch.linalg.eigh(Cv.double()); e, Q = e.flip(0).clamp(min=0), Q.flip(1).float(); r, n = 64 * n4 - 8, 256 * n1; A = torch.cat([Q[:, :r] @ orth(r, r, g).to(d), Q[:, r:] @ orth(1024 - r, n, g).to(d)], 1)
    sel = torch.randperm(len(H), generator=g)[:ns].to(d); h = H[sel].float(); tok = tok.to(d)[sel] if tok is not None else torch.cat([(c @ U.t()).argmax(-1) for c in h.split(1024)]); u, hc = U[tok], h - mean
    x, a = hc @ A, u @ A; D0 = 6.4 / 7.49 * x[:, :r].abs().amax(1).median().item(); gn = (u.square().sum(1) - a[:, :r].square().sum(1)).clamp(min=0).sqrt()
    part = (x[:, :r] * a[:, :r]).sum(1); rest = (u * hc).sum(1) - part; ag = ((x[:, r:] > 0) == (a[:, r:] > 0)).float().sum(1) - n / 2; z = ag * x[:, r:].norm(dim=1) * gn; w1 = ((rest * z).sum() / (z * z).sum()).item(); sg = w1 * x[:, r:].norm(dim=1) * gn * math.sqrt(n) / 2
    return dict(mean=mean, A=A, n4=n4, n1=n1, D0=D0, w1=w1, kap=kap, kap_draft=kap_draft, slack=slack,
                info=f'int4 x{n4} + sign x{n1}: h energy in the int4 directions {(e[:r].sum() / e.sum()).item():.3f}, sigma of a true token {sg.mean().item():.2f} logits (sign part: (exact - estimate) / sigma mean {((rest - w1 * z) / sg).mean().item():.2f} std {((rest - w1 * z) / sg).std().item():.2f})')


# ---- placement of the tokens -----------------------------------------------------------------------------------------------------------------------------------------------
# A subset (slice, column) only reports its best bound, so the maximum of a row is lost when a token with a higher bound shares its subset. Bounds carry a margin that grows with the token's norm: a few hundred
# large-norm tokens (</ , - [ digits) do most of the hiding, and tile_order puts them side by side. The placement below keeps them away from the tokens they hide. It costs nothing at run time.
def hiding(t, H, tok, kap, soft=1.5, top=64, m=128):
    """statistics over calibration rows H [N, 1024] with exact argmax tok [N]: tokens whose bound is above the bound of the maximum (weight 1; 4^-d if d < soft logits below it; a row with n of them counts sqrt(n)).
    x, y, w: pairs and their expected events per row;  f, h: shares of every token as hidden maximum / as hiding token, for pairs not seen together;  lam: events per row of those pairs.  t: tables(raw=True)"""
    from head import emulate
    V = len(t['perm']); d = t['TB'].device; perm = t['perm'].long(); pos = torch.empty(V, dtype=torch.long, device=d); pos[perm] = torch.arange(V, device=d); f, h = torch.zeros(V, device=d), torch.zeros(V, device=d); tok = tok.to(d); K_, W_, R_ = [], [], []
    for i in range(0, len(H), m):
        k, RK = emulate(t, H[i:i + m].to(d), kap); a = tok[i:i + m]; ka = k.gather(1, pos[a][:, None]); v = k.topk(top, 1); del k; q = (ka - v.values) / (RK[:, None] * 262144.); b = perm[v.indices]; e = (q < soft) & (b != a[:, None])
        raw = torch.exp2(-2 * q.clamp(min=0)) * e; w = raw / raw.sum(1, keepdim=True).clamp(min=1).sqrt(); r = e.nonzero()[:, 0]; b, w, raw = b[e], w[e], raw[e]; f.index_add_(0, a[r], w); h.index_add_(0, b, w); K_.append(torch.minimum(a[r], b) * V + torch.maximum(a[r], b)); W_.append(w); R_.append(raw)
    u, j = torch.cat(K_).unique(return_inverse=True); w, n = (torch.zeros(len(u), device=d).index_add_(0, j, torch.cat(z)) for z in (W_, R_)); fr = torch.bincount(tok, minlength=V).float()
    return dict(x=u // V, y=u % V, w=w / n * ((n - .9).clamp(min=0) + .08 * n.clamp(max=1)) / len(H), f=.5 * f / f.sum() + .3 * fr / fr.sum() + .2 / V, h=.85 * h / h.sum() + .15 / V, lam=.7 * h.sum().item() / len(H))      # a pair seen once mostly never returns


def deal(o, h, share=.02, grp=4, last=512):
    """spread the hiding tokens of a crowded tile over the tiles of its residual-norm group (4 tiles): 8 columns cannot keep 32 of them apart"""
    o = o.clone()
    for b in range(0, last, grp):
        if h[o[b:b + grp]].sum(1).max() < share: continue
        x = o[b:b + grp].reshape(-1); x = x[h[x].argsort(descending=True, stable=True)]; r = torch.arange(len(x), device=o.device); o[b:b + grp] = x[torch.where(r // grp % 2 == 0, r % grp, grp - 1 - r % grp).argsort(stable=True)].view(grp, 32)
    return o


def arrange(o, nb, st, S=108, rounds=400, near=5e-8, seed=0):
    """swap tokens inside their tiles while that lowers the expected number of hidden maxima per row: sum over pairs in one subset of w (seen pairs) + near (nearest vectors) + lam f h (all others)"""
    d = o.device; nt = len(o); V = nt * 32; g = torch.Generator(device=d).manual_seed(seed); perm = o.reshape(-1).clone(); ar = torch.arange(V, device=d); sl = torch.bucketize(torch.arange(nt, device=d), torch.tensor([nt * s // S for s in range(1, S)], device=d), right=True); pos = torch.empty(V, dtype=torch.long, device=d); pos[perm] = ar; sT = sl[pos // 32]
    X, Y, w = torch.cat([st['x'], ar.repeat_interleave(nb.shape[1])]), torch.cat([st['y'], nb.reshape(-1)]), torch.cat([st['w'], torch.full((nb.numel(),), near, device=d)]); k = (sT[X] == sT[Y]) & (X != Y); X, Y, w = X[k], Y[k], w[k]; X, Y, w = torch.cat([X, Y]), torch.cat([Y, X]), torch.cat([w, w])
    f, h, lam = st['f'], st['h'], st['lam']; col = ar.view(nt, 32) % 8; best = (1e9, None); E0 = None
    for it in range(rounds):
        pos[perm] = ar; cx = pos % 8; sub = sT * 8 + cx; F_, H_ = torch.zeros(S * 8, device=d).index_add_(0, sub, f), torch.zeros(S * 8, device=d).index_add_(0, sub, h); E = (lam * ((F_ * H_).sum() - (f * h).sum()) + w[sub[X] == sub[Y]].sum() / 2).item(); E0 = E if E0 is None else E0
        if E < best[0]: best = (E, perm.clone())
        own = torch.nn.functional.one_hot(cx, 8).float(); M = torch.zeros(V * 8, device=d).index_add_(0, X * 8 + cx[Y], w).view(V, 8) + lam * (f[:, None] * (H_.view(S, 8)[sT] - h[:, None] * own) + h[:, None] * (F_.view(S, 8)[sT] - f[:, None] * own))      # cost of token x in column k of its slice
        C = M[perm].view(nt, 32, 8).gather(2, col[:, None].expand(nt, 32, 32)); g0 = C.diagonal(dim1=1, dim2=2); v, j = (C + C.transpose(1, 2) - g0[:, :, None] - g0[:, None, :]).view(nt, -1).min(1); t = ((v < -1e-12) & (torch.rand(nt, generator=g, device=d) < .25)).nonzero()[:, 0]      # best swap of every tile, a quarter of the tiles per round
        if len(t) == 0 and it > 40: break
        a, b = t * 32 + j[t] // 32, t * 32 + j[t] % 32; p, q = perm[a].clone(), perm[b].clone(); perm[a], perm[b] = q, p
    return best[1], E0, best[0]


def place(W, c, H, tok, kap, nb, seed=0):
    """calibration entry c plus a fitted placement of the vocabulary for heads that run with margin kap (H, tok: calibration rows and their exact argmax)"""
    from head import tables, tile_order, signature
    c = {k: v for k, v in c.items() if k not in ('perm', 'sig', 'hidden')}; t = tables(W, c, nb=nb, raw=True); st = hiding(t, H, tok, kap); o = deal(tile_order(t['gn'], t['am'], t['beta']), st['h']); d = o.device; nt = len(o); g = torch.Generator().manual_seed(seed)
    o = o[torch.randperm(nt, generator=g).to(d)]; o = o.gather(1, torch.rand(nt, 32, generator=g).argsort(1).to(d)); perm, e0, e1 = arrange(o, nb, st, seed=seed); assert bool((perm.sort().values == torch.arange(len(perm), device=d)).all())
    return {**c, 'perm': perm.int().cpu(), 'sig': signature(W.float()), 'hidden': e1 * 1e6, 'hidden_random': e0 * 1e6, 'pairs': len(st['x'])}
