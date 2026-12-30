"""Drop-in replacement for `F.linear(h, W).argmax(-1)` on A100 (docs/zero/head.md).

  t = tables(W, calib)                           weight-side tables, once per kind of row (target / drafter)
  ScreenHead(t, M)                               drafter rows: small margin, approximate
  ScreenHead(t, M, T=T, exact=True)              target rows of M // T slots (row = slot * T + position): kappa-sigma certificate
  y = head(h)  /  head(h, guess)                 h [M, 1024] bf16 (output of the final norm); guess [M] int64 or None (< 0: no guess for that row)

Steps (fixed shapes, no host sync, CUDA-graph safe; all buffers are allocated in __init__):
  1. x = h A, int4 / sign codes of the queries                                           preph
  2. bound of every token's logit, best token per (row, vocabulary subset)               scan
  3. exact bf16 logit of the best winner (and the guess), list of the winners in reach   pick
  4. exact bf16 logits of the listed (row, token) pairs                                  rerank
  5. strict: the slices with a bound in reach again, tokens hidden by a better bound     spread, rescan, rerank
  6. decode                                                                              finish

Exactness (exact=True). Every token whose bound reaches the final line is rescored, so the result is that of F.linear + argmax, ties included, unless the bound of the maximum itself is too low: the bound is calibrated
(kap sigma of the int4 rounding error plus kap sigma of the bit count), not proven. Measured and expected rates on real rows: docs/zero/head.md 6.2 and RELEASE.json.
  Ties: logits are rounded to bf16 as in F.linear and the lowest id wins as in argmax; the line lies at least one bf16 step below the best logit, so tied tokens are always in reach.
  strict=False skips the second pass: then a token is also lost if another token of its vocabulary subset (slices * 8 per row) has a higher bound. Good enough for drafter rows (exact=False).
A guess is always rescored: a right guess is never missed. With T > 1, rows behind a row whose guess is beaten by an exact logit are dropped: they return the best token found so far and must not be used.
The second list is cut at its capacity (4,096 pairs per row, at least a million; the fullest of 842 real calls with 1,024 rows needed 163,000): np[1] > pairs.numel() after a call says that this happened; then hidden tokens can be lost.
"""
import math, torch, torch.nn.functional as F
try: from . import kern as K            # as zb.head.head (src on sys.path)
except ImportError: import kern as K


CALIB = str(__import__('pathlib').Path(__file__).resolve().parent / 'calib.pt')     # released, tested and frozen together with the code: 3+3 maps for target and drafter, rivals for the target (results/ZB/head/calib.pt is the older 4+4 file)


def neighbours(U, k=16):
    """k nearest token vectors of every token by cosine: the likeliest rivals for the same row"""
    n = F.normalize(U, dim=1).to(torch.bfloat16); r = []
    for i in range(0, len(n), 1024): c = n[i:i + 1024] @ n.t(); c[torch.arange(c.shape[0]), torch.arange(i, i + c.shape[0])] = -2; r.append(c.topk(k, 1).indices); del c
    return torch.cat(r)


def separate(perm, nb, S=108, rounds=400, seed=0):
    """Swap tokens inside their tile of 32 until no token shares a vocabulary subset (slice, column) with one of its rivals nb [V, k]: a subset only reports its best token."""
    V = len(perm); d = perm.device; g = torch.Generator(device=d).manual_seed(seed); perm = perm.clone(); nt = V // 32; sl = torch.bucketize(torch.arange(nt, device=d), torch.tensor([nt * s // S for s in range(1, S)], device=d), right=True); left = -1
    for it in range(rounds):
        pos = torch.empty_like(perm); pos[perm] = torch.arange(V, device=d); sub = sl[pos // 32] * 8 + pos % 8; c = (sub[nb] == sub[:, None]).any(1).nonzero()[:, 0]; left = len(c)
        if left == 0: break
        c = c[torch.randperm(left, device=d, generator=g)]; t = pos[c] // 32; first = torch.full((nt,), left, device=d).scatter_reduce_(0, t, torch.arange(left, device=d), 'amin'); c = c[first[first < left]]     # one move per tile and round
        a = pos[c]; b = a // 32 * 32 + torch.randint(0, 32, (len(c),), device=d, generator=g); x, y = perm[a].clone(), perm[b].clone(); perm[a], perm[b] = y, x
    return perm, left


def tile_order(gn, am, beta, hot=16384):
    """tiles of 32 tokens that share the residual norm gn closely, the int4 range am roughly, and the mean logit beta where possible"""
    o = gn.argsort(descending=True); V = len(o); rk = torch.arange(V, device=o.device); b1 = torch.where(rk < hot, rk // 128, 10 ** 4 + (rk - hot) // 2560)
    p = am[o].argsort(stable=True); p = p[b1[p].argsort(stable=True)]; o, b1 = o[p], b1[p]; st = torch.searchsorted(b1, b1); b2 = b1 * 1000 + (rk - st) // torch.where(b1 < 10 ** 4, 32, 320)
    p = beta[o].argsort(stable=True); p = p[b2[p].argsort(stable=True)]; return o[p].view(-1, 32)


def signature(w): return sum(x.double().square().sum().item() for x in w.split(8192))      # identifies the lm_head a placement was fitted for


def tables(W, calib, seed=0, nb=None, raw=False):
    """calib: one entry of the calibration file (calib.fit, calib.place). With a fitted placement ('perm') nb is not needed; without one the nearest vectors nb [V, k] are only kept apart"""
    d = W.device; w = W.float(); V, D = w.shape; assert V % 32 == 0 and D == 1024
    c = {k: (v.to(d) if torch.is_tensor(v) else v) for k, v in calib.items()}; wm = w.mean(0); U = w - wm; beta = U @ c['mean']; r = 64 * c['n4'] - 8; a = U @ c['A'][:, :r]; gn = (U.square().sum(1) - a.square().sum(1)).clamp(min=0).sqrt(); am = a.abs().amax(1)
    if 'perm' in c: r_ = float(signature(w) / c['sig']); assert abs(r_ - 1) < .05, 'this calibration belongs to another lm_head'; perm = c['perm'].long(); o = perm.view(-1, 32); nt = len(o); left = f"expected hidden maxima per million rows {c['hidden']:.0f}"
    else:
        g = torch.Generator().manual_seed(seed); o = tile_order(gn, am, beta); nt = len(o); o = o[torch.randperm(nt, generator=g).to(d)]; o = o.gather(1, torch.rand(nt, 32, generator=g).argsort(1).to(d)); perm, left = separate(o.reshape(-1), neighbours(U) if nb is None else nb, seed=seed); o = perm.view(-1, 32); left = f'rivals left {left}'
    da = am[o].amax(1) / 7.49; ref = da.median().item(); ex = lambda x: x.repeat_interleave(32)                                                       # int4 step per tile: nothing clips
    B = (beta[perm] / (ex(da) * c['D0'])).round(); Bm = B.view(-1, 32).mean(1).round(); b = (B - ex(Bm)).clamp(-56, 56); dg = torch.floor((b[:, None] + torch.arange(8, device=d)) / 8)      # 8 digits that sum to b
    a4 = torch.cat([(a[perm] / ex(da)[:, None]).round().clamp(-7, 7), dg], 1); s1 = (U @ c['A'][:, r:])[perm]
    GG = torch.stack([(256 * da / ref).round() * 1024, (1024 * gn[o].mean(1)).round(), Bm, torch.zeros_like(Bm)], 1).int().contiguous()
    t = dict(W=W, wm=wm.contiguous(), perm=perm.int().contiguous(), TB=K.frag_b(torch.cat([K.words4(a4), K.words1(s1)], 1)), GG=GG, nt=nt, c=c, ref=ref, MB=(c['mean'] @ c['A']).contiguous(), Bq=c['A'].t().to(W.dtype).contiguous(),
             info=f"{left}, clipped mean-logit digits {(B - ex(Bm)).abs().gt(56).sum().item()}, residual norm spread inside a tile: worst {((gn[o].amax(1) / gn[o].amin(1)).max().item() - 1) * 100:.1f}%, median {((gn[o].amax(1) / gn[o].amin(1)).median().item() - 1) * 100:.2f}%")
    if raw: t.update(a4=a4, s1=s1 > 0, gn=gn, am=am, beta=beta)
    return t


def margins(c, k):
    """accumulator starts: k sigma of the int4 rounding error (both vectors use steps of about max / 7.49: rms of 248 digits 2.5) and of the bit count"""
    return round(k * math.sqrt((64 * c['n4'] - 8) * 2 * 2.5 ** 2 / 12)), round(-128 * c['n1'] + k * math.sqrt(256 * c['n1']) / 2)


# (int4 chunks, sign chunks) -> smallest M: (row groups per warp, token ring, warps per block, slices), fastest total call measured by bench/zb_head_final_run.py among 1, 2 and 4 groups (so that any M that is a multiple of 64 fills whole warps)
SHAPE = {(3, 3): {640: (2, 4, 4, 108), 448: (4, 2, 2, 108), 320: (2, 4, 4, 108), 160: (1, 4, 4, 108), 0: (1, 4, 4, 216)}, (4, 4): {320: (4, 2, 2, 108), 160: (2, 4, 2, 108), 0: (2, 4, 2, 216)}}


class ScreenHead:
    def __init__(s, t, M, T=1, exact=False, strict=None, shape=None, kap=None, parts=None, alloc=torch.zeros):
        """M rows: a multiple of 16 (the caller pads, plug.py does) and of T. strict (default: = exact): also rescore every token that a better bound of its own subset hides.
        alloc: allocator of all buffers (the self test passes one with guard zones)"""
        d = t['W'].device; s.t, s.M, s.T, s.c = t, M, T, t['c']; c = s.c; s.strict = exact if strict is None else strict; z = lambda *a, y=torch.int32: alloc(a, device=d, dtype=y); assert M > 0 and M % 16 == 0 and M % T == 0 and M <= 16384, f'{M} rows: pad to a multiple of 16 and of T = {T}'
        s.shape = shape or next((*v[:3], 216 if exact and not s.strict else v[3]) for k, v in SHAPE[(c['n4'], c['n1'])].items() if M >= k); S = s.shape[3]      # exact but not strict: twice the subsets, half as many hidden maxima
        s.k4, s.hb = margins(c, kap if kap is not None else c['kap'] if exact else c['kap_draft']); s.pw, s.parts = max(4, T), parts or (4 if M > 512 else 8)                    # parts: pieces of a slice in the second pass (measured best)
        s.QA, s.SQ, s.RK, s.PQ, s.OUT = z(M // 16, 32, c['n4'] + c['n1'], 4), z(M // 16, 32, 4), z(M, y=torch.float32), z(M // 16, 32, 2), z(M, S, 8); s.KQ = z(2, 4).copy_(torch.tensor([[s.k4] * 4, [s.hb] * 4])); s.best, s.pairs, s.np, s.nc, s.Y = z(M, y=torch.long), z(max(M * 4096, 4 * t['nt'] * 32) if s.strict else M * S * 8), z(4), z(M), z(M, y=torch.long)      # strict: real rows bring 50 pairs on average, but a single uncertain one can bring 25,000
        s.MU, s.TH, s.BK, s.BN, s.IT = (z(M, y=torch.float32), z(M), z(S, M), z(S), z(S * (M // 16))) if s.strict else (None,) * 5; s.n1, s.n2 = s.np[0:1], s.np[1:2]      # np = lengths: pairs of the first pass, of the second pass, work items of the second pass

    def __call__(s, h, guess=None):
        t, c = s.t, s.c; QG, R, nw, _ = s.shape; codes = (s.QA, s.SQ, s.PQ, t['TB'], t['GG'], s.KQ); assert h.shape == (s.M, 1024) and h.dtype == torch.bfloat16 and h.is_contiguous(), f'h {tuple(h.shape)} {h.dtype}, expected contiguous bf16 ({s.M}, 1024)'
        assert guess is None or (guess.shape == (s.M,) and guess.dtype == torch.long and guess.is_contiguous())
        K.preph(F.linear(h, t['Bq']), t['MB'], h, c['mean'], c['n4'], c['n1'], c['D0'], 1 / t['ref'], c['w1'], 0., s.QA, s.SQ, s.RK, s.PQ, s.np); K.scan(c['n4'], c['n1'], QG, R, *codes, s.OUT, nw)
        K.pick(s.OUT, t['nt'], t['perm'], h, t['W'], guess, t['wm'], s.RK, c['slack'], s.best, s.pairs, s.np, s.nc, s.T, nw=s.pw, MU=s.MU, BN=s.BN); K.rerank(s.pairs, s.n1, t['perm'], h, t['W'], s.best)
        if s.strict: K.spread(s.OUT, s.MU, s.RK, c['slack'], s.T, guess, t['nt'] * 32, s.best, s.TH, s.BK, s.BN, s.IT, s.np, nw=s.pw); K.rescan(c['n4'], c['n1'], *codes, s.OUT, s.TH, s.BK, s.BN, s.IT, s.np, s.pairs, s.parts); K.rerank(s.pairs, s.n2, t['perm'], h, t['W'], s.best)
        K.finish(s.best, s.Y); return s.Y


def emulate(t, h, kap):
    """the integer keys of preph + scan for all tokens (tables built with raw=True), for tests: (keys [m, V] in permuted token order without the code bits, RK)"""
    c = t['c']; r = 64 * c['n4'] - 8; n = 256 * c['n1']; x = h.float() @ c['A'] - t['MB']; s = (c['D0'] * 7.49 / x[:, :r].abs().amax(1)).floor().clamp(1, 7); k4, hb = margins(c, kap); q = torch.cat([(x[:, :r] * (s / c['D0'])[:, None]).round().clamp(-7, 7), s[:, None].expand(-1, 8)], 1)
    RK = s / c['D0'] / t['ref']; PW = (c['w1'] * x[:, r:].norm(dim=1) * RK * 256).round().long(); GG = t['GG'].long().repeat_interleave(32, 0); sg = lambda v: torch.where(v > 0, 1., -1.)
    ag = ((sg(x[:, r:]) @ sg(t['s1'].float() - .5).t()) / 2).long() + n // 2; return ((q @ t['a4'].t()).long() + GG[:, 2] * s.long()[:, None] + k4) * GG[:, 0] + (ag + hb) * ((PW[:, None] * GG[:, 1]) & ~1023), RK
