"""ctypes access to hscan.cu and the pre-shuffled fragment layouts of mma.m16n8 (see the .cu header)."""
import ctypes, subprocess, torch
from pathlib import Path
D = Path(__file__).resolve().parent; _libs = {}; UNIT = 262144.   # key units per score unit


def lib(n='hscan'):
    if n not in _libs:
        so = D / f'build/lib{n}.so'
        if not so.exists() or so.stat().st_mtime < (D / f'{n}.cu').stat().st_mtime: subprocess.run(['bash', str(D / 'build.sh'), n], check=True, stdout=subprocess.DEVNULL)
        torch.cuda.init(); _libs[n] = ctypes.CDLL(str(so))
    return _libs[n]


p = lambda t: ctypes.c_void_p(t.data_ptr() if t is not None else 0)
stream = lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
f = ctypes.c_float


def ck(rc):
    if rc: raise RuntimeError(f'cuda error or unsupported variant: {rc}')


def words4(x):     # small ints [N, 64 NC] in [-7, 7] -> [N, NC, 8] int32 words of 8 nibbles
    x = x.to(torch.int8); return ((x[:, 0::2] & 15) | (x[:, 1::2] << 4)).to(torch.int8).contiguous().view(torch.int32).view(x.shape[0], -1, 8)


def words1(x):     # signs [N, 256 NC] (positive = 1) -> [N, NC, 8] int32 words
    b = (x > 0).view(x.shape[0], -1, 32).long(); w = (b << torch.arange(32, device=x.device)).sum(-1); return (w - ((w >> 31) << 32)).int().view(x.shape[0], -1, 8)


def frag_b(w):     # token words [8 G, NC, 8] -> TB [G, 32, NC, 2]
    G, NC = w.shape[0] // 8, w.shape[1]; return w.view(G, 8, NC, 2, 4).permute(0, 1, 4, 2, 3).reshape(G, 32, NC, 2).contiguous()


def frag_a(w):     # query words [16 Mg, NC, 8] -> QA [Mg, 32, NC, 4]
    Mg, NC = w.shape[0] // 16, w.shape[1]; return w.view(Mg, 2, 8, NC, 2, 4).permute(0, 2, 5, 3, 4, 1).reshape(Mg, 32, NC, 4).contiguous()


def preph(X, MB, H, mean, n4, n1, D0, ida, w1, b2, QA, SQ, RK, PQ, np, nw=4): ck(lib().hs_preph(p(X), p(MB), p(H), p(mean), X.shape[0], n4, n1, f(D0), f(ida), f(w1), f(b2), p(QA), p(SQ), p(RK), p(PQ), p(np), nw, stream()))


def scan(n4, n1, QG, R, QA, SQ, PQ, TB, GG, KQ, OUT, nw):
    Mg, S = QA.shape[0], OUT.shape[1]; assert QA.shape == (Mg, 32, n4 + n1, 4) and SQ.shape == (Mg, 32, 4) and PQ.shape == (Mg, 32, 2) and OUT.shape == (Mg * 16, S, 8) and TB.shape == (GG.shape[0] * 4, 32, n4 + n1, 2) and GG.shape[0] <= 256 * S
    ck(lib().hs_scan(n4, n1, QG, R, p(QA), p(SQ), p(PQ), p(TB), p(GG), p(KQ), GG.shape[0], Mg, p(OUT), S, nw, stream()))


def lanes(SC, PW):
    """per-lane copies of the row constants: SQ [Mg, 32, 4] = {s, s, s', s'}, PQ [Mg, 32, 2] (row of lane l: l >> 2 and + 8)"""
    a, b = SC.view(-1, 2, 8).repeat_interleave(4, 2), PW.view(-1, 2, 8).repeat_interleave(4, 2); return torch.stack([a[:, 0], a[:, 0], a[:, 1], a[:, 1]], 2).contiguous(), torch.stack([b[:, 0], b[:, 1]], 2).contiguous()


def pick(OUT, tiles, perm, H, W, guess, wm, RK, slack, best, pairs, np, nc=None, T=1, rnd=1, nw=4, MU=None, BN=None):
    """best exact logit of {best winner, guess} -> best [M] int64 keys; every other subset winner whose bound reaches it -> pairs (nw must be a multiple of T). Strict mode: MU [M] receives the mean logits, BN [S] is cleared"""
    M, S = OUT.shape[:2]; assert nw % T == 0 and nw <= 16 and M % T == 0 and M <= 16384 and H.shape == (M, 1024) and best.shape == (M,) and RK.shape == (M,) and pairs.numel() >= M * S * 8 and np.numel() == 4 and (guess is None or guess.shape == (M,)) and (MU is None or MU.shape == (M,)) and (BN is None or BN.shape == (S,))
    ck(lib().hs_pick(p(OUT), OUT.shape[1], tiles, OUT.shape[0], p(perm), p(H), p(W), p(guess), p(wm), p(RK), f(slack), rnd, T, p(best), p(pairs), p(np), p(nc), p(MU), p(BN), nw, stream()))


def rerank(pairs, np, perm, H, W, best, rnd=1, blocks=864, nw=4): ck(lib().hs_rerank(p(pairs), p(np), pairs.numel(), p(perm), p(H), p(W), rnd, p(best), blocks, nw, stream()))      # np: where the length of this list is


def spread(OUT, MU, RK, slack, T, guess, V, best, TH, BK, BN, IT, np, rnd=1, nw=4):
    """rows -> buckets BK [S, M] (sizes BN [S]) of the slices in which a winner reaches the row's line TH [M]; work items IT (length np[2]), one per 16 rows of a bucket"""
    M, S = OUT.shape[:2]; assert OUT.shape == (M, S, 8) and all(x.shape == (M,) for x in (MU, RK, best, TH)) and BK.shape == (S, M) and BN.shape == (S,) and IT.numel() >= S * ((M + 15) // 16) and np.numel() == 4 and nw % T == 0 and nw <= 16 and M % T == 0 and (guess is None or guess.shape == (M,))
    ck(lib().hs_spread(p(OUT), S, M, p(MU), p(RK), f(slack), rnd, T, p(guess), V, p(best), p(TH), p(BK), p(BN), p(IT), p(np), nw, stream()))


def rescan(n4, n1, QA, SQ, PQ, TB, GG, KQ, OUT, TH, BK, BN, IT, np, pairs, parts=4, blocks=432, nw=4):
    """second pass over the work items: tokens that lost inside their subset although their bound reaches the row's line -> pairs (length np[1]; entries beyond the capacity are dropped, np[1] > pairs.numel() tells)"""
    M, S = OUT.shape[:2]; assert QA.shape == (M // 16, 32, n4 + n1, 4) and SQ.shape == (M // 16, 32, 4) and PQ.shape == (M // 16, 32, 2) and TB.shape == (GG.shape[0] * 4, 32, n4 + n1, 2) and TH.shape == (M,) and BK.shape == (S, M) and BN.shape == (S,) and np.numel() == 4 and M <= 16384 and nw <= 4
    ck(lib().hs_rescan(n4, n1, p(QA), p(SQ), p(PQ), p(TB), p(GG), p(KQ), GG.shape[0], S, parts, p(OUT), p(TH), p(BK), p(BN), p(IT), M, p(np), p(pairs), pairs.numel(), blocks, nw, stream()))


def finish(best, Y): assert best.shape == Y.shape; ck(lib().hs_finish(p(best), Y.shape[0], p(Y), stream()))


def key_pos(OUT, tiles):
    """token position (in the permuted vocabulary) of every key of OUT [M, S, 8]"""
    S = OUT.shape[1]; dv = OUT.device; return ((torch.arange(S, device=dv).long() * tiles // S)[None, :, None] * 4 + (OUT & 1023).long()) * 8 + torch.arange(8, device=dv)[None, None]
