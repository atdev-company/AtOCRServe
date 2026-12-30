"""Drafter step with merged kernels (draft.cu): rope drafter with image cross-attention, decode path of src/zb/system/hooks.py HView._draft_rope.  41 launches instead of 123 (cuBLAS adds up to 18 reduce kernels at few rows).

    d = Draft(D, dw, B, K, T, RL)         # once per rung: D = Drafter, dw = its norm weights (SpecDecoder.dw), RL = rows of the feature ring
    d(view)                               # view: tok len act dk dv stamp rc rs xz xl dhd drafts; writes view.drafts[:, :T-1]
    d.hidden(view)                        # the normalised rows 1 .. T-1 of every slot [B*(T-1), 1024], input of the head search

Same formulas and rounding points as the module code; q, k, v come from one product and the attention is computed in fp32 sums on tensor cores, so rows differ in the last bf16 bits.  Drafts only: the served text cannot change.
The block rows are no longer written into the ring (dk, dv, stamp): nothing reads rows >= len.  Slots with act = 0 are skipped."""
import ctypes, sys, torch, torch.nn.functional as F
from pathlib import Path
HERE = Path(__file__).resolve().parent; bf = torch.bfloat16; _lib = None


class DArg(ctypes.Structure): _fields_ = [(k, ctypes.c_void_p) for k in ('y', 'rk', 'rv', 'stamp', 'len', 'rc', 'rs', 'qw', 'kw', 'o', 'act')] + [('RL', ctypes.c_int), ('C', ctypes.c_int)]


def lib(path=None):
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(str(path or HERE / 'build/libdraft.so')); p, i = ctypes.c_void_p, ctypes.c_int
        _lib.d_setup.argtypes = [p] * 7 + [i, i, p]; _lib.d_norm.argtypes = [p] * 4 + [i, i, i, p]; _lib.d_attn.argtypes = [i, i, ctypes.POINTER(DArg), p]
    return _lib


_w = {}
def weights(D, dw):      # once per drafter, shared by all rungs
    if id(D) not in _w:
        f = lambda t: t.detach().float().contiguous(); m = D.mask.detach().to(bf)
        _w[id(D)] = dict(pos=f(D.pos.to(bf)), mask=m, qkv=[torch.cat([l.q.weight, l.k.weight, l.v.weight]).detach().to(bf).contiguous() for l in D.layers], qn=[f(l.qn.w) for l in D.layers], kn=[f(l.kn.w) for l in D.layers], emb=D.emb.detach().contiguous())
        assert D.emb.dtype == bf and D.rope and D.img and D.layers[0].h == 8 and D.layers[0].hd == 128 and D.emb.shape[1] == 1024
    return _w[id(D)]


class Draft:
    def __init__(s, D, dw, B, K, T, RL, fused=None, path=None, products=None):
        """fused: module with resnorm / swiglu (src/csrc/fused.cu), default: spec_engine.FU.  products: BodyProducts(B * K) of the GEMM area (src/zb/gemm/dropin.py): fastest product per size, SwiGLU fused"""
        if fused is None: from spec_engine import FU as fused
        s.FU, s.l, s.D, s.dw, s.B, s.K, s.T, s.RL, s.w = fused, lib(path), D, dw, B, K, T, RL, weights(D, dw); assert K in (4, 8) and RL + K <= 80 and T <= K; R = B * K; z = lambda *a: torch.zeros(*a, device='cuda', dtype=bf)
        s.x, s.n, s.o, s.oo, s.sw, s.h = z(R, 1024), z(R, 1024), z(R, 1024), z(R, 1024), z(R, D.layers[0].dn.weight.shape[1]), z(B * (T - 1), 1024); s.rest = (s.w['mask'] + s.w['pos'][1:K].to(bf)).contiguous(); s.w0 = dw['ly'][0][0]; s.P = products
        if products is not None: products.prepare_weights(*s.w['qkv'], ffn=[(l.gu.weight, l.dn.weight) for l in D.layers])

    def hidden(s, v):
        P, B, K, D, w = (lambda t: t.data_ptr()), s.B, s.K, s.D, s.w; st = torch.cuda.current_stream().cuda_stream; ok = lambda rc: None if rc == 0 else (_ for _ in ()).throw(RuntimeError(f'draft kernel: error {rc}'))
        ok(s.l.d_setup(P(w['emb']), P(v.tok), P(w['pos']), P(s.rest), P(s.w0), P(s.x), P(s.n), K, B * K, st)); L = len(D.layers)
        for i, l in enumerate(D.layers):
            y = s.P.linear(s.n, w['qkv'][i]) if s.P is not None else F.linear(s.n, w['qkv'][i]); a = DArg(P(y), P(v.dk[i]), P(v.dv[i]), P(v.stamp), P(v.len), P(v.rc), P(v.rs), P(w['qn'][i]), P(w['kn'][i]), P(s.o), P(v.act), s.RL, D.C); ok(s.l.d_attn(K, B, ctypes.byref(a), st)); xa = D.xa[i]
            s.FU.resnorm(s.x, F.linear(s.o, l.o.weight), s.dw['xa'][i], s.n); v.xz.step(v.xl[i], F.linear(s.n, xa.q.weight), s.oo)      # idle slots keep old rows of oo: finite, never read
            s.FU.resnorm(s.x, F.linear(s.oo, xa.o.weight), s.dw['ly'][i][2], s.n)
            if s.P is not None: d = s.P.ffn(s.n, l.gu.weight, l.dn.weight)
            else: s.FU.swiglu(F.linear(s.n, l.gu.weight), s.sw); d = F.linear(s.sw, l.dn.weight)
            if i + 1 < L: s.FU.resnorm(s.x, d, s.dw['ly'][i + 1][0], s.n)
            else: ok(s.l.d_norm(P(s.x), P(d), P(s.dw['norm']), P(s.h), K, s.T, B * (s.T - 1), st))
        return s.h

    def __call__(s, v): h = s.hidden(v); v.drafts[:, :s.T - 1].copy_(v.dhd(h).view(s.B, s.T - 1))


_sw = {}
def stream_weights(D, dw):
    if id(D) not in _sw:
        import stream as SM; W = weights(D, dw); g = lambda m: m.weight.detach().to(bf)
        _sw[id(D)] = [dict(qkv=SM.fold(W['qkv'][i], dw['ly'][i][0]), o=SM.tile(g(l.o), True), xq=SM.fold(g(D.xa[i].q), dw['xa'][i]), xo=SM.tile(g(D.xa[i].o), True), gu=SM.fold(SM.pairs(g(l.gu)), dw['ly'][i][2]), dn=SM.tile(g(l.dn), True)) for i, l in enumerate(D.layers)]
    return _sw[id(D)]


class DraftStream(Draft):
    """the same step for few rows (B * K a multiple of 32, at most 128) with the products of stream.cu: 26 launches in front of the head search"""
    def __init__(s, D, dw, B, K, T, RL, path=None):
        import stream as SM; s.l, s.D, s.dw, s.B, s.K, s.T, s.RL, s.w, s.sw_ = lib(path), D, dw, B, K, T, RL, weights(D, dw), stream_weights(D, dw); assert K in (4, 8) and RL + K <= 80 and T <= K; R = B * K; z = lambda *a: torch.zeros(*a, device='cuda', dtype=bf)
        s.c = SM.Chain(R, None, nfeat=0, N=3072); s.o, s.oo = z(R, 1024), z(R, 1024); s.rest = (s.w['mask'] + s.w['pos'][1:K].to(bf)).contiguous(); s.y, s.q = s.c.x.view(R, 3072), z(R, 1024)

    def hidden(s, v):
        P, c, w, st = (lambda t: t.data_ptr()), s.c, s.w, torch.cuda.current_stream().cuda_stream; c.emb(w['emb'], v.tok, None, s.K, rest=s.rest, pos0=w['pos'], ids=False)
        for i, W in enumerate(s.sw_):
            c._in(W['qkv'], 3072, 0, s.y); a = DArg(P(s.y), P(v.dk[i]), P(v.dv[i]), P(v.stamp), P(v.len), P(v.rc), P(v.rs), P(w['qn'][i]), P(w['kn'][i]), P(s.o), P(v.act), s.RL, s.D.C); rc = s.l.d_attn(s.K, s.B, ctypes.byref(a), st); assert rc == 0, rc
            c._out(s.o, W['o'], 1024, True); v.xz.step(v.xl[i], c._in(W['xq'], 1024, 0, s.q), s.oo); c._out(s.oo, W['xo'], 1024, True); c._gu(W['gu']); c._out(c.u, W['dn'], 3584, False)
        return c.fin(s.dw['norm'], s.K, s.T)[:s.B * (s.T - 1)]
