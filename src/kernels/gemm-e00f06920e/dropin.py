"""Drop-in body products of the decode step (gemm area). One object per engine / CUDA stream; works eagerly and inside torch.cuda.graph.

    from dropin import BodyProducts                     # sys.path must contain src/zb/gemm
    P = BodyProducts(M, layers)                         # M = rows per step (slots * T, multiple of 16); layers = the engine's per-layer dicts (n1, w, o, n2, gu, dn)
    o = None
    for y in layers:
        x = P.norm_in(h, o, y)                          # h += o ; n = RMSNorm(h) * n1 ; x = n @ w^T   -> x [M, 8224 | 5120] bf16, row-major, as F.linear returns it
        ...                                             # from here on h is the finished output of the previous layer (drafter features: clone it here)
        ... GDN / attention: x -> ob [M, 2048] bf16 ...
        o = P.mlp(ob, h, y)                             # h += ob @ o^T ; n = RMSNorm(h) * n2 ; SwiGLU(n @ gu^T) @ dn^T  -> pending residual (opaque, pass it to the next call)
    n = P.final_norm(h, o, norm)                        # h += o ; n = RMSNorm(h) * norm -> [M, 1024] bf16, row-major
    # drafter: P.linear(x, W) = F.linear(x, W); P.ffn(x, gu, dn) = F.linear(silu(g) * u, dn) with g, u = F.linear(x, gu).chunk(2, -1); call P.prepare_weights(W, ..., ffn=[(gu, dn), ..]) once before

h is [M, 1024] bf16 and is updated in place, exactly like FU.resnorm does. Same math and the same bf16 rounding points as today; only the order of the fp32 additions inside a product differs
(relative error against fp32: identical to cuBLAS, see choice.json). choice.json (written by bench/zb_gemm_tune.py) says per M and unit which implementation is fastest on this GPU:
cuBLAS, cuBLAS split at a wave boundary of the 108 SMs, or the zg5 kernel with its work grid. Unknown M: the next larger tuned M decides, the grid is planned for the real M."""
import json, os, sys, torch, torch._dynamo, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [p for p in (HERE, os.path.join(HERE, '../..')) if p not in sys.path]
import zg2 as Z
from zgbuild import P as ptr, S as stream
bf = torch.bfloat16; G = Z.lib('glue'); _FU = None; _ARR = {}
CHOICE = json.load(open(os.path.join(HERE, 'choice.json'))) if os.path.exists(os.path.join(HERE, 'choice.json')) else {}


def FU():
    global _FU
    if _FU is None: from engine import FU as f; _FU = f
    return _FU


def arranged(w, swiglu=False):   # shared by all engines of the process
    k = (w.data_ptr(), tuple(w.shape), swiglu)
    if k not in _ARR:   # w is kept, so its address cannot be reused by another tensor
        assert not torch.cuda.is_current_stream_capturing(), 'arrange weights before graph capture: BodyProducts(M, layers) does it for the target, prepare_weights() for the drafter'
        _ARR[k] = (Z.arrange(w, swiglu), w); torch.cuda.current_stream().synchronize()   # other streams may read it right away
    return _ARR[k][0]


def cublas(a, w, split=()):
    """F.linear(a, w); split = column counts of separate cuBLAS calls (chosen so that the tiles of each call fill whole waves of 108 SMs)."""
    if not split: return F.linear(a, w)
    y = torch.empty(a.shape[0], w.shape[0], device=a.device, dtype=a.dtype); c = 0
    for n in split: torch.mm(a, w[c:c + n].t(), out=y[:, c:c + n]); c += n
    return y


PF = int(os.environ.get('ZG_PREFETCH', '0'))          # measured: no gain (bench/zb_gemm_pf.py), therefore off


def norm(h, o, kg, w, n, impl, strips, nxt=None):
    """h += o (kg: 0 none, -1 bf16 tensor, > 0 number of fp16 slices), n = RMSNorm(h) * w. nxt = arranged weights of the product that follows: its first k steps are prefetched into L2."""
    if impl == 'fu' and kg <= 0 and not strips: FU().resnorm(h, o, w, n)
    else: x = nxt if PF else None; G.resnp_(ptr(h), ptr(o), ptr(w), ptr(n), h.shape[0], kg, int(strips), ptr(x), *((x.shape[0] // 8, x.shape[1]) if x is not None else (0, 0)), stream())


class Scratch:   # partial sums of products that are split along K inside one kernel; most grids need none. Never shared by kernels that can run at the same time, so one per object
    def __init__(s, P):
        n = 0
        for u, (K, N, epi) in P.UNITS.items():
            c = P.c[u]
            if c['impl'] == 'zg' and c['plan'][2] > 1: mg, ng, kg, mt, wf = c['plan'][:5]; F, fs = (N + 7) // 8, 2 if epi == 1 else 1; nt = -(-(-(-(F // fs) // ng) * fs) // 18); n = max(n, mg * ng * kg * mt * nt * 8 * wf * (10 if epi == 1 else 9) * 128)
        s.part = torch.zeros(max(n, 1), device='cuda'); s.cnt = torch.zeros(108 * 64 * 16 if n else 1, device='cuda', dtype=torch.int32)


class BodyProducts:
    UNITS = {'in': (1024, 8224, 0), 'attn': (1024, 5120, 0), 'out+norm': (2048, 1024, 0), 'gu': (1024, 7168, 1), 'dn+norm': (3584, 1024, 0), 'dn': (3584, 1024, 0), 'sq': (1024, 1024, 0), 'qkv': (1024, 3072, 0), 'kv': (1024, 2048, 0), 'fuse': (5120, 1024, 0)}

    def __init__(s, M, layers=(), choice=None):
        assert M % 16 == 0; s.M = M; tab = choice or CHOICE; ms = sorted(int(m) for m in tab); m = next((x for x in ms if x >= M), ms[-1] if ms else None); s.c = {}
        for u, (K, N, epi) in s.UNITS.items():
            c = dict(tab[str(m)][u]) if m is not None and u in tab[str(m)] else dict(impl='zg', norm='resn')
            if c['impl'] != 'cublas' and (m != M or 'plan' not in c): c['plan'] = Z.plans(M, K, N, epi)[0][1:]; c['nostag'] = 1; c['impl'] = 'zg'
            if c['impl'] == 'slices' and not (c['plan'][2] > 1 and c['plan'][4] == 4): c['impl'] = 'zg'
            if c['impl'] == 'cublas' and m != M: c['split'] = ()
            s.c[u] = c
        s.cx = Scratch(s); s.layers(layers)

    def layers(s, layers):
        for y in layers: s.prepare(y)

    def prepare(s, y):   # arrange the weights of a layer once (0.1 GB for all 24 layers and one more copy for SwiGLU order)
        u = 'in' if y['w'].shape[0] == 8224 else 'attn'
        for k, unit, sw in (('w', u, False), ('o', 'out+norm', False), ('gu', 'gu', True), ('dn', 'dn+norm', False)):
            if s.c[unit]['impl'] != 'cublas': arranged(y[k], sw)

    def prepare_weights(s, *linear, ffn=()):   # drafter: weights that will go through linear(); ffn = pairs (gu, dn) for ffn()
        for w in linear:
            u = s._unit(w)
            if u is not None and s.c[u]['impl'] != 'cublas': arranged(w)
        for gu, dn in ffn:
            if s._strips('gu'): arranged(gu, True)
            if s._strips('dn'): arranged(dn)

    def _unit(s, w): return next((k for k, v in s.UNITS.items() if v[:2] == (w.shape[1], w.shape[0]) and k in ('in', 'attn', 'sq', 'qkv', 'kv', 'fuse', 'dn')), None)

    def _zg(s, u, a, w, out, N, epi=0, al=0, ol=0):
        c = s.c[u]; Z.gemm(a, arranged(w, epi == 1), out, N, tuple(c['plan']), epi=epi, cx=s.cx, al=al, ol=ol, pf=c.get('nostag', 0))

    def _new(s, *a, t=bf): return torch.empty(*a, device='cuda', dtype=t)

    def _strips(s, u): return s.c[u]['impl'] != 'cublas'          # our kernels read 16-row strips, cuBLAS row-major

    def norm_in(s, h, o, y):
        N = y['w'].shape[0]; u = 'in' if N == 8224 else 'attn'; n = s._new(s.M, 1024); st = s._strips(u); s._norm(h, o, y['n1'], n, st, arranged(y['w']) if st else None)
        if not st: return cublas(n, y['w'], s.c[u].get('split', ()))
        x = s._new(s.M, N); s._zg(u, n, y['w'], x, N, al=1); return x

    def _norm(s, h, o, w, n, strips, nxt=None):
        o, kg = o if o is not None else (None, 0); norm(h, o, kg, w, n, 'resn' if kg > 0 or strips else s.c['dn+norm'].get('norm', 'resn'), strips, nxt)

    def _res(s, u, a, w, al):   # product whose result is added to the residual by the next norm
        c = s.c[u]
        if c['impl'] == 'cublas': return cublas(a, w, c.get('split', ())), -1
        if c['impl'] == 'slices': kg = c['plan'][2]; r = s._new(kg * s.M, 1024, t=torch.int16); s._zg(u, a, w, r, 1024, epi=2, al=al); return r, kg
        r = s._new(s.M, 1024); s._zg(u, a, w, r, 1024, al=al); return r, -1

    def _swiglu(s, n, gu, al, ol):
        sw = s._new(s.M, 3584)
        if s.c['gu']['impl'] == 'cublas': FU().swiglu(cublas(n, gu, s.c['gu'].get('split', ())), sw); return sw
        s._zg('gu', n, gu, sw, 7168, epi=1, al=al, ol=ol); return sw

    def mlp(s, ob, h, y):
        r = s._res('out+norm', ob, y['o'], 0); n = s._new(s.M, 1024); st = s._strips('gu'); s._norm(h, r, y['n2'], n, st, arranged(y['gu'], True) if st else None); ol = int(st and s._strips('dn+norm'))
        sw = s._swiglu(n, y['gu'], int(st), ol)
        if s._strips('dn+norm') and not ol: return s._res('dn+norm', sw, y['dn'], 0)
        return s._res('dn+norm', sw, y['dn'], ol)

    def final_norm(s, h, o, w): n = s._new(s.M, 1024); s._norm(h, o, w, n, False); return n

    # ---- drafter
    @torch._dynamo.disable
    def linear(s, x, w):
        N = w.shape[0]; u = s._unit(w)
        if u is None or s.c[u]['impl'] == 'cublas' or x.shape[0] != s.M: return F.linear(x, w)
        y = s._new(s.M, N); s._zg(u, x, w, y, N); return y

    @torch._dynamo.disable
    def ffn(s, x, gu, dn):
        ol = int(s._strips('gu') and s._strips('dn')); sw = s._swiglu(x, gu, 0, ol)
        if not s._strips('dn'): return F.linear(sw, dn)
        y = s._new(s.M, 1024); s._zg('dn', sw, dn, y, 1024, al=ol); return y


class DraftProducts:
    """Products of the drafter (src/drafter.py) with everything that has the same input merged into one weight matrix: q, k, v of the block (3 x 1024 columns) and k, v of the new context rows
    (2 x 1024), MLP with fused SwiGLU. D = Drafter, Mb = rows of a draft block pass (slots * Kb), Mc = rows of a context pass (slots * T)."""
    def __init__(s, D, Mb, Mc):
        s.w = [(torch.cat([l.q.weight, l.k.weight, l.v.weight]).to(bf).contiguous(), torch.cat([l.k.weight, l.v.weight]).to(bf).contiguous(), l.gu.weight, l.dn.weight) for l in D.layers]
        s.b, s.c = BodyProducts(Mb), BodyProducts(Mc); s.c.prepare_weights(*[w[1] for w in s.w]); s.b.prepare_weights(*[w[0] for w in s.w], ffn=[w[2:] for w in s.w])

    def qkv(s, i, a): return s.b.linear(a, s.w[i][0]).split(1024, -1)          # three views [Mb, 1024]
    def ctxkv(s, i, c): return s.c.linear(c, s.w[i][1]).split(1024, -1)
    def mlp(s, i, x): return s.b.ffn(x, *s.w[i][2:])
