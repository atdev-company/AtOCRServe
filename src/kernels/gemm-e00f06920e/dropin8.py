"""int8 body products of the decode step (int8 line only, another output than the exact line). Same interface as dropin.BodyProducts, so gemm_hook.verify works with it:
    P = Body8(M, layers, C)          M = rows per step (multiple of 16), layers = the engine's per-layer dicts (n1, w, o, n2, gu, dn), C = channel constants {(product, layer): [K]} (int8_weights.decode())
    x = P.norm_in(h, o, y);   o = P.mlp(ob, h, y);   n = P.final_norm(h, o, norm)
recipe: product -> None    stays bf16: only out projections (gout, aout) and down
                -> 'row'   int8, activation scale = row maximum / 127 after division by the constants. Costs nothing behind the norm kernel; the out projections and down need an extra pass over their input (quantise kernel)
                -> 'parts' (down only) hidden units sorted by typical size, one row scale per k part of the product's K split; the parts have separate epilogues anyway, so this costs no more than 'row'
Weights: int8, one scale per output channel, rounded here from the bf16 weights, or taken from cal = calibrated(file) (rounded with calibration; this is
the recipe of the int8 line).
Between kernels: norm output int8 strips + one float per row, in-projection output bf16 row-major, down / out results bf16 or fp16 slices of a K split that the next norm kernel adds up. Work grids: choice8.json (measured); rows not in the table get a planned grid; an in-projection that is slower in int8 than in bf16 (attention at 192 rows and less) stays bf16."""
import hashlib, json, os, torch, zg2 as Z, zq2 as Q, dropin
bf, i8, i16 = torch.bfloat16, torch.int8, torch.int16; HERE = os.path.dirname(os.path.abspath(__file__)); _C = {}
BF16 = json.load(open(os.path.join(HERE, 'choice8_bf16.json'))) if os.path.exists(os.path.join(HERE, 'choice8_bf16.json')) else {}      # bf16 products at row counts that only the int8 line uses (out, down at 2,048 and 1,536 rows)
CHOICE8 = json.load(open(os.path.join(HERE, 'choice8.json'))) if os.path.exists(os.path.join(HERE, 'choice8.json')) else {}
DEFAULT = {'in': 'row', 'attn': 'row', 'mlp': 'row', 'gout': None, 'aout': None, 'down': None}      # the int8 line; with calibrated weights and the same recipe in vision and prefill +0.26 misses per 1,000 tokens (191 pages)
SHAPE = {'in': (1024, 8224, 0), 'attn': (1024, 5120, 0), 'mlp': (1024, 7168, 1), 'out': (2048, 1024, 2), 'down': (3584, 1024, 2)}      # K, N, epilogue


def grid(M, K, N, e):      # best grid of the planner that zq5.cu has a kernel for: slices need 256-row tiles; without a K split if possible, else (small M) with the sum inside the kernel
    ps = [p[1:] for p in Q.plans(M, K, N, min(e, 1)) if len(p) == 6]
    if e == 2: ps = [p for p in ps if p[4] == 4]
    else: ps = [p for p in ps if p[2] == 1] or ([p for p in ps if p[4] == 4] if e == 0 else [])
    return ps[0] if ps else None


def calibrated(G):      # int8_weights.calibrated() -> {(product, layer): (integers [N, K], scales [N])}, N in the order of the engine's merged weights
    out = {}; M_ = {'in': ['linear_attn.in_proj_' + x for x in ('qkv', 'z', 'b', 'a')], 'attn': [f'self_attn.{x}_proj' for x in 'qkv'], 'mlp': ['mlp.gate_proj', 'mlp.up_proj'], 'down': ['mlp.down_proj'], 'gout': ['linear_attn.out_proj'], 'aout': ['self_attn.o_proj']}
    for u, ns in M_.items():
        for i in {k[0] for k in G if k[1] == ns[0]}: t = [G[i, n] for n in ns]; out[u, i] = (torch.cat([x[0] for x in t]), torch.cat([x[1] for x in t]))
    return out


def weight8(w, c, swiglu=False, out=None, cal=None):       # -> arranged int8 weights, one factor per output column. out: extra factor per output column (1 / constants of the next product)
    if cal is None: W = w.float() * c; s = W.abs().amax(1).clamp(min=1e-12) / 127; q = (W / s[:, None]).round().clamp(-127, 127).to(i8)
    else: q, s = cal[0].cuda(), cal[1].cuda().float(); assert q.dtype == i8 and q.shape == w.shape
    return Q.arrange8(q, swiglu), Q.scales(s * out if out is not None else s, swiglu)


class Body8:
    def __init__(s, M, layers, C, recipe=None, plans=None, first=0, cal=None):
        assert M % 16 == 0; s.M, s.r, s.RK = M, dict(recipe or DEFAULT), (M + 255) // 256 * 256; s.b = dropin.BodyProducts(M, [], choice={**dropin.CHOICE, **BF16}); t = CHOICE8.get(str(M), {}) if plans is None else plans
        s.p = {u: tuple(t[u]['plan']) if u in t else grid(M, K, N, e) for u, (K, N, e) in SHAPE.items()}; s.ns = {u: t[u].get('nostag', 0) if u in t else 0 for u in SHAPE}; s.fm = {u: t[u].get('fm', 18) if u in t else 18 for u in SHAPE}; assert all(s.p.values()), ('no int8 grid for', M, s.p)
        s.slow = {u for u in ('in', 'attn') if s.p[u][2] > 1}; s.L = {}          # few rows (attention, 192 and less): an int8 product that has to be split along K inside the kernel is slower than bf16, so it stays bf16
        for i, y in enumerate(layers):
            s.L[y['w'].data_ptr()] = d = s.layer(y, first + i, C, cal)
            for k, unit, bf_ in (('w', d['u'], d['u'] in s.slow), ('o', 'out+norm', not s.r[d['o']]), ('dn', 'dn+norm', not s.r['down'])):          # bf16 products: arranged now, because it is not possible during graph capture
                if bf_ and s.b.c[unit]['impl'] != 'cublas': dropin.arranged(y[k])

    def layer(s, y, i, C, cal):
        key = (y['w'].data_ptr(), str(s.r), id(cal))
        if key in _C: return _C[key][0]
        assert not torch.cuda.is_current_stream_capturing(), 'build the object before graph capture'; a, o = ('in', 'gout') if y['w'].shape[0] == 8224 else ('attn', 'aout'); c = lambda p: C[p, i].cuda().float(); g = lambda p: cal.get((p, i)) if cal else None
        d = dict(u=a, o=o, ones=torch.ones(3584, device='cuda')); gu, dn, gg, gd = y['gu'], y['dn'], g('mlp'), g('down'); up = torch.ones(7168, device='cuda')
        if s.r['down']:
            cd = c('down'); z = cd.argsort(descending=True) if s.r['down'] == 'parts' else torch.arange(3584, device='cuda'); z2 = torch.cat([z, z + 3584]); up[3584:] = 1 / cd[z]          # one permutation of gate rows, up rows and down columns
            gu, dn = gu[z2], dn[:, z]; gg = gg and (gg[0].cuda()[z2], gg[1].cuda()[z2]); gd = gd and (gd[0].cuda()[:, z], gd[1]); d['wd'], d['cd'] = weight8(dn, cd[z], cal=gd)
        d['wa'], d['ca'] = weight8(y['w'], c(a), cal=g(a)); d['na'] = (y['n1'] / c(a)).contiguous(); d['wm'], d['cm'] = weight8(gu, c('mlp'), True, up, gg); d['nm'] = (y['n2'] / c('mlp')).contiguous()
        if s.r[o]: d['wo'], d['co'] = weight8(y['o'], c(o), cal=g(o)); d['qo'] = (1 / c(o)).contiguous()
        torch.cuda.current_stream().synchronize(); _C[key] = (d, y['w'], cal); return d          # weights stay referenced, so their addresses cannot be reused

    def _new(s, *a, t=bf): return torch.empty(*a, device='cuda', dtype=t)
    def _rows(s, n=1): return s._new(n * s.RK, t=torch.float32)
    def _mul(s, u, a, w, c, out, rs, **k): K, N, e = SHAPE[u]; Q.gemm8(a, w, c, out, s.M, K, N, s.p[u], epi=e, rs=rs, cx=s.b.cx, pf=s.ns[u], fm=s.fm[u], **k)
    def _res(s, u, a, w, c, rs, rsk=0): kg = s.p[u][2]; sl = s._new(kg * s.M, 1024, t=i16); s._mul(u, a, w, c, sl, rs, rsk=rsk); return sl, kg

    def norm_in(s, h, o, y):
        d = s.L[y['w'].data_ptr()]
        if d['u'] in s.slow: return s.b.norm_in(h, o, y)
        o, kg = o if o is not None else (None, 0); n, rs = s._new(s.M, 1024, t=i8), s._rows(); Q.norm8(h, o, kg, d['na'], n, rs); x = s._new(s.M, y['w'].shape[0]); s._mul(d['u'], n, d['wa'], d['ca'], x, rs); return x

    def mlp(s, ob, h, y):
        d = s.L[y['w'].data_ptr()]
        if s.r[d['o']]: q, rs = s._new(s.M, 2048, t=i8), s._rows(); Q.quant8(ob, d['qo'], q, rs); r, kg = s._res('out', q, d['wo'], d['co'], rs)
        else: r, kg = s.b._res('out+norm', ob, y['o'], 0)
        n, rs = s._new(s.M, 1024, t=i8), s._rows(); Q.norm8(h, r, kg, d['nm'], n, rs); sw = s._new(s.M, 3584)
        if not s.r['down']: st = int(s.b._strips('dn+norm')); s._mul('mlp', n, d['wm'], d['cm'], sw, rs, ol=st); return s.b._res('dn+norm', sw, y['dn'], st)
        s._mul('mlp', n, d['wm'], d['cm'], sw, rs); ng = s.p['down'][2] if s.r['down'] == 'parts' else 1; q, rd = s._new(s.M, 3584, t=i8), s._rows(ng); Q.quant8(sw, d['ones'], q, rd, ng, s.RK); return s._res('down', q, d['wd'], d['cd'], rd, s.RK if ng > 1 else 0)

    def final_norm(s, h, o, w): return s.b.final_norm(h, o, w)
