"""One decode state, many graphs.  All per-slot state lives once in a Parent (B slots); a View runs the kernels on the slots [off, off + b) of it.
A ladder of views (256 ... 8 slots), each captured as a CUDA graph over the same memory, makes the step cost follow the number of live requests:
no second engine, no engine switch, only a few slot moves when the batch crosses a rung.

Numerics: a View of b slots issues exactly the calls of src/spec_engine.py SpecDecoder(B=b, T), so tokens are bit-identical to src/server.py as long as the
slots per stream are the same (server: B256, 2 streams = views of 128).  Other rungs differ by the bf16 rounding of other cuBLAS kernels."""
import os, torch, torch.nn.functional as F
from pathlib import Path
from spec_engine import SpecDecoder, KL, bf
from tri_attn import PrefixAttn, XAttn8, quant8
R = Path(__file__).resolve().parents[2]; HCAP = 4096 + 128


class Parent(SpecDecoder):
    """Holds the state only (never stepped itself).  T = the largest T of the rungs: the drafter ring has C + T rows, as in SpecDecoder."""
    def __init__(s, sd, types, slots, maxlen, drafter, eos=(), icap=4096, T=4, kb=None):
        super().__init__(sd, types, slots, maxlen, drafter, T=T, eos=eos, kb=kb, tri=False); s.PA = None; s.init_image_slots(icap); s.XA = None; s.Tm = T
        d = 'cuda'; s.lim = torch.full((slots,), 1 << 30, device=d, dtype=torch.int32); s.hist = torch.zeros(slots, HCAP + T, device=d, dtype=torch.int32); s.hn = torch.ones(slots, device=d, dtype=torch.int32)
        for y in s.ly:
            for k in ('K', 'V'):
                if k in y: y[k] = None      # per-view scratch (new rows only)
        s.len.fill_(1)                      # empty slots still run in the batch: with len 0 the prefix attention is 0/0

    def load(s, b, res, maxtok):
        """res: result tuple of a prefill worker (layers, first token, rope delta, P, last C feature rows, image feature rows).  Same calls as src/server.py."""
        lys, tok, delta, P, Hl, Hi = res; s.load_slot(b, CView(lys), tok, delta, Hl); s.set_image_slot(b, Hi); e = slice(b, b + 1); s.lim[e] = P + maxtok - 1; s.hist[b, 0:1] = tok; s.hn[e] = 1      # slices: see hooks.HParent.load_slot
        if s.ctxpos and Hl.shape[0] == s.D.C: s.context(b, Hl, P)
        if torch.is_tensor(tok) and maxtok > 1: s.act[e] = (tok != s.eos_t).all()       # first token still on the GPU: no wait
        elif maxtok <= 1 or tok in s.eos: s.act[e] = False

    def set_image_slot(s, b, feat):      # SpecDecoder.set_image_slot, last line without its blocking copy
        D = s.D; n = min(feat.shape[0], s.icap); ie = D.ifn(D.ifuse(feat[:n].cuda().to(torch.bfloat16))); r0 = b * s.icap
        for (k8, ks, v8, vs), x in zip(s.img8, D.xa):
            k, v = (t[0].transpose(0, 1).contiguous().to(torch.bfloat16) for t in x.kv(ie))
            q, sc = quant8(k); k8[r0:r0 + n] = q; ks[r0:r0 + n] = sc; q, sc = quant8(v); v8[r0:r0 + n] = q; vs[r0:r0 + n] = sc
        s.culn[b:b + 1] = n

    def kv_prefix(s, jobs): return [[(y['K8'][b], y['V8'][b], y['KS'][b], y['VS'][b]) for y in s.ly if 'K8' in y] for b, n in jobs]       # [(slot, rows)] -> per slot and attention layer: int8 rows and scales as the prefill kernels read them (512 bytes per row)

    io = None           # slotio.SlotIO: state of a whole group in a few launches (HParent only)
    def load_group(s, items, feats=None): [s.load(*x) for x in items]       # [(slot, result tuple of the prefill, maxtok)]

    ctxpos = False      # True: see context()
    def context(s, b, Hl, n):
        """Drafter ring of slot b from the last C prompt rows at their true positions n - C .. n - 1.  load_slot numbers the rows it gets from 0, and prefill workers hand over only the last C:
        the drafter's window (positions >= len - C) then masks all of them, so every page started without any context.  Changes drafts only, never the output."""
        C = s.D.C; pos = torch.arange(n - C, n, device='cuda'); r = pos % s.RL; fz = s._fuse(Hl[-C:].to(torch.bfloat16)); s.ring[b, r] = fz
        for i, (k, v) in enumerate(s._ctxkv(fz, pos)): s.dk[i][b, r] = k; s.dv[i][b, r] = v
        s.stamp[b] = -10**6; s.stamp[b, r] = pos.int()

    def move(s, src, dst):
        """Copy whole slots src -> dst (GPU long tensors, disjoint).  Tensor by tensor, so scratch memory stays small."""
        B = s.B; cp = lambda t: t.index_copy_(0, dst, t.index_select(0, src))
        for y, ty in zip(s.ly, s.types):
            if ty == 'linear_attention':
                cp(y['conv']); [cp(y[k].view(B, 16, *y[k].shape[1:])) for k in ('S', 'LK', 'LD', 'W', 'C', 'TG')]
            else: [cp(y[k]) for k in ('K8', 'V8', 'KS', 'VS')]
        for t in [s.tok, s.len, s.delta, s.act, s.plen, s.drafts, s.lim, s.hist, s.hn, s.ring, s.stamp, s.culn] + s.dk + s.dv: cp(t)
        for tt in s.img8: [cp(t.view(B, s.icap, *t.shape[1:])) for t in tt]
        s.act.index_fill_(0, src, False)

    gl = property(lambda s: [y for y, ty in zip(s.ly, s.types) if ty == 'linear_attention'])
    def read_state(s, bs, n):
        """GDN state of slots bs after their n committed tokens: [(S [18, 16, 128, 128], conv [18, 6144, 3])]"""
        s.fold(torch.tensor(bs, device=s.plen.device)); return [(torch.stack([y['S'].view(s.B, 16, 128, 128)[b] for y in s.gl]), torch.stack([y['conv'][b] for y in s.gl])) for b in bs]

    def write_state(s, b, l, S, conv, n):
        """GDN layer l of slot b := state after n tokens (the log is empty: read_state folded it)"""
        y = s.gl[l]; y['S'].view(s.B, 16, 128, 128)[b] = S; y['conv'][b] = conv

    def fold(s, idx):
        """Fold the GDN log of slots idx (GPU long tensor) into S, so that S alone is the state (loop bursts, change to a larger T)."""
        B = s.B; m = (torch.arange(KL, device=s.plen.device)[None] < s.plen[idx][:, None])[:, None]                     # [n, 1, KL]
        for y, ty in zip(s.ly, s.types):
            if ty != 'linear_attention': continue
            g = lambda k: y[k].view(B, 16, *y[k].shape[1:])[idx]; S, C, W, LK, LD = (g(k) for k in ('S', 'C', 'W', 'LK', 'LD')); n = len(idx); w = (W * m).reshape(n * 16, KL, 1)
            S = torch.baddbmm((S * C[..., None, None]).view(n * 16, 128, 128), LK.reshape(n * 16, KL, 128).transpose(1, 2), LD.reshape(n * 16, KL, 128) * w)
            y['S'].view(B, 16, 128, 128)[idx] = S.view(n, 16, 128, 128); y['C'].view(B, 16)[idx] = 1.; y['W'].view(B, 16, KL)[idx] = 0.
        s.plen[idx] = 0


class CView:   # per-page state in the shape SpecDecoder.load_slot expects (as in src/server.py)
    class Ly: pass
    def __init__(s, lys):
        s.layers = []
        for kd, u, v in lys:
            y = CView.Ly(); s.layers.append(y)
            if kd == 'g': y.conv_states, y.recurrent_states = [u], [v]
            elif kd == 'a': y.keys, y.values = u, v


class View(SpecDecoder):
    def __init__(s, P, off, b, T, kb):
        s.__dict__.update(P.__dict__); s.P, s.off, s.B, s.T, s.Kb = P, off, b, T, kb or P.D.K; a, z = off, off + b; s.ly = []
        for y, ty in zip(P.ly, P.types):
            v = dict(y); v.pop('_x', None)
            if ty == 'linear_attention':
                v['conv'] = y['conv'][a:z]
                for k in ('S', 'LK', 'LD', 'W', 'C', 'TG'): v[k] = y[k][a * 16:z * 16]
            else:
                for k in ('K8', 'V8', 'KS', 'VS'): v[k] = y[k][a:z]
                v['K'], v['V'] = (torch.zeros(b, T, 2, 256, device='cuda', dtype=bf) for _ in range(2))
            s.ly.append(v)
        for k in ('tok', 'len', 'delta', 'act', 'drafts', 'plen', 'pn', 'nout', 'ring', 'stamp', 'culn', 'cuk', 'lim', 'hist', 'hn'): setattr(s, k, getattr(P, k)[a:z])
        s.out = P.out[a:z, :T]; s.dk = [t[a:z] for t in P.dk]; s.dv = [t[a:z] for t in P.dv]
        s.Qb = torch.zeros(b * T, 8, 256, device='cuda', dtype=bf); s.ar = torch.arange(T, device='cuda'); s.arB = torch.arange(b, device='cuda')[:, None]; s.arT = s.ar[None]
        ch = 512 if b <= 32 else 1024 if b <= 64 else 2048; s.PA = PrefixAttn(b, T, P.L, ch=ch); s.XA = XAttn8(b, s.Kb * 4, P.icap, D=P.D.xa[0].hd, ch=ch)      # chunk sizes of SpecDecoder(B=b)
        s.stage = int(b <= 16 or (b <= 32 and T <= 4)); s.graph = None; s.img = None

    def mut(s): return []

    def step(s):
        super().step()                      # verify, accept, draft: the calls of src/spec_engine.py, unchanged
        s.hist[s.arB, s.hn[:, None] + s.ar] = s.out.int(); s.hn.add_(s.nout); s.act.logical_and_(s.len < s.lim)      # token history and per-request length cap live on the GPU


class Ladder:
    RUNGS = ((256, 4, 2), (192, 4, 2), (128, 4, 2), (96, 4, 2), (64, 4, 2), (32, 4, 1), (16, 4, 1), (8, 4, 1))      # (slots, T, streams); one T is as good as an adaptive one (docs/zero/system.md 2.3)

    def __init__(s, parent, kbs, rungs=None, warm=2, view=View):
        import torch._dynamo.config as dc; dc.recompile_limit, dc.accumulated_recompile_limit = 256, 4096      # these settings are per THREAD: set in the main thread they do not reach the GPU thread, and with the default of 8 variants the drafter of the later rungs ran uncompiled (all releases up to new5)
        s.P = parent; s.pool = torch.cuda.graph_pool_handle(); s.r = []; assert not parent.act.any()
        for b, T, ns in rungs or [r for r in s.RUNGS if r[0] <= parent.B]:
            vs = [view(parent, k * b // ns, b // ns, T, kbs(T)) for k in range(ns)]
            for v in vs:
                for _ in range(warm): v.step()
            g = torch.cuda.CUDAGraph(); ss = [torch.cuda.Stream() for _ in vs]
            with torch.cuda.graph(g, pool=s.pool):
                if ns == 1: vs[0].step()
                else:
                    cs = torch.cuda.current_stream()
                    for st in ss: st.wait_stream(cs)
                    for st, v in zip(ss, vs):
                        with torch.cuda.stream(st): v.step()
                    for st in ss: cs.wait_stream(st)
            s.r.append((b, T, g, vs))
        assert max(r[0] for r in s.r) == parent.B; s.cur = max(range(len(s.r)), key=lambda i: s.r[i][0])
        parent.act.fill_(False); parent.len.fill_(1); parent.plen.zero_(); parent.hn.fill_(1); parent.drafts.zero_(); parent.stamp.fill_(-10**6)

    def index(s, size): return next(i for i, r in enumerate(s.r) if r[0] == size)

    def run(s, i):
        if s.r[i][1] > s.r[s.cur][1]: s.P.fold(torch.arange(s.r[i][0], device='cuda'))        # gdnv wants plen + T <= KL
        s.cur = i; s.r[i][2].replay()
