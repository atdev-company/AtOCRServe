"""Replacements inside the decode step, off by default.  Without hooks one.py uses ladder.Parent / ladder.View, the exact call sequence of src/server.py (tokens identical, tested).
  split : 1024 -> 7168 products as 6912 + 256 columns (cuBLAS sawtooth)            another cuBLAS kernel
  gdnz  : one GDN kernel without commit pass, fp16 state + residual                src/zb/gdn-decode/gdnz2.py
  head  : lm_head by certified search, target rows and drafter rows                src/zb/head
All of them change bf16 rounding or its order: judge by teacher forcing (bench/zb_system_tf.py) and score, never by token equality.  Kernels are loaded from frozen copies (vendor.py)."""
import hashlib, math, sys, torch, torch.nn.functional as F
from pathlib import Path
from spec_engine import SP, FU, FEAT, bf
from ladder import Parent, View
import vendor
R = Path(__file__).resolve().parents[2]; NAMES = ('split', 'gdnz', 'gdnz9', 'gdnz5', 'gdnz6', 'gdnz7', 'head', 'attnz', 'attnz4', 'attnz8', 'attnf', 'attnf2', 'attnx', 'accept', 'select', 'gemm', 'gemm8', 'draft'); versions = {}
def lib(name):
    d = vendor.path(name); versions[name] = vendor.check(d)
    if str(d) not in sys.path: sys.path.insert(0, str(d))
    return d


def split_linear(tiles=54):
    """cuBLAS works in 256 x 128 output tiles, the A100 has 108 SMs: 54 tiles (6,912 columns) per 256 rows fill whole waves; the other columns go into a second small product"""
    cut = tiles * 128
    def lin(x, w):
        n = w.shape[0]
        if n != 7168: return F.linear(x, w)
        y = torch.empty(x.shape[0], n, device=x.device, dtype=x.dtype); torch.mm(x, w[:cut].t(), out=y[:, :cut]); torch.mm(x, w[cut:].t(), out=y[:, cut:]); return y      # both products write in place (row stride n)
    return lin


AZ, AF = ('K8', 'V8', 'SC'), ('KH', 'KL', 'V8', 'SK', 'SV', 'VM', 'SM', 'NM')      # buffers of attnz2 / attnf, one row per slot
keys = lambda a: AF if 'NM' in a else AZ
EXACT = ((224, 'attnz8', 3072), (112, 'attnz8', 2048), (80, 'attnz7', 3072), (48, 'attnz7', 2048), (24, 'attnz7', 1024), (0, 'attnz4s1', 512))      # exact attention at T 8: slots per call from, library, rows per chunk (released by the attention author, 2026-12-23 01:17; same state in all three)
GZ = ('SH', 'SL', 'LK', 'LD', 'LW', 'CV', 'HB', 'RC'); rows = lambda k: 1 if k == 'CV' else 16       # buffers of gdnz2 and their rows per slot
_ix = {}
def ix(name, dev):      # gdnz2.tiles / untile copy their index table from the host at EVERY call (the argument of setdefault is always evaluated), and that copy waits for the GPU queue: keep the table on the device
    if (name, dev) not in _ix: import gdnz2; _ix[name, dev] = getattr(gdnz2, name).flatten().to(dev)
    return _ix[name, dev]
def tiles(S): return S.flatten(-2)[..., ix('IDX', S.device)].view(*S.shape[:-2], 64, 32, 8)
def untile(Z): return Z.flatten(-3)[..., ix('INV', Z.device)].view(*Z.shape[:-3], 128, 128)


def z_read(y, b, pos, KL, CR):
    """state of one slot after pos committed tokens: S [16, 128, 128] fp32, conv [6144, 3] bf16.  Formula of gdnz2_core.cuh (S residual log), see GdnzState.dense."""
    u = slice(b * 16, b * 16 + 16); g = lambda k: y[k][u]; dv = y['SH'].device; base, dead = g('HB').long().unbind(-1); p = pos - base; i = torch.arange(KL, device=dv); ok = (i[None] - base[:, None]) % KL < p[:, None]
    L, nk = g('LW').double().unbind(-1); Lc = torch.where(p > 0, L[:, (pos - 1) % KL], torch.zeros((), device=dv, dtype=torch.float64)); W = torch.where(ok, (Lc[:, None] - L).exp() * nk, torch.zeros((), device=dv, dtype=torch.float64))
    S = untile(g('SH').double() + (g('SL').double() / 4096 if y['SL'] is not None else 0)) * torch.where(dead > 0, torch.zeros_like(Lc), Lc.exp())[:, None, None]
    D = g('LD').double().transpose(2, 3).reshape(16, KL, 128); D = torch.where(ok[..., None], D, torch.zeros_like(D)); K = torch.where(ok[..., None], g('LK').double(), torch.zeros_like(D)); S = S + torch.einsum('ui,uik,uid->ukd', W, K, D)
    return S.float(), y['CV'][b, (pos - 3 + torch.arange(3, device=dv)) % CR].t().contiguous()


def gz_load(gz, y, b, S, conv, n):
    """GdnzState.load without its torch.tensor(..., device): that call waits for the whole GPU queue, 18 times per page (190 ms per page under foreign load).  Same values, checked by bench/zb_system_rungs.py"""
    t = tiles(S.float()); h = t.half(); u = slice(b * 16, b * 16 + 16); y['SH'][u] = h; y['HB'][u, 0] = n; y['HB'][u, 1] = 0
    if gz.res: y['SL'][u] = ((t - h.float()) * 4096).half()
    for i in range(3): y['CV'][b, (n - 3 + i) % gz.CR] = conv[:, i]


class HParent(Parent):
    def __init__(s, *a, hooks=(), eps=.003, fch=4096, **k):      # fch: rows per chunk of attnf on rungs of 32 slots and fewer (one block per slot and head is slow there); 4096: as on the large rungs
        super().__init__(*a, **k); s.eps, s.fch = eps, fch; s.hooks = tuple(hooks); assert all(h in NAMES for h in s.hooks), s.hooks; s.f2 = 'attnf2' in s.hooks; s.g6 = next((h for h in ('gdnz7', 'gdnz6') if h in s.hooks), ''); s.z4 = 'attnz4' in s.hooks; s.g9 = 'gdnz9' in s.hooks; s.z8 = 'attnz8' in s.hooks; s.hooks = tuple({'gdnz9': 'gdnz', 'attnz8': 'attnz', 'attnf2': 'attnf', 'gdnz6': 'gdnz5', 'gdnz7': 'gdnz5', 'attnz4': 'attnz'}.get(h, h) for h in s.hooks);      # gdnz9: gdnz (exact, same bits); attnz4: attnz; attnz8: attnz (kernel by the slots per call, EXACT); attnf2: attnf; gdnz6, gdnz7 (read all 12 bits of the state): gdnz5.  Same state, loader and moves, only the kernel of the step is another
        s.gz = None
        five = 'gdnz5' in s.hooks      # state in 12 bits, read with 8: an approximation
        if 'gdnz' in s.hooks or five:
            lib('gdn'); import gdnz2; s.gz = __import__('gdnz5').GdnzState(s.B, KL=32, pos=s.len, act=s.act) if five else gdnz2.GdnzState(s.B, s.Tm, KL=32, res=True, pos=s.len, act=s.act)
            for y, ty in zip(s.ly, s.types):
                if ty == 'linear_attention':
                    y['z'] = s.gz.layer(y['cw'], y['A'], y['dt'], y['gn'])
                    for n in ('conv', 'S', 'LK', 'LD', 'W', 'C', 'TG'): del y[n]
            torch.cuda.empty_cache()
        if 'attnz' in s.hooks or 'attnf' in s.hooks:
            assert s.gz is not None and s.L % 256 == 0; lib('attn'); z = lambda *a, t: torch.zeros(*a, dtype=t, device='cuda'); al = [y for y, ty in zip(s.ly, s.types) if ty != 'linear_attention']
            for y in al: [y.pop(k) for k in ('K8', 'V8', 'KS', 'VS')]
            torch.cuda.empty_cache()
            if 'attnf' in s.hooks: import attnf, types as ty_; [y.update(a=attnf.AttnFState.layer(ty_.SimpleNamespace(B=s.B, L=s.L, dev='cuda'), y['qn'], y['kn'])) for y in al]      # near / far attention: an approximation set by eps
            else: [y.update(a=None) for y in al]
            for y in al if 'attnz' in s.hooks else []: y['a'] = dict(qn=y['qn'], kn=y['kn'], knmax=y['kn'].abs().max().item(), K8=z(s.B, 2, s.L, 256, t=torch.uint8), V8=z(s.B, 2, s.L // 16, 8, 32, 16, t=torch.uint8), SC=z(s.B, 2, s.L, 2, t=torch.float32))      # AttnState.layer without its per-engine scratch
        s.fa = None
        if 'accept' in s.hooks: from stepio import StepIO; assert s.gz is not None and s.D.rope; s.fa = StepIO(); s.knw = [l.kn.w.float().contiguous() for l in s.D.layers]
        s.xl = None
        if 'attnx' in s.hooks:
            assert s.D.img; lib('attn'); s.img8 = []; torch.cuda.empty_cache(); L = -(-s.icap // 64) * 64; z = lambda *a, t: torch.zeros(*a, dtype=t, device='cuda')      # K/V rows of the drafter's image attention in the layout of attnx (CrossState.layer without its scratch)
            s.xl = [dict(qn=x.qn.w.float().contiguous(), knmax=float(x.kn.w.abs().max()), K8=z(s.B, 2, L, 128, t=torch.uint8), V8=z(s.B, 2, L // 16, 4, 32, 16, t=torch.uint8), SC=z(s.B, 2, L, 2, t=torch.float32)) for x in s.D.xa]
        if 'head' in s.hooks:
            d = lib('head'); import head as HD; cal = torch.load(str(d/'calib.pt')); versions['calib'] = hashlib.sha256((d/'calib.pt').read_bytes()).hexdigest()[:12] + ' ' + ' '.join(f"{k} {v['n4']}+{v['n1']}" for k, v in cal.items() if isinstance(v, dict) and 'n4' in v); W = s.head.to(bf).contiguous(); nb = HD.neighbours(W.float() - W.float().mean(0)); s.TT, s.TD = HD.tables(W, cal['target'], nb=nb), HD.tables(W, cal['draft'], nb=nb); assert torch.equal(s.dvid, torch.arange(W.shape[0], device='cuda')), 'the drafter head must cover the whole vocabulary in order'

    # ---- mixer state: the only places that know its layout
    def load_slot(s, b, cache, tok, delta, feats):
        if s.gz is None: return super().load_slot(b, cache, tok, delta, feats)
        from tri_attn import quant8
        for y, c, ty in zip(s.ly, cache.layers, s.types):
            if ty != 'linear_attention' and 'a' in y: import attnz, types as ty_; n = c.keys.shape[2]; (__import__('attnf').AttnFState if 'NM' in y['a'] else attnz.AttnState).load(ty_.SimpleNamespace(dev='cuda'), y['a'], b, c.keys[0].to(bf), c.values[0].to(bf))       # the author's own loader: reference for slotio
            elif ty != 'linear_attention':
                n = c.keys.shape[2]
                for c8, cs, c16 in ((y['K8'], y['KS'], c.keys), (y['V8'], y['VS'], c.values)): q8, sc = quant8(c16[0].transpose(0, 1).to(bf)); c8[b, :n] = q8; cs[b, :n] = sc
        for y, c, ty in zip(s.ly, cache.layers, s.types):
            if ty == 'linear_attention': (s.gz.load if 'RC' in y['z'] else lambda *q: gz_load(s.gz, *q))(y['z'], b, c.recurrent_states[0][0], c.conv_states[0][0, :, -3:], n)
        e = slice(b, b + 1); s.tok[e] = tok; s.len[e] = n; s.delta[e] = delta; s.act[e] = True; s.plen[e] = 0       # slices: writing a Python number into ONE element is a blocking copy, into a slice it is a fill
        P = feats.shape[0]; pos = torch.arange(P - s.D.C, P, device='cuda'); fz = s._fuse(feats[-s.D.C:].to(bf)); s.ring[b, pos % s.RL] = fz
        for i, (k, v) in enumerate(s._ctxkv(fz, pos)): s.dk[i][b, pos % s.RL] = k; s.dv[i][b, pos % s.RL] = v
        s.stamp[b] = -10**6; s.stamp[b, pos % s.RL] = pos.int()

    def tables(s):
        """address tables of every slot (made once): jobs for the GDN states, the attention rows and the drafter's image rows, with the columns that change per page left open"""
        import numpy as np; io, f = s.io, 'NM' in s.ly[3]['a']; S0, C0 = torch.zeros(16, 128, 128, device='cuda'), torch.zeros(6144, 3, device='cuda', dtype=bf); x2, x1 = torch.zeros(2, 4, 256, device='cuda', dtype=bf), torch.zeros(2, 4, 128, device='cuda', dtype=bf); zl, al = [y['z'] for y in s.ly if 'z' in y], [y['a'] for y in s.ly if 'a' in y]; arr = lambda g: np.array([[*g(b)] for b in range(s.B)], np.int64)
        s.tb = dict(g=arr(lambda b: (io.gdn(z, b, S0, C0, 3, s.gz) for z in zl)), k=arr(lambda b: ((io.rowsf if f else io.rowsz)(x2, a, b, v) for a in al for v in (0, 1))), x=arr(lambda b: (io.rowsz(x1, y, b, v) for y in s.xl for v in (0, 1))), m=arr(lambda b: (io.meanjob(a, b, 0, 1) for a in al)) if f else None, f=f)

    # shapes of the products at loading: a row must get the same bits in every page group.  cuBLAS rounds a row differently depending on the number of rows (bench/zb_system_padtest.py), so image rows are padded with zeros to
    # a multiple of QI, at least QM (bench/zb_system_groupload.py 2026-12-22: the image rows of a page loaded alone differed, in groups of 2 to 6 they did not, whatever QI), and context rows always to QC pages.
    # QI = QC = 0: products over exactly the rows of the group, as in all releases up to new8 / f3
    QI, QC, QM = 256, 8, 4096
    def rows_of(s, x, m):
        x = x.contiguous()
        if x.shape[0] == m: return x
        y = torch.zeros(m, x.shape[1], device='cuda', dtype=x.dtype); y[:x.shape[0]] = x; return y
    def ctx_products(s, x, J, np_):      # x [pages * C, features]: drafter context of a page group -> rings of its slots
        n = x.shape[0]; fz = s._fuse(s.rows_of(x, max(s.QC, np_) * s.D.C if s.QC else n))
        for i, l in enumerate(s.D.layers): c = s._rms(fz, s.dw['ly'][i][1]); s.fa.ctxp(s, l.k(c)[:n], l.v(c)[:n], s.knw[i], s.dk[i], s.dv[i], J, np_)

    def load_fast(s, items, feats):
        """load_group while the group still lies in the prefill's buffers: feats = (feature rows of all pages, cut).  One product over all rows instead of one per page, one launch for all slot entries: about 9 launches per page instead of 133"""
        import numpy as np; F_, cut = feats; D, C, np_ = s.D, s.D.C, len(items); tb = s.tb if hasattr(s, 'tb') else (s.tables(), s.tb)[1]; ptr = lambda t: t.data_ptr(); g, k, x, m, adm = [], [], [], [], []; ie = D.ifn(D.ifuse(s.rows_of(F_[:cut[np_]], max(s.QM, -(-cut[np_] // s.QI) * s.QI) if s.QI else cut[np_]))); kv = [t[0].to(bf) for a in D.xa for t in a.kv(ie)]; kp = np.array([[ptr(t), t.stride(0), t.stride(1)] for t in kv], np.int64)
        for p, (b, (lys, tok, delta, n, Hl, Hi), mt) in enumerate(items):
            c = 8 if tb['g'].shape[2] == 13 else 7; q = tb['g'][b].copy(); q[:, c] = [ptr(v) for kd, u, v in lys if kd == 'g']; q[:, c + 1] = [ptr(u) for kd, u, v in lys if kd == 'g']; q[:, c + 2] = n; g.append(q)
            c = 4 if tb['f'] else 3; al = [t[0] for kd, u, v in lys if kd == 'a' for t in (u, v)]; q = tb['k'][b].copy(); q[:, 0] = [ptr(t) for t in al]; q[:, c] = n; q[:, c + 1] = al[0].stride(0); q[:, c + 2] = al[0].stride(1); k.append(q)
            i = min(cut[p + 1] - cut[p] - C, s.icap); q = tb['x'][b].copy(); q[:, 0] = kp[:, 0] + cut[p] * kp[:, 2] * 2; q[:, 3] = i; q[:, 4:6] = kp[:, 1:]; x.append(q)
            if tb['f']: q = tb['m'][b].copy(); q[:, 6] = n >> 4; m.append(q)
            adm.append([ptr(tok), b, n, int(delta), i, n + mt - 1, int(mt > 1)])
        io = s.io; io.load(np.concatenate(g)); io.quantz(np.concatenate(x)); (io.quantf if tb['f'] else io.quantz)(np.concatenate(k)); tb['f'] and io.means(np.concatenate(m)); J = torch.tensor(adm, dtype=torch.int64).pin_memory().cuda(non_blocking=True)
        s.ctx_products(torch.cat([F_[cut[p + 1] - C:cut[p + 1]] for p in range(np_)]), J, np_)
        s.drafts.index_fill_(0, J[:, 1], 0)      # not the previous page's drafts: they are rejected anyway, but attnf picks its near rounds for all rows of a step together, so rejected rows have a (tiny) influence, and the page's first step depended on who had used the slot before
        s.fa.admit(s, J, np_)          # last: sets the active flags

    def load_student(s, items):
        """a page group of the 10x line's prefill (stu.py): K/V rows arrive in int8 with their scales, GDN states as in the exact line, drafter context = features of the last live rows.  The drafter of the exact line gets no image rows (its deep image features do not exist here)"""
        io, C, ptr = s.io, s.D.C, lambda t: t.data_ptr(); f = 'NM' in s.ly[3]['a']; g, k, m, adm = [], [], [], []
        for b, r, mt in items:
            n = r['rows']; assert r['txt'].shape == (C, 5, 1024) and n + mt < s.L, (r['txt'].shape, n)
            for l, y in enumerate(s.ly):
                if 'z' in y: g.append(io.gdn(y['z'], b, r['S'][l], r['conv'][l], n, s.gz))
                else: k.append(io.plain(y['a'], b, 0, *r['kv'][l])); f and m.append(io.meanjob(y['a'], b, 0, n >> 4))
            adm.append([ptr(r['tok']), b, n, int(r['delta']), 0, n + mt - 1, int(mt > 1)])
        io.load(g); io.putz(k); f and io.means(m); J = torch.tensor(adm, dtype=torch.int64).pin_memory().cuda(non_blocking=True); s.ctx_products(torch.cat([r['txt'].reshape(C, -1) for _, r, _ in items]).to(bf), J, len(items))
        s.drafts.index_fill_(0, J[:, 1], 0); s.fa.admit(s, J, len(items))

    def load_group(s, items, feats=None):
        """Same bits as load() for every slot.  All GDN states in one launch, all K/V rows (text prefix and drafter image rows) in one launch; per page only the drafter's small matrix products remain."""
        if isinstance(items[0][1], dict): return s.load_student(items)
        if s.io is None or s.gz is None: return super().load_group(items)
        if feats is not None and s.fa is not None and s.xl is not None and 'a' in s.ly[3] and s.ctxpos and all(torch.is_tensor(r[1]) for _, r, _ in items): return s.load_fast(items, feats)
        g, q, qz, qf, mz, keep, D = [], [], [], [], [], [], s.D
        for b, (lys, tok, delta, n, Hl, Hi), mt in items:
            for y, (kd, u, v) in zip(s.ly, lys):
                if kd == 'g': g.append(s.io.gdn(y['z'], b, v[0], u[0], n, s.gz))
                elif 'a' in y and 'NM' in y['a']: qf += [s.io.rowsf(u[0], y['a'], b, 0), s.io.rowsf(v[0], y['a'], b, 1)]; mz.append(s.io.meanjob(y['a'], b, 0, n >> 4))
                elif 'a' in y: qz += [s.io.rowsz(u[0], y['a'], b, 0), s.io.rowsz(v[0], y['a'], b, 1)]
                else: q += [s.io.rows8(u[0], y['K8'][b], y['KS'][b]), s.io.rows8(v[0], y['V8'][b], y['VS'][b])]
            m = min(Hi.shape[0], s.icap); ie = D.ifn(D.ifuse(Hi[:m].to(bf))); r0 = b * s.icap
            for y, x in zip(s.xl or [], D.xa): k, v = (t[0].to(bf) for t in x.kv(ie)); keep += [k, v]; qz += [s.io.rowsz(k, y, b, 0), s.io.rowsz(v, y, b, 1)]
            for (k8, ks, v8, vs), x in zip(s.img8, D.xa): k, v = (t[0].to(bf) for t in x.kv(ie)); keep += [k, v]; q += [s.io.rows8(k, k8[r0:r0 + m], ks[r0:r0 + m]), s.io.rows8(v, v8[r0:r0 + m], vs[r0:r0 + m])]
            s.context(b, Hl, n if s.ctxpos else Hl.shape[0]); e = slice(b, b + 1); s.drafts[e] = 0
            s.tok[e] = tok; s.len[e] = n; s.delta[e] = delta; s.plen[e] = 0; s.culn[e] = m; s.lim[e] = n + mt - 1; s.hist[b, 0:1] = tok; s.hn[e] = 1; s.act[e] = ((tok != s.eos_t).all() if torch.is_tensor(tok) else tok not in s.eos) if mt > 1 else False
        s.io.load(g); s.io.quant(q); s.io.quantz(qz); s.io.quantf(qf); s.io.means(mz)      # mean rows last: they read the rows just written

    def set_image_slot(s, b, feat):
        if s.xl is None: return super().set_image_slot(b, feat)
        import attnx, types as ty_; D = s.D; n = min(feat.shape[0], s.icap); ie = D.ifn(D.ifuse(feat[:n].to(bf))); me = ty_.SimpleNamespace(dev='cuda', L=s.xl[0]['K8'].shape[2])       # the author's own loader: reference for slotio
        for y, x in zip(s.xl, D.xa): k, v = (t[0].transpose(0, 1).contiguous().to(bf) for t in x.kv(ie)); attnx.CrossState.load(me, y, b, k, v)
        s.culn[b:b + 1] = n

    def fold(s, idx): return super().fold(idx) if s.gz is None else None      # gdnz folds its log by itself when a larger T needs the room

    def kv_prefix(s, jobs):
        al = [y['a'] for y in s.ly if 'a' in y]
        if not al: return super().kv_prefix(jobs)
        o = [[(torch.empty(n, 2, 256, device='cuda', dtype=torch.int8), torch.empty(n, 2, 256, device='cuda', dtype=torch.int8), torch.empty(n, 2, device='cuda'), torch.empty(n, 2, device='cuda')) for _ in al] for b, n in jobs]
        s.io.getz([s.io.plain(a, b, 0, *t) for (b, n), r in zip(jobs, o) for a, t in zip(al, r)]); return o

    def move(s, src, dst):
        if s.gz is None: return super().move(src, dst)
        B = s.B; cp = lambda t: t.index_copy_(0, dst, t.index_select(0, src))
        for y, ty in zip(s.ly, s.types):
            if ty == 'linear_attention': [cp(y['z'][k].view(B, rows(k), *y['z'][k].shape[1:])) for k in GZ if y['z'].get(k) is not None]
            elif 'a' in y: [cp(y['a'][k]) for k in keys(y['a'])]
            else: [cp(y[k]) for k in ('K8', 'V8', 'KS', 'VS')]
        for t in [s.tok, s.len, s.delta, s.act, s.plen, s.drafts, s.lim, s.hist, s.hn, s.ring, s.stamp, s.culn] + s.dk + s.dv: cp(t)
        for tt in s.img8: [cp(t.view(B, s.icap, *t.shape[1:])) for t in tt]
        for y in s.xl or []: [cp(y[k]) for k in AZ]
        s.act.index_fill_(0, src, False)

    def read_state(s, bs, n):
        if s.gz is None: return super().read_state(bs, n)
        if s.io is not None:
            k = len(bs); gl = [y['z'] for y in s.ly if 'z' in y]; S = torch.empty(len(gl), k, 16, 128, 128, device='cuda'); C = torch.empty(len(gl), k, 6144, 3, device='cuda', dtype=bf)
            s.io.read([s.io.gdn(z, b, S[l, i], C[l, i], e, s.gz) for i, (b, e) in enumerate(zip(bs, n)) for l, z in enumerate(gl)]); return [(S[:, i], C[:, i]) for i in range(k)]
        out = []
        for b, e in zip(bs, n): r = [z_read(y['z'], b, e, s.gz.KL, s.gz.CR) for y, ty in zip(s.ly, s.types) if ty == 'linear_attention']; out.append((torch.stack([x for x, _ in r]), torch.stack([c for _, c in r])))
        return out

    def write_state(s, b, l, S, conv, n):
        if s.gz is None: return super().write_state(b, l, S, conv, n)
        gz_load(s.gz, s.gl[l]['z'], b, S, conv, n)


class Rows64:
    """The head search in whole 64-row blocks.  One warp of the scan kernel covers 4 groups of 16 rows, but checks only the first one against the row count and writes all four, so with M % 64 != 0 it writes up to
    48 rows (330 KB) past its output (found 2026-12-22: illegal address at 8 slots, silent at 16 and 32).  plug.DraftHead pads to 16 only; every rung but 256 and 128 needs more.  Padding rows repeat real rows: a zero
    row would have every token in range and go through the slow exact pass."""
    def __init__(s, e, t, exact):
        import head as HD; s.e, s.exact, s.n = e, exact, e.B * (e.T if exact else e.T - 1); q = math.lcm(64, e.T) if exact else 64; s.M = -(-s.n // q) * q;      # whole 64-row blocks and, for the verify rows, whole slots
        s.h = HD.ScreenHead(t, s.M, **(dict(T=e.T, exact=True) if exact else {}))
        s.x = torch.zeros(s.M, 1024, device='cuda', dtype=bf) if s.M > s.n else None; s.ix = torch.arange(s.M, device='cuda') % s.n; s.g = torch.full((s.M // e.T, e.T), -1, dtype=torch.long, device='cuda') if exact else None; check_rows(s.h)
    @torch._dynamo.disable
    def __call__(s, h):
        h = h.contiguous()
        if s.x is not None: torch.index_select(h, 0, s.ix, out=s.x); h = s.x
        if not s.exact: return s.h(h)[:s.n]
        s.g[:s.e.B, :-1].copy_(s.e.drafts[:, :s.e.T - 1]); return s.h(h, s.g.view(-1))[:s.n]


def check_rows(h): assert h.M % (16 * h.shape[0]) == 0, ('the scan would write past its output', h.M, h.shape)


class HView(View):
    def __init__(s, P, off, b, T, kb):
        s0 = {i: y.pop('z') for i, y in enumerate(P.ly) if 'z' in y}                   # View slices the old mixer buffers: hide the new ones, slice them here
        if s0:
            dummy = {k: torch.empty(P.B * (1 if k == 'conv' else 16), 0, device='cuda') for k in ('conv', 'S', 'LK', 'LD', 'W', 'C', 'TG')}
            for i in s0: P.ly[i].update(dummy)
        a0 = {i: y.pop('a') for i, y in enumerate(P.ly) if 'a' in y}; kd = ('K8', 'V8', 'KS', 'VS')
        for i in a0: P.ly[i].update({k: torch.empty(P.B, 0, device='cuda') for k in kd})
        super().__init__(P, off, b, T, kb); a, z = off, off + b; s.az = None
        for i, y in a0.items():
            for k in kd: del P.ly[i][k], s.ly[i][k]
            P.ly[i]['a'] = y; s.ly[i]['a'] = {k: (v[a:z] if k in keys(y) else v) for k, v in y.items()}
        if a0 and 'attnf' in P.hooks:
            import attnf; P.aflib = getattr(P, 'aflib', None) or attnf.Lib(attnf.HERE/'build/attnf2_lib.so' if P.f2 else None); s.PA = None; s.az = attnf.AttnFState(b, P.L, s.ct, s.st, s.len, s.delta, TM=T, ch=P.fch if b <= 32 else 4096, eps=P.eps, lib=P.aflib, act=s.act)      # by default the same chunk on every rung: near rounds are chosen from the weight inside a chunk, so with other chunks a page's text would depend on the moment at which the server steps down (attention author, 18:14)
        elif a0:
            import attnz; P.azlib = getattr(P, 'azlib', None) or (attnz.Lib(attnz.HERE/'build/attnz4s1_lib.so') if P.z4 else attnz.Lib()); s.PA = None      # rows per chunk as measured by its author: 2048 from 128 slots, 1024 at 64, 512 at 16
            zl, ch = P.azlib, 2048 if b >= 128 else 1024 if b >= 48 else 512
            if P.z8: nm, ch = next((l, c) for lo, l, c in EXACT if b >= lo); P.azl = getattr(P, 'azl', {}); P.azl[nm] = zl = P.azl.get(nm) or attnz.Lib(attnz.HERE/f'build/{nm}_lib.so')
            s.az = attnz.AttnState(b, P.L, s.ct, s.st, s.len, s.delta, TM=T, ch=ch, lib=zl, act=s.act)
        for i, y in s0.items():
            for k in dummy: del P.ly[i][k], s.ly[i][k]
            P.ly[i]['z'] = y; s.ly[i]['z'] = {k: (v[a * rows(k):z * rows(k)] if k in GZ and v is not None else v) for k, v in y.items()}
        if s0 and P.g6: g6 = __import__(P.g6); P.g6lib = getattr(P, 'g6lib', None) or g6.Lib(g6.HERE/f'build/{P.g6}_lib.so'); s.gz = g6.GdnzState(b, KL=P.gz.KL, bits=12, lib=P.g6lib, pos=s.len, act=s.act)
        elif s0 and 'gdnz5' in P.hooks: import gdnz5; s.gz = gdnz5.GdnzState(b, KL=P.gz.KL, lib=P.gz.lib, pos=s.len, act=s.act)
        elif s0 and P.g9: import gdnz9; assert P.gz.CR == 16 and P.gz.KL == 32 and b <= 256, (P.gz.CR, P.gz.KL, b); P.g9lib = getattr(P, 'g9lib', None) or gdnz9.Lib(gdnz9.HERE/'build/gdnz9_lib.so'); s.gz = gdnz9.GdnzState(b, KL=P.gz.KL, lib=P.g9lib, pos=s.len, act=s.act)      # needs a rung with T > 4 (conv ring of 16 rows); one state object per stream: it holds the work queue
        elif s0: import gdnz2; s.gz = gdnz2.GdnzState(b, T, KL=P.gz.KL, res=True, lib=P.gz.lib, pos=s.len, act=s.act); s.gz.CR = P.gz.CR      # one conv ring for all rungs: its size follows the largest T of the ladder
        s.xz = s.dhd = None
        if P.xl is not None:
            import attnx; P.axlib = getattr(P, 'axlib', None) or attnx.Lib(); s.XA = None; s.xl = [{k: (v[a:z] if k in AZ else v) for k, v in y.items()} for y in P.xl]      # rows per chunk as measured by its author: 1024 for a half of 128 slots ... see docs/zero/attn-decode.md
            s.xz = attnx.CrossState(b, P.xl[0]['K8'].shape[2], KM=s.Kb, ch=2048 if 96 <= b <= 128 else 1024 if b >= 48 else 512, lib=P.axlib, len=s.culn, act=s.act)
        if 'split' in P.hooks: s.lin = split_linear()
        if 'head' in P.hooks:
            assert P.drafts.shape[1] >= T - 1; s.fhead, s.dhd = Rows64(s, P.TT, True), Rows64(s, P.TD, False)
            if 'select' in P.hooks:      # the draft token is picked among the 8 best and the page's own continuations; drafts change, the output cannot (every token is verified)
                d = lib('sel'); __import__('os').environ.setdefault('ZB_NOBUILD', '1'); import hook, select_gpu; select_gpu.pair_table.__defaults__ = (str(d/'sel_pairs.npz'),); P.selw = getattr(P, 'selw', None) or torch.load(d/('sel_w2.pt' if (d/'sel_w2.pt').exists() else 'sel_w.pt'), weights_only=False); hook.Selector = (lambda *a, **k: select_gpu.Selector(*a, **dict(k, kernel='sel2'))) if (d/'sel2.cu').exists() else select_gpu.Selector;      # sel2: no sum depends on the order of the warps
                assert T in P.selw, f'no selector weights for T {T}'; hook.attach(s, P.selw[T])

        if 'gemm8' in P.hooks: assert 'gemm' not in P.hooks; lib('gemm'); import gemm_hook; gemm_hook.attach8(s)      # int8 line: in, q/k/v, gate + up in int8 with calibrated weights (version of vendor part gemm made from src/zb/gemm/release8)
        if 'gemm' in P.hooks: lib('gemm'); import gemm_hook; gemm_hook.attach(s)      # verify chain with the products of the GEMM area: norms, products and SwiGLU fused, same roundings, other order of the sums
        if 'draft' in P.hooks:      # drafter step in 39 instead of 117 launches (area metal); needs head and attnx, replaces the compiled _draft_rope; ends in s.dhd like today's, so the selector fits behind it
            assert {'head', 'attnx'} <= set(P.hooks); lib('gemm'); lib('metal'); import dropin, draft as DR; s.dr = DR.Draft(s.D, s.dw, b, s.Kb, T, s.RL, products=dropin.BodyProducts(b * s.Kb)); s._draft = lambda: s.dr(s)

    def step(s):
        if s.fa is None: return super().step()
        ids, yt, feats = s._verify(); s._accept1(ids, yt, feats); s._draft()

    def _accept1(s, ids, yt, feats):
        """_accept, token history and length limit in 15 launches instead of about 145: the drafter's own products stay, everything else is in stepio.cu"""
        fz = s._fuse(feats.view(s.B * s.T, -1))
        for i, l in enumerate(s.D.layers): c = s._rms(fz, s.dw['ly'][i][1]); s.fa.ctx(s, l.k(c), l.v(c), s.knw[i], s.dk[i], s.dv[i])
        s.fa.accept(s, ids, yt)          # last: the ring positions above use the old length

    def _draft_rope(s):
        """SpecDecoder._draft_rope, written out: same calls, except the image cross-attention (attnx) and the search of the draft tokens (head hook)"""
        if s.xz is None and s.dhd is None: return super()._draft_rope()
        D, B, C, K = s.D, s.B, s.D.C, s.Kb; ar = torch.arange(K, device='cuda'); x = D.mask.expand(B, K, -1).clone(); x[:, 0] = D.emb[s.tok]; x = x + D.pos[:K]
        bp = (s.len[:, None] + ar).view(-1); cs = (s.rc[bp][:, None], s.rs[bp][:, None]); assert K <= s.RL - C and D.img and s.xa8
        bi = torch.arange(B, device='cuda')[:, None]; brow = (s.len[:, None] + ar) % s.RL; s.stamp[bi, brow] = (s.len[:, None] + ar).int(); mask = ((s.stamp >= (s.len - C)[:, None]) & (s.stamp < (s.len + K)[:, None]))[:, None, None]
        for i, l in enumerate(D.layers):
            w1, wc, w2 = s.dw['ly'][i]; a = s._rms(x, w1).view(B * K, -1); q = s._rope(l.qn(l.q(a).view(-1, l.h, l.hd)), cs).view(B, K, l.h, l.hd).transpose(1, 2)
            kb = s._rope(l.kn(l.k(a).view(-1, l.h, l.hd)), cs).view(B, K, l.h, l.hd); vb = l.v(a).view(B, K, l.h, l.hd); s.dk[i][bi, brow] = kb; s.dv[i][bi, brow] = vb; k = s.dk[i].transpose(1, 2); v = s.dv[i].transpose(1, 2)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask); x = x + l.o(o.transpose(1, 2).reshape(B, K, -1)); xa = D.xa[i]; qi = xa.q(s._rms(x, s.dw['xa'][i]))
            if s.xz is not None: oo = torch.zeros(B * K, 1024, device='cuda', dtype=bf); s.xz.step(s.xl[i], qi.view(B * K, 1024).contiguous(), oo); x = x + xa.o(oo).view(B, K, 1024)      # idle slots stay zero
            else:
                qq = xa.qn(qi.view(B * K, xa.kvh, xa.h // xa.kvh, xa.hd)).transpose(1, 2).reshape(-1, xa.kvh, xa.hd); k8, ks, v8, vs = s.img8[i]; oo = s.XA(qq, k8, v8, ks, vs, s.cuk, s.culn)
                x = x + xa.o(oo.view(B * K, xa.h // xa.kvh, xa.kvh, xa.hd).transpose(1, 2).reshape(B, K, xa.h * xa.hd))
            u, w = l.gu(s._rms(x, w2)).chunk(2, -1); x = x + l.dn(F.silu(u) * w)
        hid = s._rms(x[:, 1:s.T], s.dw['norm'])
        s.drafts[:, :s.T - 1].copy_(s.dhd(hid.reshape(-1, 1024)).view(B, s.T - 1) if s.dhd is not None else s.dvid[(hid @ s.dhead.t()).argmax(-1)])

    def _verify(s):
        if s.gz is None: return super()._verify()
        B, T = s.B, s.T; Rw = B * T; ids = torch.cat([s.tok[:, None], s.drafts[:, :T - 1]], 1)
        h = s.emb[ids].view(Rw, 1024).contiguous(); n = torch.empty_like(h); o = None; sw = torch.empty(Rw, 3584, device='cuda', dtype=bf); ob = torch.zeros(Rw, 2048, device='cuda', dtype=bf); feats = []      # zeros: the kernel skips idle slots
        for i, (y, ty) in enumerate(zip(s.ly, s.types)):
            FU.resnorm(h, o, y['n1'], n)
            if ty == 'linear_attention': s.gz.verify(y['z'], s.lin(n, y['w']), ob)
            elif s.az is not None: s.az.step(y['a'], F.linear(n, y['w']), ob)      # reads the prefix, appends the T new rows; idle slots are skipped (their rows of ob stay zero)
            else:
                x = F.linear(n, y['w']); SP.attnpreT8(x, y['qn'], y['kn'], s.ct, s.st, s.len, s.delta, T, s.Qb, y['K'], y['V'], y['K8'], y['V8'], y['KS'], y['VS'])
                a, lse = s.PA(s.Qb.view(Rw * 4, 2, 256), y['K8'], y['V8'], s.len, KS=y['KS'], VS=y['VS']); SP.attnmix(a, lse, s.Qb, y['K'], y['V'], s.len, T, x, ob, 1)
            FU.resnorm(h, F.linear(ob, y['o']), y['n2'], n); FU.swiglu(s.lin(n, y['gu']), sw); o = F.linear(sw, y['dn'])
            if i + 1 in FEAT[:-1]: feats.append((h + o).view(B, T, 1024))
        FU.resnorm(h, o, s.norm, n); feats.append(n.view(B, T, 1024)); yt = s.fhead(n).view(B, T) if s.fhead is not None else F.linear(n, s.head).argmax(-1).view(B, T)
        return ids, yt, torch.cat(feats, -1)

    def _accept(s, ids, yt, feats):
        if s.gz is None: return super()._accept(ids, yt, feats)
        B, T = s.B, s.T; ok = (ids[:, 1:] == yt[:, :-1]).int(); m = torch.cumprod(ok, 1).sum(1); nacc = (m + 1).int()                                          # SpecDecoder._accept without the gdnc pass: `len += nacc` is the commit
        emit = torch.cat([ids[:, 1:], yt[:, -1:]], 1); emit = torch.where(s.ar[None] == m[:, None], yt.gather(1, m[:, None]).expand(-1, T), emit)
        valid = s.ar[None] <= m[:, None]; ise = torch.isin(emit, s.eos_t) & valid; first_e = torch.where(ise.any(1), ise.int().argmax(1), torch.full_like(m, T))
        nemit = torch.minimum(m + 1, first_e + 1); room = (s.L - 1 - T - s.len).clamp(min=0); nemit = torch.minimum(nemit, room); nemit = torch.where(s.act, nemit, torch.zeros_like(nemit))
        nacc = torch.where(s.act, torch.minimum(nacc, nemit.clamp(min=1)), torch.zeros_like(nacc)).int(); s.out.copy_(emit); s.nout.copy_(nemit.int())
        rpos = ((s.len[:, None] + s.ar) % s.RL); fz = s._fuse(feats.view(B * T, -1)); bi = torch.arange(B, device='cuda')[:, None]; ap = (s.len[:, None] + s.ar).view(-1)
        for i, (k, v) in enumerate(s._ctxkv(fz, ap)): s.dk[i][bi, rpos] = k.view(B, T, 8, 128); s.dv[i][bi, rpos] = v.view(B, T, 8, 128)
        s.stamp[bi, rpos] = (s.len[:, None] + s.ar).int(); newtok = yt.gather(1, (nacc.long() - 1).clamp(min=0)[:, None])[:, 0]
        s.tok.copy_(torch.where(nacc > 0, newtok, s.tok)); s.len.add_(nacc); s.act.logical_and_(~ise.any(1) & (s.len < s.L - 1 - T))
