"""Stand-alone prefill of the text model on hand-built CUDA kernels (lm.cu). No HF modules.
    m = NativeLM(state_dict, max_tokens, max_pages);  r = m([ids per page], [(h, w) merged grid per page], feat_tiles)  -> first token, GDN states, conv states, K/V, hidden states"""
import ctypes, torch
from zbk import *
from vit import wt
bf = torch.bfloat16; IMG = 248056
NAMES = 'emap feat emb x raw o u q kv g st rope jg ja bad S K V C'.split()
PL = 'w_in w_o w_up w_dn cw ad gn nw'.split()
class Pfx(ctypes.Structure): _fields_ = [(n, ctypes.c_void_p) for n in ('K', 'V', 'KS', 'VS')]
class Args(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in NAMES] + [(n, ctypes.c_void_p * 24) for n in PL] + [(n, ctypes.c_int) for n in 'M njg nja first last pages'.split()] + [('off', ctypes.c_float), ('nrows', ctypes.c_int), ('rows', ctypes.c_void_p), ('D', ctypes.c_void_p), ('gvar', ctypes.c_int), ('slot', ctypes.c_int * 25),
        ('fnorm', ctypes.c_void_p), ('w_head', ctypes.c_void_p), ('PV', ctypes.c_void_p), ('PI', ctypes.c_void_p), ('amax', ctypes.c_void_p), ('want_argmax', ctypes.c_int),
        ('S0', ctypes.c_void_p), ('C0', ctypes.c_void_p), ('pkv', ctypes.c_void_p), ('pj', ctypes.c_void_p), ('MP', ctypes.c_int), ('n0', ctypes.c_int * 16), ('pt0', ctypes.c_int * 16), ('ST', ctypes.c_longlong), ('SU', ctypes.c_longlong), ('pfx', (Pfx * 6) * 16), ('K8', ctypes.c_void_p), ('V8', ctypes.c_void_p), ('KS', ctypes.c_void_p), ('VS', ctypes.c_void_p), ('shape', ctypes.c_int), ('njc', ctypes.c_int), ('jc', ctypes.c_void_p), ('segs', ctypes.c_void_p), ('sg', ctypes.c_void_p), ('ckv', ctypes.c_void_p), ('MC', ctypes.c_int), ('pad_', ctypes.c_int),
        ('oa', ctypes.c_void_p * 24), ('ob', ctypes.c_void_p * 24), ('oc', ctypes.c_void_p * 24), ('fz', ctypes.c_int), ('MA', ctypes.c_int), ('ja2', ctypes.c_void_p), ('nja2', ctypes.c_int), ('stag', ctypes.c_int)] + [(n, ctypes.c_void_p) for n in 'jsg jsm jsx RV RK SI MT SS'.split()] + [('njs', ctypes.c_int), ('njx', ctypes.c_int), ('avar', ctypes.c_int), ('nf', ctypes.c_int)] + [(n, ctypes.c_void_p) for n in 'hs ks ps RB RS NQ jf jc5'.split()] + [('njc5', ctypes.c_int), ('nbm', ctypes.c_int), ('bmap', ctypes.c_void_p), ('ja3', ctypes.c_void_p), ('nja3', ctypes.c_int), ('pad6', ctypes.c_int)]
HOOK = ctypes.CFUNCTYPE(None, ctypes.c_int); VP24 = ctypes.c_void_p * 24
class Args8(ctypes.Structure): _fields_ = [('mode', ctypes.c_int), ('pad', ctypes.c_int)] + [(n, VP24) for n in 'gb1 gb2 w_in w_o w_up w_dn cs_in cs_o cs_up cs_dn ic_o'.split()] + [(n, ctypes.c_void_p) for n in ('A', 'B', 'RA', 'RB')]
I8 = ('i8_constants_pk.pt', '1ffceb4035c4816f')   # constants per input channel {(layer, 'in' | 'up' | 'out' | 'down'): [K]}, see zbk.constants


class NativeLM:
    def __init__(s, sd, max_tokens=12000, max_pages=4, pre='model.language_model.'):
        g = lambda k: sd[pre + k].to('cuda'); s.L = lib('lm'); s.keep = []; a = s.a = Args(); assert s.L.lm_args_size() == ctypes.sizeof(Args)
        def put(name, t, i=None):
            t = t.contiguous(); s.keep.append(t)
            if i is None: setattr(a, name, t.data_ptr())
            else: getattr(a, name)[i] = t.data_ptr()
            return t
        for l in range(24):
            p = f'layers.{l}.'; n1, n2 = 1 + g(p + 'input_layernorm.weight').float(), 1 + g(p + 'post_attention_layernorm.weight').float(); fold = lambda w, n: wt((w.float() * n).to(bf))
            if l % 4 != 3:
                q = p + 'linear_attn.'; w = g(q + 'in_proj_qkv.weight').view(3, 16, 128, 1024); z = g(q + 'in_proj_z.weight').view(1, 16, 128, 1024)
                put('w_in', fold(torch.cat([torch.cat([w, z]).transpose(0, 1).reshape(8192, 1024), g(q + 'in_proj_b.weight'), g(q + 'in_proj_a.weight')]), n1), l); put('w_o', wt(g(q + 'out_proj.weight').to(bf)), l)
                put('cw', g(q + 'conv1d.weight').float().view(3, 16, 128, 4).transpose(0, 1).reshape(-1, 4), l); put('ad', torch.cat([-g(q + 'A_log').float().exp(), g(q + 'dt_bias').float()]), l); put('gn', g(q + 'norm.weight').float(), l)
            else:
                q = p + 'self_attn.'; put('w_in', fold(torch.cat([g(q + f'{x}_proj.weight') for x in 'qkv']), n1), l); put('w_o', wt(g(q + 'o_proj.weight').to(bf)), l); put('nw', torch.cat([1 + g(q + 'q_norm.weight').float(), 1 + g(q + 'k_norm.weight').float()]), l)
            put('w_up', fold(torch.stack([g(p + 'mlp.gate_proj.weight').view(112, 32, 1024), g(p + 'mlp.up_proj.weight').view(112, 32, 1024)], 1).reshape(7168, 1024), n2), l); put('w_dn', wt(g(p + 'mlp.down_proj.weight').to(bf)), l)
        s.emb = put('emb', g('embed_tokens.weight').to(bf)); s.head = sd['lm_head.weight'].to('cuda') if 'lm_head.weight' in sd else s.emb; s.norm = put('fnorm', 1 + g('norm.weight').float()); a.off = 0.; a.gvar = 5; a.shape = 1; s.ops = None; a.fz = 24; a.stag = 0; a.avar = 1; s.kvlast = False; s.sd, s.pre_, s.q8, s.i8on = sd, pre, None, False; s.seg = None if os.environ.get('ZB_SEG') == 'auto' else 1
        M = s.M = pad16(max_tokens) // 16; s.mp = max_pages; z = lambda *sh, dt=bf: torch.zeros(*sh, dtype=dt, device='cuda')
        s.b = {n: put(n, z(m + 2200, 256)) for n, m in dict(x=M * 64, raw=(M + 8) * 514, o=M * 128, u=M * 224, q=2 * M * 64, kv=2 * M * 32, g=M * 128).items()}
        put('RS', z(2 * max_pages * 384, 256)); put('NQ', z((M + 8) * 16 * 64, dt=torch.float32)); s.RB = None; s.st = put('st', z(M * 16 * 16, 2, dt=torch.float32)); s.bad = put('bad', z(1, dt=torch.int32)); s.S = put('S', z(18 * max_pages, 16, 128, 128, dt=torch.float32)); s.K = put('K', z(6 * 2 * M * 16, 256)); s.V = put('V', z(6 * 2 * M * 16, 256)); s.C = put('C', z(18 * max_pages, 6144, 3))
        for l in range(25): a.slot[l] = -1
        s.inv = 1.0 / (1e7 ** (torch.arange(0, 64, 2, dtype=torch.float, device='cuda') / 64))

    @staticmethod
    def positions(ids, h, w, keep=None):
        """M-RoPE positions [3, P] of  text | image tokens | text  and the rope delta. h, w: merged grid. keep: kept merged tokens (ascending) when blank ones were dropped: every kept token
        stays at its original position and the text after the image starts where it would start for the full image."""
        P = ids.shape[0]; i0 = int((ids == IMG).nonzero()[0]); k = torch.arange(h * w) if keep is None else keep.cpu().long(); n = len(k); assert int((ids == IMG).sum()) == n, (int((ids == IMG).sum()), n)
        pos = torch.empty(3, P, dtype=torch.long); pos[:, :i0] = torch.arange(i0); pos[0, i0:i0 + n] = i0; pos[1, i0:i0 + n] = i0 + k // w; pos[2, i0:i0 + n] = i0 + k % w; nx = i0 + max(h, w)
        pos[:, i0 + n:] = torch.arange(P - i0 - n) + nx; return pos, nx - i0 - n

    def set_prompt(s, ops):
        """ops = prompt_ops.pt[live]: {GDN layer: (A [16, 128, 128], B [16, 128, 128], conv [6144, 3]), attention layer: (K before rope [2, T, 256], V [2, T, 256]), 'F': (drafter features [T, 5 * 1024],)}.
        The T prompt rows behind the image are then not computed: state S <- A S + B per head, constant conv history, constant K/V rows (rotated to their position on the page); only the rows after them run."""
        T = ops['F'][0].shape[0]; s.ops = dict(T=T, F=ops['F'][0].to('cuda', bf), KV={l: tuple(t.cuda().float() for t in ops[l]) for l in range(3, 24, 4)}); s.ck = {}; s.opk = []
        for l in range(24):
            if l % 4 != 3:
                A, B, C = ops[l]; t = (tile(A.cuda().to(bf), True).contiguous(), B.cuda().float().contiguous(), C.cuda().to(bf).contiguous()); s.opk.append(t); s.a.oa[l], s.a.ob[l], s.a.oc[l] = (x.data_ptr() for x in t)

    def const_kv(s, nx):
        """constant K/V rows with the rope of positions nx .. nx + T - 1 (cached): row-major K, V [6, 2, T, 256] and key tiles [6, 2, ceil(T / 16), 32, 256]"""
        if nx not in s.ck:
            T = s.ops['T']; an = (torch.arange(T, device='cuda') + nx).float()[:, None] * s.inv; c, sn = an.cos(), an.sin(); K, V = (torch.stack([s.ops['KV'][l][i] for l in range(3, 24, 4)]) for i in (0, 1)); a, b = K[..., :32], K[..., 32:64]
            K = torch.cat([a * c - b * sn, b * c + a * sn, K[..., 64:]], -1).to(bf); V = V.to(bf); p = lambda t: torch.nn.functional.pad(t, (0, 0, 0, pad16(T) - T)); m = pad16(T) // 16
            s.ck[nx] = (K, V, torch.cat([tile(p(K), True), tile(p(V).view(6, 2, m, 16, 16, 16).permute(0, 1, 2, 4, 5, 3).contiguous(), True)[:, :, :, :, 0, 0]], 3).contiguous())
            K_, V_, c_ = s.ck[nx]; s.ck[nx] = (K_, V_, c_.view(torch.int32).view(*c_.shape[:-1], 32, 4).transpose(-1, -2).contiguous().view(*c_.shape[:-1], 128).view(bf))   # word-major tiles
            if len(s.ck) > 64: s.ck.pop(next(iter(s.ck)))
        return s.ck[nx]

    def prepare(s, ids, grids=None, feat_start=None, keep=None, pos=None, prefix=None, const=None):
        """ids: token ids per page (image positions = IMG, one per KEPT merged token). Positions: from grids / keep, or explicit pos ([3, P] per page).
        feat_start: first merger-output row of each page.  const: use the constant prompt block (default: if set_prompt() was called and this is not a continuation).
        prefix: continue running requests instead of starting prompts, one dict per page:
          n0 tokens so far, delta, S [18, 16, 128, 128] fp32, conv [18, 6144, 3] bf16, kv: 6 tuples (K, V, KS, VS), ST, SU = element strides per token / per kv head, the same for all pages (engine slots: 512, 256; KS = VS = None: bf16 source)
        Row layout: the first piece of every page (all rows up to the end of the image, or everything), then the second pieces (live prompt rows behind the constant block); every piece starts at a new row tile."""
        np = len(ids); keep = keep or [None] * np; a = s.a; s.pre = prefix; const = (s.ops is not None and not prefix) if const is None else const; T = s.ops['T'] if const else 0; A, B, s.delta, s.nx = [], [], [], []   # pieces: (ids, pos [3, n])
        for q, i in enumerate(ids):
            n = len(i)
            if prefix: d = prefix[q]['delta']; po = (torch.arange(n) + prefix[q]['n0'] + d).expand(3, n)
            elif pos is not None: po = pos[q]; d = int(po.max()) + 1 - n
            else: po, d = s.positions(i, *grids[q], keep[q])
            s.delta.append(d); e = int((i == IMG).nonzero()[-1]) + 1 if const else n; s.nx.append(int(po[0, e]) if const else None); assert not const or n - e > T, (n, e, T)
            A.append((i[:e], po[:, :e])); B.append((i[e + T:], po[:, e + T:])) if const else None
        pieces = A + B; st = [0]
        for i, _ in pieces: st.append(st[-1] + pad16(len(i)) // 16)
        s.start, s.n, s.np = st, [len(i) for i, _ in pieces], np; s.last = [(st[p] * 16 + s.n[p] - 1) for p in (range(np, 2 * np) if const else range(np))]; s.P = [len(i) + (prefix[q]['n0'] if prefix else 0) for q, i in enumerate(ids)]
        M = a.M = st[-1]; assert M <= s.M and np <= s.mp <= 16; em, cs = [], []
        for q, (i, po) in enumerate(pieces):
            n, m = len(i), pad16(len(i)); e = torch.full((m,), -1, dtype=torch.int32); e[:n] = -(i.int() + 2); im = i == IMG
            if feat_start is not None and im.any(): e[:n][im] = feat_start[q] + torch.arange(int(im.sum()), dtype=torch.int32)
            em.append(e); fr = up(po.contiguous()).float()[..., None] * s.inv; th = fr[0].clone(); th[:, 1:33:3] = fr[1][:, 1:33:3]; th[:, 2:30:3] = fr[2][:, 2:30:3]; c = torch.zeros(m, 32, 2, device='cuda'); c[:n] = torch.stack([th.cos(), th.sin()], -1); cs.append(c)
        put = lambda n, t: (setattr(s, n, up(t.contiguous())), setattr(a, n, getattr(s, n).data_ptr()))[0]; i32 = lambda x: torch.tensor(x, dtype=torch.int32)
        put('emap', torch.cat(em)); put('rope', torch.cat(cs).view(M, 2, 8, 2, 2, 4, 2, 2).permute(0, 3, 4, 1, 2, 5, 6, 7))
        put('jg', i32([(st[p], s.n[p], h, p) for p in range(np) for h in range(16)])); f = np if const else 0; put('jc', i32([(st[f + p], s.n[f + p], h, p) for p in range(np) for h in range(16)])); a.njg = a.njc = 16 * np; a.pages = np
        # gdn5: slots of the row tiles whose first 3 rows need the conv history of another block (borders of the 8-tile blocks of in5; frozen runs start a second launch at the live rows), of a conv state or of the constant block
        hs, ks, ps, jf, jc = [-1] * (M + 9), [-1] * (M + 9), [0] * (M + 9), [], []; first = {st[q]: q for q in range(len(pieces))}; m0 = st[np] if const else M
        for r in first: ps[r] = 1
        for r in sorted(set(range(0, M, 8)) | set(range(m0, M, 8)) | set(first)):
            q = first.get(r); src = 0 if q is None else 1 if prefix else 2 if q >= np else None   # start of a fresh prompt: history 0, nothing to repair
            if src is not None: hs[r] = len(jf); jf.append((r, src, 0 if q is None else q % np, 0))
        for p in range(np):   # raw rows for the conv state export: the row tiles of the last 3 tokens of each page
            q = p + (np if const else 0); r = st[q] + (max(s.n[q] - 3, 0) >> 4); ks[r] = 2 * p; jc += [(2 * p, s.n[q], h, p) for h in range(16)]
            if r + 1 < st[q + 1]: ks[r + 1] = 2 * p + 1
        put('hs', i32(hs)); put('ks', i32(ks)); put('ps', i32(ps)); put('jf', i32(jf or [(0, 0, 0, 0)])); put('jc5', i32(jc)); a.nf, a.njc5 = len(jf), len(jc)
        if getattr(s, 'RB', None) is None or s.RB.shape[0] < len(jf): put('RB', torch.zeros(len(jf) + 16, 2, 384, 12, 2, dtype=torch.int32, device='cuda'))
        G = 1 if const else (s.seg if s.seg is not None else {1: 3, 2: 2}.get(np, 1)); a.njs = 0   # segments per page: one GDN chain per head leaves 92 of 108 SMs idle for one page (s.seg: 1 = off, the default: results do not depend on how many pages share a forward; None (ZB_SEG=auto) = as many as fit, 4 ms faster for a single page, equal up to rounding)
        if G > 1 and min(s.n[:np]) > 128 * G:
            cut = [[round(-(-s.n[p] // 64) * i / G) * 64 for i in range(G)] + [s.n[p]] for p in range(np)]; ls = [(p, k, st[p] + cut[p][k] // 16, cut[p][k + 1] - cut[p][k]) for p in range(np) for k in range(G)]
            j = sorted([(r, n, h | kd << 8 | k << 16, p) for p, k, r, n in ls for h in range(16) for kd in ((1, 2) if k else (0,))], key=lambda x: -x[1]); jx = [(r + c // 16, min(64, n - c), h | k << 16, p) for p, k, r, n in ls if k for h in range(16) for c in range(0, n, 64)]
            put('jsg', i32(j)); put('jsm', i32([(G, h, p, 0) for p in range(np) for h in range(16)])); put('jsx', i32(jx)); a.njs, a.njx = len(j), len(jx); z = lambda nm, *sh, dt=bf: None if getattr(s, nm, None) is not None and getattr(s, nm).numel() >= torch.Size(sh).numel() else put(nm, torch.empty(*sh, dtype=dt, device='cuda'))
            z('RV', (M + 4) * 128, 256); z('RK', (M + 4) * 128, 256); z('SI', np * 16 * 4 * 64, 256); z('MT', np * 16 * 4 * 128, 256); z('SS', np * 16 * 4, 128, 128, dt=torch.float32)
        a.S0 = a.C0 = a.pkv = a.pj = a.sg = a.ckv = a.rows = None; a.want_argmax = 0; pt = []   # rows (drafter feature export) is set by NativePrefill.prepare after this
        if const:
            put('sg', i32([(st[np + p], s.n[np + p]) for p in range(np)])); d = sorted(set(s.nx)); s.ckt = torch.cat([s.const_kv(x)[2] for x in d], 2).contiguous(); a.ckv, a.MC = s.ckt.data_ptr(), s.ckt.shape[2]; slot = {x: k * (pad16(T) // 16) for k, x in enumerate(d)}
        if prefix:
            s.S0 = torch.stack([x['S'].float() for x in prefix], 1).contiguous(); s.C0 = torch.stack([x['conv'].to(bf) for x in prefix], 1).contiguous(); a.S0, a.C0 = s.S0.data_ptr(), s.C0.data_ptr(); t = 0
            for p, x in enumerate(prefix):
                a.n0[p], a.pt0[p] = x['n0'], t; pt.append((t, x['n0'])); t += pad16(x['n0']) // 16; assert p == 0 or (a.ST, a.SU) == (x['ST'], x['SU']); a.ST, a.SU = x['ST'], x['SU']
                for l in range(6):
                    for nm, y in zip(('K', 'V', 'KS', 'VS'), x['kv'][l]): setattr(a.pfx[p][l], nm, None if y is None else y.data_ptr())
            a.MP = t; s.pkv = torch.empty(2 * t * 32 + 64, 256, device='cuda', dtype=bf); a.pkv = s.pkv.data_ptr()
        sg, ja = [], []   # key segments of every piece: [running prefix] [image rows] [constant rows] own rows (causal)
        for q in range(len(pieces)):
            p = q % np; l = ([(1, *pt[p], 0)] if prefix else []) + ([(0, st[p], s.n[p], 0), (2, slot[s.nx[p]], T, 0)] if q >= np else []) + [(0, st[q], -1, 0)]; k0 = len(sg); sg += l
            ja += [(r, k0, len(l), u | st[q + 1] << 8) for u in range(2) for r in range(st[q], st[q + 1], 2)]
        w = lambda x: sum((s.start[0] * 0 + (x[0] - g[1] if g[2] < 0 else (g[2] + 15) // 16)) for g in sg[x[1]:x[1] + x[2]]); ja.sort(key=lambda x: -w(x)); put('segs', i32(sg)); put('ja', i32(ja)); a.nja = len(ja)   # long rows first
        a.nbm = 0
        if s.kvlast and not const and not prefix:   # last layer: everything only from the row tile of the first token behind the image on. Same first token, states, K and V; drafter feature 24 of the image rows is then the normalised INPUT of the last layer
            r0 = [st[p] + (int((ids[p] == IMG).nonzero()[-1]) + 1) // 16 for p in range(np)]; bm = [(r, st[p + 1]) for p in range(np) for r in range(r0[p], st[p + 1], 8)]
            j3 = [(r, p, 1, u | st[p + 1] << 8) for u in range(2) for p in range(np) for r in range(r0[p], st[p + 1], 2)]; j3.sort(key=lambda x: st[x[1]] - x[0]); put('bmap', i32(bm)); put('ja3', i32(j3)); a.nbm, a.nja3 = len(bm), len(j3)
        a.MA = st[np] if const else 0; j2 = [x for x in ja if x[0] >= a.MA]; put('ja2', i32(j2)); a.nja2 = len(j2)   # freezing (a.fz < 24) needs the split into image rows and live rows, i.e. the constant prompt block

    def want_int8(s, on=True):
        """also write the K/V of all new rows as int8 rows + scales in the layout of the decode engine's slots (kv8(p) returns them per page)"""
        a = s.a
        if not on: a.K8 = a.V8 = a.KS = a.VS = None; return
        R = s.M * 16; z = lambda *sh, dt: torch.empty(*sh, dtype=dt, device='cuda'); s.K8, s.V8, s.KS, s.VS = z(6 * R, 2, 256, dt=torch.int8), z(6 * R, 2, 256, dt=torch.int8), z(6 * R, 2, dt=torch.float32), z(6 * R, 2, dt=torch.float32)
        a.K8, a.V8, a.KS, a.VS = (t.data_ptr() for t in (s.K8, s.V8, s.KS, s.VS))

    def set_int8(s, mode=1, const=None, weights='gptq'):
        """int8 products (approximate: teacher-forced misses at the bf16 noise floor, src/zb/gemm/i8_recipe.py). mode: 0 off, 1 = in_proj, q/k/v and gate + up, 2 = out_proj, 4 = down_proj, 7 = all (4 needs 1).
        const: {(layer, 'in' | 'up' | 'out' | 'down'): constant per input channel} or None = the file I8. weights: 'gptq' = calibrated integers (zbk.py: file I8W for in and up; with mode 2 or 4 also I8WO for out and down), 'round' = all weights rounded to the nearest integer. Used for whole pages only; continuations (verify), runs with the constant prompt block, segments or skipped rows stay in bf16."""
        assert not (mode & 4) or mode & 1; s.i8on = mode > 0
        if not mode: return
        od = bool(weights == 'gptq' and mode & 6)   # out / down in int8: their calibrated weights come from a file of their own
        if s.q8 is None or od and not s.q8od:
            s.q8od = od
            from quant8 import weights8, tiles8; const = constants(*I8) if const is None else const; cal = {} if weights != 'gptq' else {**constants(*I8W), **constants(*I8WO)} if od else constants(*I8W)
            s.L8 = lib('lm8'); q = s.q8 = Args8(); assert s.L8.lm8_args_size() == ctypes.sizeof(Args8) and s.L8.lm_args_size() == ctypes.sizeof(Args); s.k8, s.k8up = [], []; z = lambda t: torch.cat([t, torch.zeros(128, device='cuda')]).contiguous()
            def put(n, l, t): s.k8.append(t); getattr(q, n)[l] = t.data_ptr()
            for l in range(24):
                g = lambda k: s.sd[s.pre_ + f'layers.{l}.{k}'].to('cuda').float(); c = {k: const[l, k].cuda().float() for k in ('in', 'up', 'out', 'down')}
                def prod(names, x, order=lambda t: t):   # integers and scales of the products `names` with constants c[x], stacked by `order` (a function of the rows)
                    if all((l, k) in cal for k in names): q, e = (torch.cat([cal[l, k][i] for k in names]).cuda() for i in (0, 1)); assert all(torch.equal(cal[l, k][2], const[l, x]) for k in names), 'weights calibrated with other constants'; return tiles8(order(q)), order(e.float()[:, None])[:, 0].contiguous()
                    return weights8(order(torch.cat([g(k + '.weight') for k in names]) * c[x]))
                if l % 4 != 3: k = 'linear_attn.'; o = k + 'out_proj'; put_in = prod([k + f'in_proj_{x}' for x in ('qkv', 'z', 'b', 'a')], 'in', lambda t: torch.cat([torch.cat([t[:6144].view(3, 16, 128, -1), t[6144:8192].view(1, 16, 128, -1)]).transpose(0, 1).reshape(8192, -1), t[8192:]]))
                else: k = 'self_attn.'; o = k + 'o_proj'; put_in = prod([k + f'{x}_proj' for x in 'qkv'], 'in')
                f = torch.stack([torch.ones(112, 32, device='cuda'), 1 / c['down'].view(112, 32)], 1).reshape(-1)   # the hidden units leave the SwiGLU divided by down's constants
                for n, (t, cs), e in (('in', put_in, 1.), ('o', prod([o], 'out'), 1.), ('up', prod(['mlp.gate_proj', 'mlp.up_proj'], 'up', lambda t: t.view(2, 112, 32, -1).transpose(0, 1).reshape(7168, -1)), f), ('dn', prod(['mlp.down_proj'], 'down'), 1.)): put('w_' + n, l, t); put('cs_' + n, l, z(cs * e)); n == 'up' and s.k8up.append((s.k8[-1], z(cs)))
                put('gb1', l, torch.stack([(1 + g('input_layernorm.weight')) / c['in'], torch.zeros(1024, device='cuda')], -1).contiguous()); put('gb2', l, torch.stack([(1 + g('post_attention_layernorm.weight')) / c['up'], torch.zeros(1024, device='cuda')], -1).contiguous()); put('ic_o', l, (1 / c['out']).contiguous())
            M = s.M; s.b8 = (torch.zeros(M * 32 + 64, 256, dtype=bf, device='cuda'), torch.zeros(M * 112 + 64, 256, dtype=bf, device='cuda'), torch.zeros(M * 8 + 16, 2, device='cuda'), torch.zeros(M * 8 + 16, 2, device='cuda')); q.A, q.B, q.RA, q.RB = (t.data_ptr() for t in s.b8)
        s.q8.mode = mode
        for l, (a, b) in enumerate(s.k8up): s.q8.cs_up[l] = (a if mode & 4 else b).data_ptr()   # hidden units divided by down's constants, or as they are for a bf16 down

    def kv8(s, p): R, a, n = s.a.M * 16, s.start[p] * 16, s.n[p]; return [tuple(t[l * R + a:l * R + a + n] for t in (s.K8, s.V8, s.KS, s.VS)) for l in range(6)]   # per attention layer (K8, V8 [n, 2, 256], KS, VS [n, 2])

    def argmax_rows(s):
        """before run(): ask for the argmax of every row. After run(): s.argmax() -> list of [n] token ids"""
        if not s.a.w_head: s.whead = wt((s.head.float() * s.norm).to(bf)); s.a.w_head = s.whead.data_ptr()
        R = s.a.M * 16; s.PV = torch.empty(R, 3880, device='cuda'); s.PI = torch.empty(R, 3880, device='cuda', dtype=torch.int32); s.am = torch.empty(R, device='cuda', dtype=torch.int32); a = s.a; a.PV, a.PI, a.amax, a.want_argmax = s.PV.data_ptr(), s.PI.data_ptr(), s.am.data_ptr(), 1

    def argmax(s): return [s.am[a * 16:a * 16 + n] for a, n in zip(s.start, s.n)]   # per piece

    def as_prefix(s, p):
        """state of page p after run() in the form prepare(prefix=) takes (tests; bf16 K/V of this module's own layout; only for a run that itself started from an empty state)"""
        t = s.state(p); ls = [l for l in range(24) if l % 4 != 3]
        return dict(n0=s.P[p], delta=s.delta[p], S=torch.stack([t['S'][l] for l in ls]).clone(), conv=torch.stack([t['conv'][l] for l in ls]).clone(), kv=[(t['K'][l].transpose(0, 1).contiguous(), t['V'][l].transpose(0, 1).contiguous(), None, None) for l in range(3, 24, 4)], ST=512, SU=256)   # [n, 2, 256], the engine's slot layout

    def set_x(s, xs):
        """tests: overwrite the hidden state (list of [n, 1024]) and its row statistics"""
        M = s.a.M; x = torch.zeros(M * 16, 1024, device='cuda', dtype=bf)
        for a, y in zip(s.start, xs): x[a * 16:a * 16 + len(y)] = y.to('cuda', bf)
        s.b['x'][:M * 64] = tile(x).view(-1, 256); y = x.float().view(M, 16, 16, 64); s.st[:M * 256] = torch.stack([y.sum(-1), (y * y).sum(-1)], -1).transpose(1, 2).reshape(-1, 2)

    def get_x(s): M = s.a.M; x = untile(s.b['x'][:M * 64].view(M, 64, 256)); return [x[a * 16:a * 16 + n] for a, n in zip(s.start, s.n)]

    def run(s, feat=None, first=0, last=24, hook=None):
        s.a.feat = None if feat is None else feat.data_ptr()   # None: keep the injected hidden state (tests)
        s.a.first, s.a.last = first, last; s.hk = HOOK(hook) if hook else ctypes.cast(None, HOOK); i8 = s.i8on and not (s.pre or s.a.sg or s.a.njs or s.a.nbm); r = s.L8.lm8_run(ctypes.byref(s.a), ctypes.byref(s.q8), s.hk, ST()) if i8 else s.L.lm_run(ctypes.byref(s.a), s.hk, ST()); assert r == 0, r

    def state(s, p):
        """per-page results in the layout of the HF cache: S {layer: [16, 128, 128]}, conv {layer: [6144, 3]}, K / V {layer: [2, n, 256]} (with the constant prompt rows in their place)"""
        np, R = s.np, s.a.M * 16; g = [q for q in (p, np + p) if q < len(s.n)]; K, V = ([t[:12 * R].view(6, 2, R, 256)[:, :, s.start[q] * 16:s.start[q] * 16 + s.n[q]] for q in g] for t in (s.K, s.V))
        if len(g) == 2: c = s.const_kv(s.nx[p]); K, V = torch.cat([K[0], c[0], K[1]], 2), torch.cat([V[0], c[1], V[1]], 2)
        else: K, V = K[0], V[0]
        gl = [l for l in range(24) if l % 4 != 3]; return dict(S={l: s.S[i * np + p] for i, l in enumerate(gl)}, conv={l: s.C[i * np + p] for i, l in enumerate(gl)}, K={l: K[l // 4] for l in range(3, 24, 4)}, V={l: V[l // 4] for l in range(3, 24, 4)})

    def logits(s):
        M = s.a.M; r = up(torch.tensor(s.last)); x = untile(s.b['x'][:M * 64].view(M, 64, 256))[r].float(); return torch.nn.functional.linear((x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * s.norm).to(bf), s.head)
