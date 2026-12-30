"""Drop-in replacement for the HF forward of src/pf_worker.py: ViT + text prefill of several pages in one pass on hand-built kernels.
    pf = NativePrefill(MODEL, max_patches, max_tokens, max_pages)
    res = pf([x0, x1, ...])      x = processor output of one page (input_ids, pixel_values, image_grid_thw), single image
                                 optional x['keep']: indices of the merged (32x32 px) image tokens to keep, ascending; the others vanish from ViT and LM, all positions stay what they were.
                                 pixel_values / input_ids may be full (thinned here) or already thinned.
    res[i] = (layers, first_token, rope_delta, P, H_last[C, 5*1024], H_img[Ti, 5*1024])   exactly the tuple the worker sends to the decode process"""
import ctypes, glob, os, numpy as np, torch
from safetensors.torch import load_file
from zbk import *
from vit import NativeViT
from lm import NativeLM, IMG
FEAT = (4, 10, 16, 22, 24)


class NativePrefill:
    def __init__(s, model, max_patches=40000, max_tokens=12500, max_pages=4, feat=FEAT, C=64, prompt=None, int8=None):   # prompt: entry of prompt_ops.pt (constant prompt block), see NativeLM.set_prompt
        # int8: (text, vision) = mode sums of NativeLM.set_int8 and NativeViT.set_int8, approximate; (1, 7) is the recipe that passed the screen (docs/zero/prefill-kernels.md), +0.28 misses per 1,000; (7, 7) = out and down of the text model in int8 as well: withdrawn, not tested on the card. None: the environment variable ZB_PF_INT8='1,7', without it bf16
        sd = {}; [sd.update(load_file(f)) for f in glob.glob(model + '/*.safetensors')]
        s.v, s.m, s.feat, s.C = NativeViT(sd, max_patches), NativeLM(sd, max_tokens, max_pages), feat, C
        if prompt is not None: s.m.set_prompt(prompt)
        s.int8 = tuple(int(k) for k in os.environ['ZB_PF_INT8'].split(',')) if int8 is None and os.environ.get('ZB_PF_INT8') else int8 or (0, 0); s.int8[0] and s.m.set_int8(s.int8[0]); s.int8[1] and s.v.set_int8(s.int8[1])
        for i, l in enumerate(feat): s.m.a.slot[l] = i
        s.hl, s.pin, s.cpp = hostlib('host'), True, True; s.hl.page_tables.restype = ctypes.c_int64; s.ax = torch.from_numpy(np.array([0] + [(1, 2, 0)[(i - 1) % 3] for i in range(1, 32)])).cuda()   # cpp: tables of whole pages from host.cpp, else the PyTorch versions (same bits)

    def prepare_pages(s, xs):
        """prepare() for whole pages in one host call and one upload (host.cpp)"""
        n = len(xs); v, m = s.v, s.m; assert n <= m.mp <= 16; g = np.array([[int(k) for k in x['image_grid_thw'][0, 1:]] for x in xs], np.int32); s.pix = [x['pixel_values'] for x in xs]; ids = [np.ascontiguousarray(x['input_ids'][0].cpu().numpy(), np.int64) for x in xs]
        keep = [None if x.get('keep') is None else np.ascontiguousarray(x['keep'].cpu().numpy(), np.int64) for x in xs]; nk = np.array([0 if k is None else len(k) for k in keep], np.int32); full = np.array([p.shape[0] == h * w for p, (h, w) in zip(s.pix, g)], np.int32); ni = np.array([len(i) for i in ids], np.int32)
        A = lambda x: x.ctypes.data_as(ctypes.c_void_p); V = lambda x: (ctypes.c_void_p * n)(*(None if t is None else t.ctypes.data for t in x)); sv, st, cut = (np.zeros(n + 1, np.int32) for _ in range(3)); nt, de = np.zeros(n, np.int32), np.zeros(n, np.int32); pos, cnt = np.zeros(15, np.int64), np.zeros(6, np.int32); cap = 24 * int(ni.sum() + (g[:, 0] * g[:, 1]).sum()) + 4000 * n + 4000
        u = torch.empty(cap, dtype=torch.int32, pin_memory=s.pin); r = s.hl.page_tables(n, A(g), V(ids), A(ni), V(keep), A(nk), A(full), IMG, s.C, v.ROWS, ctypes.c_void_p(u.data_ptr()), ctypes.c_int64(cap), A(pos), A(cnt), A(sv), A(st), A(nt), A(de), A(cut)); assert r > 0, ('page tables', r)   # -1: buffer too small, -2: image tokens do not fit the image size
        Mv, nj, M, nf, nja, nr = cnt.tolist(); assert Mv <= v.M and M <= m.M, (Mv, v.M, M, m.M); tb = s.tb = up(u[:r]); ad = [tb.data_ptr() + 4 * int(k) for k in pos]
        a = v.a; v.start, v.ns = sv.tolist(), [4 * (int(h) * int(w) // 4 if k is None else len(k)) for (h, w), k in zip(g, keep)]; a.map, a.bias, a.jobs, a.njobs, a.M, a.pos, a.rope = ad[0], ad[2], ad[3], nj, Mv, v.b['pos'].data_ptr(), v.b['rope'].data_ptr()
        for i, (h, w) in enumerate(g.tolist()): pp, rp = v.grid(h, w); q = v.L.vit_gather(P(pp), P(rp), ctypes.c_void_p(ad[1] + 64 * v.start[i]), P(v.b['pos'][v.start[i] * 48:]), P(v.b['rope'][v.start[i] * 256:]), I(v.start[i + 1] - v.start[i]), ST()); assert q == 0, q
        a = m.a; m.pre, m.np, m.start, m.n, m.delta, m.nx = None, n, st.tolist(), nt.tolist(), de.tolist(), [None] * n; m.P = list(m.n); m.last = [m.start[p] * 16 + m.n[p] - 1 for p in range(n)]
        th = tb[int(pos[5]):int(pos[5]) + 48 * M].view(torch.float32).view(3, M * 16); an = th[s.ax].T * m.inv; c = torch.stack([an.cos(), an.sin()], -1).masked_fill_((th[0] < 0)[:, None, None], 0.); m.rope = c.view(M, 2, 8, 2, 2, 4, 2, 2).permute(0, 3, 4, 1, 2, 5, 6, 7).contiguous()
        a.M, a.pages, a.njg, a.njc, a.njc5, a.nf, a.nja, a.nja2, a.njs, a.nbm, a.MA, a.want_argmax, a.nrows = M, n, 16 * n, 16 * n, 16 * n, nf, nja, nja, 0, 0, 0, 0, nr; a.rope = m.rope.data_ptr(); a.S0 = a.C0 = a.pkv = a.pj = a.sg = a.ckv = None
        a.emap, a.jg, a.jc, a.hs, a.ks, a.ps, a.jf, a.jc5, a.segs, a.ja, a.ja2, a.rows = ad[4], ad[6], ad[6], ad[7], ad[8], ad[9], ad[10], ad[11], ad[12], ad[13], ad[13], ad[14]
        if m.RB is None or m.RB.shape[0] < nf: m.RB = torch.zeros(nf + 16, 2, 384, 12, 2, dtype=torch.int32, device='cuda'); a.RB = m.RB.data_ptr()
        s.cut = cut.tolist(); s.rows = tb[int(pos[14]):int(pos[14]) + nr]; s.D = torch.empty(nr, len(s.feat) * 1024, dtype=torch.bfloat16, device='cuda'); a.D = s.D.data_ptr()

    def prepare(s, xs, const=None):   # const: None = constant prompt block if one was given, False = run the exact prompt
        if s.cpp and not (s.m.ops is not None and const is None or const) and s.m.seg == 1 and not s.m.kvlast: return s.prepare_pages(xs)
        g = [tuple(int(k) for k in x['image_grid_thw'][0, 1:]) for x in xs]; ids, keep, s.pix = [], [], []
        for x, (h, w) in zip(xs, g):
            i, k, px = x['input_ids'][0].cpu(), x.get('keep'), x['pixel_values']; keep.append(k)
            if k is not None:
                k = k.cpu().long(); im = (i == IMG).nonzero()[:, 0]
                if len(im) == h * w // 4 != len(k): m = torch.ones(len(i), dtype=torch.bool); m[im] = False; m[im[k]] = True; i = i[m]
            ids.append(i); s.pix.append(px)
        s.v.prepare(g, keep, [p.shape[0] == h * w for p, (h, w) in zip(s.pix, g)]); s.m.prepare(ids, [(h // 2, w // 2) for h, w in g], [a * 4 for a in s.v.start[:-1]], keep=keep, const=const)
        rows, s.cut, m = [], [0], s.m; np = len(xs); two = len(m.n) > np   # rows whose features the drafter wants: the image positions, then the last C computed positions of each page
        for p, i in enumerate(ids): q = np + p if two else p; r = torch.cat([(i[:m.n[p]] == IMG).nonzero()[:, 0] + m.start[p] * 16, torch.arange(max(0, m.n[q] - s.C), m.n[q]) + m.start[q] * 16]); rows.append(r); s.cut.append(s.cut[-1] + len(r))
        s.rows = up(torch.cat(rows).int()); s.D = torch.empty(len(s.rows), len(s.feat) * 1024, dtype=torch.bfloat16, device='cuda'); a = s.m.a; a.rows, a.nrows, a.D = s.rows.data_ptr(), len(s.rows), s.D.data_ptr()

    def forward(s, pix): s.v.run(pix); s.m.run(s.v.b['out'])

    def launch(s, xs, const=None): s.prepare(xs, const); s.forward(torch.cat([up(p) if p.dtype == torch.uint8 else up(p).float() for p in s.pix]))

    def results(s, tok):   # result tuples of the last forward: views of this object's buffers
        out = []; n = len(tok)
        for p in range(n):
            st = s.m.state(p); lys = [('g', st['conv'][l][None], st['S'][l][None]) if l in st['S'] else ('a', st['K'][l][None], st['V'][l][None]) for l in range(24)]; H = s.D[s.cut[p]:s.cut[p + 1]]; q = n + p if len(s.m.n) > n else p; k = min(s.C, s.m.n[q])
            Hl = H[-k:] if k == s.C else torch.cat([s.m.ops['F'][k - s.C:], H[-k:]]); out.append((lys, tok[p], s.m.delta[p], s.m.P[p], Hl, H[:-k]))   # missing positions of the window come from the constant block
        return out

    def __call__(s, xs, const=None): s.launch(xs, const); return s.results(s.m.logits().argmax(-1).tolist())   # the system area replaces m.logits here (src/zb/system/pfill.py): keep .argmax(-1).tolist()

    def start(s, xs, const=None):
        """Launch everything for one batch and return at once. The results are views of this object's buffers: whoever wants to start the next batch before finish() must first queue copies of them on the same stream
        (start, copy, start, copy, ...: the stream keeps the order, so the GPU never waits for the CPU part of the next batch)."""
        s.launch(xs, const); tk = torch.cat([s.m.logits().argmax(-1).int(), s.v.bad.int().view(-1)[:1], s.m.bad.int().view(-1)[:1]]).to('cpu', non_blocking=True)
        return dict(out=s.results([None] * len(xs)), tk=tk, ev=torch.cuda.current_stream().record_event())

    def finish(s, h):
        """Wait for a started batch; returns the result tuples. h['bad'] is True if an attention score overflowed."""
        h['ev'].synchronize(); t = h['tk'].tolist(); h['bad'] = bool(t[-1] or t[-2]); return [(o[0], k, *o[2:]) for o, k in zip(h['out'], t)]

    def verify(s, states, tokens):
        """Check long guesses (e.g. copies of a repetition loop) in one pass. states: per request the dict of NativeLM.prepare(prefix=); tokens: per request the ids [last committed token, guess 1, guess 2, ...].
        Returns per request (accepted guesses a, next token = the model's own choice after them) and leaves in s.m the state after the committed token + the a accepted guesses (read with s.m.state(p)):
        rows after a mismatch would pollute the GDN state, so if any guess fails the batch is run a second time with the accepted rows only."""
        m = s.m; tokens = [t.cpu().long() for t in tokens]; m.prepare(tokens, prefix=states); m.argmax_rows(); m.run(None); am = [t.cpu().long() for t in m.argmax()]; out = []
        for t, y in zip(tokens, am): ok = (y[:-1] == t[1:]).long().cumprod(0); a = int(ok.sum()); out.append((a, int(y[a])))
        if any(a + 1 < len(t) for (a, _), t in zip(out, tokens)): m.prepare([t[:a + 1] for (a, _), t in zip(out, tokens)], prefix=states); m.run(None)
        return out
