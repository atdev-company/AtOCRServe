"""Stand-alone ViT forward of the OCR model on hand-built CUDA kernels (vit.cu, vattn.cu). No HF modules.
    v = NativeViT(state_dict, max_patches=40000);  feats = v([(pixel_values [N, 1536] fp32, (h, w)), ...])  -> list of [N/4, 1024] bf16 (merger output, one per page)
Several pages are packed in one forward (each page attends only to itself); keep = merged tokens to compute, the others are dropped before the first block."""
import numpy as np_
import ctypes, math, torch
from zbk import *
bf = torch.bfloat16
NAMES = 'pix map pos ptile x q kv o f mi mf out st rope jobs offs bad w_patch w_m1 w_m2 b_patch b_m1 b_m2 gb_m'.split()
class Args(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in NAMES] + [(n, ctypes.c_void_p * 12) for n in 'w_qkv w_proj w_fc1 w_fc2 uc_qkv uc_fc1 b_proj b_fc2'.split()] + [(n, ctypes.c_int) for n in 'M njobs first last shape pad_'.split()] + [(n, ctypes.c_void_p) for n in ('bias', 'pix8', 'tab')]


def wt(w): return torch.cat([tile(w, True).reshape(-1, 256), torch.zeros(4 * (w.shape[1] // 16) + 8, 256, device=w.device, dtype=w.dtype)]).contiguous()   # B tiles + spare rows (partial warp tiles, look-ahead load)


def u8_patches(pv):
    """HF pixel_values [n, 1536] -> uint8 patches [n, 768] (8x fewer bytes to upload, same bf16 values after the table)"""
    return torch.round((pv.view(-1, 3, 2, 256)[:, :, 0].float() * .5 + .5) * 255).clamp(0, 255).to(torch.uint8).reshape(-1, 768)


I8 = ('i8_constants_vit.pt', '368693551dffa6d2')   # constants per input channel {(layer, 'qkv' | 'fc1' | 'proj' | 'fc2'): [K]}, see zbk.constants
class Args8(ctypes.Structure):
    _fields_ = [('mode', ctypes.c_int), ('pad', ctypes.c_int)] + [(n, ctypes.c_void_p * 12) for n in 'gb1 gb2 w_qkv w_proj w_fc1 w_fc2 uc_qkv uc_fc1 cs_proj cs_fc2 ic_proj ic_fc2'.split()] + [(n, ctypes.c_void_p) for n in ('A', 'B', 'RA', 'RB')]


class NativeViT:
    ROWS = 12   # query tiles per attention block
    FOLD = 0   # 1: the queries carry the factor of the scores (below); 0: the attention kernel multiplies (needed for attention libraries built from the source of the releases before 18:00)
    QF = 1.4426950408889634 / 8   # log2(e) / sqrt(64), part of the weights that make the queries: the attention kernel takes a score as the exponent of 2 (a.pad_ = 1)

    def __init__(s, sd, max_patches=40000, pre='model.visual.', shape=1):
        g = lambda k: sd[pre + k].to('cuda'); s.L = lib('vit'); s.g, s.q8, s.i8on = g, None, False; s.keep = []; a = s.a = Args(); a.shape = shape; a.pad_ = s.FOLD; s.qf = s.QF if s.FOLD else 1.; s.A = lib('vattn6'); s.avar = 0; assert s.L.vit_args_size() == ctypes.sizeof(Args)
        def put(name, t, i=None):
            t = t.contiguous(); s.keep.append(t)
            if i is None: setattr(a, name, t.data_ptr())
            else: getattr(a, name)[i] = t.data_ptr()
            return t
        def folded(name, i, w, b, ln):   # LayerNorm(x) @ w^T + b -> weights w*gamma, (u, c)
            ga, be = g(ln + '.weight').float(), g(ln + '.bias').float(); w1 = (w.float() * ga).to(bf); put('w_' + name, wt(w1), i); put('uc_' + name, torch.stack([w1.float().sum(1), w.float() @ be + b.float()], -1), i)
        w = g('patch_embed.proj.weight').reshape(768, -1).to(bf); put('w_patch', wt(w)); put('b_patch', g('patch_embed.proj.bias').float())
        for l in range(12):
            p = f'blocks.{l}.'
            w, b = (g(p + 'attn.qkv.' + x).float().clone() for x in ('weight', 'bias')); w[:768] *= s.qf; b[:768] *= s.qf; folded('qkv', l, w, b, p + 'norm1'); folded('fc1', l, g(p + 'mlp.linear_fc1.weight'), g(p + 'mlp.linear_fc1.bias'), p + 'norm2')
            put('w_proj', wt(g(p + 'attn.proj.weight').to(bf)), l); put('b_proj', g(p + 'attn.proj.bias').float(), l); put('w_fc2', wt(g(p + 'mlp.linear_fc2.weight').to(bf)), l); put('b_fc2', g(p + 'mlp.linear_fc2.bias').float(), l)
        put('gb_m', torch.stack([g('merger.norm.weight').float(), g('merger.norm.bias').float()], -1))
        put('w_m1', wt(g('merger.linear_fc1.weight').to(bf))); put('b_m1', g('merger.linear_fc1.bias').float()); put('w_m2', wt(g('merger.linear_fc2.weight').to(bf))); put('b_m2', g('merger.linear_fc2.bias').float())
        put('tab', ((torch.arange(256).float() / 255 - .5) / .5).to(bf).cuda()); s.pe = g('pos_embed.weight'); s.cache = {}; M = s.M = pad16(max_patches) // 16; z = lambda *sh, dt=bf: torch.zeros(*sh, dtype=dt, device='cuda')
        s.b = {n: put(n, z(m + 1024, 256)) for n, m in dict(ptile=M * 96, x=M * 48, q=M * 48, kv=M * 96, o=M * 48, f=M * 192, mi=(M // 4 + 1) * 192, mf=(M // 4 + 1) * 192, out=(M // 4 + 1) * 64).items()}; s.b['pos'] = z(M * 48, 256); s.b['rope'] = z(M * 256, 4, dt=torch.float32)
        s.st = put('st', z(M * 12 * 16, 2, dt=torch.float32)); s.offs = put('offs', z(12, dt=torch.float32)); s.bad = put('bad', z(1, dt=torch.int32))
        s.inv = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float, device='cuda') / 32))

    def set_int8(s, mode, const=None, weights='gptq'):
        """int8 products (approximate, vit8.cu). mode: 0 off, sum of 1 = qkv, 2 = fc1, 4 = proj, 8 = fc2. const: {(layer, 'qkv' | 'fc1' | 'proj' | 'fc2'): constant per input channel (recipe: src/zb/gemm/i8_recipe.py)} or None = the file I8; weights: 'gptq' = calibrated integers where the file I8W (zbk.py) has them, 'round' = nearest integers"""
        s.i8on = mode > 0
        if not mode: return
        if s.q8 is None:
            from quant8 import weights8, tiles8, table; const = constants(*I8) if const is None else const; cal = constants(*I8W) if weights == 'gptq' else {}; s.L8 = lib('vit8'); q = s.q8 = Args8(); assert s.L8.vit8_args_size() == ctypes.sizeof(Args8) and s.L8.vit_args_size() == ctypes.sizeof(Args); s.k8 = []; z = lambda t: torch.cat([t, torch.zeros(128, device='cuda')]).contiguous()
            def put(n, l, t): s.k8.append(t); getattr(q, n)[l] = t.data_ptr()
            for l in range(12):
                g = lambda k: s.g(f'blocks.{l}.{k}').float(); c = {k: const[l, k].cuda().float() for k in ('qkv', 'fc1', 'proj', 'fc2')}
                def prod(n, k):
                    if (l, k) in cal: q, e, x = cal[l, k]; assert torch.equal(x, const[l, n]), 'weights calibrated with other constants'; return tiles8(q.cuda()), e.cuda().float()
                    return weights8(g(k + '.weight') * c[n])
                for n, k in (('qkv', 'attn.qkv'), ('fc1', 'mlp.linear_fc1')): w, cs = prod(n, k); f = torch.ones_like(cs); f[:768 if n == 'qkv' else 0] = s.qf; put('w_' + n, l, w); put('uc_' + n, l, table(cs * f, g(k + '.bias') * f))
                for n, k in (('proj', 'attn.proj'), ('fc2', 'mlp.linear_fc2')): w, cs = prod(n, k); put('w_' + n, l, w); put('cs_' + n, l, z(cs)); put('ic_' + n, l, (1 / c[n]).contiguous())
                for n, k, x in (('gb1', 'norm1', 'qkv'), ('gb2', 'norm2', 'fc1')): put(n, l, torch.stack([g(k + '.weight') / c[x], g(k + '.bias') / c[x]], -1).contiguous())
            M = s.M; s.b8 = (torch.zeros(M * 24 + 64, 256, dtype=bf, device='cuda'), torch.zeros(M * 96 + 64, 256, dtype=bf, device='cuda'), torch.zeros(M * 8 + 16, 2, device='cuda'), torch.zeros(M * 8 + 16, 2, device='cuda')); q.A, q.B, q.RA, q.RB = (t.data_ptr() for t in s.b8)
        s.q8.mode = mode

    def grid(s, h, w):
        """row-major tables of one h x w grid (cached), computed exactly as HF does: position embedding [n, 768] bf16, rope (cos, sin) [n, 32, 2] fp32; patches in HF's 2x2-merge order"""
        if (h, w) not in s.cache:
            from transformers.vision_utils import get_vision_interpolation_indices_and_weights as iw, get_vision_position_ids as pid
            t = torch.tensor([[1, h, w]]); ix, wg = iw(t, num_grid_per_side=48, mode='bilinear', align_corners=True, spatial_merge_size=2, kwargs={})   # on the CPU: on the GPU these functions wait for it several times. Same bits (bench/zb_prefill-kernels_host.py)
            ix, wg = up(ix.contiguous()), up(wg.contiguous()); pos = (s.pe[ix] * wg[:, :, None]).sum(1).to(bf).contiguous(); p = pid(t, 2, kwargs={}); p = up((p if p.shape[0] == h * w else p.T).contiguous())
            f = p[..., None].float() * s.inv; f = torch.cat([f[:, 0], f[:, 1]], -1); s.cache[h, w] = (pos, torch.stack([f.cos(), f.sin()], -1).contiguous())
            if len(s.cache) > 64: s.cache.pop(next(iter(s.cache)))
        return s.cache[h, w]

    def prepare(s, grids, keep=None, full=None):
        """grids: (h, w) in patches per page. keep: per page None (all) or the MERGED tokens (indices into the h/2 x w/2 grid, ascending) that are computed; every patch keeps its own position embedding and rope position.
        full: per page True if the pixel rows passed to run() are the whole page (rows are then picked by index), False if they hold only the kept patches, packed. Default: False where keep is given."""
        np = len(grids); keep = keep or [None] * np; a = s.a; T4 = torch.arange(4); pd = lambda t, v=-1: torch.cat([t, torch.full((pad16(len(t)) - len(t),), v, dtype=t.dtype)]); full = full or [k is None for k in keep]
        idx = [torch.arange(h * w) if k is None else (k.cpu().long()[:, None] * 4 + T4).flatten() for (h, w), k in zip(grids, keep)]; s.ns = [len(i) for i in idx]; s.start = [0] + torch.tensor([pad16(k) // 16 for k in s.ns]).cumsum(0).tolist(); M = s.start[-1]; assert M <= s.M, (M, s.M)
        mp, base = [], 0
        for i in range(np): mp.append(pd(base + (idx[i] if full[i] else torch.arange(s.ns[i])))); base += grids[i][0] * grids[i][1] if full[i] else s.ns[i]
        put = lambda n, t: (setattr(s, n, up(t)), setattr(a, n, getattr(s, n).data_ptr()))[0]; put('map', torch.from_numpy(np_.concatenate([t.numpy() for t in mp]).astype(np_.int32)))   # NumPy for the tables that grow beyond 32,768 entries, see zbk.up
        for i, (h, w) in enumerate(grids):   # position embedding and rope tiles of the explicit patch list
            pp, rp = s.grid(h, w); r = s.L.vit_gather(P(pp), P(rp), P(up(pd(idx[i]).int())), P(s.b['pos'][s.start[i] * 48:]), P(s.b['rope'][s.start[i] * 256:]), I(s.start[i + 1] - s.start[i]), ST()); assert r == 0, r
        bi = np_.concatenate([np_.full(pad16(n), -1e30, np_.float32) for n in s.ns] + [np_.full(32, -1e30, np_.float32)])
        for a_, n in zip(s.start, s.ns): bi[a_ * 16:a_ * 16 + n] = 0
        put('bias', torch.from_numpy(np_.ascontiguousarray(bi.reshape(-1, 2, 4, 2).transpose(0, 2, 1, 3))))   # [key tile][j][nb, e], two spare tiles for the look-ahead
        J = [(s.start[i] + r, s.start[i], s.start[i + 1] - s.start[i], h | (min(s.ROWS, s.start[i + 1] - s.start[i] - r) << 8)) for h in range(12) for i in range(np) for r in range(0, s.start[i + 1] - s.start[i], s.ROWS)]
        put('jobs', torch.tensor(J, dtype=torch.int32)); a.njobs, a.M = len(J), M; a.pos, a.rope = s.b['pos'].data_ptr(), s.b['rope'].data_ptr()

    def run(s, pix, first=0, last=12):
        """pix: rows of all pages, HF pixel_values [n, 1536] fp32 or uint8 patches [n, 768] (u8_patches)"""
        s.pix = pix; u8 = pix.dtype == torch.uint8; s.a.pix, s.a.pix8 = (None, pix.data_ptr()) if u8 else (pix.data_ptr(), None); s.a.first, s.a.last = first, last
        at = ctypes.cast(s.A.vattn_rect, ctypes.c_void_p); r = s.L8.vit8_run(ctypes.byref(s.a), ctypes.byref(s.q8), I(s.avar), at, ST()) if s.i8on else s.L.vit_run(ctypes.byref(s.a), I(s.avar), at, ST()); assert r == 0, r

    def __call__(s, pages, keep=None):
        s.prepare([g for _, g in pages], keep, [p.shape[0] == g[0] * g[1] for p, g in pages]); s.run(torch.cat([p for p, _ in pages]) if len(pages) > 1 else pages[0][0]); M = s.a.M; o = untile(s.b['out'][:((M + 3) // 4) * 64].view((M + 3) // 4, 64, 256))
        return [o[a * 4:a * 4 + n // 4] for a, n in zip(s.start, s.ns)]
