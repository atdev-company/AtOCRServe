"""Speculative decode engine: block drafter (src/drafter.py) + one-pass verification of T tokens per slot.

Per step (one CUDA graph):
  1. verify: the target runs on [tok, g_1 .. g_{T-1}] for every slot. GDN layers use spec.cu gdnv (state read once, nothing committed),
     attention layers write K/V at len..len+T-1 and run flash-attn (causal, bottom-right) over the slot's cache.
  2. accept: m = leading matches of g_j with the target's argmax y_{j-1}; n = m + 1 inputs are committed (spec.cu gdnc), len += n,
     new tok = y_m. Rejected K/V rows are simply overwritten later. Greedy output is exactly the target's.
  3. draft: the drafter reads the target features of the last C committed positions (ring buffer) and the page image features,
     and guesses the next T-1 tokens after tok.
"""
import os, torch, torch.nn.functional as F
import torch._dynamo
torch._dynamo.config.cache_size_limit = 256   # one compiled drafter/accept per (batch, T) engine in a process
try: torch._dynamo.config.recompile_limit = 256
except Exception: pass
from engine import ext, FU, rms, R, MODEL
from tri_attn import quant8
from drafter import Drafter, FEAT, rope_cs, rope
def flash_attn_varlen_func(*a, **k):          # attention of the first engine version; the server's own kernels replace it, so vllm is not a requirement
    from vllm.vllm_flash_attn import flash_attn_varlen_func as f; return f(*a, **k)
SP = ext('spec'); bf, f32 = torch.bfloat16, torch.float32
KL, TM = int(os.environ.get('KLC', 32)), 16


class SpecDecoder:
    def __init__(s, sd, types, slots, maxlen, drafter, T=16, eos=(), bs=256, kb=None, tri=None):
        KV8 = s.kv8 = os.environ.get('KV8', '0') == '1'   # int8 shadow of the target K/V cache, read by the prefix attention (accuracy-gated option)
        d = 'cuda'; B = slots; s.Kb = kb or drafter.K; s.B, s.L, s.T, s.types, s.eos, s.D = B, maxlen, T, types, eos, drafter
        s.dhead, s.dvid = drafter.head, drafter.vid
        s.fhead = None
        nv = int(os.environ.get('DVOC', '0'))   # drafter-only: restrict draft argmax to the nv most frequent output tokens (outputs unchanged)
        if nv:
            import json; keep = torch.zeros(sd['lm_head.weight'].shape[0], dtype=torch.bool, device='cuda'); keep[torch.tensor(json.load(open(os.path.dirname(__file__) + '/../data/vocab_freq_order.json'))[:nv], device='cuda')] = True
            m = keep[drafter.vid]; s.dhead, s.dvid = drafter.head[m].contiguous(), drafter.vid[m].contiguous()
        assert maxlen % bs == 0 and T <= TM; s.nb = maxlen // bs
        g = lambda k: sd['model.language_model.' + k].to(d)
        s.emb = g('embed_tokens.weight'); s.head = sd['lm_head.weight'].to(d); s.norm = 1 + g('norm.weight').float()
        if os.environ.get('FHEAD', '0') == '1': from tri_head import HeadArgmax; s.fhead = HeadArgmax(s.head, B * T)
        z = lambda *a, t=f32: torch.zeros(*a, device=d, dtype=t); s.ly = []
        for i, ty in enumerate(types):
            p = f'layers.{i}.'; y = dict(n1=1 + g(p+'input_layernorm.weight').float(), n2=1 + g(p+'post_attention_layernorm.weight').float(),
                gu=torch.cat([g(p+'mlp.gate_proj.weight'), g(p+'mlp.up_proj.weight')]), dn=g(p+'mlp.down_proj.weight'))
            if ty == 'linear_attention':
                q = p + 'linear_attn.'
                y.update(w=torch.cat([g(q+f'in_proj_{x}.weight') for x in ('qkv', 'z', 'b', 'a')]), o=g(q+'out_proj.weight'), cw=g(q+'conv1d.weight')[:, 0].float().contiguous(),
                    A=-g(q+'A_log').float().exp(), dt=g(q+'dt_bias').float(), gn=g(q+'norm.weight').float(),
                    conv=z(B, 6144, 3, t=bf), S=z(B*16, 128, 128), LK=z(B*16, KL, 128), LD=z(B*16, KL, 128), W=z(B*16, KL), C=torch.ones(B*16, device=d), TG=z(B*16, TM))
            else:
                q = p + 'self_attn.'
                y.update(w=torch.cat([g(q+f'{x}_proj.weight') for x in 'qkv']), o=g(q+'o_proj.weight'), qn=1 + g(q+'q_norm.weight').float(), kn=1 + g(q+'k_norm.weight').float(),
                    K=z(B, T if KV8 else maxlen, 2, 256, t=bf), V=z(B, T if KV8 else maxlen, 2, 256, t=bf),   # KV8: bf16 only for the T new rows
                    **(dict(K8=z(B, maxlen, 2, 256, t=torch.int8), V8=z(B, maxlen, 2, 256, t=torch.int8), KS=z(B, maxlen, 2), VS=z(B, maxlen, 2)) if KV8 else {}))
            s.ly.append(y)
        inv = 1 / (1e7 ** (torch.arange(0, 64, 2, device=d).float() / 64)); an = torch.arange(maxlen + 64, device=d).float()[:, None] * inv
        s.ct, s.st = an.cos().to(bf).contiguous(), an.sin().to(bf).contiguous()
        s.tok = z(B, t=torch.long); s.len = z(B, t=torch.int32); s.delta = z(B, t=torch.int32); s.act = z(B, t=torch.bool)
        s.drafts = z(B, T - 1, t=torch.long); s.plen = z(B, t=torch.int32); s.pn = z(B, t=torch.int32); s.TG = z(B*16, TM)
        s.out = z(B, T, t=torch.long); s.Qb = z(B * T, 8, 256, t=bf); s.nout = z(B, t=torch.int32)                      # tokens emitted by the last step
        s.bt = (torch.arange(B, device=d, dtype=torch.int32)[:, None] * s.nb + torch.arange(s.nb, device=d, dtype=torch.int32)).contiguous()
        s.cuq = torch.arange(0, B * T + 1, T, device=d, dtype=torch.int32); s.cuq4 = s.cuq * 4; s.ar = torch.arange(T, device=d)
        # drafter state: feature ring (C + T positions) and packed image K/V per drafter layer
        drafter.to(bf); nw = lambda m: m.w.float().contiguous()
        s.dw = dict(fn=nw(drafter.fn), norm=nw(drafter.norm), ly=[(nw(l.n1), nw(l.nc), nw(l.n2)) for l in drafter.layers], xa=[nw(x.n) for x in drafter.xa] if drafter.img else None)
        s.cpos = drafter.cpos.detach().to(bf)
        s.RL = drafter.C + T; s.ring = z(B, s.RL, 1024, t=bf); s.eos_t = torch.tensor(list(eos) or [-1], device=d)
        if drafter.rope:   # drafter K/V of committed positions, cached per layer (ring of C + T rows, stamped with absolute positions)
            s.dk = [z(B, s.RL, 8, 128, t=bf) for _ in drafter.layers]; s.dv = [z(B, s.RL, 8, 128, t=bf) for _ in drafter.layers]
            s.stamp = torch.full((B, s.RL), -10**6, device=d, dtype=torch.int32); c, sn = rope_cs(torch.arange(maxlen + 64, device=d)); s.rc, s.rs = c, sn
        # split-KV for small batches: each slot's prefix is cut into NCH chunks of CB blocks (virtual sequences), partial results merged by LSE
        s.CB = 4; s.NCH = s.nb // s.CB; s.split = False and s.nb % s.CB == 0   # measured: no gain at real prompt lengths (E44 A/B)
        if s.split:
            s.vbt = s.bt.view(B, s.NCH, s.CB).reshape(B * s.NCH, s.CB).contiguous()
            s.cuqv = torch.arange(0, B * s.NCH * T * 4 + 1, T * 4, device=d, dtype=torch.int32); s.coff = torch.arange(s.NCH, device=d, dtype=torch.int32) * s.CB * bs
        # prefix attention: Triton split-K (src/tri_attn.py) beats flash-attn at every B for T>=4 (2.2x at B16, ~1.1x at B128)
        s.PA = None
        if tri is None: tri = B <= 32 and os.environ.get('TRI_ATTN', '1') == '1'   # measured: with 2-stream slices (B>=64) flash-attn is as good or better
        if T >= 4 and (tri or s.kv8):
            from tri_attn import PrefixAttn; s.PA = PrefixAttn(B, T, maxlen, ch=512 if B <= 32 else 1024 if B <= 64 else 2048)
        s.arB = torch.arange(B, device=d)[:, None]; s.arT = torch.arange(T, device=d)[None, :]
        s.lin = F.linear   # set to a torch.compile'd (max-autotune) linear for big verify GEMMs, see use_tuned()
        s.stage = int(B <= 16 or (B <= 32 and T <= 4))   # gdnv: stage the old log in shared memory only for small batches
        s.RS = 1; s.Pp = z(max(1, B * 16 * s.RS * 2 * 16 * 128) if s.RS > 1 else 1)   # gdnv row split for small batches
        s.img = None; s.graph = None; s.steps = 0

    # ---- loading -------------------------------------------------------------------------------------------------
    def load_slot(s, b, cache, tok, delta, feats):
        """cache: HF cache after prefill; feats: [P, 5*1024] target features of the prompt (HF hidden_states at FEAT)."""
        for y, c, ty in zip(s.ly, cache.layers, s.types):
            if ty == 'linear_attention':
                y['conv'][b] = c.conv_states[0][0, :, -3:]; y['S'].view(s.B, 16, 128, 128)[b] = c.recurrent_states[0][0].float()
                y['W'].view(s.B, -1)[b] = 0; y['C'].view(s.B, 16)[b] = 1
            else:
                n = c.keys.shape[2]
                if s.kv8:
                    for c8, cs, c16 in ((y['K8'], y['KS'], c.keys), (y['V8'], y['VS'], c.values)): q8, sc = quant8(c16[0].transpose(0, 1).to(bf)); c8[b, :n] = q8; cs[b, :n] = sc
                else: y['K'][b, :n] = c.keys[0].transpose(0, 1); y['V'][b, :n] = c.values[0].transpose(0, 1)
        s.tok[b] = tok; s.len[b] = n; s.delta[b] = delta; s.act[b] = True; s.plen[b] = 0
        P = feats.shape[0]; pos = torch.arange(P - s.D.C, P, device='cuda'); fz = s._fuse(feats[-s.D.C:].to(bf)); s.ring[b, pos % s.RL] = fz
        if s.D.rope:
            for i, (k, v) in enumerate(s._ctxkv(fz, pos)): s.dk[i][b, pos % s.RL] = k; s.dv[i][b, pos % s.RL] = v
            s.stamp[b] = -10**6; s.stamp[b, pos % s.RL] = pos.int()

    def copy_slot(s, b, src, sb):
        """Move one running request from engine src (slot sb) into slot b of this engine without recomputing anything:
        same model, maxlen, KL/TM and image capacity; T may differ (drafter ring re-indexed by absolute position, drafts truncated:
        drafts are only proposals, verification keeps the output exact)."""
        for y, x, ty in zip(s.ly, src.ly, s.types):
            if ty == 'linear_attention':
                y['conv'][b] = x['conv'][sb]
                for k in ('S', 'LK', 'LD', 'W', 'C', 'TG'): y[k].view(s.B, 16, *y[k].shape[1:])[b] = x[k].view(src.B, 16, *x[k].shape[1:])[sb]
            else:
                n = int(src.len[sb])
                for k in (('K8', 'V8', 'KS', 'VS') if s.kv8 else ('K', 'V')): y[k][b, :n] = x[k][sb, :n]
        for k in ('tok', 'len', 'delta', 'act', 'plen'): getattr(s, k)[b] = getattr(src, k)[sb]
        m = min(s.T, src.T) - 1; s.drafts[b].zero_(); s.drafts[b, :m] = src.drafts[sb, :m]
        st = src.stamp[sb]; ok = st >= 0; pos = st[ok]; idx = ok.nonzero()[:, 0]; o = pos.argsort()[-s.RL:]; pos, idx = pos[o], idx[o]
        s.stamp[b] = -10**6; s.stamp[b, pos % s.RL] = pos; s.ring[b, pos % s.RL] = src.ring[sb, idx]
        for dk, dv, sk, sv in zip(s.dk, s.dv, src.dk, src.dv): dk[b, pos % s.RL] = sk[sb, idx]; dv[b, pos % s.RL] = sv[sb, idx]
        n = int(src.culn[sb]); r0, q0 = b * s.icap, sb * src.icap
        for dst_t, src_t in zip(s.img8, src.img8):
            for u, v in zip(dst_t, src_t): u[r0:r0 + n] = v[q0:q0 + n]
        s.culn[b] = n; src.act[sb] = False
        p = int(src.plen[sb])
        if p > KL - s.T:   # the log must leave room for this engine's T entries (gdnv needs p + T <= KL): fold it into S now
            for y, ty in zip(s.ly, s.types):
                if ty != 'linear_attention': continue
                S, C = y['S'].view(s.B, 16, 128, 128)[b], y['C'].view(s.B, 16)[b]
                W, LK, LD = y['W'].view(s.B, 16, KL)[b, :, :p], y['LK'].view(s.B, 16, KL, 128)[b, :, :p], y['LD'].view(s.B, 16, KL, 128)[b, :, :p]
                S.copy_(C[:, None, None] * S + torch.einsum('hi,hij,hit->hjt', W, LK, LD)); C.fill_(1.)
            s.plen[b] = 0

    def init_image_slots(s, cap):
        """Serving: fixed image capacity per slot (rows b*cap ..), so one slot can be replaced without repacking the others."""
        D = s.D; hd = D.xa[0].hd; s.icap = cap; s.xa8 = True
        from tri_attn import XAttn8
        s.cuk = torch.arange(s.B, device='cuda', dtype=torch.int32) * cap; s.culn = torch.zeros(s.B, device='cuda', dtype=torch.int32)
        s.img8 = [(torch.zeros(s.B * cap, 2, hd, device='cuda', dtype=torch.int8), torch.zeros(s.B * cap, 2, device='cuda'),
                   torch.zeros(s.B * cap, 2, hd, device='cuda', dtype=torch.int8), torch.zeros(s.B * cap, 2, device='cuda')) for _ in D.xa]
        s.XA = XAttn8(s.B, s.Kb * 4, cap, D=hd, ch=512 if s.B <= 32 else 1024 if s.B <= 64 else 2048)

    def set_image_slot(s, b, feat):
        D = s.D; n = min(feat.shape[0], s.icap); ie = D.ifn(D.ifuse(feat[:n].cuda().to(bf))); r0 = b * s.icap
        for (k8, ks, v8, vs), x in zip(s.img8, D.xa):
            k, v = (t[0].transpose(0, 1).contiguous().to(bf) for t in x.kv(ie))
            q, sc = quant8(k); k8[r0:r0 + n] = q; ks[r0:r0 + n] = sc; q, sc = quant8(v); v8[r0:r0 + n] = q; vs[r0:r0 + n] = sc
        s.culn[b] = n

    def set_images(s, imgs):
        """imgs: list (one per slot) of [Ti, 5*1024] target features at the image positions. Packs per-layer drafter K/V."""
        D = s.D; s.cuk = torch.tensor([0] + [i.shape[0] for i in imgs], device='cuda').cumsum(0).int(); s.maxk = max(i.shape[0] for i in imgs); s.culn = s.cuk[1:] - s.cuk[:-1]
        if True:
            ie = torch.cat([D.ifn(D.ifuse(i.cuda().to(bf))) for i in imgs])
            s.img = [tuple(t[0].transpose(0, 1).contiguous().to(bf) for t in x.kv(ie)) for x in D.xa]          # [sumT, kvh, hd]
            s.xa8 = os.environ.get('DXA8', '1') == '1'   # drafter image K/V in int8 + Triton split-K (drafter only proposes: output unchanged)
            if s.xa8:
                from tri_attn import XAttn8
                s.img8 = [sum((quant8(t) for t in kv), ()) for kv in s.img]                                   # (k8, ks, v8, vs) per layer
                s.XA = XAttn8(s.B, s.Kb * 4, max(i.shape[0] for i in imgs), D=D.xa[0].hd, ch=512 if s.B <= 32 else 1024 if s.B <= 64 else 2048)
        s.cuqd = torch.arange(0, s.B * s.Kb + 1, s.Kb, device='cuda', dtype=torch.int32) * 4
        # image K/V cut into chunks of CI tokens (virtual sequences) so small batches still fill the GPU; merged by LSE in _xattn
        CI = 512; lens = [i.shape[0] for i in imgs]; bounds = [0]; cp = []
        for b_, n_ in enumerate(lens):
            for c0 in range(0, n_, CI): bounds.append(bounds[-1] + min(CI, n_ - c0)); cp.append(b_)
        s.xcuk = torch.tensor(bounds, device='cuda', dtype=torch.int32); s.xcp = torch.tensor(cp, device='cuda'); s.xnc = len(cp)
        s.xcuq = torch.arange(0, s.xnc * s.Kb * 4 + 1, s.Kb * 4, device='cuda', dtype=torch.int32); s.xsplit = False   # measured: no gain (E44 A/B)

    def first_drafts(s):
        s._draft()

    # ---- one step ------------------------------------------------------------------------------------------------
    def _verify(s):
        B, T = s.B, s.T; Rw = B * T
        ids = torch.cat([s.tok[:, None], s.drafts[:, :T - 1]], 1)                         # [B, T]
        h = s.emb[ids].view(Rw, 1024).contiguous(); n = torch.empty_like(h); o = None; sw = torch.empty(Rw, 3584, device='cuda', dtype=bf)
        ob = torch.empty(Rw, 2048, device='cuda', dtype=bf); feats = []
        seqk = (s.len + T).int()
        for i, (y, ty) in enumerate(zip(s.ly, s.types)):
            FU.resnorm(h, o, y['n1'], n); x = s.lin(n, y['w']) if ty == 'linear_attention' else F.linear(n, y['w'])
            if ty == 'linear_attention': SP.gdnv(x, T, y['conv'], y['cw'], y['A'], y['dt'], y['gn'], y['S'], y['LK'], y['LD'], y['W'], y['C'], s.plen, y['TG'], ob, s.Pp, s.RS, s.stage); y['_x'] = x
            else:
                if s.kv8: SP.attnpreT8(x, y['qn'], y['kn'], s.ct, s.st, s.len, s.delta, T, s.Qb, y['K'], y['V'], y['K8'], y['V8'], y['KS'], y['VS'])
                else: SP.attnpreT(x, y['qn'], y['kn'], s.ct, s.st, s.len, s.delta, T, s.Qb, y['K'], y['V'])
                if s.kv8:   # attnpreT8 wrote the int8 shadow of the T new rows; the prefix (keys < len) is read in int8
                    a, lse = s.PA(s.Qb.view(Rw * 4, 2, 256), y['K8'], y['V8'], s.len, KS=y['KS'], VS=y['VS'])
                elif s.PA is not None: a, lse = s.PA(s.Qb.view(Rw * 4, 2, 256), y['K'], y['V'], s.len)
                elif s.split: a, lse = s._prefix_split(y)
                else:
                    a, lse = flash_attn_varlen_func(s.Qb.view(Rw * 4, 2, 256), y['K'].view(B * s.nb, -1, 2, 256), y['V'].view(B * s.nb, -1, 2, 256), T * 4, s.cuq4, s.L,
                                                    seqused_k=s.len, softmax_scale=1 / 16, causal=False, block_table=s.bt, return_softmax_lse=True)
                SP.attnmix(a, lse, s.Qb, y['K'], y['V'], s.len, T, x, ob, int(s.kv8))
            FU.resnorm(h, F.linear(ob, y['o']), y['n2'], n); FU.swiglu(s.lin(n, y['gu']), sw); o = F.linear(sw, y['dn'])
            if getattr(s, 'dbg', None) is not None: s.dbg.append((h + o).clone())
            if getattr(s, 'hook', None) is not None: s.hook(i)
            if i + 1 in FEAT[:-1]: feats.append((h + o).view(B, T, 1024))
        FU.resnorm(h, o, s.norm, n); feats.append(n.view(B, T, 1024))
        if s.fhead is not None: yt = s.fhead(n).view(B, T)          # lm_head GEMM fused with argmax (logits never stored)
        else: yt = F.linear(n, s.head).argmax(-1).view(B, T)
        return ids, yt, torch.cat(feats, -1)

    def use_tuned(s, on=True):
        if not on: s.lin = F.linear; return
        import torch._inductor.config as C; C.max_autotune = True; C.max_autotune_gemm_backends = 'TRITON,ATEN'
        s.lin = torch.compile(lambda a, b: F.linear(a, b), dynamic=False)

    def _prefix_split(s, y):
        B, T, N = s.B, s.T, s.NCH; R4 = T * 4
        sv = (s.len[:, None] - s.coff).clamp(0, s.CB * 256).int()                                     # [B, N] keys per chunk
        Qv = s.Qb.view(B, 1, R4, 2, 256).expand(B, N, R4, 2, 256).reshape(B * N * R4, 2, 256)
        o, l = flash_attn_varlen_func(Qv, y['K'].view(B * s.nb, -1, 2, 256), y['V'].view(B * s.nb, -1, 2, 256), R4, s.cuqv, s.CB * 256,
                                      seqused_k=sv.clamp(min=1).view(-1), softmax_scale=1 / 16, causal=False, block_table=s.vbt, return_softmax_lse=True)   # empty chunks read 1 row, weight 0 below
        l = l.view(2, B, N, R4).float(); l = torch.where((sv > 0)[None, :, :, None], l, torch.full_like(l, -float('inf')))
        m = l.amax(2, keepdim=True); w = torch.exp(l - m)                                                # [2, B, N, R4]
        den = w.sum(2)                                                                                   # [2, B, R4]
        o = o.view(B, N, R4, 2, 256).float(); wt = w.permute(1, 2, 3, 0)[..., None]                       # [B, N, R4, 2, 1]
        a = ((o * wt).sum(1) / den.permute(1, 2, 0)[..., None]).to(torch.bfloat16).view(B * R4, 2, 256)
        lse = (m.squeeze(2) + den.log()).reshape(2, B * R4).contiguous()
        return a, lse

    def _xattn(s, qq, ki, vi, K, hd):
        if not s.xsplit: return flash_attn_varlen_func(qq, ki, vi, K * 4, s.cuqd, s.maxk, cu_seqlens_k=s.cuk, softmax_scale=hd ** -.5, causal=False)
        B, R = s.B, K * 4; q = qq.view(B, R, 2, hd)[s.xcp].reshape(-1, 2, hd)
        o, l = flash_attn_varlen_func(q, ki, vi, R, s.xcuq, 512, cu_seqlens_k=s.xcuk, softmax_scale=hd ** -.5, causal=False, return_softmax_lse=True)
        l = l.view(2, s.xnc, R).permute(1, 2, 0)                                                        # [NC, R, 2]
        m = torch.full((B, R, 2), -float('inf'), device='cuda').index_reduce_(0, s.xcp, l, 'amax')
        w = torch.exp(l - m[s.xcp])                                                                      # [NC, R, 2]
        num = torch.zeros(B, R, 2, hd, device='cuda').index_add_(0, s.xcp, o.view(-1, R, 2, hd).float() * w[..., None])
        den = torch.zeros(B, R, 2, device='cuda').index_add_(0, s.xcp, w)
        return (num / den[..., None]).to(torch.bfloat16).view(B * R, 2, hd)

    def _accept(s, ids, yt, feats):
        B, T = s.B, s.T
        ok = (ids[:, 1:] == yt[:, :-1]).int(); m = torch.cumprod(ok, 1).sum(1)              # leading matches
        nacc = (m + 1).int()
        # stop at the first emitted EOS: emitted tokens are ids[1..m] then yt[m]
        emit = torch.cat([ids[:, 1:], yt[:, -1:]], 1); emit = torch.where(s.ar[None] == m[:, None], yt.gather(1, m[:, None]).expand(-1, T), emit)
        valid = s.ar[None] <= m[:, None]; ise = torch.isin(emit, s.eos_t) & valid
        first_e = torch.where(ise.any(1), ise.int().argmax(1), torch.full_like(m, T))
        nemit = torch.minimum(m + 1, first_e + 1); room = (s.L - 1 - T - s.len).clamp(min=0)
        nemit = torch.minimum(nemit, room); nemit = torch.where(s.act, nemit, torch.zeros_like(nemit))
        nacc = torch.where(s.act, torch.minimum(nacc, nemit.clamp(min=1)), torch.zeros_like(nacc)).int()
        s.out.copy_(emit); s.nout.copy_(nemit.int())
        for y, ty in zip(s.ly, s.types):
            if ty == 'linear_attention': SP.gdnc(y['_x'], T, y['conv'], y['S'], y['LK'], y['LD'], y['W'], y['C'], s.plen, s.pn, nacc, y['TG'])
        s.plen.copy_(s.pn)
        # features of committed positions into the ring (writing all T is safe: ring length C + T)
        rpos = ((s.len[:, None] + s.ar) % s.RL); fz = s._fuse(feats.view(B * T, -1)); bi = torch.arange(B, device='cuda')[:, None]
        if s.D.rope:
            ap = (s.len[:, None] + s.ar).view(-1)
            for i, (k, v) in enumerate(s._ctxkv(fz, ap)): s.dk[i][bi, rpos] = k.view(B, T, 8, 128); s.dv[i][bi, rpos] = v.view(B, T, 8, 128)
            s.stamp[bi, rpos] = (s.len[:, None] + s.ar).int()
        else: s.ring[bi, rpos] = fz.view(B, T, 1024)
        newtok = yt.gather(1, (nacc.long() - 1).clamp(min=0)[:, None])[:, 0]
        s.tok.copy_(torch.where(nacc > 0, newtok, s.tok)); s.len.add_(nacc)
        s.act.logical_and_(~ise.any(1) & (s.len < s.L - 1 - T))

    def _fuse(s, f):
        D = s.D; y = F.linear(f.contiguous(), D.fuse.weight); n = torch.empty_like(y); FU.resnorm(y, None, s.dw['fn'], n); return n

    def _rms(s, x, w):
        x2 = x.reshape(-1, 1024).contiguous(); n = torch.empty_like(x2); FU.resnorm(x2, None, w, n); return n.view(x.shape)

    def _ctxkv(s, fz, pos):
        """Drafter K/V rows (all layers) for fused context features fz [N, 1024] at absolute positions pos [N]."""
        D = s.D; cs = (s.rc[pos][:, None], s.rs[pos][:, None]); r = []
        for i, l in enumerate(D.layers):
            c = s._rms(fz, s.dw['ly'][i][1]); k = l.kn(l.k(c).view(-1, l.h, l.hd)); v = l.v(c).view(-1, l.h, l.hd)
            r.append((s._rope(k, cs), v))
        return r

    @staticmethod
    def _rope(x, cs):   # x [N, H, hd], cos/sin [N, 1, hd]
        h = x.shape[-1] // 2; return (x.float() * cs[0] + torch.cat([-x[..., h:], x[..., :h]], -1).float() * cs[1]).to(x.dtype)

    def _draft(s):
        if s.D.rope:
            if os.environ.get('DCOMP', '1') == '1':
                if not hasattr(s, '_drc'): s._drc = torch.compile(s._draft_rope, dynamic=False, mode=os.environ.get('DCMODE') or None)
                return s._drc()
            return s._draft_rope()
        D, B, C, K = s.D, s.B, s.D.C, s.D.K
        idx = (s.len[:, None] - C + torch.arange(C, device='cuda')) % s.RL                    # last C committed positions
        ctx = s.ring[torch.arange(B, device='cuda')[:, None], idx] + s.cpos
        x = D.mask.expand(B, K, -1).clone(); x[:, 0] = D.emb[s.tok]; x = x + D.pos
        for i, l in enumerate(D.layers):
            w1, wc, w2 = s.dw['ly'][i]; a = s._rms(x, w1); c = s._rms(ctx, wc); sp = lambda t: t.view(B, -1, l.h, l.hd).transpose(1, 2)
            q = l.qn(sp(l.q(a))); kv_in = torch.cat([c, a], 1); k = l.kn(sp(l.k(kv_in))); v = sp(l.v(kv_in))
            o = F.scaled_dot_product_attention(q, k, v); x = x + l.o(o.transpose(1, 2).reshape(B, K, -1))
            if D.img:
                xa = D.xa[i]; ki, vi = s.img[i]
                qq = xa.qn(xa.q(s._rms(x, s.dw['xa'][i])).view(B * K, xa.kvh, xa.h // xa.kvh, xa.hd)).transpose(1, 2).reshape(-1, xa.kvh, xa.hd)   # GQA rows packed
                oo = s._xattn(qq, ki, vi, K, xa.hd)
                x = x + xa.o(oo.view(B * K, xa.h // xa.kvh, xa.kvh, xa.hd).transpose(1, 2).reshape(B, K, xa.h * xa.hd))
            u, w = l.gu(s._rms(x, w2)).chunk(2, -1); x = x + l.dn(F.silu(u) * w)
        hid = s._rms(x[:, 1:s.T], s.dw['norm'])
        s.drafts[:, :s.T - 1].copy_(s.dvid[(hid @ s.dhead.t()).argmax(-1)])

    def _draft_rope(s):
        D, B, C, K = s.D, s.B, s.D.C, s.Kb
        x = D.mask.expand(B, K, -1).clone(); x[:, 0] = D.emb[s.tok]; x = x + D.pos[:K]
        bp = (s.len[:, None] + torch.arange(K, device='cuda')).view(-1); cs = (s.rc[bp][:, None], s.rs[bp][:, None])
        inring = K <= s.RL - C   # block K/V go straight into the free ring rows len..len+K-1 (no per-step concat of the whole ring)
        if inring:
            bi = torch.arange(B, device='cuda')[:, None]; brow = (s.len[:, None] + torch.arange(K, device='cuda')) % s.RL
            s.stamp[bi, brow] = (s.len[:, None] + torch.arange(K, device='cuda')).int()
            mask = ((s.stamp >= (s.len - C)[:, None]) & (s.stamp < (s.len + K)[:, None]))[:, None, None]
        else:
            valid = (s.stamp >= (s.len - C)[:, None]) & (s.stamp < s.len[:, None])
            mask = torch.cat([valid, torch.ones(B, K, dtype=torch.bool, device='cuda')], 1)[:, None, None]
        for i, l in enumerate(D.layers):
            w1, wc, w2 = s.dw['ly'][i]; a = s._rms(x, w1).view(B * K, -1)
            q = s._rope(l.qn(l.q(a).view(-1, l.h, l.hd)), cs).view(B, K, l.h, l.hd).transpose(1, 2)
            kb = s._rope(l.kn(l.k(a).view(-1, l.h, l.hd)), cs).view(B, K, l.h, l.hd); vb = l.v(a).view(B, K, l.h, l.hd)
            if inring: s.dk[i][bi, brow] = kb; s.dv[i][bi, brow] = vb; k = s.dk[i].transpose(1, 2); v = s.dv[i].transpose(1, 2)
            else: k = torch.cat([s.dk[i], kb], 1).transpose(1, 2); v = torch.cat([s.dv[i], vb], 1).transpose(1, 2)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask); x = x + l.o(o.transpose(1, 2).reshape(B, K, -1))
            if D.img:
                xa = D.xa[i]
                qq = xa.qn(xa.q(s._rms(x, s.dw['xa'][i])).view(B * K, xa.kvh, xa.h // xa.kvh, xa.hd)).transpose(1, 2).reshape(-1, xa.kvh, xa.hd)
                if s.xa8: k8, ks, v8, vs = s.img8[i]; oo = s.XA(qq, k8, v8, ks, vs, s.cuk, s.culn)
                else: ki, vi = s.img[i]; oo = s._xattn(qq, ki, vi, K, xa.hd)
                x = x + xa.o(oo.view(B * K, xa.h // xa.kvh, xa.kvh, xa.hd).transpose(1, 2).reshape(B, K, xa.h * xa.hd))
            u, w = l.gu(s._rms(x, w2)).chunk(2, -1); x = x + l.dn(F.silu(u) * w)
        hid = s._rms(x[:, 1:s.T], s.dw['norm']); lg = hid @ s.dhead.t()
        s.drafts[:, :s.T - 1].copy_(s.dvid[lg.argmax(-1)])
        if getattr(s, 'keepconf', False): s.dconf = lg.float().softmax(-1).amax(-1); s.dtop = s.dvid[lg.topk(4, -1).indices]   # analysis only

    def step(s):
        if os.environ.get('VCOMP', '0') == '1':
            if not hasattr(s, '_vc'): s._vc = torch.compile(s._verify, dynamic=False)
            ids, yt, feats = s._vc()
        else: ids, yt, feats = s._verify()
        if os.environ.get('ACOMP', '1' if s.B >= 32 else '0') == '1':
            if not hasattr(s, '_acc'): s._acc = torch.compile(s._accept, dynamic=False)
            s._acc(ids, yt, feats)
        else: s._accept(ids, yt, feats)
        s._draft()

    def mut(s):
        # target K/V caches are left out: warm-up steps only write rows at positions >= len, which are rewritten before they are read
        r = [s.tok, s.len, s.act, s.drafts, s.plen, s.pn, s.TG, s.out, s.nout, s.ring] + (s.dk + s.dv + [s.stamp] if s.D.rope else [])
        for y in s.ly: r += [y[k] for k in ('conv', 'S', 'LK', 'LD', 'W', 'C', 'TG') if k in y]
        return r

    def capture(s):
        sv = [x.clone() for x in s.mut()]; back = lambda: [x.copy_(v) for x, v in zip(s.mut(), sv)]
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3): s.step()
        torch.cuda.current_stream().wait_stream(st); back(); s.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(s.graph): s.step()
        back()

    def run(s): s.graph.replay() if s.graph else s.step()


class SpecMulti:
    """ns independent sub-engines (slices of the batch) stepped on ns CUDA streams inside one graph: the memory-bound kernels
    (GDN verify, attention) of one slice overlap the GEMMs of the other. Measured +6~7% at B 64~128 with ns=2 (bench/t_dual.py)."""
    def __init__(s, subs):
        s.hs = subs; s.graph = None

    def capture(s):
        for x in s.hs: x.capture(); x.graph = None                       # warm-up (restores state)
        ss = [torch.cuda.Stream() for _ in s.hs]; allm = sum((x.mut() for x in s.hs), []); sv = [x.clone() for x in allm]
        s.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(s.graph):
            cs = torch.cuda.current_stream()
            for st in ss: st.wait_stream(cs)
            for st, x in zip(ss, s.hs):
                with torch.cuda.stream(st): x.step()
            for st in ss: cs.wait_stream(st)
        for x, v in zip(allm, sv): x.copy_(v)

    def run(s):
        if s.graph: s.graph.replay()
        else:
            for x in s.hs: x.step()

    nout = property(lambda s: torch.cat([x.nout for x in s.hs]))
    out = property(lambda s: torch.cat([x.out for x in s.hs]))
    act = property(lambda s: torch.cat([x.act for x in s.hs]))
