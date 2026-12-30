"""Block drafter (DFlash-style, no KV cache of its own).

Input for one anchor t (last position whose target hidden states exist; the target's next token x_{t+1} is already known):
  ctx  = fuse(target hidden states of layers FEAT at positions t-C+1..t)       [C, D]
  blk  = [emb(x_{t+1}), m, m, ..., m] + pos                                      [K, D]
Each layer: block tokens attend (no causal mask) to [ctx_l ; blk]; then an MLP.
Output: logits over a reduced draft vocabulary for positions 1..K-1 -> guesses for x_{t+2..t+K}.
Greedy speculative decoding stays exact: the target verifies every guessed token.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F

FEAT = (4, 10, 16, 22, 24)    # indices into HF hidden_states (0 = embeddings, 24 = last layer output before final norm)


class RMS(nn.Module):
    def __init__(s, d): super().__init__(); s.w = nn.Parameter(torch.ones(d))
    def forward(s, x): return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * s.w).to(x.dtype)


class Cross(nn.Module):
    """Block tokens read the page image: cross-attention to the fused target hidden states at the image positions (shared by all anchors of one page).
    Small K/V (kvh heads of 128) so the serving cost per image token stays ~1/12 of the target's own attention KV."""
    def __init__(s, d, h=8, kvh=2, hd=128):
        super().__init__(); s.h, s.kvh, s.hd = h, kvh, hd
        s.n = RMS(d); s.q = nn.Linear(d, h * hd, bias=False); s.k = nn.Linear(d, kvh * hd, bias=False); s.v = nn.Linear(d, kvh * hd, bias=False)
        s.o = nn.Linear(h * hd, d, bias=False); s.qn, s.kn = RMS(hd), RMS(hd); nn.init.zeros_(s.o.weight)

    def kv(s, img):                      # img [Ti, d] -> k, v [1, kvh, Ti, hd]
        T = img.shape[0]; return s.kn(s.k(img).view(1, T, s.kvh, s.hd)).transpose(1, 2), s.v(img).view(1, T, s.kvh, s.hd).transpose(1, 2)

    def forward(s, x, kv):
        N, K, D = x.shape; k, v = kv
        q = s.qn(s.q(s.n(x)).view(1, N * K, s.h, s.hd)).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        return x + s.o(o.transpose(1, 2).reshape(N, K, s.h * s.hd))


def rope_cs(pos, hd=128, theta=10000.0):
    """cos/sin [.., hd] for integer positions (rotate-half over the full head)."""
    inv = 1.0 / theta ** (torch.arange(0, hd, 2, device=pos.device).float() / hd); a = pos.float()[..., None] * inv; a = torch.cat([a, a], -1); return a.cos(), a.sin()


def rope(x, cs):                     # x [N, H, T, hd]; cos/sin [N or 1, T, hd]
    c, s = cs; h = x.shape[-1] // 2; r = torch.cat([-x[..., h:], x[..., :h]], -1)
    return (x.float() * c[:, None] + r.float() * s[:, None]).to(x.dtype)


class Layer(nn.Module):
    def __init__(s, d, h, m):
        super().__init__(); s.h, s.hd = h, d // h
        s.n1, s.nc, s.n2 = RMS(d), RMS(d), RMS(d)
        s.q, s.k, s.v, s.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        s.qn, s.kn = RMS(s.hd), RMS(s.hd)
        s.gu, s.dn = nn.Linear(d, 2 * m, bias=False), nn.Linear(m, d, bias=False)

    def forward(s, x, ctx, cmask, xa=None, kv=None, cs=None):
        # x [N, K, D], ctx [N, C, D], cmask [N, C] (True = valid); cs: rope cos/sin for [ctx ; block] positions (rope drafter)
        N, K, D = x.shape; C = ctx.shape[1]; a = s.n1(x); c = s.nc(ctx)
        sp = lambda t: t.view(N, -1, s.h, s.hd).transpose(1, 2)
        q = s.qn(sp(s.q(a))); kv_in = torch.cat([c, a], 1)
        k = s.kn(sp(s.k(kv_in))); v = sp(s.v(kv_in))
        if cs is not None: q = rope(q, (cs[0][:, C:], cs[1][:, C:])); k = rope(k, cs)
        m = torch.cat([cmask, torch.ones(N, K, dtype=torch.bool, device=x.device)], 1)[:, None, None, :]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        x = x + s.o(o.transpose(1, 2).reshape(N, K, D))
        if xa is not None: x = xa(x, kv)
        u, w = s.gu(s.n2(x)).chunk(2, -1)
        return x + s.dn(F.silu(u) * w)


class Drafter(nn.Module):
    def __init__(s, emb, head, vocab_ids, K=16, C=64, L=3, d=1024, h=8, m=3584, nfeat=len(FEAT), img=False, rope=False):
        """emb, head: frozen target embedding [V, d] and lm_head [V, d] (shared, not trained). vocab_ids: draft vocabulary (target token ids)."""
        super().__init__(); s.K, s.C, s.rope = K, C, rope
        s.register_buffer('emb', emb.detach(), persistent=False)
        s.register_buffer('vid', vocab_ids.long())
        s.register_buffer('head', head.detach()[vocab_ids].clone(), persistent=False)
        s.fuse = nn.Linear(nfeat * d, d, bias=False); s.fn = RMS(d)
        s.mask = nn.Parameter(torch.zeros(d)); s.pos = nn.Parameter(torch.zeros(K, d)); s.cpos = nn.Parameter(torch.zeros(C, d))
        s.layers = nn.ModuleList(Layer(d, h, m) for _ in range(L)); s.norm = RMS(d); s.img = img
        if img: s.ifuse = nn.Linear(nfeat * d, d, bias=False); s.ifn = RMS(d); s.xa = nn.ModuleList(Cross(d, h) for _ in range(L))
        nn.init.normal_(s.mask, std=0.02); nn.init.normal_(s.pos, std=0.02); nn.init.normal_(s.cpos, std=0.02)

    def hidden(s, feats, cmask, first, img=None, K=None):
        """feats [N, C, nfeat*d] (oldest .. newest), cmask [N, C], first [N] = x_{t+1}; img [Ti, nfeat*d] target features at the page's image
        positions (all N anchors from one page). Returns block hidden [N, K, d]."""
        K = K or s.K; C = feats.shape[1]
        ctx = s.fn(s.fuse(feats)) + (0 if s.rope else s.cpos)
        x = s.mask.expand(first.shape[0], K, -1).clone(); x[:, 0] = s.emb[first]; x = x + s.pos[:K]
        ie = s.ifn(s.ifuse(img)) if s.img else None; cs = None
        if s.rope: cs = tuple(t[None] for t in rope_cs(torch.arange(C + K, device=x.device), s.layers[0].hd))
        for i, l in enumerate(s.layers): x = l(x, ctx, cmask, *((s.xa[i], s.xa[i].kv(ie)) if s.img else (None, None)), cs=cs)
        return s.norm(x)

    def logits(s, hid): return hid @ s.head.t()            # [.., Vd] over the draft vocabulary

    @torch.no_grad()
    def draft(s, feats, cmask, first, img=None, K=None):
        """Greedy guesses x_{t+2..t+K} as target token ids [N, K-1]."""
        return s.vid[s.logits(s.hidden(feats, cmask, first, img, K)[:, 1:]).argmax(-1)]
