"""Split-K prefix attention for the verify pass (GQA rows packed), Triton.
Q  [B*R4, 2, 256] bf16 (row-major packed: slot b owns rows b*R4 .. b*R4+R4-1, R4 = T*4), K/V cache [B, L, 2, 256] bf16, keys < len[b].
Phase 1: CTA (b, kvh, chunk) -> partial O (fp32, unnormalised by the chunk max) + chunk max m and sum l.
Phase 2: merge chunks -> A [B*R4, 2, 256] bf16 and LSE [2, B*R4] fp32 (same layout flash-attn returns), consumed by spec.cu attnmix."""
import torch, triton, triton.language as tl


@triton.jit
def _part(Q, K, V, LEN, PO, PM, PL, L, NC, T4, R4: tl.constexpr, CH: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr):
    b = tl.program_id(0); h = tl.program_id(1); c = tl.program_id(2)
    n = tl.load(LEN + b); k0 = c * CH
    rr = tl.arange(0, R4); dd = tl.arange(0, D)
    q = tl.load(Q + ((b * T4 + rr[:, None]) * 2 + h) * D + dd[None, :], mask=(rr < T4)[:, None], other=0.)                       # [R4, D]
    m = tl.full([R4], -float('inf'), tl.float32); l = tl.zeros([R4], tl.float32); acc = tl.zeros([R4, D], tl.float32)
    hi = tl.maximum(tl.minimum(n - k0, CH), 0)
    for kb in range(0, hi, BK):
        kk = k0 + kb + tl.arange(0, BK); ok = kk < n
        kt = tl.load(K + ((b * L + kk[None, :]) * 2 + h) * D + dd[:, None], mask=ok[None, :], other=0.)   # [D, BK]
        s = tl.dot(q, kt) * SCALE; s = tl.where(ok[None, :], s, -float('inf'))
        mn = tl.maximum(m, tl.max(s, 1)); mn_safe = tl.where(mn == -float('inf'), 0., mn)
        p = tl.exp(s - mn_safe[:, None]); al = tl.exp(m - mn_safe)
        l = l * al + tl.sum(p, 1)
        v = tl.load(V + ((b * L + kk[:, None]) * 2 + h) * D + dd[None, :], mask=ok[:, None], other=0.)  # [BK, D]
        acc = acc * al[:, None] + tl.dot(p.to(tl.bfloat16), v); m = mn
    o = ((b * 2 + h) * NC + c) * R4 + rr
    tl.store(PO + o[:, None] * D + dd[None, :], acc); tl.store(PM + o, m); tl.store(PL + o, l)


@triton.jit
def _part8(Q, K, V, KS, VS, LEN, PO, PM, PL, L, NC, T4, R4: tl.constexpr, CH: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr):
    b = tl.program_id(0); h = tl.program_id(1); c = tl.program_id(2)
    n = tl.load(LEN + b); k0 = c * CH
    rr = tl.arange(0, R4); dd = tl.arange(0, D)
    q = tl.load(Q + ((b * T4 + rr[:, None]) * 2 + h) * D + dd[None, :], mask=(rr < T4)[:, None], other=0.)
    m = tl.full([R4], -float('inf'), tl.float32); l = tl.zeros([R4], tl.float32); acc = tl.zeros([R4, D], tl.float32)
    hi = tl.maximum(tl.minimum(n - k0, CH), 0)
    for kb in range(0, hi, BK):
        kk = k0 + kb + tl.arange(0, BK); ok = kk < n
        kt = tl.load(K + ((b * L + kk[None, :]) * 2 + h) * D + dd[:, None], mask=ok[None, :], other=0).to(tl.bfloat16)
        ks = tl.load(KS + (b * L + kk) * 2 + h, mask=ok, other=0.)
        s = tl.dot(q, kt) * (ks * SCALE)[None, :]; s = tl.where(ok[None, :], s, -float('inf'))
        mn = tl.maximum(m, tl.max(s, 1)); mn_safe = tl.where(mn == -float('inf'), 0., mn)
        p = tl.exp(s - mn_safe[:, None]); al = tl.exp(m - mn_safe)
        l = l * al + tl.sum(p, 1)
        vs = tl.load(VS + (b * L + kk) * 2 + h, mask=ok, other=0.)
        v = tl.load(V + ((b * L + kk[:, None]) * 2 + h) * D + dd[None, :], mask=ok[:, None], other=0).to(tl.bfloat16)
        acc = acc * al[:, None] + tl.dot((p * vs[None, :]).to(tl.bfloat16), v); m = mn
    o = ((b * 2 + h) * NC + c) * R4 + rr
    tl.store(PO + o[:, None] * D + dd[None, :], acc); tl.store(PM + o, m); tl.store(PL + o, l)


@triton.jit
def _merge(PO, PM, PL, A, LSE, NCA, NC, BR4, T4, R4: tl.constexpr, NCP: tl.constexpr, D: tl.constexpr):
    b = tl.program_id(0); h = tl.program_id(1); r = tl.program_id(2)
    cc = tl.arange(0, NCP); okc = cc < NC; dd = tl.arange(0, D)
    o = ((b * 2 + h) * NCA + cc) * R4 + r
    m = tl.load(PM + o, mask=okc, other=-float('inf')); l = tl.load(PL + o, mask=okc, other=0.)
    M = tl.max(m, 0); w = tl.where(m == -float('inf'), 0., tl.exp(m - M)); den = tl.sum(w * l, 0)
    po = tl.load(PO + o[:, None] * D + dd[None, :], mask=(okc & (m > -float('inf')))[:, None], other=0.)
    a = tl.sum(po * w[:, None], 0) / den
    tl.store(A + ((b * T4 + r) * 2 + h) * D + dd, a.to(tl.bfloat16))
    tl.store(LSE + h * BR4 + b * T4 + r, M + tl.log(den))


class PrefixAttn:
    def __init__(s, B, T, L, ch=512, bk=64):
        s.B, s.R4, s.L, s.CH, s.BK = B, max(16, triton.next_power_of_2(T * 4)), L, ch, bk; s.T4 = T * 4; s.NC = (L + ch - 1) // ch
        s.PO = torch.empty(B * 2 * s.NC * s.R4, 256, device='cuda'); s.PM = torch.empty(B * 2 * s.NC * s.R4, device='cuda'); s.PL = torch.empty_like(s.PM)
        s.A = torch.empty(B * s.T4, 2, 256, device='cuda', dtype=torch.bfloat16); s.LSE = torch.empty(2, B * s.T4, device='cuda')

    def __call__(s, Q, K, V, ln, nc=None, KS=None, VS=None):
        nc = nc or s.NC      # chunks to launch (covers max len); fixed per graph
        if KS is None: _part[(s.B, 2, nc)](Q, K, V, ln, s.PO, s.PM, s.PL, s.L, s.NC, s.T4, R4=s.R4, CH=s.CH, BK=s.BK, D=256, SCALE=1 / 16, num_warps=4, num_stages=2)
        else: _part8[(s.B, 2, nc)](Q, K, V, KS, VS, ln, s.PO, s.PM, s.PL, s.L, s.NC, s.T4, R4=s.R4, CH=s.CH, BK=s.BK, D=256, SCALE=1 / 16, num_warps=4, num_stages=2)
        _merge[(s.B, 2, s.T4)](s.PO, s.PM, s.PL, s.A, s.LSE, s.NC, nc, s.B * s.T4, s.T4, R4=s.R4, NCP=triton.next_power_of_2(nc), D=256, num_warps=4)
        return s.A, s.LSE


def quant8(x):
    """x [..., 256] bf16 -> (int8 [..., 256], fp32 scale [...]) symmetric per row."""
    a = x.float().abs().amax(-1).clamp(min=1e-8) / 127; return torch.round(x.float() / a[..., None]).clamp(-127, 127).to(torch.int8), a


@triton.jit
def _xpart8(Q, K, V, KS, VS, CU, LN, PO, PM, PL, NC, R: tl.constexpr, CH: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr):
    """Drafter image cross-attention, packed varlen int8 K/V ([sumT, 2, D] + scales [sumT, 2]); R query rows per slot (GQA packed)."""
    b = tl.program_id(0); h = tl.program_id(1); c = tl.program_id(2)
    base = tl.load(CU + b); n = tl.load(LN + b); k0 = c * CH   # slot b's image rows: [base, base + n)
    rr = tl.arange(0, R); dd = tl.arange(0, D)
    q = tl.load(Q + ((b * R + rr[:, None]) * 2 + h) * D + dd[None, :])
    m = tl.full([R], -float('inf'), tl.float32); l = tl.zeros([R], tl.float32); acc = tl.zeros([R, D], tl.float32)
    hi = tl.maximum(tl.minimum(n - k0, CH), 0)
    for kb in range(0, hi, BK):
        kk = k0 + kb + tl.arange(0, BK); ok = kk < n; kr = base + kk
        kt = tl.load(K + (kr[None, :] * 2 + h) * D + dd[:, None], mask=ok[None, :], other=0).to(tl.bfloat16)
        ks = tl.load(KS + kr * 2 + h, mask=ok, other=0.)
        s = tl.dot(q, kt) * (ks * SCALE)[None, :]; s = tl.where(ok[None, :], s, -float('inf'))
        mn = tl.maximum(m, tl.max(s, 1)); mn_safe = tl.where(mn == -float('inf'), 0., mn)
        p = tl.exp(s - mn_safe[:, None]); al = tl.exp(m - mn_safe)
        l = l * al + tl.sum(p, 1)
        vs = tl.load(VS + kr * 2 + h, mask=ok, other=0.)
        v = tl.load(V + (kr[:, None] * 2 + h) * D + dd[None, :], mask=ok[:, None], other=0).to(tl.bfloat16)
        acc = acc * al[:, None] + tl.dot((p * vs[None, :]).to(tl.bfloat16), v); m = mn
    o = ((b * 2 + h) * NC + c) * R + rr
    tl.store(PO + o[:, None] * D + dd[None, :], acc); tl.store(PM + o, m); tl.store(PL + o, l)


class XAttn8:
    """q [B*R, 2, D] bf16 against per-slot packed image K/V (int8) -> [B*R, 2, D] bf16."""
    def __init__(s, B, R, maxk, D=128, ch=1024, bk=64):
        s.B, s.R, s.D, s.CH, s.BK = B, R, D, ch, bk; s.NC = (maxk + ch - 1) // ch
        s.PO = torch.empty(B * 2 * s.NC * R, D, device='cuda'); s.PM = torch.empty(B * 2 * s.NC * R, device='cuda'); s.PL = torch.empty_like(s.PM)
        s.A = torch.empty(B * R, 2, D, device='cuda', dtype=torch.bfloat16); s.LSE = torch.empty(2, B * R, device='cuda')

    def __call__(s, q, K8, V8, KS, VS, cu, ln=None):
        if ln is None: ln = cu[1:] - cu[:-1]
        _xpart8[(s.B, 2, s.NC)](q, K8, V8, KS, VS, cu, ln, s.PO, s.PM, s.PL, s.NC, R=s.R, CH=s.CH, BK=s.BK, D=s.D, SCALE=s.D ** -.5, num_warps=4, num_stages=2)
        _merge[(s.B, 2, s.R)](s.PO, s.PM, s.PL, s.A, s.LSE, s.NC, s.NC, s.B * s.R, s.R, R4=s.R, NCP=triton.next_power_of_2(s.NC), D=s.D, num_warps=4)
        return s.A
