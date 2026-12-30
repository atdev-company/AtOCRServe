"""Speed-ups for the HF prefill used by the server (same math, fused kernels)."""
import torch, triton, triton.language as tl
import transformers.models.qwen3_5.modeling_qwen3_5 as M


@triton.jit
def _dwconv(X, W, Y, C, Tn, KW: tl.constexpr, BC: tl.constexpr, BT: tl.constexpr, SILU: tl.constexpr):
    """Causal depthwise conv over time. X, Y [B, C, T] (contiguous), W [C, KW]. fp32 accumulate, bf16 out."""
    b = tl.program_id(2); pc = tl.program_id(0); pt = tl.program_id(1)
    c = pc * BC + tl.arange(0, BC); t = pt * BT + tl.arange(0, BT); mc = c < C
    acc = tl.zeros([BC, BT], tl.float32)
    for k in tl.static_range(KW):
        tt = t - (KW - 1 - k); w = tl.load(W + c * KW + k, mask=mc, other=0.).to(tl.float32)
        x = tl.load(X + (b * C + c[:, None]) * Tn + tt[None, :], mask=mc[:, None] & (tt[None, :] >= 0) & (tt[None, :] < Tn), other=0.).to(tl.float32)
        acc += x * w[:, None]
    acc = acc.to(tl.bfloat16).to(tl.float32)
    if SILU: acc = acc * tl.sigmoid(acc)
    tl.store(Y + (b * C + c[:, None]) * Tn + t[None, :], acc.to(tl.bfloat16), mask=mc[:, None] & (t[None, :] < Tn))


def causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kw):
    if bias is not None or activation not in (None, 'silu') or hidden_states.dtype != torch.bfloat16: return _orig(hidden_states, weight, bias, activation, **kw)
    x = hidden_states.contiguous(); B, C, T = x.shape; y = torch.empty_like(x); w = weight.contiguous()
    _dwconv[(triton.cdiv(C, 64), triton.cdiv(T, 64), B)](x, w, y, C, T, KW=w.shape[-1], BC=64, BT=64, SILU=activation == 'silu')
    return y


_orig = M.causal_conv1d_fn


def patch(): M.causal_conv1d_fn = causal_conv1d_fn
