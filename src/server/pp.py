"""GPU page preprocessing that is bit-identical to the HF image processor (torchvision uint8 antialiased bicubic -> /127.5 - 1 -> patches).
CPU part: only the resampling tables (cached per size pair).  GPU part: src/zb/system/pp.cu (two integer passes + table look-up + patch order)."""
import math, functools, numpy as np, torch


def smart_size(h, w, f=32, mn=448*448, mx=2880*2880):
    hb, wb = round(h / f) * f, round(w / f) * f
    if hb * wb > mx: b = math.sqrt(h * w / mx); hb, wb = max(f, math.floor(h / b / f) * f), max(f, math.floor(w / b / f) * f)
    elif hb * wb < mn: b = math.sqrt(mn / (h * w)); hb, wb = math.ceil(h * b / f) * f, math.ceil(w * b / f) * f
    return hb, wb


@functools.lru_cache(4096)
def table(n_in, n_out):
    """PyTorch's int16 weights for antialiased bicubic on uint8 (same as Pillow): xmin [n_out], w [n_out, k] int16, precision."""
    sc = n_in / n_out; sup = 2.0 * max(sc, 1.0); inv = 1.0 / sc if sc >= 1.0 else 1.0; K = math.ceil(sup) * 2 + 1
    i = np.arange(n_out, dtype=np.float64); c = sc * (i + 0.5)
    lo = np.maximum((c - sup + 0.5).astype(np.int64), 0); hi = np.minimum((c + sup + 0.5).astype(np.int64), n_in); n = hi - lo
    j = np.arange(K)[None]; x = np.abs((j + lo[:, None] - c[:, None] + 0.5) * inv); a = -0.5
    w = np.where(x < 1, ((a + 2) * x - (a + 3)) * x * x + 1, np.where(x < 2, ((a * x - 5 * a) * x + 8 * a) * x - 4 * a, 0.0)); w = np.where(j < n[:, None], w, 0.0)
    tot = np.zeros(n_out)
    for q in range(K): tot = tot + w[:, q]          # same summation order as the C++ loop
    w = w / tot[:, None]; mx = w.max(); p = 0
    while p < 22 and int(0.5 + mx * (1 << (p + 1))) < (1 << 15): p += 1
    v = w * (1 << p); wi = np.where(v < 0, (v - 0.5).astype(np.int64), (v + 0.5).astype(np.int64)).astype(np.int16)
    return lo.astype(np.int32), wi, p


def resize_cpu(a, hb, wb):
    """Reference in numpy: a [H, W, 3] uint8 -> [hb, wb, 3] uint8 (horizontal pass first, uint8 intermediate)."""
    H, W, _ = a.shape
    if W != wb:
        lo, w, p = table(W, wb); idx = np.minimum(lo[:, None] + np.arange(w.shape[1]), W - 1)
        s = np.full((H, wb, 3), 1 << (p - 1), np.int32)
        for q in range(w.shape[1]): s += a[:, idx[:, q]].astype(np.int32) * w[None, :, q, None].astype(np.int32)
        a = np.clip(s >> p, 0, 255).astype(np.uint8)
    if H != hb:
        lo, w, p = table(H, hb); idx = np.minimum(lo[:, None] + np.arange(w.shape[1]), H - 1)
        s = np.full((hb, wb, 3), 1 << (p - 1), np.int32)
        for q in range(w.shape[1]): s += a[idx[:, q]].astype(np.int32) * w[:, q, None, None].astype(np.int32)
        a = np.clip(s >> p, 0, 255).astype(np.uint8)
    return a


def patches_cpu(a):
    """[H, W, 3] uint8 -> [N, 3, 16, 16] uint8 in the processor's order (2x2 merge blocks)."""
    H, W, _ = a.shape; g = a.transpose(2, 0, 1).reshape(3, H // 32, 2, 16, W // 32, 2, 16)
    return g.transpose(1, 4, 2, 5, 0, 3, 6).reshape(-1, 3, 16, 16)
