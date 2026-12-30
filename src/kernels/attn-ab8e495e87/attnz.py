"""attnz: full attention of the decode step in two kernels (attnz_core.cuh). Python side: K/V buffers, layout conversion.

    z = AttnState(B, L, ct, st, len=engine.len, delta=engine.delta)     # one per engine: scratch buffers and the engine's own counters (shared, not copied)
    y = z.layer(qn, kn)                                                 # one per attention layer: K/V cache of B slots x L rows
    z.load(y, b, K, V)                                                  # prefilled rows of slot b: K, V [2, n, 256] bf16 (K rotated and normalized, as in the HF cache)
    z.step(y, x, O, ns=None)                                            # x [ns*T, 5120] bf16 (q/gate x 8 | k x 2 | v x 2) -> O [ns*T, 2048] bf16, slots 0 .. ns-1
The T new rows are written at len .. len+T-1; the commit is the caller's len += accepted."""
import ctypes, torch
from pathlib import Path
HERE = Path(__file__).resolve().parent; bf = torch.bfloat16


def quant8(x):   # as tri_attn.quant8
    a = x.float().abs().amax(-1).clamp(min=1e-8) / 127; return torch.round(x.float() / a[..., None]).clamp(-127, 127).to(torch.int16), a


def vtile(u):    # [..., 16 k rows, 256] bytes -> [..., k, 8, 32, 16]: group, dim block, lane (g, q), byte 4 i + b = (dim 4 g + i, row 4 q + b)
    s = u.shape[:-2]; k = u.shape[-2] // 16; n = len(s); y = u.view(*s, k, 4, 4, 8, 8, 4)     # group, q, b, block, g, i
    return y.permute(*range(n), n, n + 3, n + 4, n + 1, n + 5, n + 2).reshape(*s, k, 8, 32, 16)


def vrows(t):    # inverse of vtile -> [..., 16 k, 256]
    s = t.shape[:-4]; k = t.shape[-4]; n = len(s); y = t.view(*s, k, 8, 8, 4, 4, 4)             # group, block, g, q, i, b
    return y.permute(*range(n), n, n + 3, n + 5, n + 1, n + 2, n + 4).reshape(*s, 16 * k, 256)


class Lib:
    def __init__(s, path=None): s.l = ctypes.CDLL(str(path or HERE / 'build/attnz2_lib.so')); s.l.attnz_step.argtypes = [ctypes.c_void_p, ctypes.c_float] + [ctypes.c_int] * 6 + [ctypes.c_void_p]


class AttnState:
    def __init__(s, B, L, ct, st, len, delta, TM=8, ch=1024, minb=0, lib=None, dev='cuda', act=None):
        assert L % 64 == 0 and ch % 64 == 0; s.B, s.L, s.CH, s.NC, s.minb, s.dev, s.TM = B, L, ch, -(-L // ch), minb, dev, TM; s.ct, s.st, s.len, s.delta, s.act = ct, st, len, delta, act; s.lib = lib or Lib(); z = lambda *a, t=torch.float32: torch.zeros(*a, dtype=t, device=dev)
        s.KN, s.VN, s.Q, s.CQ = z(B, TM, 2, 256, t=bf), z(B, TM, 2, 256, t=bf), z(B * TM, 8, 256, t=bf), z(B * TM, 8); s.PA, s.DN = z(s.NC * B * 2 * 4 * TM, 256), z(s.NC * B * 2 * 4 * TM)

    def layer(s, qn, kn): z = lambda *a, t: torch.zeros(*a, dtype=t, device=s.dev); return dict(qn=qn, kn=kn, knmax=kn.abs().max().item(), K8=z(s.B, 2, s.L, 256, t=torch.uint8), V8=z(s.B, 2, s.L // 16, 8, 32, 16, t=torch.uint8), SC=z(s.B, 2, s.L, 2, t=torch.float32))

    def load(s, y, b, K, V):
        n = K.shape[1]; m = -(-n // 16) * 16; k, ks = quant8(K); v, vs = quant8(V); y['K8'][b, :, :n] = (k + 128).to(torch.uint8); y['SC'][b, :, :n, 0] = ks; y['SC'][b, :, :n, 1] = vs
        u = torch.full((2, m, 256), 128, dtype=torch.uint8, device=s.dev); u[:, :n] = (v + 128).to(torch.uint8); y['V8'][b, :, :m // 16] = vtile(u)

    def rows(s, y, b, n):   # K8, V8 as signed values and scales of the first n rows of slot b (tests)
        m = -(-n // 16); return y['K8'][b, :, :n].int() - 128, vrows(y['V8'][b, :, :m])[:, :n].int() - 128, y['SC'][b, :, :n]

    def step(s, y, x, O, ns=None):
        ns = ns or s.B; T = x.numel() // 5120 // ns; assert x.numel() == ns * T * 5120 and O.numel() == ns * T * 2048 and T <= s.TM and x.is_contiguous() and O.is_contiguous()
        ts = [x, y['qn'], y['kn'], s.ct, s.st, y['K8'], y['V8'], y['SC'], s.len, s.delta, s.KN, s.VN, s.Q, s.CQ, s.PA, s.DN, O, s.act]; p = (ctypes.c_void_p * len(ts))(*[t.data_ptr() if t is not None else None for t in ts])
        rc = s.lib.l.attnz_step(p, y['knmax'], s.L, s.CH, s.NC, ns, T, s.minb, torch.cuda.current_stream().cuda_stream if x.is_cuda else None); assert rc == 0, ('no kernel for T' if rc < 0 else f'launch failed, CUDA error {rc - 1000}', T)
