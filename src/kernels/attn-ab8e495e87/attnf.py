"""attnf: full attention of the decode step in ONE kernel, near field / far field (attnf_core.cuh). Python side: K/V buffers and layout conversion. Used like attnz.AttnState:

    z = AttnFState(B, L, ct, st, len=engine.len, delta=engine.delta, eps=0.01)   # eps 0: plain int8 attention; larger: fewer bytes per step, more error
    y = z.layer(qn, kn);  z.load(y, b, K, V)                                     # K, V [2, n, 256] bf16, prefilled rows of slot b
    z.step(y, x, O, ns=None)                                                     # x [ns*T, 5120] bf16 -> O [ns*T, 2048] bf16, slots 0 .. ns-1; commit: the caller's len += accepted (1 .. T)
len may only grow between two loads of a slot (rounds of 16 rows get their mean row when they are complete). L is a multiple of 256.
REPRODUCIBILITY: use ONE chunk size ch for all calls that may serve the same slot. Near rounds are chosen by the weight inside a chunk, so another ch gives another result (6e-3 relative), not only other rounding.
The choice is made for all rows of a step together: the result also depends (3e-3) on how rows are grouped into steps, including rejected draft rows."""
import ctypes, torch
from pathlib import Path
from attnz import quant8, vtile, vrows
HERE = Path(__file__).resolve().parent; bf = torch.bfloat16


class Lib:
    def __init__(s, path=None): s.l = ctypes.CDLL(str(path or HERE / 'build/attnf_lib.so')); s.l.attnf_step.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float] + [ctypes.c_int] * 6 + [ctypes.c_void_p]


def planes(u):   # bytes [..., 256] -> upper and lower nibbles [..., 128] each; 32-bit word l: dims 8 l .. 8 l + 7
    h = lambda x: (lambda y: (y[..., 0, :] | y[..., 1, :] << 4).reshape(*u.shape[:-1], 128))(x.reshape(*u.shape[:-1], 32, 2, 4)); return h(u >> 4), h(u & 15)


def unplanes(a, b): f = lambda x: torch.stack([x & 15, x >> 4], -2); x = lambda p: f(p.reshape(*p.shape[:-1], 32, 4)).reshape(*p.shape[:-1], 256); return x(a) << 4 | x(b)


class AttnFState:
    def __init__(s, B, L, ct, st, len, delta, TM=8, ch=4096, eps=0.01, minb=0, lib=None, dev='cuda', act=None):
        assert L % 256 == 0 and ch % 256 == 0 and ch <= 4096; s.B, s.L, s.CH, s.NC, s.minb, s.dev, s.TM, s.eps = B, L, ch, -(-L // ch), minb, dev, TM, eps; s.ct, s.st, s.len, s.delta, s.act = ct, st, len, delta, act; s.lib = lib or Lib(); z = lambda *a, t=torch.float32: torch.zeros(*a, dtype=t, device=dev)
        s.PA, s.DN, s.CT = z(s.NC * B * 2 * 4 * TM, 256), z(s.NC * B * 2 * 4 * TM), z(B, 2, t=torch.int32)

    def layer(s, qn, kn):
        z = lambda *a, t: torch.zeros(*a, dtype=t, device=s.dev); B, L, u8, f4 = s.B, s.L, torch.uint8, torch.float32
        return dict(qn=qn, kn=kn, knmax=kn.abs().max().item(), KH=z(B, 2, L, 128, t=u8), KL=z(B, 2, L, 128, t=u8), V8=z(B, 2, L // 16, 8, 32, 16, t=u8), SK=z(B, 2, L, t=f4), SV=z(B, 2, L, t=f4), VM=z(B, 2, L // 256, 8, 32, 16, t=u8), SM=z(B, 2, L // 16, t=f4), NM=z(B, 2, t=torch.int64))

    def load(s, y, b, K, V):
        n = K.shape[1]; m = -(-n // 16) * 16; r = n // 16; k, ks = quant8(K); v, vs = quant8(V); y['KH'][b, :, :n], y['KL'][b, :, :n] = planes((k + 128).to(torch.uint8)); y['SK'][b, :, :n] = ks; y['SV'][b, :, :n] = vs
        u = torch.full((2, m, 256), 128, dtype=torch.uint8, device=s.dev); u[:, :n] = (v + 128).to(torch.uint8); y['V8'][b, :, :m // 16] = vtile(u); y['NM'][b] = r
        if r:   # mean rows of the complete rounds, same tile layout with rounds in place of rows
            sm = vs[:, :16 * r].view(2, r, 16).amax(-1); mean = (v[:, :16 * r].float() * vs[:, :16 * r, None]).view(2, r, 16, 256).mean(2); g = -(-r // 16); c = torch.full((2, 16 * g, 256), 128, dtype=torch.uint8, device=s.dev); c[:, :r] = (torch.round(mean / sm[..., None]).clamp(-127, 127) + 128).to(torch.uint8); y['VM'][b, :, :g] = vtile(c); y['SM'][b, :, :r] = sm

    def rows(s, y, b, n):   # tests: int8 rows, scales, mean rows of the first n rows of slot b
        m = -(-n // 16); r = n // 16; g = -(-r // 16); return unplanes(y['KH'][b, :, :n], y['KL'][b, :, :n]).int() - 128, vrows(y['V8'][b, :, :m])[:, :n].int() - 128, y['SK'][b, :, :n], y['SV'][b, :, :n], vrows(y['VM'][b, :, :g])[:, :r].int() - 128, y['SM'][b, :, :r]

    def step(s, y, x, O, ns=None):
        ns = ns or s.B; T = x.numel() // 5120 // ns; assert x.numel() == ns * T * 5120 and O.numel() == ns * T * 2048 and T <= s.TM and x.is_contiguous() and O.is_contiguous()
        ts = [x, y['qn'], y['kn'], s.ct, s.st, y['KH'], y['KL'], y['V8'], y['SK'], y['SV'], y['VM'], y['SM'], y['NM'], s.len, s.delta, s.PA, s.DN, s.CT, O, s.act]; p = (ctypes.c_void_p * len(ts))(*[t.data_ptr() if t is not None else None for t in ts])
        rc = s.lib.l.attnf_step(p, y['knmax'], s.eps, s.L, s.CH, s.NC, ns, T, s.minb, torch.cuda.current_stream().cuda_stream if x.is_cuda else None); assert rc == 0, ('no kernel for T' if rc < 0 else f'launch failed, CUDA error {rc - 1000}', T)
