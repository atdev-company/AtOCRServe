"""attnx: the drafter's image cross-attention in one kernel (attnx_core.cuh). Python side.

    z = CrossState(B, cap)                        # B slots, room for cap image rows each (rounded up to 64)
    y = z.layer(qn, kn_max)                       # one per drafter layer: weight of the q norm [128]; largest |weight| of the k norm (float)
    z.load(y, b, k, v)                            # slot b: k, v [n, 2, 128] bf16 as Cross.kv() returns them (k already normalized);  z.len[b] = n is the caller's
    z.step(y, x, O, ns=None)                      # x [ns*K, 1024] bf16 = output of the q projection -> O [ns*K, 1024] bf16 = input of the o projection
Loading never waits for the GPU."""
import ctypes, torch
from pathlib import Path
from attnz import quant8, bf
HERE = Path(__file__).resolve().parent


def vtile(u, blocks=4):   # [..., 16 k rows, 32 * blocks] bytes -> [..., k, blocks, 32, 16], see attnz.vtile
    s = u.shape[:-2]; k = u.shape[-2] // 16; n = len(s); y = u.view(*s, k, 4, 4, blocks, 8, 4); return y.permute(*range(n), n, n + 3, n + 4, n + 1, n + 5, n + 2).reshape(*s, k, blocks, 32, 16)


class Lib:
    def __init__(s, path=None): s.l = ctypes.CDLL(str(path or HERE / 'build/attnx_lib.so')); s.l.attnx_step.argtypes = [ctypes.c_void_p, ctypes.c_float] + [ctypes.c_int] * 5 + [ctypes.c_void_p]


class CrossState:
    def __init__(s, B, cap, KM=8, ch=2048, lib=None, dev='cuda', len=None, act=None):
        assert ch % 64 == 0; s.B, s.L, s.CH, s.KM, s.dev, s.act = B, -(-cap // 64) * 64, ch, KM, dev, act; s.NC = -(-s.L // ch); s.lib = lib or Lib(); z = lambda *a, t=torch.float32: torch.zeros(*a, dtype=t, device=dev)
        s.len = z(B, t=torch.int32) if len is None else len; s.PA, s.DN, s.CT = z(s.NC * B * 2 * 4 * KM, 128), z(s.NC * B * 2 * 4 * KM), z(B, 2, t=torch.int32)

    def layer(s, qn, kn_max): z = lambda *a, t: torch.zeros(*a, dtype=t, device=s.dev); return dict(qn=qn.float().contiguous(), knmax=float(kn_max), K8=z(s.B, 2, s.L, 128, t=torch.uint8), V8=z(s.B, 2, s.L // 16, 4, 32, 16, t=torch.uint8), SC=z(s.B, 2, s.L, 2, t=torch.float32))

    def load(s, y, b, k, v):
        n = k.shape[0]; m = -(-n // 16) * 16; assert n <= s.L; kq, ks = quant8(k.transpose(0, 1)); vq, vs = quant8(v.transpose(0, 1)); y['K8'][b, :, :n] = (kq + 128).to(torch.uint8); y['SC'][b, :, :n, 0] = ks; y['SC'][b, :, :n, 1] = vs
        u = torch.full((2, m, 128), 128, dtype=torch.uint8, device=s.dev); u[:, :n] = (vq + 128).to(torch.uint8); y['V8'][b, :, :m // 16] = vtile(u)

    def step(s, y, x, O, ns=None):
        ns = ns or s.B; K = x.numel() // 1024 // ns; assert x.numel() == ns * K * 1024 == O.numel() and K <= s.KM and x.is_contiguous() and O.is_contiguous()
        ts = [x, y['qn'], y['K8'], y['V8'], y['SC'], s.len, s.PA, s.DN, s.CT, O, s.act]; p = (ctypes.c_void_p * len(ts))(*[t.data_ptr() if t is not None else None for t in ts])
        rc = s.lib.l.attnx_step(p, y['knmax'], s.L, s.CH, s.NC, ns, K, torch.cuda.current_stream().cuda_stream if x.is_cuda else None); assert rc == 0, ('no kernel for K' if rc < 0 else f'launch failed, CUDA error {rc - 1000}', K)
