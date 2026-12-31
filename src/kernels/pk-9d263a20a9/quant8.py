"""int8 products of the student (10x line), as defined in w1.py: inputs behind a norm with a scale per row (fq_row), the other inputs with one fixed scale per layer (fq_static), weights with a scale per output
channel (fq_weight).      y = W_int8 x_int8 * cs[output] * rs[row] + b"""
import torch
from zbk import tile


def perm8(K):
    """order of the k bytes inside an int8 tile: byte b of the word (half h, lane j) of tile q holds column 32 q + 16 h + 2 j + (b & 1) + 8 (b >> 1)"""
    i = torch.arange(K); q, h, j, b = i // 32, i // 16 % 2, i // 4 % 4, i % 4; return 32 * q + 16 * h + 2 * j + b % 2 + 8 * (b // 2)


def tiles8(q):   # integers int8 [N, K] -> B tiles + spare rows
    K = q.shape[1]; t = tile(q[:, perm8(K).to(q.device)].contiguous().view(torch.int16), True).reshape(-1, 256); return torch.cat([t, torch.zeros(4 * (K // 32) + 8, 256, device=q.device, dtype=torch.int16)]).contiguous()


def weights8(w):   # w [N, K] rounded to the nearest integers, one scale per output -> B tiles + spare rows, cs [N]
    v = w.float(); cs = v.abs().amax(1).clamp(min=1e-9) / 127; return tiles8((v / cs[:, None]).round().clamp(-127, 127).to(torch.int8)), cs.contiguous()


def table(cs, b=None): return torch.stack([cs, torch.zeros_like(cs) if b is None else b.float()], -1).contiguous()   # per output column (scale, bias), read as float4 for two columns
def fq_row(x): s = x.float().abs().amax(-1, keepdim=True).clamp(min=1e-6) / 127; return (x.float() / s).round().clamp(-127, 127) * s
def fq_static(x, s): return (x.float() / s).round().clamp(-127, 127) * s
def fq_weight(w): s = w.float().abs().amax(1, keepdim=True).clamp(min=1e-9) / 127; return (w.float() / s).round().clamp(-127, 127) * s
