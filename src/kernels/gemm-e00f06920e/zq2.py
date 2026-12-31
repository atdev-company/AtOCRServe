"""Python side of the int8 products zq5.cu / glue8.cu. int8 matrices are passed as tensors of dtype int8; inside, k is counted in byte pairs, so the layouts and the grid planner of zg2.py apply with K / 2."""
import torch, zg2 as Z
from zgbuild import lib, P, S
L, G = lib('zq5'), lib('glue8'); i16 = torch.int16


def arrange8(w, swiglu=False):            # w int8 [N, K], K multiple of 64 -> fragment strips
    return Z.arrange(w.contiguous().view(i16), swiglu)


def scales(cs, swiglu=False):             # one factor per output column, in the fragment order of arrange8, plus spare room for the last copy
    cs = cs.float(); cs = torch.nn.functional.pad(cs, (0, -cs.numel() % 8))
    if swiglu: h = cs.numel() // 2; cs = torch.stack([cs[:h].view(-1, 8), cs[h:].view(-1, 8)], 1).reshape(-1)
    return torch.nn.functional.pad(cs, (0, 80)).contiguous()


def strips8(a): return Z.strips(a.contiguous().view(i16)).view(torch.int8)      # row-major int8 [M, K] -> strips
def unstrips8(o): return Z.unstrips(o.view(i16)).view(torch.int8)


def plans(M, K, N, epi=0): return Z.plans(M, K // 2, N, epi)


def wide(M, N):                           # grids for plain products with column tiles of up to 20 fragments (160 columns, gemm8(.., fm=20)) instead of 18: fewer tiles per SM, so the activations are read less often from L2
    R, F, r = -(-M // 256), (N + 7) // 8, []
    for mg in range(1, min(R, 27) + 1):
        ng = min(108 // mg, F // 4); mt = -(-R // mg); nf = -(-F // ng); nt = -(-nf // 20); r.append((mt * (nf * 32 + nt * 60), (mg, ng, 1, mt, 4)))          # tensor clocks per k step + a share for every tile end
    return [p for _, p in sorted(r)][:5]


def gemm8(a, w, cs, c, M, K, N, plan, epi=0, q8=0, rs=None, al=1, ol=0, pf=0, cx=None, rsk=0, fm=18):      # rsk: distance between the row factors of consecutive k parts (0 = one set)
    """c = float(a @ w^T) * cs * rs. a: int8 strips (al = 1) or row-major int8 [M, K]; w, cs from arrange8 / scales; rs: float per row, allocated up to a multiple of 256, or None.
    epi 0: c bf16 [M, N] (ol = 1: strips). epi 1: SwiGLU, c bf16 [M, N / 2] or with q8 = 1 int8 strips. epi 2: fp16 slices [kg, M, N] of a K split."""
    mg, ng, kg, mt, wf = plan[:5]; nfm = 10 if epi == 1 or fm == 20 else 9; assert fm == 18 or fm == 20 and epi == 0 and kg == 1 and wf == 4; cx = cx or Z.ctx(); F, fs = (N + 7) // 8, 2 if epi == 1 else 1; nt = -(-(-(-(F // fs) // ng) * fs) // fm)
    if kg > 1 and epi != 2: assert mg * ng * kg * mt * nt * 8 * wf * nfm * 128 <= cx.part.numel(), ('K-split scratch too small', plan)
    ldc = N // 2 if epi == 1 else N if epi == 2 else c.shape[-1]
    r = L.zq5_run(P(a), P(w), P(cs), P(rs), P(c), P(cx.part), P(cx.cnt), M, K // 2, F, K // 2, ldc, mg, ng, kg, mt, fm, wf, nfm, 1, epi, q8, al, ol, pf, rsk, S()); assert r == 0, (r, plan, epi, q8)


def norm8(h, o, kg, w, n, rs=None): G.resn8_(P(h), P(o), P(w), P(n), P(rs), h.shape[0], kg, int(rs is not None), S())
def quant8(a, w, n, rs=None, ng=1, rsk=0): r = G.quant_(P(a), P(w), P(n), P(rs), a.shape[0], a.shape[1], int(rs is not None), ng, rsk, S()); assert r == 0, ng
def cuts(K, ng): return [(p * (K // 64) // ng) * 64 for p in range(ng + 1)]            # column borders of the k parts
