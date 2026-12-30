"""Python side of zg3.cu (or the older zg2.cu with ZGLIB=zg2): weight arrangement, work-grid planner, call. Used by the gemm-area benches."""
import ctypes, functools, math, torch
from zgbuild import lib, P, S
import os
NEW = os.environ.get('ZGLIB', 'zg5') != 'zg2'; PF = int(os.environ.get('ZGPF', '0')); L = lib(os.environ.get('ZGLIB', 'zg5'))


class Ctx:
    """Scratch of the K-split reduction (fp32 partials, arrival counters). One per CUDA stream: concurrent kernels must not share it."""
    def __init__(s, ncta=108, nfm=10, tiles=4): s.part = torch.zeros(ncta * tiles * 8 * 4 * nfm * 128, device='cuda'); s.cnt = torch.zeros(ncta * 64 * 16, device='cuda', dtype=torch.int32)


CTX = None


def ctx():
    global CTX
    if CTX is None: CTX = Ctx()
    return CTX


def arrange(w, swiglu=False):
    """w [N, K] (F.linear layout) -> fragment strips. swiglu: w = [gate rows; up rows]; fragments are interleaved gate, up, gate, up .."""
    N, K = w.shape; pad = (-N) % 8
    if pad: w = torch.cat([w, w.new_zeros(pad, K)])
    if swiglu: H = N // 2; w = torch.stack([w[:H].view(H // 8, 8, K), w[H:].view(H // 8, 8, K)], 1).reshape(N, K)
    w = w.contiguous(); o = torch.empty_like(w); L.arrange2(P(w), P(o), w.shape[0] // 8, K, S()); return o


@functools.lru_cache(None)
def plans(M, K, N, epi=0, sms=108, kmax=6):
    """Candidate work grids, best first: (clocks per SM, mg, ng, kg, mt, wf[, half]). mg x ng x kg CTAs; a CTA owns mt row tiles and F / ng column fragments.
    half = 1: half-footprint CTAs (4 warps, 128-row tiles), two per SM. Cost model: tensor time of the largest share (or L2 time when the tile is narrow) + per-tile epilogue + K-split sum + launch."""
    F = (N + 7) // 8; r = []; KB = K // 32; fs = 2 if epi == 1 else 1; FM = 18
    for half in (0, 1):
        for wf in ((3, 4) if not half else (4,)):
            bm = (32 if half else 64) * wf; P_ = sms * (2 if half else 1)
            for kg in range(1, (1 if epi == 3 else kmax) + 1):
                for mt in range(1, 80 if half else 40):
                    mg = math.ceil(M / (bm * mt))
                    if mg * kg > P_: continue
                    ng = min(P_ // (mg * kg), F // fs)
                    nq = -(-(F // fs) // ng) * fs; nt = math.ceil(nq / FM); nk = math.ceil(KB / kg); nf = nq / nt
                    if nf < 7 or KB // kg < 4: continue                                                                        # zg4: a tile needs at least 4 k-units
                    if kg > 1 and mg * ng * kg * mt * nt * wf * (1 if half else 2) > 108 * 4 * 4 * 2: continue                 # would not fit Ctx's scratch
                    hm = nk * 2 * mt * wf * nq * (.5 if half else 1.) * (2 if half else 1)                                      # mma per sub-core (two half CTAs share an SM)
                    l2 = 4096 * (1 / bm + 1 / (nf * 8)); mma = hm * 4; t = max(hm * 8 / .92, mma * l2 / 29.)                       # 32 B/clk/SM is the L2 ceiling
                    cost = t + mt * nt * 900 * (2 if half else 1) + (kg > 1) * 4000 + 2500 + half * 300
                    r.append((round(cost), mg, ng, kg, mt, wf) + ((1,) if half else ()))
            if M > 4096 and half: break
    r.sort(); return r


def gemm(a, w, c, N, plan, epi=0, sync=1, stg=5, fp16=0, cx=None, al=0, ol=0, pf=None):   # sync 2 = half-SM footprint (rows per CTA are then 128 per tile)
    """al/ol = 1: activations read / output written as 16-row strips (see zg3.cu).
    c = a @ W^T; w from arrange(). plan = (mg, ng, kg, mt, wf). epi 0 plain, 1 SwiGLU (c [M, N/2]), 2 fp16 partial slices [kg, M, N]."""
    M, K = a.shape; mg, ng, kg, mt, wf = plan[:5]; sync = 2 if plan[5:] == (1,) else sync; cx = cx or ctx(); part, cnt = cx.part, cx.cnt; nfm = 10 if epi == 1 else 9
    F, fs = (N + 7) // 8, 2 if epi == 1 else 1; nt = -(-(-(-(F // fs) // ng) * fs) // 18)
    if kg > 1 and epi != 2: assert mg * ng * kg * mt * nt * 8 * wf * nfm * 128 <= part.numel(), ('K-split scratch too small', plan)
    r = L.zgemm2(P(a), P(w), P(c), P(part), P(cnt), M, K, (N + 7) // 8, K, c.shape[-1], mg, ng, kg, mt, 18, wf, stg, nfm, fp16, sync, epi, *((al, ol, PF if pf is None else pf) if NEW else ()), S()); assert r == 0, (r, plan, epi)


def head_argmax(a, w, N, plan, key, ids, cx=None, stg=5, pf=None, al=0, publish=True):
    """greedy token of every row: argmax(bf16(a @ W^T)) without storing logits. key [M] int64 zeros (reset by the call), ids [M] int64."""
    M, K = a.shape; mg, ng, kg, mt, wf = plan[:5]; cx = cx or ctx(); part, cnt = cx.part, cx.cnt; assert kg == 1
    r = L.zgemm2(P(a), P(w), P(key), P(part), P(cnt), M, K, (N + 7) // 8, K, 0, mg, ng, kg, mt, 18, wf, stg, 9, 0, 2 if plan[5:] == (1,) else 1, 3, *((al, 0, PF if pf is None else pf) if NEW else ()), S()); assert r == 0, r
    if publish: L.ids(P(key), P(ids), key.shape[0], S())


def strips(a):
    """row-major [M, K] -> strip layout (M padded to 16)."""
    M, K = a.shape; o = torch.empty((M + 15) // 16 * 16, K, device=a.device, dtype=a.dtype); L.strip_(P(a), P(o), M, K, K, S()); return o


def unstrips(o):
    """strip layout -> row-major (tests and mixed configurations only)."""
    R, K = o.shape; r = torch.arange(16, device=o.device); cc = torch.arange(4, device=o.device); off = (r[:, None] >> 1) * 8 + ((((r[:, None] & 1) << 2) | cc) ^ ((r[:, None] >> 1) & 3))
    return o.view(R // 16, K // 32, 64, 8)[:, :, off.view(-1)].view(R // 16, K // 32, 16, 32).transpose(1, 2).reshape(R, K).contiguous()


_TAB = None


def best(M, K, N, epi=0, al=0):
    """Configuration for a shape: measured by bench/zb_gemm_table.py when available, else the planner's first grid. -> dict(plan, stg, pf, al) for gemm() / head_argmax()."""
    global _TAB
    import json
    if _TAB is None: f = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../results/ZB/gemm/table.json'); _TAB = json.load(open(f)) if os.path.exists(f) else {}
    r = _TAB.get(f'{M}|{K}|{N}|{epi}', {}).get(f'al{al}')
    if r: return dict(plan=tuple(r['plan']), stg=r['stg'], pf=r['pf'], al=al)
    return dict(plan=next(p[1:] for p in plans(M, K, N, epi) if epi != 3 or p[3] == 1), stg=5, pf=0, al=al)
