#pragma once
#include "prod8.h"
// int8 twin of ../lm.cu g_rms: A int8 tiles, st = row scales [row tile][8] of k_nq, cs [N * 16] = scale per output column, KT = K / 32.
// EPI 1: SwiGLU, column tiles come as [gate gate up up] -> with fixed scales (qc [N / 2 * 16] = 1 / step of every input channel of down) 1 int8 output tile, without (null) 2 bf16 tiles. EPI 2: attention in_proj, output as in the exact line
template <int MT, int WM, int WN, int KT, int EPI>
DI void rms8_body(const uint4* __restrict__ A, const uint4* __restrict__ W, const float2* __restrict__ st, int M, int N, uint4* __restrict__ O, uint4* __restrict__ OK, uint4* __restrict__ OG, const float4* __restrict__ rt, const float* __restrict__ nw, int MS, int mb, int bn, float (*PS)[WN], const float* __restrict__ cs, const float* __restrict__ qc) {
  constexpr int NT = 4; 
  const int T = threadIdx.x, t = T & 31, w = T >> 5, wn = w % WN, wm = w / WN, g = t >> 2, j = t & 3;
  const int m0 = mb + wm * MT, n0 = (bn * WN + wn) * NT; const bool on = m0 < M && n0 < N;
  float c[MT][NT][2][4]; if (on) core8f<MT, NT, KT>(A + (size_t)m0 * KT * 32 + t, W + (size_t)n0 * KT * 32 + t, c, cs + n0 * 16 + 2 * j); if (!on && EPI != 2) return;
#pragma unroll
  for (int i = 0; i < MT; i++) { const float2 rs = st[(size_t)min(m0 + i, M - 1) * 8 + g]; const float s0 = rs.x, s1 = rs.y;
#pragma unroll
    for (int d = 0; d < NT; d++)
#pragma unroll
      for (int nb = 0; nb < 2; nb++) { float* p = c[i][d][nb]; p[0] *= s0; p[1] *= s0; p[2] *= s1; p[3] *= s1; } }
  if constexpr (EPI == 1) {
    if (qc) {
#pragma unroll
      for (int i = 0; i < MT; i++) if (m0 + i < M) {
#pragma unroll
        for (int d = 0; d < 2; d++)
#pragma unroll
          for (int nb = 0; nb < 2; nb++) { const float2 f = *(const float2*)(qc + (n0 / 2 + d) * 16 + nb * 8 + 2 * j);
#pragma unroll
            for (int k = 0; k < 4; k++) c[i][d][nb][k] = cl(silu(c[i][d][nb][k]) * c[i][d + 2][nb][k] * (k & 1 ? f.y : f.x)); }
        stg(O + ((size_t)(m0 + i) * (N / 4) + n0 / 4) * 32 + t, pack8(c[i][0], c[i][1])); }
    } else
#pragma unroll
      for (int i = 0; i < MT; i++) if (m0 + i < M)
#pragma unroll
        for (int d = 0; d < 2; d++) {
#pragma unroll
          for (int k = 0; k < 8; k++) c[i][d][k >> 2][k & 3] = silu(c[i][d][k >> 2][k & 3]) * c[i][d + 2][k >> 2][k & 3];
          stg(O + ((size_t)(m0 + i) * (N / 2) + n0 / 2 + d) * 32 + t, packt(c[i][d])); }
  } else {   // block = 16 column tiles = 256 dims: one of q head (0,2,..14), its gate (1,3,..15), k head (16, 17), v head (18, 19)
    static_assert(EPI != 2 || WN * NT == 16); const bool isq = bn < 16 && !(bn & 1), isg = bn < 16 && (bn & 1), isk = bn == 16 || bn == 17; const int h = bn < 16 ? bn >> 1 : bn & 1;
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
      for (int d = 0; d < NT; d++)
#pragma unroll
        for (int nb = 0; nb < 2; nb++) { float* p = c[i][d][nb]; const uint32_t a = pack(p[0], p[1]), b = pack(p[2], p[3]); p[0] = lo(a); p[1] = hi(a); p[2] = lo(b); p[3] = hi(b); }
    if (isq || isk) {   // RMSNorm over the 256 dims of the head: partial sums of the 4 warps meet in shared memory
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int rb = 0; rb < 2; rb++) { float a = 0;
#pragma unroll
          for (int d = 0; d < NT; d++)
#pragma unroll
            for (int nb = 0; nb < 2; nb++) a += c[i][d][nb][rb * 2] * c[i][d][nb][rb * 2] + c[i][d][nb][rb * 2 + 1] * c[i][d][nb][rb * 2 + 1];
          a += shx(a, 1); a += shx(a, 2); if (j == 0) PS[(wm * MT + i) * 16 + g + 8 * rb][wn] = a; }
    }
    __syncthreads(); if (!on) return;
    if (isq || isk) {
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int rb = 0; rb < 2; rb++) { const float* q = PS[(wm * MT + i) * 16 + g + 8 * rb]; float a = 0;
#pragma unroll
          for (int k = 0; k < WN; k++) a += q[k];
          a = rsqrtf(a * (1.f / 256) + 1e-6f);
#pragma unroll
          for (int d = 0; d < NT; d++)
#pragma unroll
            for (int nb = 0; nb < 2; nb++)
#pragma unroll
              for (int e = 0; e < 2; e++) c[i][d][nb][rb * 2 + e] *= a * nw[(isk ? 256 : 0) + (wn * NT + d) * 16 + nb * 8 + 2 * j + e]; }
      if (wn == 0) {   // partial rope: dims 0..63, pairs (x, x + 32)
#pragma unroll
        for (int i = 0; i < MT; i++) if (m0 + i < M)
#pragma unroll
          for (int d = 0; d < 2; d++) { const float4* r = rt + (size_t)((m0 + i) * 2 + d) * 128 + t;
#pragma unroll
            for (int nb = 0; nb < 2; nb++)
#pragma unroll
              for (int rb = 0; rb < 2; rb++) { const float4 cs = r[(nb * 2 + rb) * 32]; float *a = &c[i][d][nb][rb * 2], *b = &c[i][d + 2][nb][rb * 2];
                const float a0 = a[0], a1 = a[1], b0 = b[0], b1 = b[1]; a[0] = a0 * cs.x - b0 * cs.y; b[0] = b0 * cs.x + a0 * cs.y; a[1] = a1 * cs.z - b1 * cs.w; b[1] = b1 * cs.z + a1 * cs.w; } }
      }
    }
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
      for (int d = 0; d < NT; d++) { uint4 v = packt(c[i][d]); const size_t r = m0 + i; const int dd = wn * NT + d;
        if (!isq && !isg && !isk) v = transpose_tile(v, t);
        if (m0 + i < M) { if (isq) stg(O + (((size_t)(h >> 2) * MS + r) * 64 + (h & 3) * 16 + dd) * 32 + t, v); else if (isg) stg(OG + ((r * 8 + h) * 16 + dd) * 32 + t, v);
          else if (isk) stkv(OK + (((size_t)h * MS + r) * 32 + dd) * 32, t, swapyz(v)); else stkv(OK + (((size_t)h * MS + r) * 32 + 16 + dd) * 32, t, v); } }
  }
}
template <int MT, int WM, int WN, int KT, int EPI>
__global__ void __launch_bounds__(WM * WN * 32, 8 / (WM * WN)) g_rms8(const uint4* __restrict__ A, const uint4* __restrict__ W, const float2* __restrict__ st, int M, int N, uint4* __restrict__ O, uint4* __restrict__ OK, uint4* __restrict__ OG, const float4* __restrict__ rt, const float* __restrict__ nw, int GN, int csel, int MS, const float* __restrict__ cs, const float* __restrict__ qc) {
  __shared__ float PS[EPI == 2 ? WM * MT * 16 : 1][WN]; const int bq = blockIdx.x % GN, bn = csel == 2 ? bq + 16 : bq, mb = blockIdx.x / GN * WM * MT;
  rms8_body<MT, WM, WN, KT, EPI>(A, W, st, M, N, O, OK, OG, rt, nw, MS, mb, bn, PS, cs, qc);
}

