#pragma once
#include "prod8.h"
// int8 products of a ViT layer behind a norm (input: k_nq): y = sum * RS[row] * uc.x + uc.y.   EPI 0: qkv.   1: fc1 + gelu, int8 output with the fixed channel scales QO [N * 16] = 127 / range.   2: fc1 + gelu, bf16 output
template <int MT, int WM, int WN, int KT, int EPI>
__global__ void __launch_bounds__(WM * WN * 32, 8 / (WM * WN)) g_ln8(const uint4* __restrict__ A, const uint4* __restrict__ W, const float4* __restrict__ uc, const float2* __restrict__ RS, int M, int N, uint4* __restrict__ O1, uint4* __restrict__ O2, const float4* __restrict__ rt, const float* __restrict__ QO, int GN, int MS) {   // MS: head stride of Q, K, V (M = rows of this launch, all pointers at its first row)
  constexpr int NT = 4; const int T = threadIdx.x, t = T & 31, w = T >> 5, wn = w % WN, wm = w / WN, g = t >> 2, j = t & 3, m0 = (blockIdx.x / GN * WM + wm) * MT, n0 = (blockIdx.x % GN * WN + wn) * NT; if (m0 >= M || n0 >= N) return; STG_(4 + EPI, 0)
  int ci[MT][NT][2][4]; core8<MT, NT, KT>(A + (size_t)m0 * KT * 32 + t, W + (size_t)n0 * KT * 32 + t, ci); STG_(4 + EPI, 1) float c[MT][NT][2][4]; float2 rs[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) rs[i] = RS[(size_t)min(m0 + i, M - 1) * 8 + g];
#pragma unroll
  for (int d = 0; d < NT; d++)
#pragma unroll
    for (int nb = 0; nb < 2; nb++) { const float4 u = uc[(n0 + d) * 8 + nb * 4 + j]; float2 qo; if (EPI == 1) qo = *(const float2*)(QO + (n0 + d) * 16 + nb * 8 + 2 * j);
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int rb = 0; rb < 2; rb++) { const float s = rb ? rs[i].y : rs[i].x; float a = fma_((float)ci[i][d][nb][rb * 2], u.x * s, u.y), b = fma_((float)ci[i][d][nb][rb * 2 + 1], u.z * s, u.w);
          if (EPI == 1) { a = cl(gelu_tanh(a) * qo.x); b = cl(gelu_tanh(b) * qo.y); } if (EPI == 2) { a = gelu_tanh(a); b = gelu_tanh(b); } c[i][d][nb][rb * 2] = a; c[i][d][nb][rb * 2 + 1] = b; } }
  if constexpr (EPI == 1) {
#pragma unroll
    for (int i = 0; i < MT; i++) if (m0 + i < M)
#pragma unroll
      for (int d = 0; d < NT; d += 2) stg(O1 + ((size_t)(m0 + i) * (N / 2) + (n0 + d) / 2) * 32 + t, pack8(c[i][d], c[i][d + 1]));
  } else if constexpr (EPI == 2) {
#pragma unroll
    for (int i = 0; i < MT; i++) if (m0 + i < M)
#pragma unroll
      for (int d = 0; d < NT; d++) stg(O1 + ((size_t)(m0 + i) * N + n0 + d) * 32 + t, packt(c[i][d]));
  } else {
    const int hc = n0 >> 2, h = hc % 12, ty = hc / 12;
#pragma unroll
    for (int i = 0; i < MT; i++) if (m0 + i < M) {
      if (ty < 2)
#pragma unroll
        for (int d = 0; d < 2; d++) { const float4* r = rt + (size_t)((m0 + i) * 2 + d) * 128 + t;
#pragma unroll
          for (int nb = 0; nb < 2; nb++)
#pragma unroll
            for (int rb = 0; rb < 2; rb++) { const float4 cs = r[(nb * 2 + rb) * 32]; float *a = &c[i][d][nb][rb * 2], *b = &c[i][d + 2][nb][rb * 2]; const float a0 = a[0], a1 = a[1], b0 = b[0], b1 = b[1];
              a[0] = a0 * cs.x - b0 * cs.y; b[0] = b0 * cs.x + a0 * cs.y; a[1] = a1 * cs.z - b1 * cs.w; b[1] = b1 * cs.z + a1 * cs.w; } }
#pragma unroll
      for (int d = 0; d < 4; d++) { const uint4 v = packt(c[i][d]); if (ty == 0) stg(O1 + ((size_t)(h * MS + m0 + i) * 4 + d) * 32 + t, v); else if (ty == 1) stg(O2 + ((size_t)(h * MS + m0 + i) * 8 + d) * 32 + t, swapyz(v)); else stg(O2 + ((size_t)(h * MS + m0 + i) * 8 + 4 + d) * 32 + t, transpose_tile(v, t)); } }
  }
  STG_(4 + EPI, 2)
}
// attention output (bf16 A tiles) -> int8 with fixed channel scales: only for tests and as long as the attention kernels do not write int8 themselves
__global__ void __launch_bounds__(256) k_q8(const uint4* __restrict__ X, const float* __restrict__ QO, uint4* __restrict__ O, int M) {
  const int T = threadIdx.x, t = T & 31, j = t & 3; const size_t rt = blockIdx.x;
#pragma unroll
  for (int e = 0; e < 3; e++) { const int q = (T >> 5) + e * 8; float v[2][2][4];
#pragma unroll
    for (int h = 0; h < 2; h++) { const uint4 x = ldg(X + (rt * 48 + 2 * q + h) * 32 + t); const float2 a = *(const float2*)(QO + (2 * q + h) * 16 + 2 * j), b = *(const float2*)(QO + (2 * q + h) * 16 + 8 + 2 * j);
      v[h][0][0] = cl(lo(x.x) * a.x); v[h][0][1] = cl(hi(x.x) * a.y); v[h][0][2] = cl(lo(x.y) * a.x); v[h][0][3] = cl(hi(x.y) * a.y); v[h][1][0] = cl(lo(x.z) * b.x); v[h][1][1] = cl(hi(x.z) * b.y); v[h][1][2] = cl(lo(x.w) * b.x); v[h][1][3] = cl(hi(x.w) * b.y); }
    stg(O + (rt * 24 + q) * 32 + t, pack8(v[0], v[1])); }
}
