// qkv product (int8, as EPI 0 of g_ln8 in ln8.h) that leaves int8 queries and keys for the int8 attention: form B of the int8 line. Definition: i8_qk.py; attention kernel: vatt8.cu, hand-scheduled build of the merged kernels.
// After the rotation, per token and head (a warp holds all 64 values):  q' = q w, sq = largest |q'| / 127, q8 = round(q' / sq);   k8 = round(k / (w sk)), clamped to +-127;   v stays bf16.
//   Q  [head][row tile][2][32] A tiles, 32 dimensions each   SQ [head][row tile][8] sq of rows g and g + 8   KV [head][row tile][2 K (B tiles) | 4 V (transposed, bf16)][32]
// The 64 dimensions stand in the order in which pack8 finds them in the lanes, the same for q and k: a scalar product needs nothing else. C [24][64]: w of the 12 query heads, then 1 / (w sk) of the 12 key heads.
#pragma once
#include "ln8.h"
__global__ void __launch_bounds__(128, 2) g_qk8(const uint4* __restrict__ A, const uint4* __restrict__ W, const float4* __restrict__ uc, const float2* __restrict__ RS, int M, uint4* __restrict__ Q, uint4* __restrict__ KV, float2* __restrict__ SQ, const float4* __restrict__ rt, const float* __restrict__ C) {   // blocks: groups of 8 row tiles x 18
  constexpr int KT = 24, GN = 18; const int T = threadIdx.x, t = T & 31, w = T >> 5, wn = w & 1, wm = w >> 1, g = t >> 2, j = t & 3, m0 = (blockIdx.x / GN * 2 + wm) * 4, n0 = (blockIdx.x % GN * 2 + wn) * 4; if (m0 >= M) return;
  int ci[4][4][2][4]; core8<4, 4, KT>(A + (size_t)m0 * KT * 32 + t, W + (size_t)n0 * KT * 32 + t, ci); float c[4][4][2][4]; float2 rs[4];
#pragma unroll
  for (int i = 0; i < 4; i++) rs[i] = RS[(size_t)min(m0 + i, M - 1) * 8 + g];
#pragma unroll
  for (int d = 0; d < 4; d++)
#pragma unroll
    for (int nb = 0; nb < 2; nb++) { const float4 u = uc[(n0 + d) * 8 + nb * 4 + j];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int rb = 0; rb < 2; rb++) { const float s = rb ? rs[i].y : rs[i].x; c[i][d][nb][rb * 2] = fma_((float)ci[i][d][nb][rb * 2], u.x * s, u.y); c[i][d][nb][rb * 2 + 1] = fma_((float)ci[i][d][nb][rb * 2 + 1], u.z * s, u.w); } }
  const int hc = n0 >> 2, h = hc % 12, ty = hc / 12; const float* cw = C + hc * 64;
#pragma unroll
  for (int i = 0; i < 4; i++) if (m0 + i < M) { const size_t o = (size_t)(h * M) + m0 + i;
    if (ty == 2) {
#pragma unroll
      for (int d = 0; d < 4; d++) stg(KV + (o * 6 + 2 + d) * 32 + t, transpose_tile(packt(c[i][d]), t)); continue; }
#pragma unroll
    for (int d = 0; d < 2; d++) { const float4* r = rt + (size_t)((m0 + i) * 2 + d) * 128 + t;
#pragma unroll
      for (int nb = 0; nb < 2; nb++)
#pragma unroll
        for (int rb = 0; rb < 2; rb++) { const float4 cs = r[(nb * 2 + rb) * 32]; float *a = &c[i][d][nb][rb * 2], *b = &c[i][d + 2][nb][rb * 2]; const float a0 = a[0], a1 = a[1], b0 = b[0], b1 = b[1];
          a[0] = a0 * cs.x - b0 * cs.y; b[0] = b0 * cs.x + a0 * cs.y; a[1] = a1 * cs.z - b1 * cs.w; b[1] = b1 * cs.z + a1 * cs.w; } }
    float f[2] = {1.f, 1.f}, mx[2] = {0.f, 0.f};
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
      for (int nb = 0; nb < 2; nb++) { const float2 u = *(const float2*)(cw + d * 16 + nb * 8 + 2 * j);
#pragma unroll
        for (int rb = 0; rb < 2; rb++) { float* p = &c[i][d][nb][rb * 2]; p[0] *= u.x; p[1] *= u.y; mx[rb] = fmaxf(mx[rb], fmaxf(fabsf(p[0]), fabsf(p[1]))); } }
    if (ty == 0) {
#pragma unroll
      for (int rb = 0; rb < 2; rb++) { float x = mx[rb]; x = fmaxf(x, shx(x, 1)); x = fmaxf(x, shx(x, 2)); x = fmaxf(x, 1e-9f); mx[rb] = x; f[rb] = 127.f * rcp(x); }
      if (j == 0) SQ[o * 8 + g] = make_float2(mx[0] * (1.f / 127), mx[1] * (1.f / 127)); }
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
      for (int nb = 0; nb < 2; nb++)
#pragma unroll
        for (int e = 0; e < 4; e++) c[i][d][nb][e] = ty == 0 ? c[i][d][nb][e] * f[e >> 1] : cl(c[i][d][nb][e]);
#pragma unroll
    for (int e = 0; e < 2; e++) { const uint4 v = pack8(c[i][2 * e], c[i][2 * e + 1]); if (ty == 0) stg(Q + (o * 2 + e) * 32 + t, v); else stg(KV + (o * 6 + e) * 32 + t, swapyz(v)); } }
}
// one launch of the attention kernel per `piece` jobs (0: all at once)
typedef int (*Att8Fn)(int, int, const void*, const void*, const void*, const void*, const void*, void*, const void*, int, int, int, int, void*, cudaStream_t);   // vatt8_run
static int att8_(Att8Fn f, int piece, const void* Q, const void* SQ, const void* KV, const void* SH, const void* bias, void* O, const int4* jobs, int nj, int M, void* bad, cudaStream_t s) { if (!f) return -5; if (piece <= 0) piece = nj;
  for (int a = 0; a < nj; a += piece) { const int r = f(0, 1, Q, SQ, KV, SH, bias, O, jobs + a, nj - a < piece ? nj - a : piece, M, M, 12, bad, s); if (r) return r; } return 0; }
