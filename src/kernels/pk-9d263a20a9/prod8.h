// int8 products with the fused epilogues of the bf16 kernels. The including file defines NCW (64-column slices per row of the statistics table: 12 vision, 16 text). Inputs that follow a norm get a scale per row
// (k_nq: norm + quantise in one pass over the hidden state), the other inputs a fixed scale that the kernel in front of them applies.
#pragma once
#include "core8.h"
#ifdef DBGHOOK   // test builds only: a call between the kernels, so that a test can read the rows back
static void (*dbg_)(int) = nullptr; extern "C" void set_dbg(void (*f)(int)) { dbg_ = f; }
#define DBG_(l, k) do { if (dbg_) dbg_((l) * 16 + (k)); } while (0)
#else
#define DBG_(l, k)
#endif
// x -> int8( norm(x) * 127 / max ), row scale RS = max / 127. LN: layer norm (768 columns), otherwise RMS norm. GB [columns] = (weight, bias) of the norm (null: 1, 0): what is quantised is exactly the input of the product. Block = 2 row tiles, a warp = one row tile, a quarter of the columns
template <int NC, bool LN> __global__ void __launch_bounds__(256) k_nq(const uint4* __restrict__ X, const float2* __restrict__ st, const float2* __restrict__ GB, uint4* __restrict__ O, float2* __restrict__ RS, int M, int rev = 0) {   // rev: last rows first, because those the previous kernel wrote last are still in L2
  __shared__ float2 S[32]; __shared__ float MX[32][4]; const int T = threadIdx.x, t = T & 31, w = T >> 5, g = t >> 2, j = t & 3, bx = rev ? (M + 1) / 2 - 1 - (int)blockIdx.x : (int)blockIdx.x, rt = bx * 2 + (w >> 2), q0 = (w & 3) * (NC / 4); constexpr int W4 = NC / 4;
  if (T < 32 && bx * 32 + T < M * 16) { const float2 v = get_stats(st, NCW, bx * 32 + T); const float me = LN ? v.x * (1.f / (NC * 16)) : 0.f, s = rsqrtf(fmaxf(v.y * (1.f / (NC * 16)) - me * me, 0.f) + 1e-6f); S[T] = make_float2(s, -s * me); }
  __syncthreads(); if (rt >= M) { __syncthreads(); return; }
  const int r0 = (w >> 2) * 16 + g; const float2 s0 = S[r0], s1 = S[r0 + 8]; float v[W4][2][4], m0 = 0.f, m1 = 0.f;
#pragma unroll
  for (int d = 0; d < W4; d++) { const uint4 x = ldg(X + ((size_t)rt * NC + q0 + d) * 32 + t); const uint32_t y[2][2] = {{x.x, x.y}, {x.z, x.w}};
#pragma unroll
    for (int b = 0; b < 2; b++) { const float4 u = GB ? *(const float4*)(GB + (q0 + d) * 16 + b * 8 + 2 * j) : make_float4(1.f, 0.f, 1.f, 0.f);   // (weight, bias) of columns 2j, 2j+1
      v[d][b][0] = fma_(fma_(lo(y[b][0]), s0.x, s0.y), u.x, u.y); v[d][b][1] = fma_(fma_(hi(y[b][0]), s0.x, s0.y), u.z, u.w); v[d][b][2] = fma_(fma_(lo(y[b][1]), s1.x, s1.y), u.x, u.y); v[d][b][3] = fma_(fma_(hi(y[b][1]), s1.x, s1.y), u.z, u.w); }
#pragma unroll
    for (int b = 0; b < 2; b++) { m0 = fmaxf(m0, fmaxf(fabsf(v[d][b][0]), fabsf(v[d][b][1]))); m1 = fmaxf(m1, fmaxf(fabsf(v[d][b][2]), fabsf(v[d][b][3]))); } }
#pragma unroll
  for (int o = 1; o < 4; o <<= 1) { m0 = fmaxf(m0, shx(m0, o)); m1 = fmaxf(m1, shx(m1, o)); }
  if (j == 0) { MX[r0][w & 3] = m0; MX[r0 + 8][w & 3] = m1; }
  __syncthreads();
  const float *a = MX[r0], *b = MX[r0 + 8]; m0 = fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])) + 1e-12f; m1 = fmaxf(fmaxf(b[0], b[1]), fmaxf(b[2], b[3])) + 1e-12f; const float f0 = 127.f / m0, f1 = 127.f / m1;
  if ((w & 3) == 0 && j == 0) RS[(size_t)rt * 8 + g] = make_float2(m0 * (1.f / 127), m1 * (1.f / 127));
#pragma unroll
  for (int d = 0; d < W4; d++)
#pragma unroll
    for (int e = 0; e < 8; e++) v[d][e >> 2][e & 3] *= e & 2 ? f1 : f0;
#pragma unroll
  for (int d = 0; d < W4 / 2; d++) stg(O + ((size_t)rt * (NC / 2) + (q0 >> 1) + d) * 32 + t, pack8(v[2 * d], v[2 * d + 1]));
}
// proj, fc2: x += sum * cs + bias; cs, bias per output column as float4 (cs, b, cs, b). Row statistics as in the exact line
template <int MT, int WM, int WN, int KT>
__global__ void __launch_bounds__(WM * WN * 32, 8 / (WM * WN)) g_res8(const uint4* __restrict__ A, const uint4* __restrict__ W, const float4* __restrict__ uc, uint4* __restrict__ X, float2* __restrict__ st, int M, int N, int GN) {
  constexpr int NT = 4; const int T = threadIdx.x, t = T & 31, w = T >> 5, wn = w % WN, wm = w / WN, j = t & 3, m0 = (blockIdx.x / GN * WM + wm) * MT, n0 = (blockIdx.x % GN * WN + wn) * NT; if (m0 >= M || n0 >= N) return; STG_(KT == 24 ? 0 : 1, 0)
  int ci[MT][NT][2][4]; float s[MT][2][2]; core8<MT, NT, KT>(A + (size_t)m0 * KT * 32 + t, W + (size_t)n0 * KT * 32 + t, ci); STG_(KT == 24 ? 0 : 1, 1)
#pragma unroll
  for (int i = 0; i < MT; i++) { s[i][0][0] = s[i][0][1] = s[i][1][0] = s[i][1][1] = 0.f; if (m0 + i < M) {
#pragma unroll
    for (int d = 0; d < NT; d++) { const size_t o = ((size_t)(m0 + i) * N + n0 + d) * 32 + t; const uint4 r = ldg(X + o); const float4 u = uc[(n0 + d) * 8 + j], v = uc[(n0 + d) * 8 + 4 + j]; const int(*q)[4] = ci[i][d]; float p[2][4];
      p[0][0] = fma_((float)q[0][0], u.x, u.y + lo(r.x)); p[0][1] = fma_((float)q[0][1], u.z, u.w + hi(r.x)); p[0][2] = fma_((float)q[0][2], u.x, u.y + lo(r.y)); p[0][3] = fma_((float)q[0][3], u.z, u.w + hi(r.y));
      p[1][0] = fma_((float)q[1][0], v.x, v.y + lo(r.z)); p[1][1] = fma_((float)q[1][1], v.z, v.w + hi(r.z)); p[1][2] = fma_((float)q[1][2], v.x, v.y + lo(r.w)); p[1][3] = fma_((float)q[1][3], v.z, v.w + hi(r.w));
      stg(X + o, packt(p));
#pragma unroll
      for (int e = 0; e < 8; e++) { const float a = p[e >> 2][e & 3]; s[i][(e & 3) >> 1][0] += a; s[i][(e & 3) >> 1][1] += a * a; } } } }
  put_stats<MT>(st, NCW, m0, M, n0 >> 2, s, t); STG_(KT == 24 ? 0 : 1, 2)
}
// the same for an input with a scale per row (k_dq): x += sum * RS[row] * cs + b; cs per output column, b [N * 16] or null
template <int MT, int WM, int WN, int KT>
__global__ void __launch_bounds__(WM * WN * 32, 8 / (WM * WN)) g_res8d(const uint4* __restrict__ A, const uint4* __restrict__ W, const float* __restrict__ cs, const float2* __restrict__ RS, uint4* __restrict__ X, float2* __restrict__ st, int M, int N, int GN, const float* __restrict__ b = nullptr) {
  constexpr int NT = 4; const int T = threadIdx.x, t = T & 31, w = T >> 5, wn = w % WN, wm = w / WN, g = t >> 2, j = t & 3, m0 = (blockIdx.x / GN * WM + wm) * MT, n0 = (blockIdx.x % GN * WN + wn) * NT; if (m0 >= M || n0 >= N) return;
  int ci[MT][NT][2][4]; float s[MT][2][2]; core8<MT, NT, KT>(A + (size_t)m0 * KT * 32 + t, W + (size_t)n0 * KT * 32 + t, ci); float2 c[NT][2], e[NT][2];
#pragma unroll
  for (int d = 0; d < NT; d++)
#pragma unroll
    for (int nb = 0; nb < 2; nb++) { const int o = (n0 + d) * 16 + nb * 8 + 2 * j; c[d][nb] = *(const float2*)(cs + o); e[d][nb] = b ? *(const float2*)(b + o) : make_float2(0.f, 0.f); }
#pragma unroll
  for (int i = 0; i < MT; i++) { s[i][0][0] = s[i][0][1] = s[i][1][0] = s[i][1][1] = 0.f; if (m0 + i < M) { const float2 r = RS[(size_t)(m0 + i) * 8 + g];
#pragma unroll
    for (int d = 0; d < NT; d++) { const size_t o = ((size_t)(m0 + i) * N + n0 + d) * 32 + t; const uint4 x = ldg(X + o); const uint32_t y[2][2] = {{x.x, x.y}, {x.z, x.w}}; float p[2][4];
#pragma unroll
      for (int nb = 0; nb < 2; nb++)
#pragma unroll
        for (int rb = 0; rb < 2; rb++) { const float f = rb ? r.y : r.x; p[nb][rb * 2] = fma_((float)ci[i][d][nb][rb * 2], c[d][nb].x * f, e[d][nb].x + lo(y[nb][rb])); p[nb][rb * 2 + 1] = fma_((float)ci[i][d][nb][rb * 2 + 1], c[d][nb].y * f, e[d][nb].y + hi(y[nb][rb])); }
      stg(X + o, packt(p));
#pragma unroll
      for (int k = 0; k < 8; k++) { const float a = p[k >> 2][k & 3]; s[i][(k & 3) >> 1][0] += a; s[i][(k & 3) >> 1][1] += a * a; } } } }
  put_stats<MT>(st, NCW, m0, M, n0 >> 2, s, t);
}
// bf16 tiles [row tile][NC] -> int8( x * IC * 127 / max ) + row scales, for inputs whose producer cannot know the row maximum. IC [NC * 16] = 1 / channel constant (null: 1). Block = one row tile, a warp = NC / 8 column tiles
template <int NC> __global__ void __launch_bounds__(256, 1) k_dq(const uint4* __restrict__ X, const float* __restrict__ IC, uint4* __restrict__ O, float2* __restrict__ RS, int last = -1) {   // last >= 0: row tiles last, last - 1, .. 0
  constexpr int W8 = NC / 8; __shared__ float MX[16][8]; const int T = threadIdx.x, t = T & 31, w = T >> 5, g = t >> 2, j = t & 3, q0 = w * W8; const size_t rt = last >= 0 ? last - blockIdx.x : blockIdx.x; uint4 x[W8]; float m[2] = {0.f, 0.f};
#pragma unroll
  for (int d = 0; d < W8; d++) x[d] = ldg(X + (rt * NC + q0 + d) * 32 + t);
  auto val = [&](int d, float (&v)[2][4]) { const float2 one = {1.f, 1.f}, a = IC ? *(const float2*)(IC + (q0 + d) * 16 + 2 * j) : one, b = IC ? *(const float2*)(IC + (q0 + d) * 16 + 8 + 2 * j) : one; const uint4 y = x[d];
    v[0][0] = lo(y.x) * a.x; v[0][1] = hi(y.x) * a.y; v[0][2] = lo(y.y) * a.x; v[0][3] = hi(y.y) * a.y; v[1][0] = lo(y.z) * b.x; v[1][1] = hi(y.z) * b.y; v[1][2] = lo(y.w) * b.x; v[1][3] = hi(y.w) * b.y; };
#pragma unroll
  for (int d = 0; d < W8; d++) { float v[2][4]; val(d, v);
#pragma unroll
    for (int e = 0; e < 8; e++) m[(e >> 1) & 1] = fmaxf(m[(e >> 1) & 1], fabsf(v[e >> 2][e & 3])); }
#pragma unroll
  for (int e = 0; e < 2; e++) { m[e] = fmaxf(m[e], shx(m[e], 1)); m[e] = fmaxf(m[e], shx(m[e], 2)); if (j == 0) MX[g + 8 * e][w] = m[e]; }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 2; e++) { const float* p = MX[g + 8 * e]; float a = p[0];
#pragma unroll
    for (int i = 1; i < 8; i++) a = fmaxf(a, p[i]); m[e] = a + 1e-12f; }
  if (w == 0 && j == 0) RS[rt * 8 + g] = make_float2(m[0] * (1.f / 127), m[1] * (1.f / 127)); const float f[2] = {127.f / m[0], 127.f / m[1]};
#pragma unroll
  for (int d = 0; d < W8; d += 2) { float v[2][2][4]; val(d, v[0]); val(d + 1, v[1]);
#pragma unroll
    for (int e = 0; e < 16; e++) v[e >> 3][(e >> 2) & 1][e & 3] *= f[(e >> 1) & 1];
    stg(O + (rt * (NC / 2) + (q0 + d) / 2) * 32 + t, pack8(v[0], v[1])); }
}
