// Main loop of the register-only GEMM shared by the ViT and LM kernels, plus the element helpers used by the fused epilogues.
#pragma once
#include "common.h"
// c[i][j][nb][4]: accumulators of tile (row tile i, column tile j); nb = column half (0..7 / 8..15); 4 = (g;2j) (g;2j+1) (g+8;2j) (g+8;2j+1)
#ifdef GPROF   // cycle stamps of the fused GEMMs: [kernel id][block 216 .. 431][warp][0: entry, 1: end of the k loop, 2: end of the epilogue]
__device__ uint32_t g_profg[8][216][8][3];
extern "C" void gemm_prof(uint32_t* o) { cudaMemcpyFromSymbol(o, g_profg, sizeof(g_profg)); }
#define STG_(id, i) { const int bq_ = (int)blockIdx.x - 216; if (bq_ >= 0 && bq_ < 216 && (threadIdx.x & 31) == 0) { uint32_t c_; asm volatile("mov.u32 %0, %%clock;" : "=r"(c_)); g_profg[id][bq_][threadIdx.x >> 5][i] = c_; } }
#else
#define STG_(id, i)
#endif
#define RID (KT == 48 ? 0 : KT == 192 ? 1 : KT == 128 ? 2 : KT == 224 ? 3 : 7)
// Row tiles per warp (4 or 5) of the products with a long K and few columns: they have so few blocks that filling whole rounds of the 216 block slots decides. Height x rounds predicts the better one
// (4 pages: down 2.34 -> 2.18 ms, out 1.47 -> 1.39; a single page: height 5 would be 15 % slower).
static inline int tall(int rows, int WM, int GN) { auto cost = [&](int h) { const int blocks = (rows + WM * h - 1) / (WM * h) * GN; return (blocks + 215) / 216 * h; }; return cost(5) < cost(4) ? 5 : 4; }
DI void stgw(uint4* tile, int t, const uint4& v) { uint32_t* p = (uint32_t*)tile + t; p[0] = v.x; p[32] = v.y; p[64] = v.z; p[96] = v.w; }   // tile in word-major order (word m of lane t at [m][t]), the order ldmatrix can read
DI void pfl2(const char* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
template <int MT, int NT, int KT> DI void core(const uint4* a, const uint4* b, float (&c)[MT][NT][2][4]) {
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int k = 0; k < 8; k++) c[i][j][k >> 2][k & 3] = 0.f;
  uint4 x[2][MT], y[2][NT];
#define CLOAD(q, o) { _Pragma("unroll") for (int i = 0; i < MT; i++) x[q][i] = ldg(a + (i * KT + (o)) * 32); _Pragma("unroll") for (int j = 0; j < NT; j++) y[q][j] = ldg(b + (j * KT + (o)) * 32); }
#define CMUL(q) { _Pragma("unroll") for (int j = 0; j < NT; j++) _Pragma("unroll") for (int i = 0; i < MT; i++) { hmma(c[i][j][0], x[q][i], y[q][j].x, y[q][j].y); hmma(c[i][j][1], x[q][i], y[q][j].z, y[q][j].w); } }
  CLOAD(0, 0)
  for (int k = 0; k < KT; k += 2) { CLOAD(1, 1) CMUL(0) a += 64; b += 64; CLOAD(0, 0) CMUL(1) }
}
DI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DI float tanh_a(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DI float fma_(float a, float b, float c) { float y; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(a), "f"(b), "f"(c)); return y; }   // explicit: fast-math otherwise re-associates these into more instructions
#ifndef ACT1
#define ACT1 1   // 1: SiLU and GELU through one tanh.approx (documented max relative error 2^-11), 0: ex2 + rcp. Same distance to fp32 on 4 pages (mean 7.7e-2 against 8.2e-2 of the final hidden state), 0.25 ms per page faster
#endif
DI float gelu_tanh(float x) {   // 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) = x * sigmoid(2 u)
  const float x2 = x * x;
  if constexpr (ACT1) { const float h = 0.5f * x, t = tanh_a(x * fma_(x2, 0.035677408f, 0.79788456f)); return fma_(h, t, h); }
  return x * rcp(1.f + ex2(x * fma_(x2, -0.10294325f, -2.3022082f)));
}
DI float silu(float x) { if constexpr (ACT1) { const float h = 0.5f * x; return fma_(h, tanh_a(h), h); } return x * rcp(1.f + ex2(-1.4426950408889634f * x)); }
DI uint4 packt(const float (&c)[2][4]) { return make_uint4(pack(c[0][0], c[0][1]), pack(c[0][2], c[0][3]), pack(c[1][0], c[1][1]), pack(c[1][2], c[1][3])); }   // A tile
DI uint4 swapyz(const uint4& v) { return make_uint4(v.x, v.z, v.y, v.w); }                                                                                         // A tile <-> B tile
// transpose one 16x16 bf16 tile inside the warp: in = A tile (rows on g), out = B tile of the transposed matrix. 8 shuffles.
DI uint4 transpose_tile(const uint4& v, int t) {
  const int l0 = ((t & 3) * 2) * 4 + (t >> 3), l1 = l0 + 4; const uint32_t sel = (t >> 2) & 1 ? 0x7632u : 0x5410u; const uint32_t m = 0xffffffffu;
#define TW(f) __byte_perm(__shfl_sync(m, v.f, l0), __shfl_sync(m, v.f, l1), sel)
  return make_uint4(TW(x), TW(y), TW(z), TW(w));
#undef TW
}
// Row statistics. Producers store partial (sum, sum of squares) per 64-column slice: ST [row tile][NCW][16] float2.
template <int MT> DI void put_stats(float2* st, int ncw, int m0, int M, int cw, const float (&s)[MT][2][2], int t) {   // s[i][rb] = this thread's (sum, sumsq) of row g + 8*rb
  const int g = t >> 2, j = t & 3;
#pragma unroll
  for (int i = 0; i < MT; i++) { float v[4] = {s[i][0][0], s[i][0][1], s[i][1][0], s[i][1][1]};
#pragma unroll
    for (int q = 0; q < 4; q++) { v[q] += shx(v[q], 1); v[q] += shx(v[q], 2); }
    if (j < 2 && m0 + i < M) st[((m0 + i) * ncw + cw) * 16 + g + 8 * j] = make_float2(v[2 * j], v[2 * j + 1]); }
}
DI float2 get_stats(const float2* st, int ncw, int row) { float a = 0, b = 0; st += ((row >> 4) * ncw) * 16 + (row & 15);
  for (int c = 0; c < ncw; c++) { const float2 v = st[c * 16]; a += v.x; b += v.y; } return make_float2(a, b); }
// ---- [bias +] residual GEMMs (ViT proj, fc2, patch embedding; LM out_proj, down_proj). R = tiles added to the output (residual input or position embedding), X = destination, st = partial row stats of X
template <int MT, int WM, int WN, int KT, int NCW, bool BIAS>
DI void res_body(const uint4* __restrict__ A, const uint4* __restrict__ W, const float* __restrict__ bias, const uint4* R, uint4* X, float2* __restrict__ st, int M, int N, int mb, int bn) {   // block: row tiles mb .. mb + WM MT - 1, column tiles bn WN NT ..
  constexpr int NT = 4; const int T = threadIdx.x, t = T & 31, w = T >> 5, wn = w % WN, wm = w / WN, j = t & 3;
  const int m0 = mb + wm * MT, n0 = (bn * WN + wn) * NT; if (m0 >= M || n0 >= N) return;
  STG_(RID, 0)
  float c[MT][NT][2][4], s[MT][2][2]; core<MT, NT, KT>(A + (size_t)m0 * KT * 32 + t, W + (size_t)n0 * KT * 32 + t, c);
  STG_(RID, 1)
#pragma unroll
  for (int i = 0; i < MT; i++) { s[i][0][0] = s[i][0][1] = s[i][1][0] = s[i][1][1] = 0.f; if (m0 + i < M) {
#pragma unroll
    for (int d = 0; d < NT; d++) { const size_t o = ((size_t)(m0 + i) * N + n0 + d) * 32 + t; const uint4 r = ldg(R + o); float2 b0 = {0, 0}, b1 = {0, 0}; if (BIAS) { b0 = *(const float2*)(bias + (n0 + d) * 16 + 2 * j); b1 = *(const float2*)(bias + (n0 + d) * 16 + 8 + 2 * j); }
      float(*p)[4] = c[i][d]; p[0][0] += b0.x + lo(r.x); p[0][1] += b0.y + hi(r.x); p[0][2] += b0.x + lo(r.y); p[0][3] += b0.y + hi(r.y); p[1][0] += b1.x + lo(r.z); p[1][1] += b1.y + hi(r.z); p[1][2] += b1.x + lo(r.w); p[1][3] += b1.y + hi(r.w);
      stg(X + o, packt(c[i][d]));
#pragma unroll
      for (int nb = 0; nb < 2; nb++)   // row statistics from the fp32 values (the bf16 rounding of x changes mean and rms only in the 5th digit)
#pragma unroll
        for (int k = 0; k < 4; k++) { const float a = p[nb][k]; s[i][k >> 1][0] += a; s[i][k >> 1][1] += a * a; } } } }
  put_stats<MT>(st, NCW, m0, M, n0 >> 2, s, t); STG_(RID, 2)
}
template <int MT, int WM, int WN, int KT, int NCW, bool BIAS>
__global__ void __launch_bounds__(WM * WN * 32, 8 / (WM * WN)) g_res(const uint4* __restrict__ A, const uint4* __restrict__ W, const float* __restrict__ bias, const uint4* R, uint4* X, float2* __restrict__ st, int M, int N, int GN, int mo, const int2* map = nullptr) {   // rows [mo, M), or scattered blocks: map [block row] = {first row tile, end}
  int mb = mo + blockIdx.x / GN * WM * MT; if (map) { const int2 q = map[blockIdx.x / GN]; mb = q.x; M = q.y; }
  res_body<MT, WM, WN, KT, NCW, BIAS>(A, W, bias, R, X, st, M, N, mb, blockIdx.x % GN);
}
