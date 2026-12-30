// Stand-alone ViT forward (12 blocks, 768 hidden, 12 heads x 64, MLP 3072) + 2x2 merger, on fragment-native tiles. Pages are packed along the rows, each padded to 16 patches.
// Per block 5 kernels and no glue:   qkv GEMM [LayerNorm + bias + rope + head/K/V layout]  ->  attention (vattn.cu)  ->  proj GEMM [+ residual, row stats]
//                                    -> fc1 GEMM [LayerNorm + bias + gelu]  ->  fc2 GEMM [bias + residual, row stats]
// LayerNorm(x) @ W + b  is computed as  s_r * (x @ (W*gamma)^T) - s_r*mean_r * u + c   with u = row sums of W*gamma, c = W @ beta + b (fp32), s_r = 1/std of the row:
// the two row scalars come from partial sums the previous epilogue leaves behind, so the norm needs no pass over the data.
#include "gemm_core.h"
constexpr int NCW = 12;   // 768 columns = 12 slices of 64

// ---- LayerNorm-folded GEMMs. EPI 0: qkv (N = 144 tiles: 12 q heads, 12 k heads, 12 v heads of 4 tiles), 1: fc1 + gelu
template <int MT, int WM, int WN, int KT, int EPI>
DI void ln_body(const uint4* __restrict__ A, const uint4* __restrict__ W, const float4* __restrict__ uc, const float2* __restrict__ st, int M, int N, uint4* __restrict__ O1, uint4* __restrict__ O2, const float4* __restrict__ rt, int mb, int bn, float2* SS) {
  constexpr int NT = 4; 
  const int T = threadIdx.x, t = T & 31, w = T >> 5, wn = w % WN, wm = w / WN, g = t >> 2, j = t & 3;
  const int m0 = mb + wm * MT, n0 = (bn * WN + wn) * NT, rb0 = mb * 16; const bool on = m0 < M && n0 < N;
  for (int r = T; r < WM * MT * 16; r += WM * WN * 32) if (rb0 + r < M * 16) { const float2 v = get_stats(st, NCW, rb0 + r); const float me = v.x * (1.f / 768), s = rsqrtf(fmaxf(v.y * (1.f / 768) - me * me, 0.f) + 1e-6f); SS[r] = make_float2(s, s * me); }
  STG_(4 + EPI, 0)
  float c[MT][NT][2][4]; if (on) core<MT, NT, KT>(A + (size_t)m0 * KT * 32 + t, W + (size_t)n0 * KT * 32 + t, c);
  STG_(4 + EPI, 1)
  __syncthreads(); if (!on) return;
#pragma unroll
  for (int d = 0; d < NT; d++)
#pragma unroll
    for (int nb = 0; nb < 2; nb++) { const float4 u = uc[(n0 + d) * 8 + nb * 4 + j];   // (u, c) of columns 2j, 2j+1
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int rb = 0; rb < 2; rb++) { const float2 s = SS[(wm * MT + i) * 16 + g + 8 * rb]; float* p = &c[i][d][nb][rb * 2];
          p[0] = p[0] * s.x + (u.y - s.y * u.x); p[1] = p[1] * s.x + (u.w - s.y * u.z); if (EPI == 1) { p[0] = gelu_tanh(p[0]); p[1] = gelu_tanh(p[1]); } } }
  if constexpr (EPI == 1) {
#pragma unroll
    for (int i = 0; i < MT; i++) if (m0 + i < M)
#pragma unroll
      for (int d = 0; d < NT; d++) stg(O1 + ((size_t)(m0 + i) * N + n0 + d) * 32 + t, packt(c[i][d]));
  } else {
    const int hc = n0 >> 2, h = hc % 12, ty = hc / 12;   // 0 q, 1 k, 2 v
    if (ty < 2) {   // axial rope on pairs (x, x + 32)
#pragma unroll
      for (int i = 0; i < MT; i++) if (m0 + i < M) {
#pragma unroll
        for (int d = 0; d < 2; d++) { const float4* r = rt + (size_t)((m0 + i) * 2 + d) * 128 + t;
#pragma unroll
          for (int nb = 0; nb < 2; nb++)
#pragma unroll
            for (int rb = 0; rb < 2; rb++) { const float4 cs = r[(nb * 2 + rb) * 32]; float *a = &c[i][d][nb][rb * 2], *b = &c[i][d + 2][nb][rb * 2];
              const float a0 = a[0], a1 = a[1], b0 = b[0], b1 = b[1]; a[0] = a0 * cs.x - b0 * cs.y; b[0] = b0 * cs.x + a0 * cs.y; a[1] = a1 * cs.z - b1 * cs.w; b[1] = b1 * cs.z + a1 * cs.w; } }
#pragma unroll
        for (int d = 0; d < 4; d++) { const uint4 v = packt(c[i][d]); if (ty == 0) stg(O1 + ((size_t)(h * M + m0 + i) * 4 + d) * 32 + t, v); else stg(O2 + ((size_t)(h * M + m0 + i) * 8 + d) * 32 + t, swapyz(v)); } }
    } else {
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int d = 0; d < 4; d++) { const uint4 v = transpose_tile(packt(c[i][d]), t); if (m0 + i < M) stg(O2 + ((size_t)(h * M + m0 + i) * 8 + 4 + d) * 32 + t, v); }
    }
  }
  STG_(4 + EPI, 2)
}
template <int MT, int WM, int WN, int KT, int EPI>
__global__ void __launch_bounds__(WM * WN * 32, 8 / (WM * WN)) g_ln(const uint4* __restrict__ A, const uint4* __restrict__ W, const float4* __restrict__ uc, const float2* __restrict__ st, int M, int N, uint4* __restrict__ O1, uint4* __restrict__ O2, const float4* __restrict__ rt, int GN) {
  __shared__ float2 SS[WM * MT * 16]; ln_body<MT, WM, WN, KT, EPI>(A, W, uc, st, M, N, O1, O2, rt, blockIdx.x / GN * WM * MT, blockIdx.x % GN, SS);
}
// ---- plain GEMM + bias (merger). EPI 0: none, 1: gelu (erf)
template <int MT, int WM, int WN, int KT, int EPI>
__global__ void __launch_bounds__(WM * WN * 32, 8 / (WM * WN)) g_bias(const uint4* __restrict__ A, const uint4* __restrict__ W, const float* __restrict__ bias, uint4* __restrict__ O, int M, int N, int GN) {
  constexpr int NT = 4; const int T = threadIdx.x, t = T & 31, w = T >> 5, wn = w % WN, wm = w / WN, bn = blockIdx.x % GN, bm = blockIdx.x / GN, j = t & 3;
  const int m0 = (bm * WM + wm) * MT, n0 = (bn * WN + wn) * NT; if (m0 >= M || n0 >= N) return;
  float c[MT][NT][2][4]; core<MT, NT, KT>(A + (size_t)m0 * KT * 32 + t, W + (size_t)n0 * KT * 32 + t, c);
#pragma unroll
  for (int i = 0; i < MT; i++) if (m0 + i < M)
#pragma unroll
    for (int d = 0; d < NT; d++) {
#pragma unroll
      for (int nb = 0; nb < 2; nb++) { const float2 b = *(const float2*)(bias + (n0 + d) * 16 + nb * 8 + 2 * j);
#pragma unroll
        for (int k = 0; k < 4; k++) { float v = c[i][d][nb][k] + (k & 1 ? b.y : b.x); if (EPI == 1) v = 0.5f * v * (1.f + erff(v * 0.70710678f)); c[i][d][nb][k] = v; } }
      stg(O + ((size_t)(m0 + i) * N + n0 + d) * 32 + t, packt(c[i][d])); }
}
// ---- merger input: LayerNorm of the last hidden state, 4 consecutive patches become one row of 3072. One block = 16 merged rows = 64 patches (4 row tiles)
__global__ void __launch_bounds__(256) k_mpre(const uint32_t* __restrict__ X, const float2* __restrict__ st, const float2* __restrict__ gb, uint4* __restrict__ O, int M) {
  __shared__ float2 SS[64]; const int T = threadIdx.x, t = T & 31, g = t >> 2, j = t & 3, b = blockIdx.x;
  if (T < 64 && b * 64 + T < M * 16) { const float2 v = get_stats(st, NCW, b * 64 + T); const float me = v.x * (1.f / 768), s = rsqrtf(fmaxf(v.y * (1.f / 768) - me * me, 0.f) + 1e-6f); SS[T] = make_float2(s, s * me); }
  __syncthreads();
  for (int ct = T >> 5; ct < 192; ct += 8) { const int q = ct / 48, dt = ct % 48; uint32_t v[4];
#pragma unroll
    for (int e = 0; e < 4; e++) { const int p = (g + 8 * (e & 1)) * 4 + q, row = b * 64 + p; uint32_t x = 0;   // word e of an A tile: rows g + 8*(e&1), cols 2j + 8*(e>>1)
      if (row < M * 16) { x = X[((size_t)((row >> 4) * 48 + dt) * 32 + (row & 7) * 4 + j) * 4 + (e >> 1) * 2 + ((row >> 3) & 1)]; const int d = dt * 16 + 2 * j + 8 * (e >> 1); const float2 s = SS[p], g0 = gb[d], g1 = gb[d + 1];
        x = pack((lo(x) * s.x - s.y) * g0.x + g0.y, (hi(x) * s.x - s.y) * g1.x + g1.y); }
      v[e] = x; }
    stg(O + ((size_t)b * 192 + ct) * 32 + t, make_uint4(v[0], v[1], v[2], v[3])); }
}
// ---- pixels: HF pixel_values [rows][1536] fp32 -> bf16 A tiles [row tile][96][32] (rows of a page are padded to 16 with zeros; row map: tile row -> source row or -1)
__global__ void __launch_bounds__(256) k_pix(const float* __restrict__ P, const int* __restrict__ map, uint4* __restrict__ O) {
  const int T = threadIdx.x, t = T & 31, g = t >> 2, j = t & 3, m = blockIdx.x, r0 = map[m * 16 + g], r1 = map[m * 16 + g + 8];
  for (int ct = T >> 5; ct < 96; ct += 8) { const int c = ct * 16 + 2 * j; float2 a = {0, 0}, b = {0, 0}, d = {0, 0}, e = {0, 0};
    if (r0 >= 0) { a = *(const float2*)(P + (size_t)r0 * 1536 + c); d = *(const float2*)(P + (size_t)r0 * 1536 + c + 8); } if (r1 >= 0) { b = *(const float2*)(P + (size_t)r1 * 1536 + c); e = *(const float2*)(P + (size_t)r1 * 1536 + c + 8); }
    stg(O + ((size_t)m * 96 + ct) * 32 + t, make_uint4(pack(a.x, a.y), pack(b.x, b.y), pack(d.x, d.y), pack(e.x, e.y))); }
}

// ---- the same from uint8 patches [rows][3][16][16] (one frame; HF repeats the still image for both temporal frames). tab[256]: HF's normalised pixel values in bf16, so the result is bit-identical
__global__ void __launch_bounds__(256) k_pix8(const uint8_t* __restrict__ P, const int* __restrict__ map, const __nv_bfloat16* __restrict__ tab, uint4* __restrict__ O) {
  const int T = threadIdx.x, t = T & 31, g = t >> 2, j = t & 3, m = blockIdx.x, r[2] = {map[m * 16 + g], map[m * 16 + g + 8]};
  for (int ct = T >> 5; ct < 96; ct += 8) { uint32_t v[4];
#pragma unroll
    for (int e = 0; e < 4; e++) { const int a = r[e & 1], c = ct * 16 + 2 * j + 8 * (e >> 1); __nv_bfloat162 x; x.x = x.y = tab[0]; uint32_t y = 0;
      if (a >= 0) { const uint8_t* q = P + (size_t)a * 768 + (c >> 9) * 256 + (c & 255); x.x = tab[q[0]]; x.y = tab[q[1]]; y = *(uint32_t*)&x; } v[e] = y; }
    stg(O + ((size_t)m * 96 + ct) * 32 + t, make_uint4(v[0], v[1], v[2], v[3])); }
}

// ---- position tables of an explicit patch list: PP [grid patch][384 words] bf16 pos-embedding, RP [grid patch][32] (cos, sin); map[row] = grid patch index or -1. One block = one row tile
__global__ void __launch_bounds__(256) k_gather(const uint32_t* __restrict__ PP, const float4* __restrict__ RP, const int* __restrict__ map, uint4* __restrict__ PO, float4* __restrict__ RO) {
  const int T = threadIdx.x, t = T & 31, g = t >> 2, j = t & 3, m = blockIdx.x, r[2] = {map[m * 16 + g], map[m * 16 + g + 8]};
  for (int ct = T >> 5; ct < 48; ct += 8) { uint32_t v[4];
#pragma unroll
    for (int e = 0; e < 4; e++) { const int a = r[e & 1]; v[e] = a < 0 ? 0u : PP[(size_t)a * 384 + ct * 8 + (e >> 1) * 4 + j]; }
    stg(PO + ((size_t)m * 48 + ct) * 32 + t, make_uint4(v[0], v[1], v[2], v[3])); }
  const int d = T >> 7, nb = (T >> 6) & 1, a = r[(T >> 5) & 1]; const float4 z = {1.f, 0.f, 1.f, 0.f}; RO[(size_t)m * 256 + T] = a < 0 ? z : RP[(size_t)a * 16 + d * 8 + nb * 4 + j];   // rows g + 8*rb, dims 16d + 8nb + 2j, +1
}
extern "C" int vit_gather(const void* PP, const void* RP, const void* map, void* PO, void* RO, int M, cudaStream_t s) { k_gather<<<M, 256, 0, s>>>((const uint32_t*)PP, (const float4*)RP, (const int*)map, (uint4*)PO, (float4*)RO); return cudaGetLastError(); }

struct VitArgs {   // all device pointers; filled by vit.py
  const float* pix; const int* map; const uint4* pos; uint4 *ptile, *x, *q, *kv, *o, *f, *mi, *mf, *out; float2* st; const float4* rope; const int4* jobs; const float* offs; int* bad;
  const uint4 *w_patch, *w_m1, *w_m2; const float *b_patch, *b_m1, *b_m2; const float2* gb_m;
  const uint4 *w_qkv[12], *w_proj[12], *w_fc1[12], *w_fc2[12]; const float4 *uc_qkv[12], *uc_fc1[12]; const float *b_proj[12], *b_fc2[12]; int M, njobs, first, last, shape, pad_; const float4* bias; const uint8_t* pix8; const __nv_bfloat16* tab;   // pix8 != null: uint8 pixels instead of pix
    // shape 0: one 4x2-warp block per SM, 1: two 2x2-warp blocks per SM; bias: log2 weight per key, -1e30 for padding rows
};
extern "C" int vit_args_size() { return sizeof(VitArgs); }
typedef int (*AttnFn)(int, const void*, const void*, const void*, void*, const void*, int, int, int, int, float, void*, cudaStream_t);
template <int WM, int WN> static int vit_body(const VitArgs* a, int avar, AttnFn attn, cudaStream_t s) {
  constexpr int MT = 4, NT = 4; const int M = a->M, GM = (M + WM * MT - 1) / (WM * MT); auto gn = [](int N) { return (N + WN * NT - 1) / (WN * NT); }; constexpr int TH = WM * WN * 32; auto GB = [&](int N, int MR = 4) { return (M - 0 + WM * MR - 1) / (WM * MR) * gn(N); };   // blocks of a fused GEMM with N column tiles
 
  if (a->first == 0) {
    if (a->pix8) k_pix8<<<M, 256, 0, s>>>(a->pix8, a->map, a->tab, a->ptile); else k_pix<<<M, 256, 0, s>>>(a->pix, a->map, a->ptile);
    g_res<MT, WM, WN, 96, NCW, true><<<GB(48), TH, 0, s>>>(a->ptile, a->w_patch, a->b_patch, a->pos, a->x, a->st, M, 48, gn(48), 0);
  }
  for (int l = a->first; l < a->last; l++) {
    g_ln<MT, WM, WN, 48, 0><<<GB(144), TH, 0, s>>>(a->x, a->w_qkv[l], a->uc_qkv[l], a->st, M, 144, a->q, a->kv, a->rope, gn(144));
    attn(avar, a->q, a->kv, a->bias, a->o, a->jobs, a->njobs, M, M, 12, a->pad_ ? 0.f : 0.125f, a->bad, s);   // pad_: the queries carry the factor of the scores
    g_res<MT, WM, WN, 48, NCW, true><<<GB(48), TH, 0, s>>>(a->o, a->w_proj[l], a->b_proj[l], a->x, a->x, a->st, M, 48, gn(48), 0);
    g_ln<MT, WM, WN, 48, 1><<<GB(192), TH, 0, s>>>(a->x, a->w_fc1[l], a->uc_fc1[l], a->st, M, 192, a->f, nullptr, nullptr, gn(192));
    if (tall(M, WM, gn(48)) == 5) g_res<5, WM, WN, 192, NCW, true><<<GB(48, 5), TH, 0, s>>>(a->f, a->w_fc2[l], a->b_fc2[l], a->x, a->x, a->st, M, 48, gn(48), 0);
    else g_res<4, WM, WN, 192, NCW, true><<<GB(48), TH, 0, s>>>(a->f, a->w_fc2[l], a->b_fc2[l], a->x, a->x, a->st, M, 48, gn(48), 0);
  }
  if (a->last == 12) { const int Mm = (M + 3) / 4, G = (Mm + WM * MT - 1) / (WM * MT);
    k_mpre<<<Mm, 256, 0, s>>>((const uint32_t*)a->x, a->st, a->gb_m, a->mi, M);
    g_bias<MT, WM, WN, 192, 1><<<G * gn(192), TH, 0, s>>>(a->mi, a->w_m1, a->b_m1, a->mf, Mm, 192, gn(192));
    g_bias<MT, WM, WN, 192, 0><<<G * gn(64), TH, 0, s>>>(a->mf, a->w_m2, a->b_m2, a->out, Mm, 64, gn(64));
  }
  return cudaGetLastError();
}
extern "C" int vit_run(const VitArgs* a, int avar, AttnFn attn, cudaStream_t s) { return vit_body<2, 2>(a, avar, attn, s); }
