// ViT attention: the simple loop of vattn.cu (scores of all row tiles, exp of all, values of all) behind the interface of vattn5.cu. Measured faster than the hand-scheduled variants v3-v5, whose static
// schedule looked 25 % better (176 vs 221 TFLOPS on one page): the compiled schedule says nothing about the load/store pipe and about two warps that compete for one tensor core.
//   Q    [head][query tile][4][32] uint4    A tiles, head stride NBQ tiles          KV  [head][key tile][8][32]  B tiles; 0..3: K, 4..7: V transposed, head stride NBK tiles
//   bias [key tile][4 lanes j][4] float     log2 weight of keys 2j, 2j+1, 2j+8, 2j+9; read for the LAST key tile only (padding = -1e30)
//   O    [query tile][head * 4 + d][32]     A tiles, ready for the output projection
//   job  {first query tile, first key tile, number of key tiles, head | (query tiles << 8)}
#include "common.h"
template <int MB, int DELAY, int WPB, int MINB>
__global__ void __launch_bounds__(WPB * 32, MINB) vattn6(const uint4* __restrict__ Q, const uint4* __restrict__ KV, const float4* __restrict__ bias, uint4* __restrict__ O, const int4* __restrict__ jobs, int NBQ, int NBK, int H, float scale, int* bad) {
  const int t = threadIdx.x & 31, r0 = (threadIdx.x >> 5) * MB, j = t & 3; const int4 J = jobs[blockIdx.x]; const int head = J.w & 255, nr = J.w >> 8; if (r0 >= nr || J.z <= 0) return;
  uint4 q[MB][4]; float o[MB][8][4], sm[MB][2]; const float sc = scale * 1.4426950408889634f;
#pragma unroll
  for (int m = 0; m < MB; m++) { const uint4* qp = Q + ((size_t)(head * NBQ + J.x + min(r0 + m, nr - 1)) * 4) * 32 + t;
#pragma unroll
    for (int d = 0; d < 4; d++) q[m][d] = ldg(qp + d * 32);
#pragma unroll
    for (int d = 0; d < 8; d++)
#pragma unroll
      for (int i = 0; i < 4; i++) o[m][d][i] = 0.f;
    sm[m][0] = sm[m][1] = 0.f; }
  const uint4* p = KV + (size_t)(head * NBK + J.y) * 256 + t; const uint4* pe = p + (size_t)(J.z - 1) * 256; uint4 k[4], v[4];
#pragma unroll
  for (int d = 0; d < 4; d++) k[d] = ldg(p + d * 32);
  if (DELAY && (blockIdx.x & 1)) { uint32_t c0, c1; asm volatile("mov.u32 %0, %%clock;" : "=r"(c0)); do asm volatile("mov.u32 %0, %%clock;" : "=r"(c1)); while (c1 - c0 < (uint32_t)DELAY); }   // second block of the SM starts half a step later
#define STEP(EXPARG) { \
    float c[MB][2][4]; \
    _Pragma("unroll") for (int m = 0; m < MB; m++) _Pragma("unroll") for (int n = 0; n < 2; n++) _Pragma("unroll") for (int i = 0; i < 4; i++) c[m][n][i] = 0.f; \
    _Pragma("unroll") for (int d = 0; d < 4; d++) _Pragma("unroll") for (int m = 0; m < MB; m++) { hmma(c[m][0], q[m][d], k[d].x, k[d].y); hmma(c[m][1], q[m][d], k[d].z, k[d].w); } \
    p += 256; NEXTK uint4 a[MB]; \
    _Pragma("unroll") for (int m = 0; m < MB; m++) { \
      _Pragma("unroll") for (int n = 0; n < 2; n++) _Pragma("unroll") for (int i = 0; i < 4; i++) { const float x = ex2(EXPARG); c[m][n][i] = x; sm[m][i >> 1] += x; } \
      a[m] = make_uint4(pack(c[m][0][0], c[m][0][1]), pack(c[m][0][2], c[m][0][3]), pack(c[m][1][0], c[m][1][1]), pack(c[m][1][2], c[m][1][3])); } \
    _Pragma("unroll") for (int d = 0; d < 4; d++) _Pragma("unroll") for (int m = 0; m < MB; m++) { hmma(o[m][2 * d], a[m], v[d].x, v[d].y); hmma(o[m][2 * d + 1], a[m], v[d].z, v[d].w); } }
#define LDV _Pragma("unroll") for (int d = 0; d < 4; d++) v[d] = ldg(p + (4 + d) * 32);
#define NEXTK _Pragma("unroll") for (int d = 0; d < 4; d++) k[d] = ldg(p + d * 32);   // next keys are in flight during the second half of the step
  while (p != pe) { LDV STEP(c[m][n][i] * sc) }
#undef NEXTK
#define NEXTK
  { const float4 b4 = bias[(size_t)(J.y + J.z - 1) * 4 + j]; const float b_[4] = {b4.x, b4.y, b4.z, b4.w}; LDV STEP(c[m][n][i] * sc + b_[n * 2 + (i & 1)]) }
#pragma unroll
  for (int m = 0; m < MB; m++) if (r0 + m < nr) {
#pragma unroll
    for (int i = 0; i < 2; i++) { float x = sm[m][i]; x += shx(x, 1); x += shx(x, 2); if (!(x < INFINITY && x > 0)) *bad = 1; sm[m][i] = 1.f / x; }
    uint4* op = O + ((size_t)(J.x + r0 + m) * H + head) * 4 * 32 + t;
#pragma unroll
    for (int d = 0; d < 4; d++) { const float *x = o[m][2 * d], *y = o[m][2 * d + 1]; const float f = sm[m][0], b = sm[m][1];
      stg(op + d * 32, make_uint4(pack(x[0] * f, x[1] * f), pack(x[2] * b, x[3] * b), pack(y[0] * f, y[1] * f), pack(y[2] * b, y[3] * b))); }
  }
}
// var = variant | jobs per launch << 8 (0: everything in one launch). Pieces of 432 jobs (2 waves) stay below a time slice, so that kernel times can be measured next to other processes
extern "C" int vattn_rect(int var, const void* Q, const void* KV, const void* bias, void* O, const void* jobs, int nj, int NBQ, int NBK, int H, float scale, void* bad, cudaStream_t st) {
  const int piece = var >> 8 ? var >> 8 : nj; var &= 255;
#define GO(MB, DL, WPB, MINB) vattn6<MB, DL, WPB, MINB><<<n, WPB * 32, 0, st>>>((const uint4*)Q, (const uint4*)KV, (const float4*)bias, (uint4*)O, (const int4*)jobs + a, NBQ, NBK, H, scale, (int*)bad); break;
  for (int a = 0; a < nj; a += piece) { const int n = nj - a < piece ? nj - a : piece; switch (var) { case 0: GO(3, 0, 4, 2) case 1: GO(3, 0, 8, 1) case 4: GO(2, 0, 4, 3) default: return -1; } }
  return cudaGetLastError();
}
