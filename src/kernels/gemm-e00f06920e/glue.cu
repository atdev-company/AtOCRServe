// Residual + RMSNorm (+ sum of the K-split slices of the previous product), one warp per row, no barriers.
//   o = bf16(sum of kg fp16 slices)  or the bf16 product itself (kg = 0: none, kg = -1: bf16);  h = bf16(h + o);  n = bf16(h * rsqrt(mean h^2 + eps) * w)
// nw / nF / nK: arranged weights of the product that follows (F = N / 8 strips, K): the first three 32-wide steps of every strip are prefetched into L2 while this kernel works; the product
// otherwise waits ~2,700 clocks for them. Same rounding points as src/csrc/fused.cu resnorm. ol = 1: n is written as 16-row strips (zg3.cu al = 1), the layout the next product reads fastest.
#include "common.cuh"
DI float hfl(u32 x) { u16 h = x; float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h)); return r; }
DI float hfh(u32 x) { u16 h = x >> 16; float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h)); return r; }
DI void pfl2(const char* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
__global__ void resn(u16* h, const u16* o, const float* w, u16* n, int M, int kg, int ol, const char* nw, int nF, int nK) {
  if (nw) { const int nl = nF * 12, nt = gridDim.x * blockDim.x; for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nl; i += nt) pfl2(nw + (size_t)(i / 12) * 16 * nK + (i % 12) * 128); }      // strip = 16 K bytes, step = 512 bytes = 4 lines
  const int l = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); if (row >= M) return; const size_t r = (size_t)row * 1024;
  uint4 x[4], s[4]; float v[32], a = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) x[i] = reinterpret_cast<const uint4*>(h + r)[i * 32 + l];
  const float4* wp = reinterpret_cast<const float4*>(w); float4 g[8];
#pragma unroll
  for (int i = 0; i < 8; i++) g[i] = wp[(i >> 1) * 64 + l * 2 + (i & 1)];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int q = 0; q < 4; q++) { const u32 y = reinterpret_cast<const u32*>(&x[i])[q]; v[i * 8 + q * 2] = bf_lo(y); v[i * 8 + q * 2 + 1] = bf_hi(y); }
  if (kg == -1) {
#pragma unroll
    for (int i = 0; i < 4; i++) s[i] = reinterpret_cast<const uint4*>(o + r)[i * 32 + l];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int q = 0; q < 4; q++) { const u32 y = reinterpret_cast<const u32*>(&s[i])[q]; const u32 z = pack_bf(v[i * 8 + q * 2] + bf_lo(y), v[i * 8 + q * 2 + 1] + bf_hi(y)); v[i * 8 + q * 2] = bf_lo(z); v[i * 8 + q * 2 + 1] = bf_hi(z); reinterpret_cast<u32*>(&x[i])[q] = z; }
  } else if (kg > 0) {
    float t[32];
#pragma unroll
    for (int i = 0; i < 32; i++) t[i] = 0.f;
    for (int k = 0; k < kg; k++) {
#pragma unroll
      for (int i = 0; i < 4; i++) s[i] = reinterpret_cast<const uint4*>(o + (size_t)k * M * 1024 + r)[i * 32 + l];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) { const u32 y = reinterpret_cast<const u32*>(&s[i])[q]; t[i * 8 + q * 2] += hfl(y); t[i * 8 + q * 2 + 1] += hfh(y); }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int q = 0; q < 4; q++) { const u32 y = pack_bf(t[i * 8 + q * 2], t[i * 8 + q * 2 + 1]), z = pack_bf(v[i * 8 + q * 2] + bf_lo(y), v[i * 8 + q * 2 + 1] + bf_hi(y)); v[i * 8 + q * 2] = bf_lo(z); v[i * 8 + q * 2 + 1] = bf_hi(z); reinterpret_cast<u32*>(&x[i])[q] = z; }
  }
  if (kg)
#pragma unroll
    for (int i = 0; i < 4; i++) reinterpret_cast<uint4*>(h + r)[i * 32 + l] = x[i];
#pragma unroll
  for (int i = 0; i < 32; i++) a += v[i] * v[i];
#pragma unroll
  for (int d = 16; d; d >>= 1) a += __shfl_xor_sync(~0u, a, d);
  a = rsqrtf(a / 1024 + 1e-6f);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float* gg = reinterpret_cast<const float*>(&g[i * 2]); const float* vv = v + i * 8;
    const int c = i * 32 + l, q = row & 15, cc = c & 3; const size_t dst = ol ? (((size_t)(row >> 4) * 32 + (c >> 2)) * 1024 + (q >> 1) * 128) / 16 + ((((q & 1) << 2) | cc) ^ ((q >> 1) & 3)) : r / 8 + c;
    reinterpret_cast<uint4*>(n)[dst] = make_uint4(pack_bf(vv[0] * a * gg[0], vv[1] * a * gg[1]), pack_bf(vv[2] * a * gg[2], vv[3] * a * gg[3]), pack_bf(vv[4] * a * gg[4], vv[5] * a * gg[5]), pack_bf(vv[6] * a * gg[6], vv[7] * a * gg[7]));
  }
}
extern "C" {
void resn_(u16* h, const u16* o, const float* w, u16* n, int M, int kg, int ol, cudaStream_t st) { resn<<<(M + 7) / 8, 256, 0, st>>>(h, o, w, n, M, kg, ol, nullptr, 0, 0); }
void resnp_(u16* h, const u16* o, const float* w, u16* n, int M, int kg, int ol, const char* nw, int nF, int nK, cudaStream_t st) { resn<<<(M + 7) / 8, 256, 0, st>>>(h, o, w, n, M, kg, ol, nw, nF, nK); }
}
