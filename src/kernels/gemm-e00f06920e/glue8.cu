// Norm and quantise kernels around the int8 products (zq5.cu), one warp per row, no barriers.
//   resn8: o = bf16(sum of kg fp16 slices) or the bf16 product (kg = -1) or nothing (0);  h = bf16(h + o);  v = h * rsqrt(mean h^2 + eps) * w     (rounding points of fused.cu resnorm; v itself is not rounded to bf16)
//   dyn = 0: w already contains 1 / (range of the input channel) * 127, output = clamp(round(v)).      dyn = 1: rs[row] = max |v| / 127, output = round(v / rs[row])  (w = norm weight / channel constant)
//   quant: the same for a bf16 matrix [M, K] without norm. Output: int8 strips [M/16][K/64][1 KB]: row r, 16-byte chunk c at line r >> 1, slot ((r & 1) * 4 + c) ^ ((r >> 1) & 3).
#include "common.cuh"
DI float hfl(u32 x) { u16 h = x; float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h)); return r; }
DI float hfh(u32 x) { u16 h = x >> 16; float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h)); return r; }
DI u32 q8(float x) { int r; asm("cvt.rni.s32.f32 %0, %1;" : "=r"(r) : "f"(x)); return (u32)(r < -127 ? -127 : r > 127 ? 127 : r) & 255u; }
DI size_t s8off(int row, int col, int ksteps) { const int q = row & 15, c = (col >> 4) & 3; return ((size_t)(row >> 4) * ksteps + (col >> 6)) * 1024 + (q >> 1) * 128 + ((((q & 1) << 2) | c) ^ ((q >> 1) & 3)) * 16 + (col & 8); }      // byte offset of 8 consecutive columns
__global__ void resn8(u16* h, const u16* o, const float* w, unsigned char* n, float* rs, int M, int kg, int dyn) {
  const int l = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); if (row >= M) return; const size_t r = (size_t)row * 1024; uint4 x[4]; float v[32], a = 0.f; const float4* wp = reinterpret_cast<const float4*>(w); float4 g[8];
#pragma unroll
  for (int i = 0; i < 4; i++) x[i] = reinterpret_cast<const uint4*>(h + r)[i * 32 + l];
#pragma unroll
  for (int i = 0; i < 8; i++) g[i] = wp[(i >> 1) * 64 + l * 2 + (i & 1)];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int q = 0; q < 4; q++) { const u32 y = reinterpret_cast<const u32*>(&x[i])[q]; v[i * 8 + q * 2] = bf_lo(y); v[i * 8 + q * 2 + 1] = bf_hi(y); }
  if (kg) {
    float t[32];
#pragma unroll
    for (int i = 0; i < 32; i++) t[i] = 0.f;
    if (kg < 0) {
#pragma unroll
      for (int i = 0; i < 4; i++) { const uint4 s = reinterpret_cast<const uint4*>(o + r)[i * 32 + l];
#pragma unroll
        for (int q = 0; q < 4; q++) { const u32 y = reinterpret_cast<const u32*>(&s)[q]; t[i * 8 + q * 2] = bf_lo(y); t[i * 8 + q * 2 + 1] = bf_hi(y); } }
    } else for (int k = 0; k < kg; k++) {
      uint4 s[4];
#pragma unroll
      for (int i = 0; i < 4; i++) s[i] = reinterpret_cast<const uint4*>(o + (size_t)k * M * 1024 + r)[i * 32 + l];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) { const u32 y = reinterpret_cast<const u32*>(&s[i])[q]; t[i * 8 + q * 2] += hfl(y); t[i * 8 + q * 2 + 1] += hfh(y); }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
      for (int q = 0; q < 4; q++) { const u32 y = pack_bf(t[i * 8 + q * 2], t[i * 8 + q * 2 + 1]), z = pack_bf(v[i * 8 + q * 2] + bf_lo(y), v[i * 8 + q * 2 + 1] + bf_hi(y)); v[i * 8 + q * 2] = bf_lo(z); v[i * 8 + q * 2 + 1] = bf_hi(z); reinterpret_cast<u32*>(&x[i])[q] = z; }
      reinterpret_cast<uint4*>(h + r)[i * 32 + l] = x[i];
    }
  }
#pragma unroll
  for (int i = 0; i < 32; i++) a += v[i] * v[i];
#pragma unroll
  for (int d = 16; d; d >>= 1) a += __shfl_xor_sync(~0u, a, d);
  a = rsqrtf(a / 1024 + 1e-6f);
#pragma unroll
  for (int i = 0; i < 32; i++) v[i] *= a * reinterpret_cast<const float*>(g)[i];
  if (dyn) {
    float m = 1e-12f;
#pragma unroll
    for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
    if (l == 0) rs[row] = m / 127.f; const float f = 127.f / m;
#pragma unroll
    for (int i = 0; i < 32; i++) v[i] *= f;
  }
#pragma unroll
  for (int i = 0; i < 4; i++) { const float* q = v + i * 8; *reinterpret_cast<uint2*>(n + s8off(row, (i * 32 + l) * 8, 16)) = make_uint2(q8(q[0]) | q8(q[1]) << 8 | q8(q[2]) << 16 | q8(q[3]) << 24, q8(q[4]) | q8(q[5]) << 8 | q8(q[6]) << 16 | q8(q[7]) << 24); }
}
// ng > 1: the row range is taken per part of the columns, parts as the K split of zq5.cu cuts them: part p starts at column (p * (K / 64) / ng) * 64; rs[p * rsk + row]
template <int NG> __global__ void quant(const u16* A, const float* w, unsigned char* n, float* rs, int M, int K, int dyn, int rsk) {       // K multiple of 256
  const int l = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); if (row >= M) return; const uint4* a = reinterpret_cast<const uint4*>(A + (size_t)row * K) + l; const float4* g = reinterpret_cast<const float4*>(w) + l * 2; const int n_ = K / 256, KB = K / 64; float f[NG], m[NG], v[8];
  auto part = [&](int i) { const int c = (i * 32 + l) * 8; int p = 0;
#pragma unroll
    for (int j = 1; j < NG; j++) p += c >= (j * KB / NG) * 64; return p; };
  auto get = [&](int i) { const uint4 x = a[i * 32]; const float4 p = g[i * 64], q = g[i * 64 + 1]; v[0] = bf_lo(x.x) * p.x; v[1] = bf_hi(x.x) * p.y; v[2] = bf_lo(x.y) * p.z; v[3] = bf_hi(x.y) * p.w; v[4] = bf_lo(x.z) * q.x; v[5] = bf_hi(x.z) * q.y; v[6] = bf_lo(x.w) * q.z; v[7] = bf_hi(x.w) * q.w; };
#pragma unroll
  for (int j = 0; j < NG; j++) { f[j] = 1.f; m[j] = 1e-12f; }
  if (dyn) {
    for (int i = 0; i < n_; i++) { get(i); float t = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) t = fmaxf(t, fabsf(v[j]));
      const int p = part(i);
#pragma unroll
      for (int j = 0; j < NG; j++) if (j == p) m[j] = fmaxf(m[j], t); }
#pragma unroll
    for (int j = 0; j < NG; j++) {
#pragma unroll
      for (int d = 16; d; d >>= 1) m[j] = fmaxf(m[j], __shfl_xor_sync(~0u, m[j], d));
      if (l == 0) rs[(size_t)j * rsk + row] = m[j] / 127.f; f[j] = 127.f / m[j]; }
  }
  for (int i = 0; i < n_; i++) { get(i); const int p = part(i); float e = f[0];
#pragma unroll
    for (int j = 1; j < NG; j++) if (j == p) e = f[j];
    *reinterpret_cast<uint2*>(n + s8off(row, (i * 32 + l) * 8, K / 64)) = make_uint2(q8(v[0] * e) | q8(v[1] * e) << 8 | q8(v[2] * e) << 16 | q8(v[3] * e) << 24, q8(v[4] * e) | q8(v[5] * e) << 8 | q8(v[6] * e) << 16 | q8(v[7] * e) << 24); }
}
extern "C" {
void resn8_(u16* h, const u16* o, const float* w, unsigned char* n, float* rs, int M, int kg, int dyn, cudaStream_t st) { resn8<<<(M + 7) / 8, 256, 0, st>>>(h, o, w, n, rs, M, kg, dyn); }
int quant_(const u16* A, const float* w, unsigned char* n, float* rs, int M, int K, int dyn, int ng, int rsk, cudaStream_t st) {
  switch (ng) { case 1: quant<1><<<(M + 7) / 8, 256, 0, st>>>(A, w, n, rs, M, K, dyn, rsk); break; case 2: quant<2><<<(M + 7) / 8, 256, 0, st>>>(A, w, n, rs, M, K, dyn, rsk); break; case 3: quant<3><<<(M + 7) / 8, 256, 0, st>>>(A, w, n, rs, M, K, dyn, rsk); break;
    case 4: quant<4><<<(M + 7) / 8, 256, 0, st>>>(A, w, n, rs, M, K, dyn, rsk); break; case 5: quant<5><<<(M + 7) / 8, 256, 0, st>>>(A, w, n, rs, M, K, dyn, rsk); break; case 6: quant<6><<<(M + 7) / 8, 256, 0, st>>>(A, w, n, rs, M, K, dyn, rsk); break; default: return -1; } return 0; }
}
