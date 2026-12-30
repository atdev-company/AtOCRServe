// State of whole groups of slots, all layers at once, one launch each (docs/zero/system.md 0a).  Replaces about 500 small PyTorch kernels per page load and 2,500 per burst.
//   sio_load   prefilled GDN states -> slots of the merged GDN kernel (gdnz2: half tiles + residual, log base, conv ring)          = hooks.gz_load, same bits
//   sio_quant  bf16 K/V rows -> int8 rows + fp32 scale per row                                                                     = tri_attn.quant8, same bits
//   sio_read   effective GDN state of running slots (state x decay + pending log rows), fp64 inside                                = hooks.z_read up to the order of a fp64 sum
//   sio_copy   plain copies, 4-byte words
// Built with nvcc WITHOUT -use_fast_math: divisions and conversions must round like PyTorch's.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#define DI __device__ __forceinline__
typedef uint16_t u16; typedef long long i64;
DI float b2f(u16 x) { return __uint_as_float((uint32_t)x << 16); }
// flat index (key * 128 + channel) of half j of lane l in tile t: the order of gdnz2._tile_index
DI int tidx(int t, int l, int j) { const int w = t >> 4, mt = (t >> 3) & 1, kt = t & 7, g = l >> 2, q = l & 3, rg = j >> 1, hb = j & 1; return (32 * (kt >> 1) + 8 * q + 4 * (kt & 1) + 2 * (rg >> 1) + hb) * 128 + 32 * w + 4 * g + 2 * mt + (rg & 1); }
struct GJob { __half *SH, *SL; const __half *LK, *LD; const float* LW; u16* CV; int* HB; float* S; u16* C; i64 n, CR, KL; };      // one (slot, layer); pointers at the slot's first element, S [16][128 key][128 channel], C [6144][3]
struct QJob { const u16* x; int8_t* q; float* s; i64 n, hs, rs, w; };      // rows x[head * hs + row * rs + 0..w) -> q [n][2][w], s [n][2]
struct CJob { const uint32_t* s; uint32_t* d; i64 n; };

__global__ void k_load(const GJob* __restrict__ J) {      // grid (16 heads, jobs)
  const GJob j = J[blockIdx.y]; const int h = blockIdx.x, T = threadIdx.x, n = (int)j.n, CR = (int)j.CR; const float* S = j.S + h * 16384; __half *H = j.SH + h * 16384, *R = j.SL ? j.SL + h * 16384 : nullptr;
  for (int e = T; e < 2048; e += blockDim.x) { const int t = e >> 5, l = e & 31;
#pragma unroll
    for (int k = 0; k < 8; k++) { const float x = S[tidx(t, l, k)]; const __half a = __float2half_rn(x); H[e * 8 + k] = a; if (R) R[e * 8 + k] = __float2half_rn((x - __half2float(a)) * 4096.f); } }
  if (T == 0) { j.HB[h * 2] = n; j.HB[h * 2 + 1] = 0; }
  for (int c = h * 384 + T; c < h * 384 + 384; c += blockDim.x) for (int i = 0; i < 3; i++) j.CV[(size_t)((n - 3 + i) % CR) * 6144 + c] = j.C[(size_t)c * 3 + i];
}
__global__ void k_read(const GJob* __restrict__ J) {      // grid (16 heads, jobs)
  __shared__ float K[32][128], D[32][128]; __shared__ double W[32];
  const GJob j = J[blockIdx.y]; const int h = blockIdx.x, T = threadIdx.x, n = (int)j.n, CR = (int)j.CR, KL = (int)j.KL, base = j.HB[h * 2], dead = j.HB[h * 2 + 1], p = n - base;
  const float* lw = j.LW + (size_t)h * KL * 2; const double Lc = p > 0 ? (double)lw[(n - 1) % KL * 2] : 0.;
  for (int i = T; i < KL; i += blockDim.x) { const int o = ((i - base) % KL + KL) % KL; W[i] = o < p ? exp(Lc - (double)lw[i * 2]) * (double)lw[i * 2 + 1] : 0.; }
  for (int e = T; e < KL * 128; e += blockDim.x) { const int i = e >> 7, c = e & 127; K[i][c] = __half2float(j.LK[(size_t)h * KL * 128 + e]); D[i][c] = __half2float(j.LD[((size_t)h * (KL / 2) + (i >> 1)) * 256 + c * 2 + (i & 1)]); }
  __syncthreads(); const double f = dead > 0 ? 0. : exp(Lc); const __half *H = j.SH + h * 16384, *R = j.SL ? j.SL + h * 16384 : nullptr; float* S = j.S + h * 16384;
  for (int e = T; e < 2048; e += blockDim.x) { const int t = e >> 5, l = e & 31;
    for (int k = 0; k < 8; k++) {
      const int id = tidx(t, l, k), key = id >> 7, ch = id & 127; double v = (double)__half2float(H[e * 8 + k]); if (R) v += (double)__half2float(R[e * 8 + k]) / 4096.; v *= f;
      for (int i = 0; i < KL; i++) if (W[i] != 0.) v += W[i] * (double)K[i][key] * (double)D[i][ch];
      S[id] = (float)v; } }
  for (int c = h * 384 + T; c < h * 384 + 384; c += blockDim.x) for (int i = 0; i < 3; i++) j.C[(size_t)c * 3 + i] = j.CV[(size_t)((n - 3 + i) % CR) * 6144 + c];
}
__global__ void k_quant(const QJob* __restrict__ J) {      // grid (blocks of 4 rows, jobs), one warp per (row, head)
  const QJob j = J[blockIdx.y]; const int w = threadIdx.x >> 5, l = threadIdx.x & 31, u = w & 1, m = (int)j.w >> 5; const i64 r = (i64)blockIdx.x * 4 + (w >> 1); if (r >= j.n) return;
  const u16* x = j.x + u * j.hs + r * j.rs + l * m; float v[8], a = 0.f;
  for (int i = 0; i < m; i++) { v[i] = b2f(x[i]); a = fmaxf(a, fabsf(v[i])); }
#pragma unroll
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, o));
  a = fmaxf(a, 1e-8f) * (1.f / 127.f);      // PyTorch divides a GPU tensor by a Python number by multiplying with the reciprocal
  int8_t* q = j.q + (r * 2 + u) * j.w + l * m; for (int i = 0; i < m; i++) q[i] = (int8_t)fminf(fmaxf(rintf(v[i] / a), -127.f), 127.f);
  if (l == 0) j.s[r * 2 + u] = a;
}
__global__ void k_copy(const CJob* __restrict__ J) {      // grid (pieces of 4,096 words, jobs)
  const CJob j = J[blockIdx.y]; const i64 o = (i64)blockIdx.x * 4096, z = o + 4096 < j.n ? o + 4096 : j.n; for (i64 e = o + threadIdx.x; e < z; e += blockDim.x) j.d[e] = j.s[e];
}
// ---- K/V rows of the decode attention attnz2 (src/zb/attn-decode/attnz.py), per slot:  K8 [2 heads][L][256] bytes = value + 128;  V8 [2][L / 16][8 dim blocks][32 lanes (g, q)][16], byte 4 i + b = (dim 32 block + 4 g + i, row 4 q + b
// of the 16-row tile);  SC [2][L][2] fp32 scales (K, V).  value + 128 as a byte is the int8 value with its top bit flipped.
struct ZJob { const u16* x; uint8_t* d; float* s; i64 n, hs, rs, L, v, w; };                                      // bf16 rows (as QJob) -> K8 (v = 0) or V8 (v = 1) of one slot, from row 0; the last V tile is filled up with zeros (byte 128).  w: 256, or 128 for the drafter's image rows (attnx: 4 dim blocks)
struct RJob { uint8_t *K, *V; float* S; int8_t *k, *v; float *ks, *vs; i64 n, L, e; };                         // slot rows e .. e + n <-> plain rows k, v [n][2][256] int8, ks, vs [n][2]
__global__ void k_quantz(const ZJob* __restrict__ J) {      // grid (tiles of 16 rows, 2 x jobs), 4 warps of 4 rows
  __shared__ __align__(16) uint8_t B[16][256]; const ZJob j = J[blockIdx.y >> 1]; const int u = blockIdx.y & 1, T = threadIdx.x, w = T >> 5, l = T & 31, W = (int)j.w, m = W >> 5; const i64 k = blockIdx.x; if (k * 16 >= j.n) return;
  for (int o = 0; o < 4; o++) { const int q = w * 4 + o; const i64 r = k * 16 + q;
    if (r >= j.n) { for (int i = 0; i < m; i++) B[q][l * m + i] = 128; continue; }
    const u16* x = j.x + u * j.hs + r * j.rs + l * m; float v[8], a = 0.f;
    for (int i = 0; i < m; i++) { v[i] = b2f(x[i]); a = fmaxf(a, fabsf(v[i])); }
#pragma unroll
    for (int p = 16; p; p >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, p));
    a = fmaxf(a, 1e-8f) * (1.f / 127.f); for (int i = 0; i < m; i++) B[q][l * m + i] = (uint8_t)((int)fminf(fmaxf(rintf(v[i] / a), -127.f), 127.f) + 128);
    if (l == 0) j.s[(u * j.L + r) * 2 + j.v] = a; }
  __syncthreads();
  if (!j.v) { for (int o = 0; o < 4; o++) { const int q = w * 4 + o; const i64 r = k * 16 + q; if (r < j.n) for (int i = l; i < W / 4; i += 32) reinterpret_cast<uint32_t*>(j.d + (u * j.L + r) * W)[i] = reinterpret_cast<uint32_t*>(B[q])[i]; } return; }
  uint8_t* d = j.d + (u * (j.L >> 4) + k) * 16 * W;
  for (int e = T; e < W; e += blockDim.x) { const int c = (e >> 5) * 32 + ((e & 31) >> 2) * 4, q = (e & 3) * 4; uint32_t z[4]; for (int i = 0; i < 4; i++) z[i] = B[q][c + i] | B[q + 1][c + i] << 8 | B[q + 2][c + i] << 16 | (uint32_t)B[q + 3][c + i] << 24; reinterpret_cast<uint4*>(d)[e] = make_uint4(z[0], z[1], z[2], z[3]); }
}
DI size_t vpos(i64 L, int u, i64 R, int c) { const int q = (int)(R & 15); return (size_t)((u * (L >> 4) + (R >> 4)) * 4096 + ((c >> 5) * 32 + ((c & 31) >> 2) * 4 + (q >> 2)) * 16 + (c & 3) * 4 + (q & 3)); }
template <bool PUT> __global__ void k_rowz(const RJob* __restrict__ J) {      // grid (4 rows x 2 heads, jobs), one warp per (row, head); PUT: plain rows -> slot, else slot -> plain rows
  const RJob j = J[blockIdx.y]; const int w = threadIdx.x >> 5, l = threadIdx.x & 31, u = w & 1; const i64 r = (i64)blockIdx.x * 4 + (w >> 1), R = j.e + r; if (r >= j.n) return;
  uint2 *K = reinterpret_cast<uint2*>(j.K + (u * j.L + R) * 256) + l, *k = reinterpret_cast<uint2*>(j.k + (r * 2 + u) * 256) + l; int8_t* v = j.v + (r * 2 + u) * 256; float* S = j.S + (u * j.L + R) * 2;
  if (PUT) { *K = make_uint2(k->x ^ 0x80808080u, k->y ^ 0x80808080u); for (int c = l * 8; c < l * 8 + 8; c++) j.V[vpos(j.L, u, R, c)] = (uint8_t)v[c] ^ 0x80; if (l == 0) { S[0] = j.ks[r * 2 + u]; S[1] = j.vs[r * 2 + u]; } }
  else { *k = make_uint2(K->x ^ 0x80808080u, K->y ^ 0x80808080u); for (int c = l * 8; c < l * 8 + 8; c++) v[c] = (int8_t)(j.V[vpos(j.L, u, R, c)] ^ 0x80); if (l == 0) { j.ks[r * 2 + u] = S[0]; j.vs[r * 2 + u] = S[1]; } }
}
// ---- K/V rows of the near / far attention attnf (src/zb/attn-decode/attnf.py), per slot:  KH, KL [2][L][128] upper / lower nibbles of value + 128, 32-bit word l = dims 8 l .. 8 l + 7 (byte b: dim 8 l + b low, 8 l + 4 + b high);  V8 as attnz2;
// SK, SV [2][L] scales;  VM [2][L / 256] tiles of mean rows, one per complete round of 16 rows, SM [2][L / 16] their scales;  NM [2] rounds with a mean row.  The kernel itself keeps at most 3 rounds without a mean row, so whoever
// appends more rows than a step (page loads, bursts) must write the mean rows too.
struct FJob { const u16* x; uint8_t *d, *d2; float* s; i64 n, hs, rs, L, v; };                                // bf16 rows -> KH, KL, SK (v = 0) or V8, SV (v = 1)
struct GFJob { uint8_t *KH, *KL, *V; float *SK, *SV; int8_t *k, *v; float *ks, *vs; i64 n, L, e; };          // slot rows e .. e + n <-> plain rows (as RJob)
struct MJob { const uint8_t* V; const float* SV; uint8_t* VM; float* SM; i64* NM; i64 r0, r1, L; };            // mean rows of the rounds r0 .. r1, and NM = r1
DI void split8(const uint8_t* b, uint32_t& h, uint32_t& l) { h = l = 0; for (int i = 0; i < 4; i++) { h |= (uint32_t)((b[i] >> 4) | (b[i + 4] & 0xF0)) << (8 * i); l |= (uint32_t)((b[i] & 15) | (b[i + 4] & 15) << 4) << (8 * i); } }
DI void join8(uint32_t h, uint32_t l, uint8_t* b) { for (int i = 0; i < 4; i++) { const uint32_t x = h >> (8 * i) & 255, y = l >> (8 * i) & 255; b[i] = (uint8_t)((x & 15) << 4 | (y & 15)); b[i + 4] = (uint8_t)((x & 0xF0) | y >> 4); } }
__global__ void k_quantf(const FJob* __restrict__ J) {      // grid (tiles of 16 rows, 2 x jobs), 4 warps of 4 rows
  __shared__ __align__(16) uint8_t B[16][256]; const FJob j = J[blockIdx.y >> 1]; const int u = blockIdx.y & 1, T = threadIdx.x, w = T >> 5, l = T & 31; const i64 k = blockIdx.x; if (k * 16 >= j.n) return;
  for (int o = 0; o < 4; o++) { const int q = w * 4 + o; const i64 r = k * 16 + q;
    if (r >= j.n) { for (int i = 0; i < 8; i++) B[q][l * 8 + i] = 128; continue; }
    const u16* x = j.x + u * j.hs + r * j.rs + l * 8; float v[8], a = 0.f; uint8_t z[8];
    for (int i = 0; i < 8; i++) { v[i] = b2f(x[i]); a = fmaxf(a, fabsf(v[i])); }
#pragma unroll
    for (int p = 16; p; p >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, p));
    a = fmaxf(a, 1e-8f) * (1.f / 127.f); for (int i = 0; i < 8; i++) { z[i] = (uint8_t)((int)fminf(fmaxf(rintf(v[i] / a), -127.f), 127.f) + 128); B[q][l * 8 + i] = z[i]; }
    if (l == 0) j.s[u * j.L + r] = a;
    if (!j.v) { uint32_t h, g; split8(z, h, g); reinterpret_cast<uint32_t*>(j.d + (u * j.L + r) * 128)[l] = h; reinterpret_cast<uint32_t*>(j.d2 + (u * j.L + r) * 128)[l] = g; } }
  if (!j.v) return;
  __syncthreads(); uint8_t* d = j.d + (u * (j.L >> 4) + k) * 4096;
  for (int e = T; e < 256; e += blockDim.x) { const int c = (e >> 5) * 32 + ((e & 31) >> 2) * 4, q = (e & 3) * 4; uint32_t z[4]; for (int i = 0; i < 4; i++) z[i] = B[q][c + i] | B[q + 1][c + i] << 8 | B[q + 2][c + i] << 16 | (uint32_t)B[q + 3][c + i] << 24; reinterpret_cast<uint4*>(d)[e] = make_uint4(z[0], z[1], z[2], z[3]); }
}
template <bool PUT> __global__ void k_rowf(const GFJob* __restrict__ J) {      // grid (4 rows x 2 heads, jobs), one warp per (row, head)
  const GFJob j = J[blockIdx.y]; const int w = threadIdx.x >> 5, l = threadIdx.x & 31, u = w & 1; const i64 r = (i64)blockIdx.x * 4 + (w >> 1), R = j.e + r, o = u * j.L + R; if (r >= j.n) return;
  uint32_t *H = reinterpret_cast<uint32_t*>(j.KH + o * 128) + l, *G = reinterpret_cast<uint32_t*>(j.KL + o * 128) + l; int8_t *k = j.k + (r * 2 + u) * 256 + l * 8, *v = j.v + (r * 2 + u) * 256; uint8_t z[8];
  if (PUT) { uint32_t h, g; for (int i = 0; i < 8; i++) z[i] = (uint8_t)k[i] ^ 0x80; split8(z, h, g); *H = h; *G = g; for (int c = l * 8; c < l * 8 + 8; c++) j.V[vpos(j.L, u, R, c)] = (uint8_t)v[c] ^ 0x80; if (l == 0) { j.SK[o] = j.ks[r * 2 + u]; j.SV[o] = j.vs[r * 2 + u]; } }
  else { join8(*H, *G, z); for (int i = 0; i < 8; i++) k[i] = (int8_t)(z[i] ^ 0x80); for (int c = l * 8; c < l * 8 + 8; c++) v[c] = (int8_t)(j.V[vpos(j.L, u, R, c)] ^ 0x80); if (l == 0) { j.ks[r * 2 + u] = j.SK[o]; j.vs[r * 2 + u] = j.SV[o]; } }
}
__global__ void k_means(const MJob* __restrict__ J) {      // grid (rounds, 2 x jobs), 256 threads = 256 dims
  const MJob j = J[blockIdx.y >> 1]; const int u = blockIdx.y & 1, c = threadIdx.x; const i64 R = j.r0 + blockIdx.x; if (R >= j.r1) { if (R < ((j.r1 + 15) & ~15LL)) j.VM[vpos(j.L >> 4, u, R, c)] = 128; return; }      // rest of the last tile: zeros, as AttnFState.load leaves it
  const float* s = j.SV + u * j.L + R * 16; float m = 0.f, a = 0.f;
  for (int q = 0; q < 16; q++) { m = fmaxf(m, s[q]); a += (float)((int)j.V[vpos(j.L, u, R * 16 + q, c)] - 128) * s[q]; }
  j.VM[vpos(j.L >> 4, u, R, c)] = (uint8_t)((int)fminf(fmaxf(rintf(a / 16.f / m), -127.f), 127.f) + 128); if (c == 0) { j.SM[u * (j.L >> 4) + R] = m; if (R + 1 == j.r1) j.NM[u] = j.r1; }
}
// ---- GDN state in 12 bits (gdnz5): S_ij = r_i c_j (Z_ij - 2056) / 16.  SH [32 tile pairs][32 lanes][16] = Z >> 4, SL [16][32][16] = nibble pairs of Z & 15 of four tiles, RC [3][128] = r, c, m;  LW has 4 columns
struct HJob { uint8_t *SH, *SL; float* RC; const __half *LK, *LD; const float* LW; u16* CV; int* HB; float* S; u16* C; i64 n, CR, KL; };
__global__ void k_load5(const HJob* __restrict__ J) {      // grid (16 heads, jobs), 128 threads; same steps as gdnz5.encode
  __shared__ float r[128], m[128]; const HJob j = J[blockIdx.y]; const int h = blockIdx.x, T = threadIdx.x, n = (int)j.n, CR = (int)j.CR; const float* S = j.S + h * 16384; float* RC = j.RC + h * 384; uint8_t *H = j.SH + h * 16384, *G = j.SL + h * 8192;
  float q = 0.f; for (int c = 0; c < 128; c++) { const float x = S[T * 128 + c]; q += x * x; } r[T] = sqrtf(q / 128.f); __syncthreads();      // rms of key row T
  float mx = 0.f; for (int i = 0; i < 128; i++) mx = fmaxf(mx, r[i]); __syncthreads(); r[T] = fmaxf(r[T] / fmaxf(mx, 1e-20f), 1e-5f); __syncthreads();
  float a = 0.f; for (int i = 0; i < 128; i++) a = fmaxf(a, fabsf(S[i * 128 + T] / r[i])); m[T] = a; RC[T] = r[T]; RC[256 + T] = a; RC[128 + T] = fmaxf(a, 1e-20f) * (1.f / 127.f); __syncthreads();
  for (int e = T; e < 2048; e += blockDim.x) { const int t = e >> 5, l = e & 31; uint8_t lo[8];
    for (int k = 0; k < 8; k++) { const int id = tidx(t, l, k), key = id >> 7, ch = id & 127; const float z = fminf(fmaxf(rintf(S[id] / (r[key] * (fmaxf(m[ch], 1e-20f) * (1.f / 127.f))) * 16.f), -2040.f), 2039.f); const int Z = (int)z + 2056; H[((t >> 1) * 32 + l) * 16 + (t & 1) * 8 + k] = (uint8_t)(Z >> 4); lo[k] = Z & 15; }
    for (int k = 0; k < 4; k++) G[((t >> 2) * 32 + l) * 16 + (t & 3) * 4 + k] = lo[2 * k] | lo[2 * k + 1] << 4; }
  if (T == 0) { j.HB[h * 2] = n; j.HB[h * 2 + 1] = 0; }
  for (int c = h * 384 + T; c < h * 384 + 384; c += blockDim.x) for (int i = 0; i < 3; i++) j.CV[(size_t)((n - 3 + i) % CR) * 6144 + c] = j.C[(size_t)c * 3 + i];
}
__global__ void k_read5(const HJob* __restrict__ J) {      // as k_read, S decoded from its codes
  __shared__ float K[32][128], D[32][128]; __shared__ double W[32];
  const HJob j = J[blockIdx.y]; const int h = blockIdx.x, T = threadIdx.x, n = (int)j.n, CR = (int)j.CR, KL = (int)j.KL, base = j.HB[h * 2], dead = j.HB[h * 2 + 1], p = n - base;
  const float* lw = j.LW + (size_t)h * KL * 4; const double Lc = p > 0 ? (double)lw[(n - 1) % KL * 4] : 0.; const float* RC = j.RC + h * 384;
  for (int i = T; i < KL; i += blockDim.x) { const int o = ((i - base) % KL + KL) % KL; W[i] = o < p ? exp(Lc - (double)lw[i * 4]) * (double)lw[i * 4 + 1] : 0.; }
  for (int e = T; e < KL * 128; e += blockDim.x) { const int i = e >> 7, c = e & 127; K[i][c] = __half2float(j.LK[(size_t)h * KL * 128 + e]); D[i][c] = __half2float(j.LD[((size_t)h * (KL / 2) + (i >> 1)) * 256 + c * 2 + (i & 1)]); }
  __syncthreads(); const double f = dead > 0 ? 0. : exp(Lc); const uint8_t *H = j.SH + h * 16384, *G = j.SL + h * 8192; float* S = j.S + h * 16384;
  for (int e = T; e < 2048; e += blockDim.x) { const int t = e >> 5, l = e & 31;
    for (int k = 0; k < 8; k++) {
      const int id = tidx(t, l, k), key = id >> 7, ch = id & 127, Z = H[((t >> 1) * 32 + l) * 16 + (t & 1) * 8 + k] << 4 | (G[((t >> 2) * 32 + l) * 16 + (t & 3) * 4 + (k >> 1)] >> (4 * (k & 1)) & 15);
      double v = (double)(Z - 2056) / 16. * (double)RC[key] * (double)RC[128 + ch] * f; for (int i = 0; i < KL; i++) if (W[i] != 0.) v += W[i] * (double)K[i][key] * (double)D[i][ch];
      S[id] = (float)v; } }
  for (int c = h * 384 + T; c < h * 384 + 384; c += blockDim.x) for (int i = 0; i < 3; i++) j.C[(size_t)c * 3 + i] = j.CV[(size_t)((n - 3 + i) % CR) * 6144 + c];
}
#define RET return (int)cudaGetLastError()
extern "C" {
int sio_load(const void* J, int nj, cudaStream_t st) { k_load<<<dim3(16, nj), 128, 0, st>>>((const GJob*)J); RET; }
int sio_read(const void* J, int nj, cudaStream_t st) { k_read<<<dim3(16, nj), 128, 0, st>>>((const GJob*)J); RET; }
int sio_quant(const void* J, int nj, int most, cudaStream_t st) { k_quant<<<dim3((most + 3) / 4, nj), 256, 0, st>>>((const QJob*)J); RET; }
int sio_quantz(const void* J, int nj, int most, cudaStream_t st) { k_quantz<<<dim3((most + 15) / 16, 2 * nj), 128, 0, st>>>((const ZJob*)J); RET; }
int sio_getz(const void* J, int nj, int most, cudaStream_t st) { k_rowz<false><<<dim3((most + 3) / 4, nj), 256, 0, st>>>((const RJob*)J); RET; }
int sio_putz(const void* J, int nj, int most, cudaStream_t st) { k_rowz<true><<<dim3((most + 3) / 4, nj), 256, 0, st>>>((const RJob*)J); RET; }
int sio_quantf(const void* J, int nj, int most, cudaStream_t st) { k_quantf<<<dim3((most + 15) / 16, 2 * nj), 128, 0, st>>>((const FJob*)J); RET; }
int sio_getf(const void* J, int nj, int most, cudaStream_t st) { k_rowf<false><<<dim3((most + 3) / 4, nj), 256, 0, st>>>((const GFJob*)J); RET; }
int sio_putf(const void* J, int nj, int most, cudaStream_t st) { k_rowf<true><<<dim3((most + 3) / 4, nj), 256, 0, st>>>((const GFJob*)J); RET; }
int sio_means(const void* J, int nj, int most, cudaStream_t st) { k_means<<<dim3(most, 2 * nj), 256, 0, st>>>((const MJob*)J); RET; }
int sio_load5(const void* J, int nj, cudaStream_t st) { k_load5<<<dim3(16, nj), 128, 0, st>>>((const HJob*)J); RET; }
int sio_read5(const void* J, int nj, cudaStream_t st) { k_read5<<<dim3(16, nj), 128, 0, st>>>((const HJob*)J); RET; }
int sio_copy(const void* J, int nj, int most, cudaStream_t st) { k_copy<<<dim3((most + 4095) / 4096, nj), 256, 0, st>>>((const CJob*)J); RET; }
}
