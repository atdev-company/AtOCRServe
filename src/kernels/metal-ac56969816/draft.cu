// Merged kernels of the block drafter (src/drafter.py, rope variant), decode path of src/zb/system/hooks.py _draft_rope:
//   dsetup: x = [emb(tok) + pos0 ; mask + pos_i], n = RMSNorm(x) * w                                         replaces ~8 launches
//   dattn:  y = [q | k | v] of the block rows (one product) -> q/k norm, rope, attention of the K block rows over the valid ring rows (stamp in [len - C, len)) and the block rows themselves -> o [rows][1024]
//           replaces q/k norms and ropes, four index writes, five mask kernels and flash-attention. Block rows are NOT written into the ring: nobody reads them after this step.
//   dnorm:  x + o, RMSNorm of the rows 1 .. T-1 of every slot, packed for the head search                    replaces add, norm and gather
// Slots with act = 0 are skipped (their rows keep old finite values, nobody reads their drafts).
// One block = (slot, head) with 4 warps. Ring rows are copied asynchronously into shared memory while the block rows are normalised; everything after that runs on tensor cores.
#include "prim.h"
#define pk pack
DI u32 pk1(float x) { return pk(x, 0.f) & 0xffffu; }

__global__ void __launch_bounds__(256) dsetup(const u16* __restrict__ emb, const long long* __restrict__ tok, const float* __restrict__ pos0, const u16* __restrict__ rest, const float* __restrict__ w, u16* __restrict__ x, u16* __restrict__ n, int K, int R) {   // rest [K - 1][1024]: bf16(mask + pos_i)
  const int l = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5); if (row >= R) return; const int i = row % K; const size_t o = (size_t)row * 1024; float v[32], a = 0; const u16* s = i ? rest + (size_t)(i - 1) * 1024 : emb + (size_t)tok[row / K] * 1024; uint4 q[4];
#pragma unroll
  for (int c = 0; c < 4; c++) q[c] = reinterpret_cast<const uint4*>(s)[c * 32 + l];
#pragma unroll
  for (int c = 0; c < 4; c++) { const float4 *p = reinterpret_cast<const float4*>(pos0) + (c * 32 + l) * 2; const float4 p0 = i ? make_float4(0, 0, 0, 0) : p[0], p1 = i ? p0 : p[1]; const float e[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w}; u32* z = reinterpret_cast<u32*>(&q[c]);
#pragma unroll
    for (int d = 0; d < 4; d++) { if (!i) z[d] = pk(bl(z[d]) + e[2 * d], bh(z[d]) + e[2 * d + 1]); v[c * 8 + 2 * d] = bl(z[d]); v[c * 8 + 2 * d + 1] = bh(z[d]); }
    reinterpret_cast<uint4*>(x + o)[c * 32 + l] = q[c]; }
#pragma unroll
  for (int c = 0; c < 32; c++) a += v[c] * v[c];
  a = rsqrtf(wsum(a) * (1.f / 1024) + 1e-6f);
#pragma unroll
  for (int c = 0; c < 4; c++) { const float4* p = reinterpret_cast<const float4*>(w) + (c * 32 + l) * 2; const float4 p0 = p[0], p1 = p[1]; const float e[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w}; u32 z[4];
#pragma unroll
    for (int d = 0; d < 4; d++) z[d] = pk(v[c * 8 + 2 * d] * a * e[2 * d], v[c * 8 + 2 * d + 1] * a * e[2 * d + 1]);
    reinterpret_cast<uint4*>(n + o)[c * 32 + l] = make_uint4(z[0], z[1], z[2], z[3]); }
}

constexpr int NK = 80, HD = 128;      // key rows in shared memory: ring rows, then the block rows, padded to 5 tiles
// 256-byte rows, 16-byte chunk c of row r at slot c ^ (r & 7): the 8 rows of an ldmatrix block lie in 8 different bank groups
DI int sw(int r, int c) { return r * 16 + (c ^ (r & 7)); }
__global__ void __launch_bounds__(256) dnorm(const u16* __restrict__ x, const u16* __restrict__ o, const float* __restrict__ w, u16* __restrict__ n, int K, int T, int R) {   // R = slots * (T - 1) output rows
  const int l = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5); if (row >= R) return; const size_t src = (size_t)(row / (T - 1) * K + row % (T - 1) + 1) * 1024, dst = (size_t)row * 1024; float v[32], a = 0;
#pragma unroll
  for (int c = 0; c < 4; c++) { const uint4 p = reinterpret_cast<const uint4*>(x + src)[c * 32 + l], q = reinterpret_cast<const uint4*>(o + src)[c * 32 + l]; const u32 e[4] = {p.x, p.y, p.z, p.w}, f[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int d = 0; d < 4; d++) { const u32 z = pk(bl(e[d]) + bl(f[d]), bh(e[d]) + bh(f[d])); v[c * 8 + 2 * d] = bl(z); v[c * 8 + 2 * d + 1] = bh(z); } }
#pragma unroll
  for (int c = 0; c < 32; c++) a += v[c] * v[c];
  a = rsqrtf(wsum(a) * (1.f / 1024) + 1e-6f);
#pragma unroll
  for (int c = 0; c < 4; c++) { const float4* p = reinterpret_cast<const float4*>(w) + (c * 32 + l) * 2; const float4 p0 = p[0], p1 = p[1]; const float e[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w}; u32 z[4];
#pragma unroll
    for (int d = 0; d < 4; d++) z[d] = pk(v[c * 8 + 2 * d] * a * e[2 * d], v[c * 8 + 2 * d + 1] * a * e[2 * d + 1]);
    reinterpret_cast<uint4*>(n + dst)[c * 32 + l] = make_uint4(z[0], z[1], z[2], z[3]); }
}
struct DArg { const u16 *y, *rk, *rv; const int *stamp, *len; const float *rc, *rs, *qw, *kw; u16* o; const bool* act; int RL, C; };
template <int K>
__global__ void __launch_bounds__(128, 3) dattn(DArg a) {
  __shared__ __align__(1024) uint4 KS[NK * 16], VS[NK * 16]; __shared__ __align__(128) uint4 QS[8 * 16]; __shared__ __align__(16) u16 PS[8 * NK]; __shared__ float red[4][2 * K], mx[4][8], sm[4][8]; __shared__ unsigned char ok[NK];
  const int t = threadIdx.x, l = t & 31, w = t >> 5, s = blockIdx.x >> 3, h = blockIdx.x & 7, len = a.len[s]; const int RL = a.RL; if (a.act && !a.act[s]) return;
  // ---- ring rows on their way
  const size_t base = (size_t)s * RL * 1024 + h * HD;
#pragma unroll 1
  for (int q = t; q < RL * 32; q += 128) { const int v = q >= RL * 16, z = v ? q - RL * 16 : q, r = z >> 4, c = z & 15; cpa((v ? VS : KS) + sw(r, c), (v ? a.rv : a.rk) + base + (size_t)r * 1024 + c * 8); }
  cpa_commit();
  if (t < NK) { bool g = false; if (t < RL) { const int p = a.stamp[(size_t)s * RL + t]; g = p >= len - a.C && p < len; } else g = t < RL + K; ok[t] = g; }
  // ---- block rows: one dimension per thread
  float q[K], k[K]; u16 v[K]; const u16* y = a.y + (size_t)s * K * 3072 + h * HD + t;
#pragma unroll
  for (int r = 0; r < K; r++) { q[r] = bl(y[(size_t)r * 3072]); k[r] = bl(y[(size_t)r * 3072 + 1024]); v[r] = y[(size_t)r * 3072 + 2048]; }
#pragma unroll
  for (int r = 0; r < K; r++) { const float x = wsum(q[r] * q[r]), z = wsum(k[r] * k[r]); if (l == 0) { red[w][r] = x; red[w][K + r] = z; } }
  __syncthreads(); const float qw = a.qw[t], kw = a.kw[t]; auto at = [&](uint4* p, int r, int d) -> u16& { return reinterpret_cast<u16*>(p + sw(r, d >> 3))[d & 7]; };
#pragma unroll
  for (int r = 0; r < K; r++) { const float x = red[0][r] + red[1][r] + red[2][r] + red[3][r], z = red[0][K + r] + red[1][K + r] + red[2][K + r] + red[3][K + r];
    q[r] = bl(pk1(q[r] * rsqrtf(x * (1.f / HD) + 1e-6f) * qw)); k[r] = bl(pk1(k[r] * rsqrtf(z * (1.f / HD) + 1e-6f) * kw)); at(QS, r, t) = pk1(q[r]); at(KS, RL + r, t) = pk1(k[r]); at(VS, RL + r, t) = v[r]; }
  __syncthreads(); const int o = t ^ 64; const float sg = t < 64 ? -1.f : 1.f;
#pragma unroll
  for (int r = 0; r < K; r++) { const size_t p = (size_t)(len + r) * HD + t; const float cs = a.rc[p], sn = a.rs[p] * sg; q[r] = q[r] * cs + bl(at(QS, r, o)) * sn; k[r] = k[r] * cs + bl(at(KS, RL + r, o)) * sn; }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < K; r++) { at(QS, r, t) = pk1(q[r]); at(KS, RL + r, t) = pk1(k[r]); }
  if (K < 8 && t < (8 - K) * 16) QS[K * 16 + t] = make_uint4(0, 0, 0, 0);
  for (int z = t; z < (NK - RL - K) * 16; z += 128) { KS[(RL + K) * 16 + z] = make_uint4(0, 0, 0, 0); VS[(RL + K) * 16 + z] = make_uint4(0, 0, 0, 0); }
  cpa_wait(); __syncthreads();
  // ---- scores: warp w takes key tile w (and warp 0 tile 4), all 128 dimensions
  const int r8 = l & 7, q4 = l >> 3; float c[2][4];
#pragma unroll
  for (int i = 0; i < 8; i++) c[i >> 2][i & 3] = 0.f;
  const int nt = w == 0 ? 2 : 1; auto kt = [&](int i) { return i ? 4 : w; };
#pragma unroll
  for (int d = 0; d < 8; d++) { u32 b[2]; ld2(b[0], b[1], sh(QS + sw(r8, d * 2 + (q4 & 1))));
#pragma unroll
    for (int i = 0; i < 2; i++) if (i < nt) { u32 x[4]; ld4(x[0], x[1], x[2], x[3], sh(KS + sw(kt(i) * 16 + (q4 & 1) * 8 + r8, d * 2 + (q4 >> 1)))); hmma(c[i], x[0], x[1], x[2], x[3], b[0], b[1]); } }
  const int g = l >> 2, j = l & 3; const float sc = 0.08838834764831845f * 1.4426950408889634f; float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
  for (int i = 0; i < 2; i++) { const bool e0 = i < nt && ok[kt(i) * 16 + g], e1 = i < nt && ok[kt(i) * 16 + g + 8]; c[i][0] = e0 ? c[i][0] * sc : -INFINITY; c[i][1] = e0 ? c[i][1] * sc : -INFINITY; c[i][2] = e1 ? c[i][2] * sc : -INFINITY; c[i][3] = e1 ? c[i][3] * sc : -INFINITY; m0 = fmaxf(m0, fmaxf(c[i][0], c[i][2])); m1 = fmaxf(m1, fmaxf(c[i][1], c[i][3])); }
#pragma unroll
  for (int d = 4; d < 32; d <<= 1) { m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, d)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, d)); }
  if (g == 0) { mx[w][2 * j] = m0; mx[w][2 * j + 1] = m1; }
  __syncthreads(); m0 = fmaxf(fmaxf(mx[0][2 * j], mx[1][2 * j]), fmaxf(mx[2][2 * j], mx[3][2 * j])); m1 = fmaxf(fmaxf(mx[0][2 * j + 1], mx[1][2 * j + 1]), fmaxf(mx[2][2 * j + 1], mx[3][2 * j + 1])); float s0 = 0, s1 = 0;
#pragma unroll
  for (int i = 0; i < 2; i++) if (i < nt) { const int k0 = kt(i) * 16 + g; const float p0 = ex2(c[i][0] - m0), p1 = ex2(c[i][1] - m1), p2 = ex2(c[i][2] - m0), p3 = ex2(c[i][3] - m1); s0 += p0 + p2; s1 += p1 + p3; PS[2 * j * NK + k0] = pk1(p0); PS[(2 * j + 1) * NK + k0] = pk1(p1); PS[2 * j * NK + k0 + 8] = pk1(p2); PS[(2 * j + 1) * NK + k0 + 8] = pk1(p3); }
#pragma unroll
  for (int d = 4; d < 32; d <<= 1) { s0 += __shfl_xor_sync(~0u, s0, d); s1 += __shfl_xor_sync(~0u, s1, d); }
  if (g == 0) { sm[w][2 * j] = s0; sm[w][2 * j + 1] = s1; }
  __syncthreads();
  // ---- values: warp w takes 32 of the 128 dimensions, all 5 key tiles
  s0 = 1.f / (sm[0][2 * j] + sm[1][2 * j] + sm[2][2 * j] + sm[3][2 * j]); s1 = 1.f / (sm[0][2 * j + 1] + sm[1][2 * j + 1] + sm[2][2 * j + 1] + sm[3][2 * j + 1]);
#pragma unroll
  for (int i = 0; i < 8; i++) c[i >> 2][i & 3] = 0.f;
#pragma unroll
  for (int i = 0; i < 5; i++) { u32 b[2]; ld2(b[0], b[1], sh(PS + r8 * NK + i * 16 + (q4 & 1) * 8));
#pragma unroll
    for (int d = 0; d < 2; d++) { u32 x[4]; ld4t(x[0], x[1], x[2], x[3], sh(VS + sw(i * 16 + (q4 >> 1) * 8 + r8, (w * 2 + d) * 2 + (q4 & 1)))); hmma(c[d], x[0], x[1], x[2], x[3], b[0], b[1]); } }
  __syncthreads();      // the query rows are used up: their space takes the output rows
#pragma unroll
  for (int d = 0; d < 2; d++) { const int e = w * 32 + d * 16 + g; if (2 * j < K) { at(QS, 2 * j, e) = pk1(c[d][0] * s0); at(QS, 2 * j, e + 8) = pk1(c[d][2] * s0); } if (2 * j + 1 < K) { at(QS, 2 * j + 1, e) = pk1(c[d][1] * s1); at(QS, 2 * j + 1, e + 8) = pk1(c[d][3] * s1); } }
  __syncthreads();
  if (t < K * 16) { const int r = t >> 4, d = t & 15; *reinterpret_cast<uint4*>(a.o + ((size_t)s * K + r) * 1024 + h * HD + d * 8) = QS[sw(r, d)]; }
}
extern "C" {
int d_setup(const void* emb, const void* tok, const void* pos0, const void* rest, const void* w, void* x, void* n, int K, int R, cudaStream_t s) { LAUNCH(dsetup, (R + 7) / 8, 256, 0, s, (const u16*)emb, (const long long*)tok, (const float*)pos0, (const u16*)rest, (const float*)w, (u16*)x, (u16*)n, K, R); return LAST_ERROR; }
int d_norm(const void* x, const void* o, const void* w, void* n, int K, int T, int R, cudaStream_t s) { LAUNCH(dnorm, (R + 7) / 8, 256, 0, s, (const u16*)x, (const u16*)o, (const float*)w, (u16*)n, K, T, R); return LAST_ERROR; }
int d_attn(int K, int B, const DArg* a, cudaStream_t s) { if (a->RL + K > NK) return -1; if (K == 4) { LAUNCH((dattn<4>), B * 8, 128, 0, s, *a); } else if (K == 8) { LAUNCH((dattn<8>), B * 8, 128, 0, s, *a); } else return -2; return LAST_ERROR; }
}
