// attnz: full attention of the speculative decode step (T new rows per slot, 8 query heads, 2 K/V heads of 256, int8 K/V) in two kernels.
// Replaces attnpreT8 + tri_attn _part8 + _merge + attnmix. Same math and bf16 rounding points, except that the prefix result is no longer rounded to bf16
// before the new rows are added.
//   part: block (chunk, slot, K/V head): queries from the in_proj output (norm, rope), K rows [c CH, min(len, (c+1) CH)) with tensor cores, partial sums.
//         Chunk 0 also appends the T new K/V rows at len .. len+T-1: they count once the caller advances len.
//   fin:  block (row, head): adds the partials and the causal tail over the new rows, applies the gate, writes the o_proj input.
// (attnz4 = attnz3 with the queries stored in operand order: one warp load = 512 contiguous bytes of shared memory instead of 8 rows that share the same banks. ATTNZ_SUMS = 1 or 4
// accumulators per query tile. Same math, state and interface.)
// Scores are bounded, |q k| / 16 <= c = |q| max(k_norm weight), so every query uses the fixed shift p = exp(s - c + 40): it cannot overflow in fp32 / bf16, there is
// no running maximum, and partial sums over K simply add up.
// Rows are streamed in rounds of 32 with asynchronous copies into two shared-memory buffers: the next round is in flight while the current one is computed. (Plain loads do not
// work here: the compiler sinks them next to their uses and every round pays the memory latency several times.)
// Layouts: K8 [B, 2, L, 256] bytes k + 128. V8 [B, 2, L/16, 8, 32, 16]: groups of 16 rows, 8 blocks of 32 dims, per lane (g = lane / 4, q = lane % 4) the bytes
// (dim 4 g + i, row 4 q + b) at 4 i + b: one 16-byte load per lane is a B operand of P V. SC [B, 2, L, 2] scales of K and V.
#pragma once
#include <cstdint>
#ifdef GDNZ_HOST
#include "../gdn-decode/cuda_host_shim.h"
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif
namespace attnz {
typedef __nv_bfloat16 bf;
typedef __half hf;
constexpr int XW = 5120, D = 256;   // x row: [q 256 | gate 256] x 8 | k 256 x 2 | v 256 x 2
constexpr float TOP = 40.f;
__device__ __forceinline__ float f(bf x) { return __bfloat162float(x); }
__device__ __forceinline__ bf b(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float rb(float x) { return f(b(x)); }
__device__ __forceinline__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float wsum(float x) { for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(~0u, x, o); return x; }
__device__ __forceinline__ float wmax(float x) { for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, o)); return x; }
#ifdef GDNZ_HOST
using emu::mma; using emu::mma_bf;
__device__ __forceinline__ uint32_t pkb(float lo, float hi) { return (uint32_t)__float2bfloat16(lo).x | (uint32_t)__float2bfloat16(hi).x << 16; }
__device__ __forceinline__ uint32_t i2h(uint32_t w, uint32_t sel) { const uint32_t h = __byte_perm(w, 0x66666666u, sel); const float a = _cvtsh_ss(h & 0xffff) - 1664.f, c = _cvtsh_ss(h >> 16) - 1664.f; return (uint32_t)_cvtss_sh(a, 0) | (uint32_t)_cvtss_sh(c, 0) << 16; }
__device__ __forceinline__ uint32_t i2b(uint32_t w, uint32_t sel) { const uint32_t h = __byte_perm(w, 0x66666666u, sel); return pkb(_cvtsh_ss(h & 0xffff) - 1664.f, _cvtsh_ss(h >> 16) - 1664.f); }
#else
#define ATTNZ_MMA(NAME, TY) __device__ __forceinline__ void NAME(float4& c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) { \
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." TY "." TY ".f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
               : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
ATTNZ_MMA(mma, "f16") ATTNZ_MMA(mma_bf, "bf16")
__device__ __forceinline__ uint32_t pkb(float lo, float hi) { const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<const uint32_t*>(&h); }
// two bytes u = v + 128 -> two exact values v. 0x6600 | u is 1536 + u in fp16 (last place 1), one byte permutation for both.
__device__ __forceinline__ uint32_t i2h(uint32_t w, uint32_t sel) { const uint32_t h = __byte_perm(w, 0x66666666u, sel), c = 0xE680E680u; const half2 r = __hadd2(*reinterpret_cast<const half2*>(&h), *reinterpret_cast<const half2*>(&c)); return *reinterpret_cast<const uint32_t*>(&r); }
__device__ __forceinline__ uint32_t i2b(uint32_t w, uint32_t sel) { const uint32_t h = i2h(w, sel); const float2 v = __half22float2(*reinterpret_cast<const half2*>(&h)); return pkb(v.x, v.y); }
#endif
constexpr uint32_t LO = 0x4140u, HI = 0x4342u;   // bytes 0,1 / 2,3 of a word
struct Args {
  const bf* x; const float* qn; const float* kn; const bf* ct; const bf* st; uint8_t* K8; uint8_t* V8; float* SC; const int* len; const int* delta;   // ct st [pos, 32]
  bf* KN; bf* VN; bf* Q; float* CQ; float* PA; float* DN; bf* O; const uint8_t* act;   // KN VN [B, T, 2, 256], Q [rows, 8, 256], CQ [rows, 8], PA [NC, B, 2, 4T, 256], DN [NC, B, 2, 4T]
  float knmax; int L, CH, NC, ns, T;
};
#ifdef GDNZ_HOST
using emu::cp16; using emu::cp_commit; using emu::cp_wait;
#define ATTNZ_DYN(name) static __align__(16) char name[1 << 17]
#else
#define ATTNZ_DYN(name) extern __shared__ __align__(16) char name[]
__device__ __forceinline__ void cp16(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
#define cp_wait(n) asm volatile("cp.async.wait_group %0;" :: "n"(n) : "memory")
#endif
constexpr int RW = 32;   // rows per round
struct Buf { uint8_t K[RW * D]; uint8_t V[RW * D]; float SC[RW][2]; };
#ifndef ATTNZ_SUMS
#define ATTNZ_SUMS 1
#endif
__device__ __forceinline__ uint32_t pkh(float lo, float hi) { const half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<const uint32_t*>(&h); }
template <int TM> struct Sm { uint4 QA[TM / 4][16][32]; Buf buf[2]; uint4 PB[TM / 4][2][32]; bf RT[TM][2][32]; float CS[4 * TM], RD[4][4 * TM]; };   // T 8: 53 KB, 3 blocks per SM
template <int N> __device__ __forceinline__ void allsum(float s[N]) {   // N block-of-32 sums side by side: the shuffles of different vectors do not wait for each other
#pragma unroll
  for (int o = 16; o; o >>= 1)
#pragma unroll
    for (int i = 0; i < N; i++) s[i] += __shfl_xor_sync(~0u, s[i], o);
}
// N vectors of 256 values, 8 per lane, given as raw bf16 words: rms norm * weight, rotation of the first 64 dims (rt[i] = cos, sin of the position of vector i, null: zero vector)
template <int N> __device__ __forceinline__ void normropeN(const uint4 z[N], const float wt[8], const bf (*const rt[N])[32], float v[N][8]) {
  const int ln = threadIdx.x & 31; float s[N];
#pragma unroll
  for (int i = 0; i < N; i++) { const uint32_t w[4] = {z[i].x, z[i].y, z[i].z, z[i].w}; s[i] = 0;
#pragma unroll
    for (int e = 0; e < 8; e++) { const uint32_t h = (w[e >> 1] >> (16 * (e & 1))) & 0xffff; bf y; *reinterpret_cast<uint16_t*>(&y) = (uint16_t)h; v[i][e] = f(y); s[i] += v[i][e] * v[i][e]; } }
  allsum<N>(s);
#pragma unroll
  for (int i = 0; i < N; i++) { const float r = rsqrtf(s[i] / D + 1e-6f);
#pragma unroll
    for (int e = 0; e < 8; e++) v[i][e] = rb(v[i][e] * r * wt[e]); }
#pragma unroll
  for (int i = 0; i < N; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) { const float y = __shfl_xor_sync(~0u, v[i][e], 4); if (ln < 8 && rt[i]) { const int j = (8 * ln + e) & 31; v[i][e] = rb(rb(v[i][e] * f(rt[i][0][j])) + rb((ln < 4 ? -y : y) * f(rt[i][1][j]))); } }
}
// -DATTNZ_CLK: thread 0 of every block adds up the cycles of each phase and writes them behind the used part of DN (diagnosis only; needs AttnState(TM=16))
#ifdef ATTNZ_CLK
#define CK(i) { const long long now_ = clock64(); ck[i] += (float)(now_ - ct_); ct_ = now_; }
#else
#define CK(i)
#endif
template <int TM, int MINB>
__global__ void __launch_bounds__(128, MINB) part(const Args a) {
  constexpr int MT = TM / 4, M = 4 * TM;   // query tiles of 16, queries m = 4 j + g
  ATTNZ_DYN(dyn); Sm<TM>& sm = *reinterpret_cast<Sm<TM>*>(dyn);
  const int u = blockIdx.x % (2 * a.ns), c = blockIdx.x / (2 * a.ns), r = u >> 1, kh = u & 1, t = threadIdx.x, ln = t & 31, w = t >> 5, g = ln >> 2, q = ln & 3, T = a.T;
  if (a.act && !a.act[r]) return;
#ifdef ATTNZ_CLK
  float ck[8] = {0, 0, 0, 0, 0, 0, 0, 0}; long long ct_ = clock64();
#endif
  const int n = a.len[r], k0 = c * a.CH; if (c && k0 >= n) return;
  const int ke = n < k0 + a.CH ? n : k0 + a.CH, ps = n + a.delta[r]; const size_t sh = (size_t)r * 2 + kh; uint8_t* K8 = a.K8 + sh * a.L * D; uint8_t* V8 = a.V8 + sh * a.L * D; float2* SC = reinterpret_cast<float2*>(a.SC) + sh * a.L; const bf* X = a.x + (size_t)r * T * XW;
  // ---- three groups of copies in flight: raw queries + rotation tables, round 0, round 1
#pragma unroll
  for (int i = 0; i < M / 4; i++) { const int e = t + 128 * i, m = e >> 5, j = m >> 2; if (j < T) cp16(reinterpret_cast<bf*>(sm.QA) + m * D + 8 * (e & 31), X + (size_t)j * XW + (kh * 4 + (m & 3)) * 512 + 8 * (e & 31)); }
  if (t < 8 * T) { const int j = t >> 3, i = t & 3; cp16(&sm.RT[j][(t >> 2) & 1][8 * i], ((t & 4) ? a.st : a.ct) + (size_t)(ps + j) * 32 + 8 * i); }
  cp_commit();
  auto fetch = [&](int k, int b_) { Buf& y = sm.buf[b_];   // rows k .. k + 31, contiguous 512 bytes per warp and copy
#pragma unroll
    for (int i = 0; i < 4; i++) { const int e = (t + 128 * i) * 16; cp16(y.K + e, K8 + (size_t)k * D + e); cp16(y.V + e, V8 + (size_t)k * D + e); }
    if (t < 16) cp16(&y.SC[2 * t], SC + k + 2 * t);
    cp_commit(); };
  fetch(k0, 0); const bool two = k0 + RW < ke; if (two) fetch(k0 + RW, 1); else cp_commit();
  uint4 nk[TM / 4], nv[TM / 4]; const float4 w0 = reinterpret_cast<const float4*>(a.qn)[2 * ln], w1 = reinterpret_cast<const float4*>(a.qn)[2 * ln + 1], w2 = reinterpret_cast<const float4*>(a.kn)[2 * ln], w3 = reinterpret_cast<const float4*>(a.kn)[2 * ln + 1];
  const float wq[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w}, wk[8] = {w2.x, w2.y, w2.z, w2.w, w3.x, w3.y, w3.z, w3.w};
  if (c == 0) {
#pragma unroll
    for (int i = 0; i < TM / 4; i++) { const int j = w + 4 * i; if (j < T) { const bf* p = X + (size_t)j * XW + 4096 + kh * D + 8 * ln; nk[i] = *reinterpret_cast<const uint4*>(p); nv[i] = *reinterpret_cast<const uint4*>(p + 512); } } }
  cp_wait(2); __syncthreads(); CK(0)   // first memory trip
  {   // ---- queries in place: raw bf16 -> normalized, rotated, fp16; one warp per query, all TM queries of a warp side by side
    uint4 z[TM]; const bf (*rt[TM])[32]; float v[TM][8], s2[TM];
#pragma unroll
    for (int i = 0; i < TM; i++) { const int m = w + 4 * i, j = m >> 2; z[i] = j < T ? reinterpret_cast<const uint4*>(sm.QA)[m * 32 + ln] : make_uint4(0, 0, 0, 0); rt[i] = j < T ? sm.RT[j] : nullptr; }
    __syncthreads();   // every warp has its raw queries in registers: the memory is reused for the operand order
    normropeN<TM>(z, wq, rt, v);
#pragma unroll
    for (int i = 0; i < TM; i++) { const int m = w + 4 * i; s2[i] = 0;   // value (query m, dim d) -> tile m / 16, step d / 64 * 4 + d % 16 / 4, lane (m % 8, d % 64 / 16), word (m / 8 % 2) + 2 (d / 2 % 2)
#pragma unroll
      for (int e = 0; e < 8; e += 2) { const int d = 8 * ln + e; reinterpret_cast<uint32_t*>(&sm.QA[m >> 4][(d >> 6) * 4 + ((d >> 2) & 3)][(m & 7) * 4 + ((d >> 4) & 3)])[((m >> 3) & 1) + 2 * ((d >> 1) & 1)] = pkh(v[i][e], v[i][e + 1]); s2[i] += v[i][e] * v[i][e] + v[i][e + 1] * v[i][e + 1]; } }
    allsum<TM>(s2);
#pragma unroll
    for (int i = 0; i < TM; i++) { const int m = w + 4 * i, j = m >> 2, h = kh * 4 + (m & 3); const float c_ = sqrtf(s2[i]) * a.knmax * (D / 256.f); if (!ln) sm.CS[m] = c_;
      if (c == 0 && j < T) { const size_t row = (size_t)r * T + j; if (!ln) a.CQ[row * 8 + h] = c_; *reinterpret_cast<uint4*>(a.Q + (row * 8 + h) * D + 8 * ln) = make_uint4(pkb(v[i][0], v[i][1]), pkb(v[i][2], v[i][3]), pkb(v[i][4], v[i][5]), pkb(v[i][6], v[i][7])); } }
  }
  if (c == 0) {   // ---- append the new K/V rows
    constexpr int NN = TM / 4; const bf (*rt[NN])[32]; float k[NN][8], v[NN][8], km[NN], vm[NN];
#pragma unroll
    for (int i = 0; i < NN; i++) { const int j = w + 4 * i; if (j >= T) nk[i] = nv[i] = make_uint4(0, 0, 0, 0); rt[i] = j < T ? sm.RT[j] : nullptr; }
    normropeN<NN>(nk, wk, rt, k);
#pragma unroll
    for (int i = 0; i < NN; i++) { const uint32_t vw[4] = {nv[i].x, nv[i].y, nv[i].z, nv[i].w}; km[i] = vm[i] = 0;
#pragma unroll
      for (int e = 0; e < 8; e++) { bf y; *reinterpret_cast<uint16_t*>(&y) = (uint16_t)(vw[e >> 1] >> (16 * (e & 1))); v[i][e] = f(y); km[i] = fmaxf(km[i], fabsf(k[i][e])); vm[i] = fmaxf(vm[i], fabsf(v[i][e])); } }
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
      for (int i = 0; i < NN; i++) { km[i] = fmaxf(km[i], __shfl_xor_sync(~0u, km[i], o)); vm[i] = fmaxf(vm[i], __shfl_xor_sync(~0u, vm[i], o)); }
#pragma unroll
    for (int i = 0; i < NN; i++) { const int j = w + 4 * i, pos = n + j; if (j >= T) continue; const float ka = fmaxf(km[i], 1e-8f) / 127.f, va = fmaxf(vm[i], 1e-8f) / 127.f; const size_t o = (((size_t)r * T + j) * 2 + kh) * D + 8 * ln;
      *reinterpret_cast<uint4*>(a.KN + o) = make_uint4(pkb(k[i][0], k[i][1]), pkb(k[i][2], k[i][3]), pkb(k[i][4], k[i][5]), pkb(k[i][6], k[i][7])); *reinterpret_cast<uint4*>(a.VN + o) = nv[i]; if (pos >= a.L) continue;
      uint8_t* V = V8 + (size_t)(pos >> 4) * 4096 + (ln >> 2) * 512;   // dims 8 ln .. 8 ln + 7 lie in dim block ln / 4
#pragma unroll
      for (int e = 0; e < 8; e++) { K8[(size_t)pos * D + 8 * ln + e] = (uint8_t)((int)fminf(fmaxf(rintf(k[i][e] / ka), -127.f), 127.f) + 128); const int d = 8 * (ln & 3) + e; V[((d >> 2) * 4 + ((pos & 15) >> 2)) * 16 + (d & 3) * 4 + (pos & 3)] = (uint8_t)((int)fminf(fmaxf(rintf(v[i][e] / va), -127.f), 127.f) + 128); }
      if (!ln) SC[pos] = make_float2(ka, va); }
  }
  CK(1) cp_wait(1); __syncthreads(); CK(2)   // queries and round 0 ready
  float4 acc[MT][8]; float den[MT][2], cs[MT][2];
#pragma unroll
  for (int m = 0; m < MT; m++) { den[m][0] = den[m][1] = 0; cs[m][0] = TOP - sm.CS[16 * m + g]; cs[m][1] = TOP - sm.CS[16 * m + g + 8];
#pragma unroll
    for (int i = 0; i < 8; i++) acc[m][i] = make_float4(0, 0, 0, 0); }
  const int kt = w >> 1, s = w & 1;   // this warp scores the 8 rows 16 kt + 2 s + {0, 1, 4, 5, 8, 9, 12, 13} and accumulates V dims 64 w .. 64 w + 63
  for (int k = k0, ib = 0; k < ke; k += RW, ib ^= 1) {
    const Buf& y = sm.buf[ib]; const int row = k + 16 * kt + 4 * q + 2 * s; const uint8_t* kp = y.K + (16 * kt + 4 * (g >> 1) + 2 * s + (g & 1)) * D + 16 * q; float4 sc[MT], sp[MT][ATTNZ_SUMS];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int e = 0; e < ATTNZ_SUMS; e++) sp[m][e] = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < 4; i++) { const uint4 kv = *reinterpret_cast<const uint4*>(kp + 64 * i); const uint32_t kw[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
      for (int e = 0; e < 4; e++) { const uint32_t b0 = i2h(kw[e], LO), b1 = i2h(kw[e], HI);
#pragma unroll
        for (int m = 0; m < MT; m++) { const uint4 A = sm.QA[m][4 * i + e][ln]; mma(sp[m][e % ATTNZ_SUMS], A.x, A.y, A.z, A.w, b0, b1); } } }
#pragma unroll
    for (int m = 0; m < MT; m++) if constexpr (ATTNZ_SUMS == 1) sc[m] = sp[m][0]; else sc[m] = make_float4((sp[m][0].x + sp[m][1].x) + (sp[m][2].x + sp[m][3].x), (sp[m][0].y + sp[m][1].y) + (sp[m][2].y + sp[m][3].y), (sp[m][0].z + sp[m][1].z) + (sp[m][2].z + sp[m][3].z), (sp[m][0].w + sp[m][1].w) + (sp[m][2].w + sp[m][3].w));
    const float4 sv = *reinterpret_cast<const float4*>(&y.SC[16 * kt + 4 * q + 2 * s]); const float f0 = sv.x * 0.0625f, f1 = sv.z * 0.0625f; const bool ok0 = row < ke, ok1 = row + 1 < ke;
#pragma unroll
    for (int m = 0; m < MT; m++) {
      const float p0 = ok0 ? expf(sc[m].x * f0 + cs[m][0]) : 0.f, p1 = ok1 ? expf(sc[m].y * f1 + cs[m][0]) : 0.f, p2 = ok0 ? expf(sc[m].z * f0 + cs[m][1]) : 0.f, p3 = ok1 ? expf(sc[m].w * f1 + cs[m][1]) : 0.f;
      den[m][0] += p0 + p1; den[m][1] += p2 + p3; reinterpret_cast<uint2*>(&sm.PB[m][kt][ln])[s] = make_uint2(pkb(ok0 ? p0 * sv.y : 0.f, ok1 ? p1 * sv.w : 0.f), pkb(ok0 ? p2 * sv.y : 0.f, ok1 ? p3 * sv.w : 0.f)); }
    CK(3) __syncthreads(); CK(4)
#pragma unroll
    for (int e2 = 0; e2 < 2; e2++) { uint4 A[MT];
#pragma unroll
      for (int m = 0; m < MT; m++) A[m] = sm.PB[m][e2][ln];
#pragma unroll
      for (int i = 0; i < 2; i++) { const uint4 z = *reinterpret_cast<const uint4*>(y.V + e2 * 4096 + (2 * w + i) * 512 + ln * 16); const uint32_t wv[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
        for (int e = 0; e < 4; e++) { const uint32_t b0 = i2b(wv[e], LO), b1 = i2b(wv[e], HI);
#pragma unroll
          for (int m = 0; m < MT; m++) mma_bf(acc[m][4 * i + e], A[m].x, A[m].y, A[m].z, A[m].w, b0, b1); } } }
    CK(5) if (k + RW < ke) { cp_wait(0); __syncthreads(); CK(6) if (k + 2 * RW < ke) fetch(k + 2 * RW, ib); }   // next round has arrived, everybody is done with this buffer: refill it
  }
  // ---- partial sums: query rows g, g + 8; dims 64 w + 32 i + 8 q + 4 b + e
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int e = 0; e < 2; e++) { const int qy = 16 * m + g + 8 * e; float v = den[m][e]; v += __shfl_xor_sync(~0u, v, 1); v += __shfl_xor_sync(~0u, v, 2); if (!q) sm.RD[w][qy] = v;
      if (qy < 4 * T) { float* o = a.PA + (((size_t)c * 2 * a.ns + u) * 4 * T + qy) * D + 64 * w + 8 * q;
#pragma unroll
        for (int i = 0; i < 2; i++) { const float4* y = &acc[m][4 * i]; reinterpret_cast<float4*>(o + 32 * i)[0] = e ? make_float4(y[0].z, y[1].z, y[2].z, y[3].z) : make_float4(y[0].x, y[1].x, y[2].x, y[3].x); reinterpret_cast<float4*>(o + 32 * i)[1] = e ? make_float4(y[0].w, y[1].w, y[2].w, y[3].w) : make_float4(y[0].y, y[1].y, y[2].y, y[3].y); } } }
  __syncthreads();
  if (t < 4 * T) a.DN[((size_t)c * 2 * a.ns + u) * 4 * T + t] = sm.RD[0][t] + sm.RD[1][t] + sm.RD[2][t] + sm.RD[3][t];
#ifdef ATTNZ_CLK
  CK(7) if (t == 0) { float* o = a.DN + ((size_t)a.NC * 2 * a.ns) * 4 * T + ((size_t)c * 2 * a.ns + u) * 9;   // first trip, queries + append, wait round 0, scores, barrier, V, wait next round, fetch + end, rounds
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = ck[i]; o[8] = (float)((ke - k0 + RW - 1) / RW); }
#endif
}
__global__ void __launch_bounds__(256) fin(const Args a) {   // all loads are issued before the first use: up to 8 partials at once
  __shared__ float RD[8][8]; const int row = blockIdx.x >> 3, h = blockIdx.x & 7, t = threadIdx.x, kh = h >> 2, T = a.T, r = row / T, j = row % T; if (a.act && !a.act[r]) return;
  const int nc = (a.len[r] + a.CH - 1) / a.CH; const size_t nw = ((size_t)r * T * 2 + kh) * D + t, qi = 4 * j + (h & 3); auto pe = [&](int c) { return ((size_t)c * 2 * a.ns + 2 * r + kh) * 4 * T + qi; };
  bf kn[8], vn[8]; float pa[8], dn[8];
#pragma unroll
  for (int i = 0; i < 8; i++) { kn[i] = i <= j ? a.KN[nw + (size_t)i * 2 * D] : b(0.f); vn[i] = i <= j ? a.VN[nw + (size_t)i * 2 * D] : b(0.f); pa[i] = i < nc ? a.PA[pe(i) * D + t] : 0.f; dn[i] = i < nc ? a.DN[pe(i)] : 0.f; }
  const float q = f(a.Q[((size_t)row * 8 + h) * D + t]), cs = TOP - a.CQ[(size_t)row * 8 + h], gt = f(a.x[(size_t)row * XW + h * 512 + 256 + t]); float s[8];
#pragma unroll
  for (int i = 0; i < 8; i++) s[i] = q * f(kn[i]);
#pragma unroll
  for (int n = 8, o = 16, z = 0; n > 1; n >>= 1, o >>= 1, z++)   // 8 sums at once: after 3 steps lane l holds a part of sum l >> 2
#pragma unroll
    for (int i = 0; i < n / 2; i++) { const bool up = (t & 31) & o; const float snd = up ? s[i] : s[i + n / 2], kp = up ? s[i + n / 2] : s[i]; s[i] = kp + __shfl_xor_sync(~0u, snd, o); }
  s[0] += __shfl_xor_sync(~0u, s[0], 2); s[0] += __shfl_xor_sync(~0u, s[0], 1); if (!(t & 3)) RD[t >> 5][(t & 31) >> 2] = s[0];
  float num = 0, den = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) { num += pa[i]; den += dn[i]; }
  for (int c = 8; c < nc; c++) { num += a.PA[pe(c) * D + t]; den += a.DN[pe(c)]; }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; i++) if (i <= j) { float e = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) e += RD[k][i];
    e = expf(e * 0.0625f + cs); den += e; num += e * f(vn[i]); }
  a.O[(size_t)row * 2048 + h * D + t] = b(rb(num / den) * rb(sig(gt)));
}
#ifdef GDNZ_HOST
inline int go(const Args& a, int, cudaStream_t) { const int N = a.NC * 2 * a.ns; if (a.T <= 4) emu::run(N, [&] { part<4, 1>(a); }); else if (a.T <= 8) emu::run(N, [&] { part<8, 1>(a); }); else return -1; emu::run(a.ns * a.T * 8, [&] { fin(a); }, 256); return 0; }
#else
template <int TM, int MINB> inline void lp(const Args& a, int N, cudaStream_t st) { cudaFuncSetAttribute(part<TM, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Sm<TM>)); part<TM, MINB><<<N, 128, sizeof(Sm<TM>), st>>>(a); }   // more than 48 KB needs the opt-in; no static flag: the linker would share it between all libraries of the process
inline int go(const Args& a, int minb, cudaStream_t st) {
  const int N = a.NC * 2 * a.ns;   // chunks beyond len return at once
  if (a.T <= 4) { if (minb == 1) lp<4, 1>(a, N, st); else if (minb == 2) lp<4, 2>(a, N, st); else lp<4, 3>(a, N, st); } else if (a.T <= 8) { if (minb == 1) lp<8, 1>(a, N, st); else if (minb == 2) lp<8, 2>(a, N, st); else lp<8, 3>(a, N, st); } else return -1;
  fin<<<a.ns * a.T * 8, 256, 0, st>>>(a); const cudaError_t e = cudaGetLastError(); return e == cudaSuccess ? 0 : 1000 + (int)e;
}
#endif
}  // namespace attnz
