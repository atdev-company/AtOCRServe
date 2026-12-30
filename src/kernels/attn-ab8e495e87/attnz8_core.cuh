// attnz: full attention of the speculative decode step (T new rows per slot, 8 query heads, 2 K/V heads of 256, int8 K/V) in two kernels.
// Replaces attnpreT8 + tri_attn _part8 + _merge + attnmix. Same math and bf16 rounding points, except that the prefix result is no longer rounded to bf16
// before the new rows are added.
//   part: block (chunk, slot, K/V head): queries from the in_proj output (norm, rope), K rows [c CH, min(len, (c+1) CH)) with tensor cores, partial sums.
//         Chunk 0 also appends the T new K/V rows at len .. len+T-1: they count once the caller advances len.
//   fin:  block (row, head): adds the partials and the causal tail over the new rows, applies the gate, writes the o_proj input.
// (attnz6, metal area, 2026-12-22 = the attention author's attnz4 without the second launch.  Chunk 0 scores the T new rows against each other after its last round (tensor cores, bf16 rows as fin read them, causal mask), then every
// block stores its partial sums and counts itself; the last one of a slot and K/V head adds the sums in chunk order, applies the gate and writes O.  One chunk only: straight from the registers.  The scheme is that of attnf_core.cuh.
// The counters live in CQ, which nobody else uses any more (zero before and after every call); Q is not written.  Math as part + fin; the weights of the new rows are fp16 numbers relative to the
// largest of them (11 bits; with bf16 weights the output error rose from 2.2e-3 to 2.7e-3, because the newest rows carry much of the weight).)
// (attnz8 = attnz7 with even pieces and the longest pieces first: block i takes the i-th piece in the order of falling length, which it works out from `len` itself.  Pieces depend on the slot's own length only, the order changes no result.)
// (attnz7 = attnz6 with fewer memory trips one after the other: the slot's numbers in one trip, the partial sums of a chunk all requested before the first is added, whole words where eight new bytes lie next to each other;
// ATTNZ_EVEN: a slot's rows are cut into equal pieces of about CH rows, a function of the slot's own length only.)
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
#include "../../gdn-decode/cuda_host_shim.h"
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
template <int TM> struct Sm { uint4 QA[TM / 4][16][32]; Buf buf[2]; uint4 PB[TM / 4][2][32]; bf RT[TM][2][32]; float CS[4 * TM], RD[4][4 * TM]; int last; };   // T 8: 53 KB, 3 blocks per SM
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
#define CKW if (t == 0) { float* o_ = a.DN + ((size_t)a.NC * 2 * a.ns) * 4 * T + ((size_t)c * 2 * a.ns + u) * 13; ck[12] = (float)((ke - k0 + RW - 1) / RW); for (int i = 0; i < 13; i++) o_[i] = ck[i]; }   // first trip, queries + append, wait round 0, scores, barrier, V, wait next round, fetch + end, new rows, store + count, sums, gate + output, rounds
#else
#define CK(i)
#define CKW
#endif
// Piece `it` of all pieces (slot, part of its rows) in the order of falling length, equal lengths by slot.  H: shared scratch of 288 + 20 ints.  Returns false when there are fewer pieces.
#ifdef GDNZ_HOST
inline int shfl_at(int v, int l) { struct In { int v, l; } i{v, l}; int r; emu::collect(301, &i, 8, &r, 4, [](emu::Warp& w) { for (int k = 0; k < 32; k++) *(int*)w.out[k] = ((In*)w.in[((In*)w.in[k])->l])->v; }); return r; }
#else
__device__ __forceinline__ int shfl_at(int v, int l) { return __shfl_sync(~0u, v, l); }
#endif
__device__ __forceinline__ int scan32(int x) { const int ln = threadIdx.x & 31;   // sum over lanes 0 .. ln
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int y = shfl_at(x, (ln - o) & 31); if (ln >= o) x += y; } return x; }
template <int NR> __device__ __forceinline__ void scan128(const int x[NR], int ex[NR], int* tot) {   // exclusive sums over NR rows of 128 values, one per thread
  const int ln = threadIdx.x & 31, w = threadIdx.x >> 5; int s[NR];
#pragma unroll
  for (int i = 0; i < NR; i++) { s[i] = scan32(x[i]); if (ln == 31) tot[i * 4 + w] = s[i]; }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < NR; i++) { int b = 0;
#pragma unroll
    for (int k = 0; k < i * 4 + 4; k++) { const int v = tot[k]; if (k < i * 4 + w) b += v; } ex[i] = b + s[i] - x[i]; }
}
__device__ __forceinline__ bool piece(const Args& a, int it, int* H, int& r, int& c) {
  constexpr int NB = 288; const int t = threadIdx.x; int* tot = H + NB; int* sel = tot + 12; int q[2], k[2];
#pragma unroll
  for (int i = 0; i < 2; i++) { const int j = t + 128 * i; q[i] = -1; k[i] = 0; if (j < a.ns) { const int n = a.len[j]; if (!a.act || a.act[j]) { const int m = (n + a.CH / 2) / a.CH, p = m > 1 ? m : 1; q[i] = n <= RW ? 1 : (n + RW * p - 1) / (RW * p); k[i] = n <= RW ? 1 : ((n + RW - 1) / RW + q[i] - 1) / q[i]; } } }
#pragma unroll
  for (int i = 0; i < 3; i++) if (t + 128 * i < NB) H[t + 128 * i] = 0;
  if (t < 2) sel[t] = -1;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; i++) if (q[i] >= 0) atomicAdd(H + q[i], k[i]);
  __syncthreads(); int h[3], e[3];
#pragma unroll
  for (int i = 0; i < 3; i++) { const int u = NB - 1 - t - 128 * i; h[i] = u >= 0 ? H[u] : 0; }
  scan128<3>(h, e, tot);
#pragma unroll
  for (int i = 0; i < 3; i++) if (e[i] <= it && it < e[i] + h[i]) { sel[0] = NB - 1 - t - 128 * i; sel[1] = it - e[i]; }
  __syncthreads(); const int bin = sel[0], rem = sel[1]; __syncthreads(); if (bin < 0) return false;
  int x[2], f[2];
#pragma unroll
  for (int i = 0; i < 2; i++) x[i] = q[i] == bin ? k[i] : 0;
  scan128<2>(x, f, tot);
#pragma unroll
  for (int i = 0; i < 2; i++) if (f[i] <= rem && rem < f[i] + x[i]) { sel[0] = t + 128 * i; sel[1] = rem - f[i]; }
  __syncthreads(); r = sel[0]; c = sel[1]; __syncthreads(); return true;
}
template <int TM, int MINB>
__global__ void __launch_bounds__(128, MINB) part(const Args a) {
  constexpr int MT = TM / 4, M = 4 * TM;   // query tiles of 16, queries m = 4 j + g
  ATTNZ_DYN(dyn); Sm<TM>& sm = *reinterpret_cast<Sm<TM>*>(dyn);
  int r, c; const int kh = blockIdx.x & 1; if (!piece(a, blockIdx.x >> 1, reinterpret_cast<int*>(dyn), r, c)) return;
  const int u = 2 * r + kh, t = threadIdx.x, ln = t & 31, w = t >> 5, g = ln >> 2, q = ln & 3, T = a.T;
  const int n = a.len[r], dl_ = a.delta[r]; const bool act_ = !a.act || a.act[r];
#ifdef ATTNZ_CLK
  float ck[13] = {0}; long long ct_ = clock64();
#endif
  if (!act_) return;
#if 1          // attnz8: always even pieces
  const int kp_ = (n + a.CH / 2) / a.CH, CR = n <= RW ? RW : (n + RW * (kp_ > 1 ? kp_ : 1) - 1) / (RW * (kp_ > 1 ? kp_ : 1)) * RW;   // rows per piece of this slot
#else
  const int CR = a.CH;
#endif
  const int k0 = c * CR; if (c && k0 >= n) return;
  const int ke = n < k0 + CR ? n : k0 + CR, ps = n + dl_; const size_t sh = (size_t)r * 2 + kh; uint8_t* K8 = a.K8 + sh * a.L * D; uint8_t* V8 = a.V8 + sh * a.L * D; float2* SC = reinterpret_cast<float2*>(a.SC) + sh * a.L; const bf* X = a.x + (size_t)r * T * XW;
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
    for (int i = 0; i < TM; i++) { const int m = w + 4 * i; const float c_ = sqrtf(s2[i]) * a.knmax * (D / 256.f); if (!ln) sm.CS[m] = c_;
}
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
      uint32_t kb[2] = {0, 0}; uint8_t* V = V8 + (size_t)(pos >> 4) * 4096 + (ln >> 2) * 512;   // dims 8 ln .. 8 ln + 7 lie in dim block ln / 4
#pragma unroll
      for (int e = 0; e < 8; e++) { kb[e >> 2] |= (uint32_t)((int)fminf(fmaxf(rintf(k[i][e] / ka), -127.f), 127.f) + 128) << (8 * (e & 3)); const int d = 8 * (ln & 3) + e; V[((d >> 2) * 4 + ((pos & 15) >> 2)) * 16 + (d & 3) * 4 + (pos & 3)] = (uint8_t)((int)fminf(fmaxf(rintf(v[i][e] / va), -127.f), 127.f) + 128); }
      *reinterpret_cast<uint2*>(K8 + (size_t)pos * D + 8 * ln) = make_uint2(kb[0], kb[1]); if (!ln) SC[pos] = make_float2(ka, va); }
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
  CK(7)
  if (c == 0) {   // ---- the new rows among themselves: K as fp16 rows, V transposed (row j of dim d at [d][j]), in the buffer that is free now
    __syncthreads(); hf(*KT)[D] = reinterpret_cast<hf(*)[D]>(sm.buf[0].K); hf(*VT)[TM] = reinterpret_cast<hf(*)[TM]>(sm.buf[0].V); float* PX = &sm.buf[0].SC[0][0]; uint4 kn[TM / 4], vn[TM / 4];
#pragma unroll
    for (int i = 0; i < TM / 4; i++) { const int j = w + 4 * i; const size_t o = (((size_t)r * T + j) * 2 + kh) * D + 8 * ln; if (j < T) { kn[i] = *reinterpret_cast<const uint4*>(a.KN + o); vn[i] = *reinterpret_cast<const uint4*>(a.VN + o); } else kn[i] = vn[i] = make_uint4(0, 0, 0, 0); }
#pragma unroll
    for (int i = 0; i < TM / 4; i++) { const int j = w + 4 * i; const uint32_t kw[4] = {kn[i].x, kn[i].y, kn[i].z, kn[i].w}, vw[4] = {vn[i].x, vn[i].y, vn[i].z, vn[i].w}; uint32_t o[4];
#pragma unroll
      for (int e = 0; e < 4; e++) { bf y0, y1; *reinterpret_cast<uint16_t*>(&y0) = (uint16_t)kw[e]; *reinterpret_cast<uint16_t*>(&y1) = (uint16_t)(kw[e] >> 16); o[e] = pkh(f(y0), f(y1)); *reinterpret_cast<uint16_t*>(&y0) = (uint16_t)vw[e]; *reinterpret_cast<uint16_t*>(&y1) = (uint16_t)(vw[e] >> 16); VT[8 * ln + 2 * e][j] = __float2half(f(y0)); VT[8 * ln + 2 * e + 1][j] = __float2half(f(y1)); }
      *reinterpret_cast<uint4*>(&KT[j][8 * ln]) = make_uint4(o[0], o[1], o[2], o[3]); }
    __syncthreads();
    if (w == 0) { float4 sc[MT];   // key rows 0 .. 7 are the 8 columns of one product, this lane: rows 2 q, 2 q + 1
#pragma unroll
      for (int m = 0; m < MT; m++) sc[m] = make_float4(0, 0, 0, 0);
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) { const uint2 z = *reinterpret_cast<const uint2*>(&KT[g & (TM - 1)][64 * i + 16 * q + 4 * e]);
#pragma unroll
          for (int m = 0; m < MT; m++) { const uint4 A = sm.QA[m][4 * i + e][ln]; mma(sc[m], A.x, A.y, A.z, A.w, z.x, z.y); } }
#pragma unroll
      for (int m = 0; m < MT; m++) { const int j0 = (16 * m + g) >> 2, j1 = (16 * m + g + 8) >> 2, i0 = 2 * q, i1 = 2 * q + 1; auto P = [&](float x, float s_, int i, int j) { return i <= j && i < T ? expf(x * 0.0625f + s_) : 0.f; };
        const float p0 = P(sc[m].x, cs[m][0], i0, j0), p1 = P(sc[m].y, cs[m][0], i1, j0), p2 = P(sc[m].z, cs[m][1], i0, j1), p3 = P(sc[m].w, cs[m][1], i1, j1); den[m][0] += p0 + p1; den[m][1] += p2 + p3;
        float x0 = fmaxf(p0, p1), x1 = fmaxf(p2, p3); x0 = fmaxf(x0, __shfl_xor_sync(~0u, x0, 1)); x1 = fmaxf(x1, __shfl_xor_sync(~0u, x1, 1)); x0 = fmaxf(x0, __shfl_xor_sync(~0u, x0, 2)); x1 = fmaxf(x1, __shfl_xor_sync(~0u, x1, 2)); if (!q) { PX[16 * m + g] = x0; PX[16 * m + g + 8] = x1; } x0 = x0 > 0.f ? 1.f / x0 : 0.f; x1 = x1 > 0.f ? 1.f / x1 : 0.f;
        uint32_t* y = reinterpret_cast<uint32_t*>(&sm.PB[m][0][4 * g + (q >> 1)]) + 2 * (q & 1); y[0] = pkh(p0 * x0, p1 * x0); y[1] = pkh(p2 * x1, p3 * x1); y = reinterpret_cast<uint32_t*>(&sm.PB[m][0][4 * g + 2 + (q >> 1)]) + 2 * (q & 1); y[0] = y[1] = 0; } }
    __syncthreads(); float4 tl[MT][8];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int i = 0; i < 8; i++) tl[m][i] = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int e = 0; e < 4; e++) { const uint2 z = *reinterpret_cast<const uint2*>(&VT[64 * w + 32 * i + 4 * g + e][(4 * q) & (TM - 1)]);   // rows 8 .. 15 do not exist: weight 0, any finite value will do
#pragma unroll
        for (int m = 0; m < MT; m++) { const uint4 A = sm.PB[m][0][ln]; mma(tl[m][4 * i + e], A.x, A.y, A.z, A.w, z.x, z.y); } }
#pragma unroll
    for (int m = 0; m < MT; m++) { const float x0 = PX[16 * m + g], x1 = PX[16 * m + g + 8];
#pragma unroll
      for (int i = 0; i < 8; i++) { float4 &o = acc[m][i]; const float4 y = tl[m][i]; o.x += x0 * y.x; o.y += x0 * y.y; o.z += x1 * y.z; o.w += x1 * y.w; } } }
  CK(8)
  const int nc = n ? (n + CR - 1) / CR : 1; auto pe = [&](int c2, int qy) { return ((size_t)c2 * 2 * a.ns + u) * 4 * T + qy; }; auto getden = [&](int qy) { return sm.RD[0][qy] + sm.RD[1][qy] + sm.RD[2][qy] + sm.RD[3][qy]; };
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int e = 0; e < 2; e++) { float v = den[m][e]; v += __shfl_xor_sync(~0u, v, 1); v += __shfl_xor_sync(~0u, v, 2); if (!q) sm.RD[w][16 * m + g + 8 * e] = v; }
  __syncthreads();
  if (nc > 1) {   // ---- store the partial sums (query rows g, g + 8; dims 64 w + 32 i + 8 q + 4 b + e), then count this block; the last one goes on
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int e = 0; e < 2; e++) { const int qy = 16 * m + g + 8 * e; if (qy >= 4 * T) continue; float* o = a.PA + pe(c, qy) * D + 64 * w + 8 * q;
#pragma unroll
        for (int i = 0; i < 2; i++) { const float4* y = &acc[m][4 * i]; reinterpret_cast<float4*>(o + 32 * i)[0] = e ? make_float4(y[0].z, y[1].z, y[2].z, y[3].z) : make_float4(y[0].x, y[1].x, y[2].x, y[3].x); reinterpret_cast<float4*>(o + 32 * i)[1] = e ? make_float4(y[0].w, y[1].w, y[2].w, y[3].w) : make_float4(y[0].y, y[1].y, y[2].y, y[3].y); } }
    if (t < 4 * T) a.DN[pe(c, t)] = getden(t);
    __threadfence(); __syncthreads(); int* CT = reinterpret_cast<int*>(a.CQ) + u;
    if (t == 0) { const int o = atomicAdd(CT, 1); sm.last = o == nc - 1; if (sm.last) *CT = 0; }
    __syncthreads(); if (!sm.last) { CK(9) CKW return; } __threadfence();
  }
  CK(9)
  float sm_[MT][2][2][8], dn_[MT][2];   // ---- the sums over all chunks, in chunk order: every value of a chunk is requested before the first one is added
#define EACH_ _Pragma("unroll") for (int m = 0; m < MT; m++) _Pragma("unroll") for (int e = 0; e < 2; e++)
  if (nc == 1) { EACH_ { const int qy = 16 * m + g + 8 * e; dn_[m][e] = qy < 4 * T ? getden(qy) : 1.f;
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) { const float4& y = acc[m][4 * i + k]; sm_[m][e][i][k] = e ? y.z : y.x; sm_[m][e][i][4 + k] = e ? y.w : y.y; } } }
  else {
    EACH_ { dn_[m][e] = 0;
#pragma unroll
      for (int k = 0; k < 16; k++) sm_[m][e][k >> 3][k & 7] = 0; }
    for (int c2 = 0; c2 < nc; c2++) { float4 z[MT][2][2][2]; float d_[MT][2];
      EACH_ { const int qy = (16 * m + g + 8 * e) % (4 * T); d_[m][e] = a.DN[pe(c2, qy)]; const float4* o = reinterpret_cast<const float4*>(a.PA + pe(c2, qy) * D + 64 * w + 8 * q);
#pragma unroll
        for (int i = 0; i < 2; i++) { z[m][e][i][0] = o[8 * i]; z[m][e][i][1] = o[8 * i + 1]; } }
      EACH_ { dn_[m][e] += d_[m][e];
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
          for (int h = 0; h < 2; h++) { float* v = sm_[m][e][i] + 4 * h; const float4 y = z[m][e][i][h]; v[0] += y.x; v[1] += y.y; v[2] += y.z; v[3] += y.w; } } } }
  CK(10)
  uint4 gt[MT][2][2];   // gate values, all loads before the first use
  EACH_
#pragma unroll
    for (int i = 0; i < 2; i++) { const int qy = 16 * m + g + 8 * e; if (qy < 4 * T) gt[m][e][i] = *reinterpret_cast<const uint4*>(X + (size_t)(qy >> 2) * XW + (kh * 4 + (qy & 3)) * 512 + 256 + 64 * w + 32 * i + 8 * q); }
  EACH_ { const int qy = 16 * m + g + 8 * e; if (qy >= 4 * T) continue; const float iv = 1.f / dn_[m][e];
#pragma unroll
    for (int i = 0; i < 2; i++) { const float* v = sm_[m][e][i]; const uint4 z = gt[m][e][i]; const uint32_t zw[4] = {z.x, z.y, z.z, z.w}; uint32_t o[4];
#pragma unroll
      for (int k = 0; k < 4; k++) { bf g0, g1; *reinterpret_cast<uint16_t*>(&g0) = (uint16_t)zw[k]; *reinterpret_cast<uint16_t*>(&g1) = (uint16_t)(zw[k] >> 16); o[k] = pkb(rb(v[2 * k] * iv) * rb(sig(f(g0))), rb(v[2 * k + 1] * iv) * rb(sig(f(g1)))); }
      *reinterpret_cast<uint4*>(a.O + ((size_t)r * T + (qy >> 2)) * 2048 + (kh * 4 + (qy & 3)) * D + 64 * w + 32 * i + 8 * q) = make_uint4(o[0], o[1], o[2], o[3]); } }
  CK(11) CKW
}
#ifdef GDNZ_HOST
inline int go(const Args& a, int, cudaStream_t) { const int N = a.NC * 2 * a.ns; if (a.T <= 4) emu::run(N, [&] { part<4, 1>(a); }); else if (a.T <= 8) emu::run(N, [&] { part<8, 1>(a); }); else return -1; return 0; }
#else
template <int TM, int MINB> inline void lp(const Args& a, int N, cudaStream_t st) { cudaFuncSetAttribute(part<TM, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Sm<TM>)); part<TM, MINB><<<N, 128, sizeof(Sm<TM>), st>>>(a); }   // more than 48 KB needs the opt-in; no static flag: the linker would share it between all libraries of the process
inline int go(const Args& a, int minb, cudaStream_t st) {
  const int N = a.NC * 2 * a.ns;   // chunks beyond len return at once
  if (a.T <= 4) { if (minb == 1) lp<4, 1>(a, N, st); else if (minb == 2) lp<4, 2>(a, N, st); else lp<4, 3>(a, N, st); } else if (a.T <= 8) { if (minb == 1) lp<8, 1>(a, N, st); else if (minb == 2) lp<8, 2>(a, N, st); else lp<8, 3>(a, N, st); } else return -1;
  const cudaError_t e = cudaGetLastError(); return e == cudaSuccess ? 0 : 1000 + (int)e;
}
#endif
}  // namespace attnz
