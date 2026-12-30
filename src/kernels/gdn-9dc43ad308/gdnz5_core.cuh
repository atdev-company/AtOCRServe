// gdnz: GDN mixer for speculative decoding, one kernel, no commit pass. Replaces gdnv + gdnc of src/csrc/spec.cu.
// (gdnz5 = gdnz4 with S as 12-bit codes under row and column scales; a step that does not fold reads only the upper 8 bits: 16 KB per head instead of 32, a fold moves 48 KB instead of 128.)
//
// State of one (slot, head) after pos committed tokens:   S_true = e^{L} S + sum_{base <= i < pos} e^{L - L_i} |k_i|^-1 k_i d_i^T,   L = L_{pos-1}
//   S     S_ij = r_i c_j (Z_ij - 2056) / 16, Z a 12-bit code: upper 8 bits in SH, lower 4 in SL, both in the operand order of the tensor-core instruction. A plain step uses r_i c_j (SH_ij - 128); the row
//         scales go into the key / query operands, the column scales onto the result. When folding, the scales of the new S must be known before the first value is written (S is streamed once), so
//         they are predicted: r from the old r and the norms of the log entries, c from the bound e^L m_j r_i + |P_ij| >= |S_new,ij|, P = the log's outer product, m_j = max_i |S_ij| / r_i as measured
//         when S was written. Simulated on real inputs: 9% wider than the tightest scale, output error 4.6e-3 (bf16 rounding of q, k, v alone: 3.6e-3), no growth over 1,024 tokens.
//   log   ring of KL entries indexed by absolute position % KL: k_i raw (a bf16 value, exact in fp16), d_i fp16 (entry pairs interleaved), LW: L_i = decay (log) accumulated since the last fold,
//         |k_i|^-1, |d_i|^2 / 128.
//   HB    per head: base = first position that is not folded into S, dead = S has decayed below e^THETA and is not read any more.
//   CV    ring of raw conv inputs indexed by absolute position % CR.
// The T new rows are written at ring positions pos..pos+T-1 and count only once the caller advances pos by the number of accepted tokens: the commit
// is "pos += n". If pos - base + T > KL the kernel first folds the committed log into S while it streams S.
// Heads with a fast decay (about 1 of 6) never fold: their negligible entries are dropped from the log and S is not read at all.
// Math and bf16 rounding points of the mixer are those of gdnv (= the HF module).
#pragma once
#include <cstdint>
#ifdef GDNZ_HOST
#include "cuda_host_shim.h"
#define GDNZ_DYN(name) static __align__(16) char name[1 << 18]
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#define GDNZ_DYN(name) extern __shared__ __align__(16) char name[]
#endif
#ifndef GDNZ_THETA
#define GDNZ_THETA (-12.f)
#endif
namespace gdnz {
typedef __nv_bfloat16 bf;
typedef __half hf;
constexpr int XW = 8224;   // qkv 6144 | z 2048 | b 16 | a 16
constexpr float QS = 0.08838834764831845f;   // 128^-0.5
__device__ __forceinline__ float f(bf x) { return __bfloat162float(x); }
__device__ __forceinline__ bf b(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float rb(float x) { return f(b(x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ uint32_t pk(float lo, float hi) { half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ float2 up(uint32_t v) { half2 h = *reinterpret_cast<half2*>(&v); return __half22float2(h); }
// C[16x8] += A[16x16] B[16x8], fp16 in, fp32 accumulate. Lane (g = lane / 4, q = lane % 4):
//   A: a0 (row g; cols 2q,2q+1) a1 (row g+8) a2 (row g; cols 2q+8,2q+9) a3 (row g+8);  B: b0 (rows 2q,2q+1; col g) b1 (rows 2q+8,2q+9)
//   C: x,y (row g; cols 2q,2q+1) z,w (row g+8)
#ifdef GDNZ_HOST
using emu::mma;
#else
__device__ __forceinline__ void mma(float4& c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
#ifdef GDNZ_HOST
using emu::cp16; using emu::cp_commit; using emu::cp_wait;
#else
__device__ __forceinline__ void cp16(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
#define cp_wait(n) asm volatile("cp.async.wait_group %0;" :: "n"(n) : "memory")
#endif
// -DGDNZ_CLK: thread 0 of every block adds up the cycles of each phase; `act` is then not a slot mask but the output, float [B*16, 10] (diagnosis only)
#ifdef GDNZ_CLK
#define CK(i) { const long long now_ = clock64(); ck[i] += (float)(now_ - ct_); ct_ = now_; }
#else
#define CK(i)
#endif
struct Args {
  const bf* x; const float* cw; const float* A; const float* dt; const float* gn;   // x [B*T, 8224], cw [6144, 4], A dt [16], gn [128]
  uint8_t* SH; uint8_t* SL; hf* LK; hf* LD; float* LW; bf* CV; int* HB; float* RC;     // SH [B*16, 32, 32, 16], SL [B*16, 16, 32, 16], LK [B*16, KL, 128], LD [B*16, KL/2, 128, 2], LW [B*16, KL, 4], CV [B, CR, 6144], HB [B*16, 2], RC [B*16, 3, 128] = r, c, m
  const int* pos; bf* O; const uint8_t* act;                                         // pos [B], O [B*T, 2048], act [B] or null (0: slot skipped)
  const int* n; const int* off;                                                      // packed rows (PK): slot r owns rows off[r] .. off[r]+n[r]-1 of x and O, n[r] in 0..TM (0: slot skipped)
};
// two bytes u = v + 128 -> two exact fp16 values v: 0x6600 | u is 1536 + u (last place 1)
#ifdef GDNZ_HOST
__device__ __forceinline__ uint32_t i2h(uint32_t w, uint32_t sel) { const uint32_t h = __byte_perm(w, 0x66666666u, sel); return (uint32_t)_cvtss_sh(_cvtsh_ss(h & 0xffff) - 1664.f, 0) | (uint32_t)_cvtss_sh(_cvtsh_ss(h >> 16) - 1664.f, 0) << 16; }
#else
__device__ __forceinline__ uint32_t i2h(uint32_t w, uint32_t sel) { const uint32_t h = __byte_perm(w, 0x66666666u, sel), c = 0xE680E680u; const half2 r = __hadd2(*reinterpret_cast<const half2*>(&h), *reinterpret_cast<const half2*>(&c)); return *reinterpret_cast<const uint32_t*>(&r); }
#endif
constexpr uint32_t LO = 0x4140u, HI = 0x4342u;   // bytes 0,1 / 2,3 of a word
__device__ __forceinline__ float wmax(float x) { for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, o)); return x; }
// Key of column c = 2 q + b + 8 s of S tile kt: 32 (kt/2) + 8 q + 4 (kt%2) + 2 s + b: the keys one lane needs from tiles 2m, 2m+1 are 8 contiguous ones.
// Value channel of row g + 8 s of row tile m (m = 0, 1) of warp w: 32 w + 4 g + 2 m + s.
// SH, SL: unit = tiles k = 2 kp, 2 kp + 1 of row tile m: one 16-byte load per lane, bytes in the order (row g: keys 0,1) (row g+8: keys 0,1) (row g: keys 2,3) (row g+8: keys 2,3) per tile,
// keys counted from 32 kp + 8 q + 4 (k % 2). SL: 4 bits per value in the same order, two units per 16 bytes.
template <int TM, int KL, int CR, int MINB, bool PK>
__global__ void __launch_bounds__(128, MINB) verify(const Args a, const int T_) {
  constexpr int N2 = 2 * TM, NT = N2 / 8, ET = KL / 16;   // columns c = 2 j + (0: k_j, 1: q_j); NT mma column tiles; ET log tiles
  static_assert(TM == 4 || TM == 8, "TM"); static_assert(KL == 32, "KL");
  __shared__ __align__(16) hf KQ[N2][128];
  __shared__ __align__(16) union { hf K[KL][128]; uint32_t W[KL / 2][128]; } LG;                  // key log; in a folding block then its weighted keys, entry pairs interleaved
  hf (*LS)[128] = LG.K; uint32_t (*LKw)[128] = LG.W;
  __shared__ __align__(16) union { float2 AC[TM][128]; uint4 S[4][8][32]; } FB;                  // [warp][unit]: upper bits of S, later the products
  __shared__ __align__(16) union { hf KR[2 * TM][128]; uint4 LR[4][2][32]; } FA;                 // plain block: q, k times the row scales; folding block: lower bits of S, two of four 16-byte pieces per lane
  float2 (*AC)[128] = FB.AC;
  __shared__ __align__(16) float2 LQ[TM][TM];   // [j][m]: decayed normalized k_m.k_j, k_m.q_j
  __shared__ float GR[N2][N2], DT[KL][N2], WS[KL], DN[KL], G[TM], E[TM], BE[TM], red[4][TM], red2[4][TM], RM[4]; __shared__ int ctl[2][2];
  __shared__ __align__(16) float RS[128], RI[128];   // folding: e^L r_old, 1 / r_new
  const int u = blockIdx.x, r = u >> 4, h = u & 15, t = threadIdx.x, ln = t & 31, w = t >> 5, g = ln >> 2, q = ln & 3;
#ifdef GDNZ_CLK
  float ck[8] = {0, 0, 0, 0, 0, 0, 0, 0}; long long ct_ = clock64();
#else
  if (a.act && !a.act[r]) return;
#endif
  const int T = PK ? (a.n[r] < TM ? a.n[r] : TM) : T_; const size_t row0 = PK ? (size_t)a.off[r] : (size_t)r * T;   // only the row count and the first row depend on the packing
  if (PK && T <= 0) return;
  const int pos = a.pos[r]; const int2 hb = reinterpret_cast<const int2*>(a.HB)[u]; const int p = pos - hb.x, b0 = (unsigned)hb.x % KL; const bool dead = hb.y != 0;
  auto off = [&](int s) { const int o = s - b0; return o < 0 ? o + KL : o; };   // age rank of ring slot s; valid entry iff off(s) < p
  uint4 *SH = reinterpret_cast<uint4*>(a.SH) + (size_t)u * 1024 + w * 256 + ln, *SL = reinterpret_cast<uint4*>(a.SL) + (size_t)u * 512 + w * 128 + ln; float* RC = a.RC + (size_t)u * 384; const int ch0 = 32 * w + 4 * g;   // value channels ch0 .. ch0 + 3 belong to this lane
  const hf* LK = a.LK + (size_t)u * KL * 128; const hf* LD = a.LD + (size_t)u * KL * 128; const float4* LW = reinterpret_cast<const float4*>(a.LW) + (size_t)u * KL;
  // ---- asynchronous copies first: key log, then S. What a block will do with S is known from the counters alone (a dead head does not read it)
  const bool full = p + T > KL;
#pragma unroll
  for (int i = 0; i < 4; i++) { const int e_ = t + 128 * i, s_ = e_ >> 4; if (off(s_) < p) cp16(&LS[s_][8 * (e_ & 15)], LK + s_ * 128 + 8 * (e_ & 15)); }
  cp_commit();
  if (!dead) {
#pragma unroll
    for (int k = 0; k < 8; k++) cp16(&FB.S[w][k][ln], SH + k * 32);
    cp_commit(); if (full) { cp16(&FA.LR[w][0][ln], SL); cp16(&FA.LR[w][1][ln], SL + 32); cp_commit(); } }
  // ---- all other independent loads
  const bf* X = a.x + row0 * XW; bf xi[3][TM], e[3][3]; float4 cc[3];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const int c = i * 2048 + h * 128 + t; cc[i] = reinterpret_cast<const float4*>(a.cw)[c];
#pragma unroll
    for (int m = 0; m < 3; m++) e[i][m] = a.CV[((size_t)r * CR + ((pos - 3 + m) & (CR - 1))) * 6144 + c];
#pragma unroll
    for (int j = 0; j < TM; j++) xi[i][j] = j < T ? X[(size_t)j * XW + c] : b(0.f);
  }
  const float rt = dead ? 0.f : RC[t]; const float4 co = dead ? make_float4(0, 0, 0, 0) : *reinterpret_cast<const float4*>(RC + 128 + ch0);
  const float Lc = p > 0 ? LW[(unsigned)(pos - 1) % KL].x : 0.f;
  float Lt = 0; bool neg = false;
  if (t < KL) { float s = 0, d2 = 0; if (off(t) < p) { const float4 z = LW[t]; Lt = Lc - z.x; neg = Lt < GDNZ_THETA; s = expf(Lt) * z.y; d2 = z.z; } WS[t] = s; DN[t] = d2; }
  // ---- causal conv (window 4), SiLU
  float v[TM];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    float e0 = f(e[i][0]), e1 = f(e[i][1]), e2 = f(e[i][2]);
#pragma unroll
    for (int j = 0; j < TM; j++) {
      const float n = f(xi[i][j]), y = rb(silu(rb(e0 * cc[i].x + e1 * cc[i].y + e2 * cc[i].z + n * cc[i].w)));
      if (i < 2) { const int c = 2 * j + 1 - i; KQ[c][t] = __float2half(y); if (!full) FA.KR[c][t] = __float2half(y * rt); } else v[j] = y;
      e0 = e1; e1 = e2; e2 = n;
      if (j < T) a.CV[((size_t)r * CR + ((pos + j) & (CR - 1))) * 6144 + i * 2048 + h * 128 + t] = xi[i][j];
    }
  }
  if (t < TM) { float gg = 0, be = 0; if (t < T) { gg = a.A[h] * log1pf(expf(f(X[(size_t)t * XW + 8208 + h]) + a.dt[h])); be = rb(sig(f(X[(size_t)t * XW + 8192 + h]))); } G[t] = gg; BE[t] = be; }
  if (w * 32 < KL) { const int n = __popc(__ballot_sync(~0u, neg)); if (!ln) ctl[0][w] = n; }
  if (dead) { cp_wait(0); } else if (full) { cp_wait(2); } else { cp_wait(1); }   // the key log has arrived
  __syncthreads(); CK(0)   // loads of x, conv state, log scales; conv
  // ---- fold / drop decision (committed entries only, so it never has to be undone)
  const int drop = (dead || Lc < GDNZ_THETA) ? ctl[0][0] + (KL > 32 ? ctl[0][1] : 0) : 0;   // negligible entries (weight < e^THETA); only if S itself is negligible
  const bool nodead = !(dead || Lc < GDNZ_THETA), fold = (nodead ? p : p - drop) + T > KL;
  if (t == 0) { float s = 0; for (int j = 0; j < TM; j++) { s += G[j]; G[j] = s; E[j] = expf(s); } }
  const float Cb = dead ? 0.f : expf(Lc); float rn = 0;
  if (fold) {   // weighted keys in place of the raw ones; row scales of the new S: r_new^2 = (e^L r)^2 + sum_e (w_e k_e)^2 |d_e|^2 / 128, largest one = 1
    uint32_t y[KL / 2]; rn = Cb * rt; rn *= rn;
#pragma unroll
    for (int i = 0; i < KL / 2; i++) { const float y0 = off(2 * i) < p ? __half2float(LS[2 * i][t]) * WS[2 * i] : 0.f, y1 = off(2 * i + 1) < p ? __half2float(LS[2 * i + 1][t]) * WS[2 * i + 1] : 0.f; rn += y0 * y0 * DN[2 * i] + y1 * y1 * DN[2 * i + 1]; y[i] = pk(y0, y1); }
    rn = sqrtf(rn); const float m_ = wmax(rn); if (!ln) RM[w] = m_;
    __syncthreads();   // everybody has read the raw keys
#pragma unroll
    for (int i = 0; i < KL / 2; i++) LKw[i][t] = y[i];
    rn = fmaxf(rn / fmaxf(fmaxf(fmaxf(RM[0], RM[1]), fmaxf(RM[2], RM[3])), 1e-20f), 1e-5f); RS[t] = Cb * rt; RI[t] = 1.f / rn;
  }
  // ---- B fragments of [k|q]; Gram matrix (warp 0), dots with the old log (warps 1..ET)
  uint32_t B[NT][8][2];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int m = 0; m < 4; m++) { const uint4 z = *reinterpret_cast<const uint4*>(&KQ[8 * n + g][32 * m + 8 * q]); B[n][2 * m][0] = z.x; B[n][2 * m][1] = z.y; B[n][2 * m + 1][0] = z.z; B[n][2 * m + 1][1] = z.w; }
  const bool rd = nodead && !fold;   // a head whose S has just become negligible does not read it any more
  if (w <= ET) {
    float4 c[NT]; uint4 lk[2][4];
#pragma unroll
    for (int s = 0; s < 2; s++) {
      if (w == 0) {
#pragma unroll
        for (int m = 0; m < 4; m++) lk[s][m] = (s == 0 || N2 > 8) ? *reinterpret_cast<const uint4*>(&KQ[(g + 8 * s) % N2][32 * m + 8 * q]) : make_uint4(0, 0, 0, 0);
      } else { const int i = (w - 1) * 16 + g + 8 * s; const bool ok = off(i) < p && !fold;
#pragma unroll
        for (int m = 0; m < 4; m++) lk[s][m] = ok ? *reinterpret_cast<const uint4*>(&LS[i][32 * m + 8 * q]) : make_uint4(0, 0, 0, 0); }
    }
#pragma unroll
    for (int n = 0; n < NT; n++) { c[n] = make_float4(0, 0, 0, 0);
#pragma unroll
      for (int m = 0; m < 4; m++) { const uint4 y = lk[0][m], z = lk[1][m]; mma(c[n], y.x, z.x, y.y, z.y, B[n][2 * m][0], B[n][2 * m][1]); mma(c[n], y.z, z.z, y.w, z.w, B[n][2 * m + 1][0], B[n][2 * m + 1][1]); } }
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const int c0 = 8 * n + 2 * q;
      if (w == 0) { GR[g][c0] = c[n].x; GR[g][c0 + 1] = c[n].y; if (N2 > 8) { GR[(g + 8) % N2][c0] = c[n].z; GR[(g + 8) % N2][c0 + 1] = c[n].w; } }
      else { const int i = (w - 1) * 16 + g; DT[i][c0] = c[n].x; DT[i][c0 + 1] = c[n].y; DT[i + 8][c0] = c[n].z; DT[i + 8][c0 + 1] = c[n].w; }
    }
  }
  CK(1)   // fragments, Gram matrix, dots with the log (and the weighted keys if folding)
  // ---- S pass: 32 value channels per warp = 2 row tiles x 8 key tiles
  float4 C[2][NT];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int n = 0; n < NT; n++) C[m][n] = make_float4(0, 0, 0, 0);
  uint4 ld[ET][2];
#pragma unroll
  for (int et = 0; et < ET; et++)
#pragma unroll
    for (int s = 0; s < 2; s++) { const int pr = 8 * et + q + 4 * s; ld[et][s] = (off(2 * pr) < p || off(2 * pr + 1) < p) ? *reinterpret_cast<const uint4*>(LD + ((size_t)pr * 128 + 32 * w + 4 * g) * 2) : make_uint4(0, 0, 0, 0); }
  if (rd) {   // operands times the row scales; the bytes of S become fp16 operands with one permutation and one addition per two values
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int m = 0; m < 4; m++) { const uint4 z = *reinterpret_cast<const uint4*>(&FA.KR[8 * n + g][32 * m + 8 * q]); B[n][2 * m][0] = z.x; B[n][2 * m][1] = z.y; B[n][2 * m + 1][0] = z.z; B[n][2 * m + 1][1] = z.w; }
    cp_wait(0);
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
      for (int kp = 0; kp < 4; kp++) { const uint4 z = FB.S[w][4 * m + kp][ln]; const uint32_t zw[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
        for (int b_ = 0; b_ < 2; b_++) { const uint32_t a0 = i2h(zw[2 * b_], LO), a1 = i2h(zw[2 * b_], HI), a2 = i2h(zw[2 * b_ + 1], LO), a3 = i2h(zw[2 * b_ + 1], HI);
#pragma unroll
          for (int n = 0; n < NT; n++) mma(C[m][n], a0, a1, a2, a3, B[n][2 * kp + b_][0], B[n][2 * kp + b_][1]); } }
  }
  if (!fold) cp_wait(0);   // also when S was not used after all: no copy may land later, this memory gets a second use
  CK(2) __syncthreads(); CK(3)   // Gram matrix, dots, LKw ready; a plain block is done with its copy of S
  if (fold) {   // S <- e^L S + P, P = sum of the log; every lane has its own pieces of S, so there is no barrier in here, only waits for its own copies
    uint32_t A[2][ET][4]; const float4 mo = dead ? make_float4(0, 0, 0, 0) : *reinterpret_cast<const float4*>(RC + 256 + ch0); const float mo_[4] = {mo.x, mo.y, mo.z, mo.w}, co_[4] = {co.x, co.y, co.z, co.w}; float mx[4] = {0, 0, 0, 0}, mz[4] = {0, 0, 0, 0}, cn[4], ic[4];
#pragma unroll
    for (int et = 0; et < ET; et++) { const uint4 y = ld[et][0], s = ld[et][1]; A[0][et][0] = y.x; A[0][et][1] = y.y; A[0][et][2] = s.x; A[0][et][3] = s.y; A[1][et][0] = y.z; A[1][et][1] = y.w; A[1][et][2] = s.z; A[1][et][3] = s.w; }
    auto addp = [&](float4& c0, float4& c1, int m, int k) { const int ky = 32 * (k >> 1) + 8 * (g >> 1) + 4 * (k & 1) + (g & 1);   // += tile (m, k) of P
#pragma unroll
      for (int et = 0; et < ET; et++) { mma(c0, A[m][et][0], A[m][et][1], A[m][et][2], A[m][et][3], LKw[8 * et + q][ky], LKw[8 * et + q + 4][ky]); mma(c1, A[m][et][0], A[m][et][1], A[m][et][2], A[m][et][3], LKw[8 * et + q][ky + 2], LKw[8 * et + q + 4][ky + 2]); } };
    // values of one lane and tile: c0 = (row g: keys 0, 1)(row g + 8: keys 0, 1), c1 = the same for keys 2, 3
#pragma unroll
    for (int m = 0; m < 2; m++)   // first pass: a bound for every value of the new S -> column scales
#pragma unroll 2
      for (int k = 0; k < 8; k++) { float4 c0 = make_float4(0, 0, 0, 0), c1 = c0; addp(c0, c1, m, k); const int ka = 32 * (k >> 1) + 8 * q + 4 * (k & 1); const float4 rs = *reinterpret_cast<const float4*>(RS + ka), ri = *reinterpret_cast<const float4*>(RI + ka); const float m0 = mo_[2 * m], m1 = mo_[2 * m + 1];
        mx[2 * m] = fmaxf(mx[2 * m], fmaxf(fmaxf((rs.x * m0 + fabsf(c0.x)) * ri.x, (rs.y * m0 + fabsf(c0.y)) * ri.y), fmaxf((rs.z * m0 + fabsf(c1.x)) * ri.z, (rs.w * m0 + fabsf(c1.y)) * ri.w)));
        mx[2 * m + 1] = fmaxf(mx[2 * m + 1], fmaxf(fmaxf((rs.x * m1 + fabsf(c0.z)) * ri.x, (rs.y * m1 + fabsf(c0.w)) * ri.y), fmaxf((rs.z * m1 + fabsf(c1.z)) * ri.z, (rs.w * m1 + fabsf(c1.w)) * ri.w))); }
#pragma unroll
    for (int i = 0; i < 4; i++) { mx[i] = fmaxf(mx[i], __shfl_xor_sync(~0u, mx[i], 1)); mx[i] = fmaxf(mx[i], __shfl_xor_sync(~0u, mx[i], 2)); cn[i] = fmaxf(mx[i], 1e-20f) / 127.f; ic[i] = 16.f / cn[i]; }
#pragma unroll
    for (int m = 0; m < 2; m++) { uint32_t lo[4] = {0, 0, 0, 0};
#pragma unroll
      for (int kp = 0; kp < 4; kp++) {   // second pass, units of two tiles
        if (!dead) { if (m == 0 && kp == 0) { cp_wait(0); } else if (m == 1 && kp == 0) { cp_wait(1); } else if (m == 1 && kp == 2) { cp_wait(0); } }
        const uint4 hv = FB.S[w][4 * m + kp][ln], lv = FA.LR[w][kp >> 1][ln]; const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w}, lw[2] = {kp & 1 ? lv.z : lv.x, kp & 1 ? lv.w : lv.y}; uint32_t o[4]; if (!(kp & 1)) lo[0] = lo[1] = lo[2] = lo[3] = 0;
#pragma unroll
        for (int b_ = 0; b_ < 2; b_++) { const int k = 2 * kp + b_, ka = 32 * kp + 8 * q + 4 * b_; const float4 rs4 = *reinterpret_cast<const float4*>(RS + ka), ri4 = *reinterpret_cast<const float4*>(RI + ka); const float rs[4] = {rs4.x, rs4.y, rs4.z, rs4.w}, ri[4] = {ri4.x, ri4.y, ri4.z, ri4.w}; float v[8];
#pragma unroll
          for (int i = 0; i < 8; i++) { const int cc_ = 2 * m + ((i >> 1) & 1), ky = 2 * (i >> 2) + (i & 1); const int z = (int)((((hw[2 * b_ + (i >> 2)] >> (8 * (i & 3))) & 0xff) << 4) | ((lw[b_] >> (4 * i)) & 15)) - 2056; v[i] = (float)z * (rs[ky] * (co_[cc_] * 0.0625f)); }
          float4 c0 = make_float4(v[0], v[1], v[2], v[3]), c1 = make_float4(v[4], v[5], v[6], v[7]); addp(c0, c1, m, k); const float n8[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w}; o[2 * b_] = o[2 * b_ + 1] = 0;
#pragma unroll
          for (int i = 0; i < 8; i++) { const int cc_ = 2 * m + ((i >> 1) & 1), ky = 2 * (i >> 2) + (i & 1); const float z = n8[i] * (ri[ky] * ic[cc_]); mz[cc_] = fmaxf(mz[cc_], fabsf(z)); int Z = (int)rintf(z); Z = Z < -2040 ? -2040 : Z > 2039 ? 2039 : Z; const uint32_t y = (uint32_t)(Z + 2056); o[2 * b_ + (i >> 2)] |= (y >> 4) << (8 * (i & 3)); lo[2 * (kp & 1) + b_] |= (y & 15) << (4 * i); }
          const uint32_t a0 = pk(c0.x, c0.y), a1 = pk(c0.z, c0.w), a2 = pk(c1.x, c1.y), a3 = pk(c1.z, c1.w);
#pragma unroll
          for (int n = 0; n < NT; n++) mma(C[m][n], a0, a1, a2, a3, B[n][k][0], B[n][k][1]); }
        SH[(4 * m + kp) * 32] = make_uint4(o[0], o[1], o[2], o[3]);
        if (kp & 1) { if (!dead && m == 0) { cp16(&FA.LR[w][kp >> 1][ln], SL + (2 + (kp >> 1)) * 32); cp_commit(); } SL[(2 * m + (kp >> 1)) * 32] = make_uint4(lo[0], lo[1], lo[2], lo[3]); }
      } }
#pragma unroll
    for (int i = 0; i < 4; i++) { mz[i] = fmaxf(mz[i], __shfl_xor_sync(~0u, mz[i], 1)); mz[i] = fmaxf(mz[i], __shfl_xor_sync(~0u, mz[i], 2)); }
    RC[t] = rn; if (!q) { *reinterpret_cast<float4*>(RC + 128 + ch0) = make_float4(cn[0], cn[1], cn[2], cn[3]); *reinterpret_cast<float4*>(RC + 256 + ch0) = make_float4(mz[0] * cn[0] * 0.0625f, mz[1] * cn[1] * 0.0625f, mz[2] * cn[2] * 0.0625f, mz[3] * cn[3] * 0.0625f); }
    __syncthreads();   // everybody is done with S: the products take its place
  }
  CK(4)   // fold
  // ---- normalize the columns, add the log part: C += LD^T [e^{L - L_i} |k_i|^-1 dot_i,c n_c]
  {
    const float cs = fold ? 1.f : Cb, cf[4] = {fold ? 1.f : co.x, fold ? 1.f : co.y, fold ? 1.f : co.z, fold ? 1.f : co.w};   // a plain block still owes the column scales
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const int c1 = 8 * n + 2 * q, c = 8 * n + g; const float s0 = rsqrtf(GR[c1][c1] + 1e-6f) * cs, s1 = rsqrtf(GR[c1 + 1][c1 + 1] + 1e-6f) * QS * cs, nc = rsqrtf(GR[c][c] + 1e-6f) * (g & 1 ? QS : 1.f);
#pragma unroll
      for (int m = 0; m < 2; m++) { C[m][n].x *= s0 * cf[2 * m]; C[m][n].y *= s1 * cf[2 * m]; C[m][n].z *= s0 * cf[2 * m + 1]; C[m][n].w *= s1 * cf[2 * m + 1]; }
      if (!fold && p > 0) {
#pragma unroll
        for (int et = 0; et < ET; et++) {
          const int i = 16 * et + 2 * q; const uint32_t b0_ = pk(DT[i][c] * WS[i] * nc, DT[i + 1][c] * WS[i + 1] * nc), b1_ = pk(DT[i + 8][c] * WS[i + 8] * nc, DT[i + 9][c] * WS[i + 9] * nc);
          mma(C[0][n], ld[et][0].x, ld[et][0].y, ld[et][1].x, ld[et][1].y, b0_, b1_); mma(C[1][n], ld[et][0].z, ld[et][0].w, ld[et][1].z, ld[et][1].w, b0_, b1_);
        }
      }
      const int j = 4 * n + q, ch = 32 * w + 4 * g;
      AC[j][ch] = make_float2(C[0][n].x, C[0][n].y); AC[j][ch + 1] = make_float2(C[0][n].z, C[0][n].w); AC[j][ch + 2] = make_float2(C[1][n].x, C[1][n].y); AC[j][ch + 3] = make_float2(C[1][n].z, C[1][n].w);
    }
  }
  if (t < TM * TM) { const int j = t / TM, m = t % TM; if (m <= j) { const float s = expf(G[j] - G[m]) * rsqrtf(GR[2 * m][2 * m] + 1e-6f); LQ[j][m] = make_float2(s * rsqrtf(GR[2 * j][2 * j] + 1e-6f) * GR[2 * m][2 * j], s * rsqrtf(GR[2 * j + 1][2 * j + 1] + 1e-6f) * QS * GR[2 * m][2 * j + 1]); } }
  bf gz[TM];
#pragma unroll
  for (int j = 0; j < TM; j++) gz[j] = j < T ? X[(size_t)j * XW + 6144 + h * 128 + t] : b(0.f);
  __syncthreads(); CK(5)   // log product, pairwise terms
  // ---- recurrence over the T new tokens, value channel t
  float d[TM], o[TM];
#pragma unroll
  for (int j = 0; j < TM; j++) {
    const float2 z = AC[j][t]; float y = z.x * E[j], s = z.y * E[j];
#pragma unroll
    for (int m = 0; m < j; m++) { const float2 l = LQ[j][m]; y += l.x * d[m]; s += l.y * d[m]; }
    d[j] = (v[j] - y) * BE[j]; o[j] = rb(s + LQ[j][j].y * d[j]);
  }
#pragma unroll
  for (int j = 0; j < TM; j++) { float s = o[j] * o[j], y = d[j] * d[j];
#pragma unroll
    for (int k = 16; k; k >>= 1) { s += __shfl_xor_sync(~0u, s, k); y += __shfl_xor_sync(~0u, y, k); }
    if (!ln) { red[w][j] = s; red2[w][j] = y; } }
  __syncthreads(); CK(6)   // recurrence, norm
  float Ln = fold ? 0.f : Lc; float4* LWo = reinterpret_cast<float4*>(a.LW) + (size_t)u * KL;
  if (!fold && !nodead && Lc < -64.f) { Ln = 0.f; if (t < KL && off(t) >= drop && off(t) < p) LWo[t].x = -Lt; }   // dead head: move the origin of L so that it stays small
#pragma unroll
  for (int j = 0; j < TM; j++) if (j < T) {
    const float nr = rsqrtf((red[0][j] + red[1][j] + red[2][j] + red[3][j]) / 128 + 1e-6f); const int s = (unsigned)(pos + j) % KL;
    a.O[(row0 + j) * 2048 + h * 128 + t] = b(rb(rb(o[j] * nr) * a.gn[t]) * silu(f(gz[j])));
    a.LD[((size_t)u * KL + (s & ~1)) * 128 + 2 * t + (s & 1)] = __float2half(d[j]);
    if (t < 16) reinterpret_cast<uint4*>(a.LK)[((size_t)u * KL + s) * 16 + t] = *reinterpret_cast<const uint4*>(&KQ[2 * j][8 * t]);
  }
  if (t < T) LWo[(unsigned)(pos + t) % KL] = make_float4(Ln + G[t], rsqrtf(GR[2 * t][2 * t] + 1e-6f), (red2[0][t] + red2[1][t] + red2[2][t] + red2[3][t]) / 128, 0.f);
  if (t == 0) { const int nb = fold ? pos : hb.x + drop, nd = fold ? 0 : !nodead; if (nb != hb.x || nd != hb.y) reinterpret_cast<int2*>(a.HB)[u] = make_int2(nb, nd); }
#ifdef GDNZ_CLK
  CK(7) if (t == 0) { float* o = reinterpret_cast<float*>(const_cast<uint8_t*>(a.act)) + (size_t)u * 10;
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = ck[i]; o[8] = fold; o[9] = dead; }
#endif
}
#ifdef GDNZ_HOST
#define RUN(FN, SM) emu::run(ns * 16, [&] { FN(a, T); })
inline int launched() { return 0; }
#else
#define RUN(FN, SM) FN<<<ns * 16, 128, SM, st>>>(a, T)
inline int launched() { const cudaError_t e = cudaGetLastError(); return e == cudaSuccess ? 0 : 1000 + (int)e; }   // a launch that fails is silent otherwise: O would keep old data
#endif
// ns = number of slots served by this call: slots 0 .. ns-1 of the state buffers, which may be allocated for more slots. T and ns may change from call to call
// (all state depends on pos only); the ring geometry KL, CR may not. a.n != null: packed rows, T is ignored.
inline int launch(const Args& a, int ns, int T, int KL, int CR, int, int minb, cudaStream_t st) {
#ifdef GDNZ_HOST
#define GM(TM, P) { RUN((verify<TM, 32, 16, 1, P>), 0); return launched(); }
#else
#define GM(TM, P) { if (minb == 3) { RUN((verify<TM, 32, 16, 3, P>), 0); } else { RUN((verify<TM, 32, 16, 4, P>), 0); } return launched(); }
#endif
  if (KL != 32 || CR != 16) return -1;
  if (a.n) { GM(8, true) }
  if (T <= 4) { GM(4, false) } else if (T <= 8) { GM(8, false) }
  return -1;
#undef GM
}
}  // namespace gdnz
