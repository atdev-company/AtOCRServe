// gdnz: GDN mixer for speculative decoding, one kernel, no commit pass. Replaces gdnv + gdnc of src/csrc/spec.cu.
//
// State of one (slot, head) after pos committed tokens:   S_true = e^{L} S + sum_{base <= i < pos} e^{L - L_i} |k_i|^-1 k_i d_i^T,   L = L_{pos-1}
//   S     fp16 in "mma fragment order": a warp reads one 16x16 tile (512 contiguous bytes) with one 16-byte load per lane, straight into the operand
//         registers of a tensor-core instruction. Optional residual (S_true - fp16) * 4096 in fp16, touched only when folding (RES).
//   log   ring of KL entries indexed by absolute position % KL: k_i raw (a bf16 value, exact in fp16), d_i fp16 (entry pairs interleaved), L_i = decay
//         (log) accumulated since the last fold, |k_i|^-1.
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
struct Args {
  const bf* x; const float* cw; const float* A; const float* dt; const float* gn;   // x [B*T, 8224], cw [6144, 4], A dt [16], gn [128]
  hf* SH; hf* SL; hf* LK; hf* LD; float* LW; bf* CV; int* HB;                        // SH SL [B*16, 64, 32, 8], LK [B*16, KL, 128], LD [B*16, KL/2, 128, 2], LW [B*16, KL, 2], CV [B, CR, 6144], HB [B*16, 2]
  const int* pos; bf* O; const uint8_t* act;                                         // pos [B], O [B*T, 2048], act [B] or null (0: slot skipped)
};
__device__ __forceinline__ void unpack8(float4& c0, float4& c1, const uint4& z) { const float2 a = up(z.x), b = up(z.y), c = up(z.z), d = up(z.w); c0 = make_float4(a.x, a.y, b.x, b.y); c1 = make_float4(c.x, c.y, d.x, d.y); }
__device__ __forceinline__ void axpby4(float4& c, float s, const float4& y, float w) { c.x = (c.x + y.x * w) * s; c.y = (c.y + y.y * w) * s; c.z = (c.z + y.z * w) * s; c.w = (c.w + y.w * w) * s; }
__device__ __forceinline__ uint4 resid(const float4& c0, const float4& c1, const uint4& o) { float4 o0, o1; unpack8(o0, o1, o); const float s = 4096.f;
  return make_uint4(pk((c0.x - o0.x) * s, (c0.y - o0.y) * s), pk((c0.z - o0.z) * s, (c0.w - o0.w) * s), pk((c1.x - o1.x) * s, (c1.y - o1.y) * s), pk((c1.z - o1.z) * s, (c1.w - o1.w) * s)); }
// Key of column c = 2 q + b + 8 s of S tile kt: 32 (kt/2) + 8 q + 4 (kt%2) + 2 s + b: the keys one lane needs from tiles 2m, 2m+1 are 8 contiguous ones.
// Value channel of row g + 8 s of row tile m (m = 0, 1) of warp w: 32 w + 4 g + 2 m + s.
// -DGDNZ_CLK: thread 0 of every block adds up the cycles of each phase; `act` is then not a slot mask but the output, float [B*16, 10] (diagnosis only)
#ifdef GDNZ_CLK
#define CK(i) { const long long now_ = clock64(); ck[i] += (float)(now_ - ct_); ct_ = now_; }
#else
#define CK(i)
#endif
template <int TM, int KL, int CR, bool RES, int MINB, int FG>
__global__ void __launch_bounds__(128, MINB) verify(const Args a, const int T) {
  constexpr int N2 = 2 * TM, NT = N2 / 8, ET = KL / 16;   // columns c = 2 j + (0: k_j, 1: q_j); NT mma column tiles; ET log tiles
  static_assert(TM == 4 || TM == 8, "TM"); static_assert(KL == 32 || KL == 48, "KL");
  __shared__ __align__(16) hf KQ[N2][128];
  __shared__ __align__(16) float2 AC[TM][128];
  __shared__ __align__(16) uint32_t LKw[KL / 2][128];
  __shared__ __align__(16) float2 LQ[TM][TM];   // [j][m]: decayed normalized k_m.k_j, k_m.q_j
  __shared__ float GR[N2][N2], DT[KL][N2], WS[KL], G[TM], E[TM], BE[TM], red[4][TM]; __shared__ int ctl[2][2];
  const int u = blockIdx.x, r = u >> 4, h = u & 15, t = threadIdx.x, ln = t & 31, w = t >> 5, g = ln >> 2, q = ln & 3;
#ifdef GDNZ_CLK
  float ck[8] = {0, 0, 0, 0, 0, 0, 0, 0}; long long ct_ = clock64();
#else
  if (a.act && !a.act[r]) return;
#endif
  const int pos = a.pos[r]; const int2 hb = reinterpret_cast<const int2*>(a.HB)[u]; const int p = pos - hb.x, b0 = (unsigned)hb.x % KL; const bool dead = hb.y != 0;
  auto off = [&](int s) { const int o = s - b0; return o < 0 ? o + KL : o; };   // age rank of ring slot s; valid entry iff off(s) < p
  uint4* SH = reinterpret_cast<uint4*>(a.SH) + (size_t)u * 2048 + w * 512 + ln;
  const hf* LK = a.LK + (size_t)u * KL * 128; const hf* LD = a.LD + (size_t)u * KL * 128; const float2* LW = reinterpret_cast<const float2*>(a.LW) + (size_t)u * KL;
  // ---- all independent loads first
  const bf* X = a.x + (size_t)r * T * XW; bf xi[3][TM], e[3][3]; float4 cc[3];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const int c = i * 2048 + h * 128 + t; cc[i] = reinterpret_cast<const float4*>(a.cw)[c];
#pragma unroll
    for (int m = 0; m < 3; m++) e[i][m] = a.CV[((size_t)r * CR + ((pos - 3 + m) & (CR - 1))) * 6144 + c];
#pragma unroll
    for (int j = 0; j < TM; j++) xi[i][j] = j < T ? X[(size_t)j * XW + c] : b(0.f);
  }
  const float Lc = p > 0 ? LW[(unsigned)(pos - 1) % KL].x : 0.f;
  float Lt = 0; bool neg = false;
  if (t < KL) { float s = 0; if (off(t) < p) { const float2 z = LW[t]; Lt = Lc - z.x; neg = Lt < GDNZ_THETA; s = expf(Lt) * z.y; } WS[t] = s; }
  // ---- causal conv (window 4), SiLU
  float v[TM];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    float e0 = f(e[i][0]), e1 = f(e[i][1]), e2 = f(e[i][2]);
#pragma unroll
    for (int j = 0; j < TM; j++) {
      const float n = f(xi[i][j]), y = rb(silu(rb(e0 * cc[i].x + e1 * cc[i].y + e2 * cc[i].z + n * cc[i].w)));
      if (i == 0) KQ[2 * j + 1][t] = __float2half(y); else if (i == 1) KQ[2 * j][t] = __float2half(y); else v[j] = y;
      e0 = e1; e1 = e2; e2 = n;
      if (j < T) a.CV[((size_t)r * CR + ((pos + j) & (CR - 1))) * 6144 + i * 2048 + h * 128 + t] = xi[i][j];
    }
  }
  if (t < TM) { float gg = 0, be = 0; if (t < T) { gg = a.A[h] * log1pf(expf(f(X[(size_t)t * XW + 8208 + h]) + a.dt[h])); be = rb(sig(f(X[(size_t)t * XW + 8192 + h]))); } G[t] = gg; BE[t] = be; }
  if (w * 32 < KL) { const int n = __popc(__ballot_sync(~0u, neg)); if (!ln) ctl[0][w] = n; }
  __syncthreads(); CK(0)   // loads of x, conv state, log scales; conv
  // ---- fold / drop decision (committed entries only, so it never has to be undone)
  const int drop = (dead || Lc < GDNZ_THETA) ? ctl[0][0] + (KL > 32 ? ctl[0][1] : 0) : 0;   // negligible entries (weight < e^THETA); only if S itself is negligible
  const bool nodead = !(dead || Lc < GDNZ_THETA), fold = (nodead ? p : p - drop) + T > KL;
  if (t == 0) { float s = 0; for (int j = 0; j < TM; j++) { s += G[j]; G[j] = s; E[j] = expf(s); } }
  if (fold) {   // weighted keys, entry pairs interleaved (B operand of the outer product)
#pragma unroll
    for (int i = 0; i < KL / 2; i++) { const float y0 = off(2 * i) < p ? __half2float(LK[2 * i * 128 + t]) * WS[2 * i] : 0.f, y1 = off(2 * i + 1) < p ? __half2float(LK[(2 * i + 1) * 128 + t]) * WS[2 * i + 1] : 0.f; LKw[i][t] = pk(y0, y1); }
  }
  // ---- B fragments of [k|q]; Gram matrix (warp 0), dots with the old log (warps 1..ET)
  uint32_t B[NT][8][2];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int m = 0; m < 4; m++) { const uint4 z = *reinterpret_cast<const uint4*>(&KQ[8 * n + g][32 * m + 8 * q]); B[n][2 * m][0] = z.x; B[n][2 * m][1] = z.y; B[n][2 * m + 1][0] = z.z; B[n][2 * m + 1][1] = z.w; }
  uint4 z0[8];   // first S row tile in flight while the small products run
  const bool rd = !dead && !fold;
  if (rd) {
#pragma unroll
    for (int k = 0; k < 8; k++) z0[k] = SH[k * 32];
  }
  if (w <= ET) {
    float4 c[NT]; uint4 lk[2][4];
#pragma unroll
    for (int s = 0; s < 2; s++) {
      if (w == 0) {
#pragma unroll
        for (int m = 0; m < 4; m++) lk[s][m] = (s == 0 || N2 > 8) ? *reinterpret_cast<const uint4*>(&KQ[(g + 8 * s) % N2][32 * m + 8 * q]) : make_uint4(0, 0, 0, 0);
      } else { const int i = (w - 1) * 16 + g + 8 * s; const bool ok = off(i) < p && !fold;
#pragma unroll
        for (int m = 0; m < 4; m++) lk[s][m] = ok ? *reinterpret_cast<const uint4*>(LK + i * 128 + 32 * m + 8 * q) : make_uint4(0, 0, 0, 0); }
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
  const float Cb = dead ? 0.f : expf(Lc);
  if (rd) {
#pragma unroll
    for (int m = 0; m < 2; m++) {
      if (m)
#pragma unroll
        for (int k = 0; k < 8; k++) z0[k] = SH[(8 + k) * 32];
#pragma unroll
      for (int k = 0; k < 8; k++)
#pragma unroll
        for (int n = 0; n < NT; n++) mma(C[m][n], z0[k].x, z0[k].y, z0[k].z, z0[k].w, B[n][k][0], B[n][k][1]);
    }
  }
  CK(2) __syncthreads(); CK(3)   // Gram matrix, dots, LKw ready
  if (fold) {
    uint4* SL = RES ? reinterpret_cast<uint4*>(a.SL) + (size_t)u * 2048 + w * 512 + ln : nullptr;
#pragma unroll 1
    for (int m = 0; m < 2; m++) {
      uint32_t A[ET][4];
#pragma unroll
      for (int et = 0; et < ET; et++) { const uint4 y = ld[et][0], s = ld[et][1]; A[et][0] = m ? y.z : y.x; A[et][1] = m ? y.w : y.y; A[et][2] = m ? s.z : s.x; A[et][3] = m ? s.w : s.y; }
#pragma unroll 1
      for (int kg = 0; kg < 8; kg += FG) {
        uint4 zz[FG], yy[RES ? FG : 1];
#pragma unroll
        for (int k = 0; k < FG; k++) { zz[k] = dead ? make_uint4(0, 0, 0, 0) : SH[(m * 8 + kg + k) * 32]; if (RES) yy[RES ? k : 0] = dead ? make_uint4(0, 0, 0, 0) : SL[(m * 8 + kg + k) * 32]; }
#pragma unroll
        for (int i = 0; i < FG; i++) { const int k = kg + i;
          float4 c0, c1, y0 = make_float4(0, 0, 0, 0), y1 = make_float4(0, 0, 0, 0); unpack8(c0, c1, zz[i]); if (RES) unpack8(y0, y1, yy[RES ? i : 0]); axpby4(c0, Cb, y0, 1.f / 4096); axpby4(c1, Cb, y1, 1.f / 4096);
          const int ky = 32 * (k >> 1) + 8 * (g >> 1) + 4 * (k & 1) + (g & 1);
#pragma unroll
          for (int et = 0; et < ET; et++) { mma(c0, A[et][0], A[et][1], A[et][2], A[et][3], LKw[8 * et + q][ky], LKw[8 * et + q + 4][ky]); mma(c1, A[et][0], A[et][1], A[et][2], A[et][3], LKw[8 * et + q][ky + 2], LKw[8 * et + q + 4][ky + 2]); }
          const uint4 o = make_uint4(pk(c0.x, c0.y), pk(c0.z, c0.w), pk(c1.x, c1.y), pk(c1.z, c1.w)); SH[(m * 8 + k) * 32] = o; if (RES) SL[(m * 8 + k) * 32] = resid(c0, c1, o);
          const uint2 *bp = reinterpret_cast<const uint2*>(&KQ[0][32 * (k >> 1) + 8 * q + 4 * (k & 1)]);
#pragma unroll
          for (int n = 0; n < NT; n++) { const uint2 bb = bp[(8 * n + g) * 32]; mma(C[m][n], o.x, o.y, o.z, o.w, bb.x, bb.y); }
        }
      }
    }
  }
  CK(4)   // fold
  // ---- normalize the columns, add the log part: C += LD^T [e^{L - L_i} |k_i|^-1 dot_i,c n_c]
  {
    const float cs = fold ? 1.f : Cb;
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const int c1 = 8 * n + 2 * q, c = 8 * n + g; const float s0 = rsqrtf(GR[c1][c1] + 1e-6f) * cs, s1 = rsqrtf(GR[c1 + 1][c1 + 1] + 1e-6f) * QS * cs, nc = rsqrtf(GR[c][c] + 1e-6f) * (g & 1 ? QS : 1.f);
#pragma unroll
      for (int m = 0; m < 2; m++) { C[m][n].x *= s0; C[m][n].y *= s1; C[m][n].z *= s0; C[m][n].w *= s1; }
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
  for (int j = 0; j < TM; j++) { float s = o[j] * o[j];
#pragma unroll
    for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(~0u, s, k);
    if (!ln) red[w][j] = s; }
  __syncthreads(); CK(6)   // recurrence, norm
  float Ln = fold ? 0.f : Lc; float2* LWo = reinterpret_cast<float2*>(a.LW) + (size_t)u * KL;
  if (!fold && !nodead && Lc < -64.f) { Ln = 0.f; if (t < KL && off(t) >= drop && off(t) < p) LWo[t].x = -Lt; }   // dead head: move the origin of L so that it stays small
#pragma unroll
  for (int j = 0; j < TM; j++) if (j < T) {
    const float nr = rsqrtf((red[0][j] + red[1][j] + red[2][j] + red[3][j]) / 128 + 1e-6f); const int s = (unsigned)(pos + j) % KL;
    a.O[((size_t)r * T + j) * 2048 + h * 128 + t] = b(rb(rb(o[j] * nr) * a.gn[t]) * silu(f(gz[j])));
    a.LD[((size_t)u * KL + (s & ~1)) * 128 + 2 * t + (s & 1)] = __float2half(d[j]);
    if (t < 16) reinterpret_cast<uint4*>(a.LK)[((size_t)u * KL + s) * 16 + t] = *reinterpret_cast<const uint4*>(&KQ[2 * j][8 * t]);
  }
  if (t < T) LWo[(unsigned)(pos + t) % KL] = make_float2(Ln + G[t], rsqrtf(GR[2 * t][2 * t] + 1e-6f));
  if (t == 0) { const int nb = fold ? pos : hb.x + drop, nd = fold ? 0 : !nodead; if (nb != hb.x || nd != hb.y) reinterpret_cast<int2*>(a.HB)[u] = make_int2(nb, nd); }
#ifdef GDNZ_CLK
  CK(7) if (t == 0) { float* o = reinterpret_cast<float*>(const_cast<uint8_t*>(a.act)) + (size_t)u * 10;
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = ck[i]; o[8] = fold; o[9] = dead; }
#endif
}
#ifdef GDNZ_HOST
#define RUN(FN, SM) emu::run(B * 16, [&] { FN(a, T); })
inline int launched() { return 0; }
#else
#define RUN(FN, SM) FN<<<B * 16, 128, SM, st>>>(a, T)
inline int launched() { const cudaError_t e = cudaGetLastError(); return e == cudaSuccess ? 0 : 1000 + (int)e; }   // a launch that fails is silent otherwise: O would keep old data
#endif
inline int launch(const Args& a, int B, int T, int KL, int CR, bool res, int minb, cudaStream_t st) {
#define GO(TM, K, R, M, F) { if (res) RUN((verify<TM, K, R, true, M, F>), 0); else RUN((verify<TM, K, R, false, M, F>), 0); return launched(); }
#ifdef GDNZ_HOST
#define GM(TM, K, R) GO(TM, K, R, 1, 4)
#else
#define GM(TM, K, R) { if (minb >= 8) GO(TM, K, R, 8, 2) if (minb >= 6) GO(TM, K, R, 6, 4) if (minb >= 5) GO(TM, K, R, 5, 4) if (minb >= 4) GO(TM, K, R, 4, 4) GO(TM, K, R, 1, 8) }
#endif
  if (T <= 4 && CR == 8 && KL == 32) GM(4, 32, 8)
  if (T <= 8 && CR == 16 && KL == 32) GM(8, 32, 16)
#ifdef GDNZ_KL48
  if (T <= 4 && CR == 8 && KL == 48) GM(4, 48, 8)
  if (T <= 8 && CR == 16 && KL == 48) GM(8, 48, 16)
#endif
  return -1;
#undef GO
#undef GM
}
}  // namespace gdnz
