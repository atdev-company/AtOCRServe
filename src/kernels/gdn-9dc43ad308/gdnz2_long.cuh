// gdnz for long verified chunks (T 9..32): same state and math as verify() in gdnz2_core.cuh. The column fragments of [k|q] are read from shared memory
// instead of registers, the big arrays live in dynamic shared memory, and the recurrence is right-looking (independent updates of all later tokens).
#pragma once
#include "gdnz2_core.cuh"
namespace gdnz {
template <int TM, int KL> struct Big { __half KQ[2 * TM][128]; union { float AC[TM][128][2]; struct { uint32_t LKw[KL / 2][128]; float DT[KL][2 * TM]; } s; }; };
template <int TM, int KL, int CR, bool RES>
__global__ void __launch_bounds__(128, 1) verifyL(const Args a, const int T) {
  constexpr int N2 = 2 * TM, NT = N2 / 8, ET = KL / 16, MG = N2 / 16; static_assert(KL == 32 || KL == 64, "KL"); static_assert(CR >= TM + 3, "CR");
  GDNZ_DYN(dyn); Big<TM, KL>& U = *reinterpret_cast<Big<TM, KL>*>(dyn); hf (*KQ)[128] = U.KQ; float2 (*AC)[128] = reinterpret_cast<float2 (*)[128]>(U.AC);
  __shared__ __align__(16) float2 LQ[TM][TM];   // [m][j]
  __shared__ float GR[N2][N2], WS[KL], G[TM], E[TM], BE[TM], NC[N2], red[4][TM]; __shared__ int ctl[2];
  const int u = blockIdx.x, r = u >> 4, h = u & 15, t = threadIdx.x, ln = t & 31, w = t >> 5, g = ln >> 2, q = ln & 3;
  if (a.act && !a.act[r]) return;
  const int pos = a.pos[r]; const int2 hb = reinterpret_cast<const int2*>(a.HB)[u]; const int p = pos - hb.x, b0 = (unsigned)hb.x % KL; const bool dead = hb.y != 0;
  auto off = [&](int s) { const int o = s - b0; return o < 0 ? o + KL : o; };
  const bf* X = a.x + (size_t)r * T * XW; const hf* LK = a.LK + (size_t)u * KL * 128; const hf* LD = a.LD + (size_t)u * KL * 128; const float2* LW = reinterpret_cast<const float2*>(a.LW) + (size_t)u * KL;
  uint4 ld[ET][2];
#pragma unroll
  for (int et = 0; et < ET; et++)
#pragma unroll
    for (int s = 0; s < 2; s++) { const int pr = 8 * et + q + 4 * s; ld[et][s] = (off(2 * pr) < p || off(2 * pr + 1) < p) ? *reinterpret_cast<const uint4*>(LD + ((size_t)pr * 128 + 32 * w + 4 * g) * 2) : make_uint4(0, 0, 0, 0); }
  const float Lc = p > 0 ? LW[(unsigned)(pos - 1) % KL].x : 0.f; float Lt = 0; bool neg = false;
  if (t < KL) { float s = 0; if (off(t) < p) { const float2 z = LW[t]; Lt = Lc - z.x; neg = Lt < GDNZ_THETA; s = expf(Lt) * z.y; } WS[t] = s; }
  float v[TM];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const int c = i * 2048 + h * 128 + t; const float4 cc = reinterpret_cast<const float4*>(a.cw)[c]; bf xi[TM], e[3];
#pragma unroll
    for (int m = 0; m < 3; m++) e[m] = a.CV[((size_t)r * CR + ((pos - 3 + m) & (CR - 1))) * 6144 + c];
#pragma unroll
    for (int j = 0; j < TM; j++) xi[j] = j < T ? X[(size_t)j * XW + c] : b(0.f);
    float e0 = f(e[0]), e1 = f(e[1]), e2 = f(e[2]);
#pragma unroll
    for (int j = 0; j < TM; j++) {
      const float n = f(xi[j]), y = rb(silu(rb(e0 * cc.x + e1 * cc.y + e2 * cc.z + n * cc.w)));
      if (i == 0) KQ[2 * j + 1][t] = __float2half(y); else if (i == 1) KQ[2 * j][t] = __float2half(y); else v[j] = y;
      e0 = e1; e1 = e2; e2 = n;
      if (j < T) a.CV[((size_t)r * CR + ((pos + j) & (CR - 1))) * 6144 + c] = xi[j];
    }
  }
  if (t < TM) { float gg = 0, be = 0; if (t < T) { gg = a.A[h] * log1pf(expf(f(X[(size_t)t * XW + 8208 + h]) + a.dt[h])); be = rb(sig(f(X[(size_t)t * XW + 8192 + h]))); } G[t] = gg; BE[t] = be; }
  if (w * 32 < KL) { const int n = __popc(__ballot_sync(~0u, neg)); if (!ln) ctl[w] = n; }
  __syncthreads();
  const bool nodead = !(dead || Lc < GDNZ_THETA); const int drop = nodead ? 0 : ctl[0] + (KL > 32 ? ctl[1] : 0); const bool fold = p - drop + T > KL;
  if (t == 0) { float s = 0; for (int j = 0; j < TM; j++) { s += G[j]; G[j] = s; E[j] = expf(s); } }
  if (fold) {
#pragma unroll 8
    for (int i = 0; i < KL / 2; i++) { const float y0 = off(2 * i) < p ? __half2float(LK[2 * i * 128 + t]) * WS[2 * i] : 0.f, y1 = off(2 * i + 1) < p ? __half2float(LK[(2 * i + 1) * 128 + t]) * WS[2 * i + 1] : 0.f; U.s.LKw[i][t] = pk(y0, y1); }
  }
#define BF(n, k) const uint2 bb = *reinterpret_cast<const uint2*>(&KQ[8 * (n) + g][32 * ((k) >> 1) + 8 * q + 4 * ((k) & 1)])
  for (int tl = w; tl < MG + ET; tl += 4) {   // Gram tiles 0..MG-1, old-log tiles MG..MG+ET-1, dealt to the 4 warps
    const bool gram = tl < MG; const int i0 = gram ? tl * 16 + g : (tl - MG) * 16 + g; if (!gram && fold) continue; uint4 y[2][4];
#pragma unroll
    for (int s = 0; s < 2; s++) { const int i = i0 + 8 * s;
#pragma unroll
      for (int m = 0; m < 4; m++) if (gram) y[s][m] = *reinterpret_cast<const uint4*>(&KQ[i][32 * m + 8 * q]); else y[s][m] = off(i) < p ? *reinterpret_cast<const uint4*>(LK + i * 128 + 32 * m + 8 * q) : make_uint4(0, 0, 0, 0); }
#pragma unroll
    for (int n = 0; n < NT; n++) { float4 c = make_float4(0, 0, 0, 0);
#pragma unroll
      for (int k = 0; k < 8; k++) { BF(n, k); const uint4 y0 = y[0][k >> 1], y1 = y[1][k >> 1]; if (k & 1) mma(c, y0.z, y1.z, y0.w, y1.w, bb.x, bb.y); else mma(c, y0.x, y1.x, y0.y, y1.y, bb.x, bb.y); }
      const int c0 = 8 * n + 2 * q; if (gram) { GR[i0][c0] = c.x; GR[i0][c0 + 1] = c.y; GR[i0 + 8][c0] = c.z; GR[i0 + 8][c0 + 1] = c.w; } else { U.s.DT[i0][c0] = c.x; U.s.DT[i0][c0 + 1] = c.y; U.s.DT[i0 + 8][c0] = c.z; U.s.DT[i0 + 8][c0 + 1] = c.w; }
    }
  }
  __syncthreads();
  if (t < N2) NC[t] = rsqrtf(GR[t][t] + 1e-6f) * (t & 1 ? QS : 1.f);
  float4 C[2][NT];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int n = 0; n < NT; n++) C[m][n] = make_float4(0, 0, 0, 0);
  uint4* SH = reinterpret_cast<uint4*>(a.SH) + (size_t)u * 2048 + w * 512 + ln; uint4* SL = RES ? reinterpret_cast<uint4*>(a.SL) + (size_t)u * 2048 + w * 512 + ln : nullptr;
  const float Cb = dead ? 0.f : expf(Lc);
  if (!dead || fold)
#pragma unroll
  for (int m = 0; m < 2; m++) {
    uint4 z[8];
#pragma unroll
    for (int k = 0; k < 8; k++) z[k] = dead ? make_uint4(0, 0, 0, 0) : SH[(m * 8 + k) * 32];
    if (fold)
#pragma unroll 2
      for (int k = 0; k < 8; k++) {
        float4 c0, c1, y0 = make_float4(0, 0, 0, 0), y1 = make_float4(0, 0, 0, 0); unpack8(c0, c1, z[k]); if (RES && !dead) unpack8(y0, y1, SL[(m * 8 + k) * 32]); axpby4(c0, Cb, y0, 1.f / 4096); axpby4(c1, Cb, y1, 1.f / 4096);
        const int ky = 32 * (k >> 1) + 8 * (g >> 1) + 4 * (k & 1) + (g & 1);
#pragma unroll
        for (int et = 0; et < ET; et++) {
          const uint4 y = ld[et][0], s = ld[et][1]; const uint32_t a0 = m ? y.z : y.x, a1 = m ? y.w : y.y, a2 = m ? s.z : s.x, a3 = m ? s.w : s.y;
          mma(c0, a0, a1, a2, a3, U.s.LKw[8 * et + q][ky], U.s.LKw[8 * et + q + 4][ky]); mma(c1, a0, a1, a2, a3, U.s.LKw[8 * et + q][ky + 2], U.s.LKw[8 * et + q + 4][ky + 2]);
        }
        const uint4 o = make_uint4(pk(c0.x, c0.y), pk(c0.z, c0.w), pk(c1.x, c1.y), pk(c1.z, c1.w)); SH[(m * 8 + k) * 32] = o; z[k] = o; if (RES) SL[(m * 8 + k) * 32] = resid(c0, c1, o);
      }
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int k = 0; k < 8; k++) { BF(n, k); mma(C[m][n], z[k].x, z[k].y, z[k].z, z[k].w, bb.x, bb.y); }
  }
#undef BF
  __syncthreads();
  const float cs = fold ? 1.f : Cb;
#pragma unroll
  for (int n = 0; n < NT; n++) { const float s0 = NC[8 * n + 2 * q] * cs, s1 = NC[8 * n + 2 * q + 1] * cs;
#pragma unroll
    for (int m = 0; m < 2; m++) { C[m][n].x *= s0; C[m][n].y *= s1; C[m][n].z *= s0; C[m][n].w *= s1; }
    if (!fold && p > 0) { const int c = 8 * n + g; const float nc = NC[c];
#pragma unroll
      for (int et = 0; et < ET; et++) {
        const int i = 16 * et + 2 * q; const uint32_t y0 = pk(U.s.DT[i][c] * WS[i] * nc, U.s.DT[i + 1][c] * WS[i + 1] * nc), y1 = pk(U.s.DT[i + 8][c] * WS[i + 8] * nc, U.s.DT[i + 9][c] * WS[i + 9] * nc);
        mma(C[0][n], ld[et][0].x, ld[et][0].y, ld[et][1].x, ld[et][1].y, y0, y1); mma(C[1][n], ld[et][0].z, ld[et][0].w, ld[et][1].z, ld[et][1].w, y0, y1);
      } }
  }
  for (int e = t; e < TM * TM; e += 128) { const int j = e / TM, m = e % TM; if (m <= j) { const float s = expf(G[j] - G[m]) * NC[2 * m]; LQ[m][j] = make_float2(s * NC[2 * j] * GR[2 * m][2 * j], s * NC[2 * j + 1] * GR[2 * m][2 * j + 1]); } }
  __syncthreads();   // DT / LKw no longer needed: AC takes their place
#pragma unroll
  for (int n = 0; n < NT; n++) { const int j = 4 * n + q, ch = 32 * w + 4 * g;
    AC[j][ch] = make_float2(C[0][n].x, C[0][n].y); AC[j][ch + 1] = make_float2(C[0][n].z, C[0][n].w); AC[j][ch + 2] = make_float2(C[1][n].x, C[1][n].y); AC[j][ch + 3] = make_float2(C[1][n].z, C[1][n].w); }
  __syncthreads();
  float y[TM], s[TM], d[TM], o[TM]; bf gz[TM];
#pragma unroll
  for (int j = 0; j < TM; j++) { const float2 z = AC[j][t]; y[j] = v[j] - z.x * E[j]; s[j] = z.y * E[j]; gz[j] = j < T ? X[(size_t)j * XW + 6144 + h * 128 + t] : b(0.f); }
#pragma unroll
  for (int m = 0; m < TM; m++) {
    d[m] = y[m] * BE[m]; o[m] = rb(s[m] + LQ[m][m].y * d[m]);
#pragma unroll
    for (int j = m + 1; j < TM; j++) { const float2 z = LQ[m][j]; y[j] -= z.x * d[m]; s[j] += z.y * d[m]; }
  }
#pragma unroll
  for (int j = 0; j < TM; j++) y[j] = o[j] * o[j];
  int idx = 0;   // butterfly: TM block sums in log2 steps
#pragma unroll
  for (int n = TM, of = 16; n > 1; n >>= 1, of >>= 1) { const bool hi = ln & of;
#pragma unroll
    for (int j = 0; j < n / 2; j++) { const float snd = hi ? y[j] : y[j + n / 2], kp = hi ? y[j + n / 2] : y[j]; y[j] = kp + __shfl_xor_sync(~0u, snd, of); }
    if (hi) idx += n / 2; }
  float rs = y[0];
#pragma unroll
  for (int of = 16 / TM; of >= 1; of >>= 1) rs += __shfl_xor_sync(~0u, rs, of);
  if (!(ln & (32 / TM - 1))) red[w][idx] = rs;
  __syncthreads();
  float Ln = fold ? 0.f : Lc; float2* LWo = reinterpret_cast<float2*>(a.LW) + (size_t)u * KL;
  if (!fold && !nodead && Lc < -64.f) { Ln = 0.f; if (t < KL && off(t) >= drop && off(t) < p) LWo[t].x = -Lt; }
#pragma unroll
  for (int j = 0; j < TM; j++) if (j < T) {
    const float nr = rsqrtf((red[0][j] + red[1][j] + red[2][j] + red[3][j]) / 128 + 1e-6f); const int sl = (unsigned)(pos + j) % KL;
    a.O[((size_t)r * T + j) * 2048 + h * 128 + t] = b(rb(rb(o[j] * nr) * a.gn[t]) * silu(f(gz[j])));
    a.LD[((size_t)u * KL + (sl & ~1)) * 128 + 2 * t + (sl & 1)] = __float2half(d[j]);
    if (t < 16) reinterpret_cast<uint4*>(a.LK)[((size_t)u * KL + sl) * 16 + t] = *reinterpret_cast<const uint4*>(&KQ[2 * j][8 * t]);
  }
  if (t < T) LWo[(unsigned)(pos + t) % KL] = make_float2(Ln + G[t], NC[2 * t]);
  if (t == 0) { const int nb = fold ? pos : hb.x + drop, nd = fold ? 0 : !nodead; if (nb != hb.x || nd != hb.y) reinterpret_cast<int2*>(a.HB)[u] = make_int2(nb, nd); }
}
#ifdef GDNZ_HOST
#define RUNL(FN, SM) { RUN(FN, SM); }
#else   // more than 48 KB of shared memory per block needs an explicit opt-in (no static flag: the linker shares those between all libraries of a process)
#define RUNL(FN, SM) { cudaFuncSetAttribute(FN, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); RUN(FN, SM); }
#endif
inline int launchL(const Args& a, int B, int T, int KL, int CR, bool res, cudaStream_t st) {
#define GL(TM, K, R) { if (res) RUNL((verifyL<TM, K, R, true>), (sizeof(Big<TM, K>))) else RUNL((verifyL<TM, K, R, false>), (sizeof(Big<TM, K>))) return launched(); }
  if (T <= 16 && CR == 32) { if (KL == 32) GL(16, 32, 32) if (KL == 64) GL(16, 64, 32) }
  if (T <= 32 && CR == 64 && KL == 64) GL(32, 64, 64)
#undef GL
  return -1;
}
}  // namespace gdnz
