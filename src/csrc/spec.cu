// Speculative verification for the GDN mixer: T tokens per slot in one pass, state not committed.
// State per (slot, head) u = C*S + sum_{i<p} W_i LK_i LD_i^T  (p = plen[slot], log capacity KL).
// gdnv: reads S once, computes the T outputs exactly as T sequential gdn steps would (same bf16 rounding points),
//       appends tentative entries LK[p+j], LD[p+j] and the cumulative log decay TG[j]. Requires p + T <= KL.
// gdnc: commits the first n tokens (n = nacc[slot], 0 = slot idle): reweights the log, advances the conv state, and folds the
//       log into S when p + n > KL - T so the next verify fits.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
namespace {
typedef __nv_bfloat16 bf;
__device__ __forceinline__ float f(bf x) { return __bfloat162float(x); }
__device__ __forceinline__ bf b(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float rb(float x) { return f(b(x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float wsum(float x) { for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(~0u, x, o); return x; }
__device__ __forceinline__ float bsum4(float x, float* red) {
  x = wsum(x); if (!(threadIdx.x & 31)) red[threadIdx.x >> 5] = x; __syncthreads();
  float a = red[0] + red[1] + red[2] + red[3]; __syncthreads(); return a;
}
constexpr int XW = 8224;   // qkv 6144 | z 2048 | b 16 | a 16

#ifndef GDNV_MINB
#ifndef GDNV_MINB4
#define GDNV_MINB4 8
#endif
#ifndef GDNV_MINB8
#define GDNV_MINB8 5
#endif
#define GDNV_MINB 1
#endif
#ifndef GDNV_SU
#define GDNV_SU 16
#endif
#ifndef GDNV_LU
#define GDNV_LU 16
#endif
#ifndef GDNV_PFMIN
#define GDNV_PFMIN 4
#endif
constexpr int kSU = GDNV_SU, kLU = GDNV_LU;
// PH 0: whole verify in one block per (slot, head). PH 1: block (u, g) streams rows [g*128/RS, (g+1)*128/RS) of S and writes partial
// S^T[k|q] sums to Pp. PH 2: same as PH 0 but takes the S part from the RS partials (more parallelism when B is small).
template <int TM, int KL, int PH>
__global__ void __launch_bounds__(128, (TM <= 4 ? GDNV_MINB4 : TM <= 8 ? GDNV_MINB8 : 1)) gdnv(const bf* x, int T, const bf* conv, const float* cw, const float* A, const float* dt, const float* gn,
    const float* __restrict__ S, float* __restrict__ LK, float* __restrict__ LD, const float* W, const float* C, const int* plen, float* TG, bf* O, float* Pp, int RS, int stage) {
  __shared__ __align__(16) float KQT[128][2 * TM + 4]; extern __shared__ float LKd[]; /* [KL][129] when the old log is staged, else 0 bytes */ __shared__ float kS[TM][128], qS[TM][128], KK[TM][TM], KQ[TM][TM], OK_[KL][TM], OQ[KL][TM], G[TM], E[TM], BE[TM], red[4], RQ[4][TM], RK[4][TM];
  const int u = PH == 1 ? blockIdx.x / RS : blockIdx.x, t = threadIdx.x, r = u / 16, h = u % 16, p = plen[r], ln = t & 31, wp = t >> 5;
  float v[TM]; const long long ck0 = clock64();
  // depthwise conv (window 4) over [conv state (3) ; x_0..x_{T-1}]
  constexpr bool PF = TM >= GDNV_PFMIN;   // prefetch (more registers): wins for the long verify (T 5..8), loses occupancy for T <= 4
  float gt[PF ? TM : 1];   // output gate, loaded early (used at the end)
  bf xin[3][PF ? TM : 1];  // all conv inputs loaded up front: independent loads in flight together instead of one latency per token
  if constexpr (PF) {
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < TM; j++) if (j < T) xin[i][j] = x[((size_t)r * T + j) * XW + i * 2048 + h * 128 + t];
#pragma unroll
  for (int j = 0; j < TM; j++) if (j < T) gt[j] = silu(f(x[((size_t)r * T + j) * XW + 6144 + h * 128 + t]));
  }
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const int c = i * 2048 + h * 128 + t; const bf* s = conv + ((size_t)r * 6144 + c) * 3; const float* cc = cw + c * 4;
    float e0 = f(s[0]), e1 = f(s[1]), e2 = f(s[2]);
#pragma unroll
    for (int j = 0; j < TM; j++) if (j < T) {
      const float n = PF ? f(xin[i][PF ? j : 0]) : f(x[((size_t)r * T + j) * XW + c]); const float y = rb(silu(rb(e0 * cc[0] + e1 * cc[1] + e2 * cc[2] + n * cc[3])));
      if (i == 0) qS[j][t] = y; else if (i == 1) kS[j][t] = y; else v[j] = y;
      e0 = e1; e1 = e2; e2 = n;
    }
  }

  if (PH == 0 && (stage & 4) && t == 0) Pp[(size_t)blockIdx.x * 8 + 0] = (float)(clock64() - ck0);
  {   // q/k L2 norms for all T tokens with a single block barrier
#pragma unroll
    for (int j = 0; j < TM; j++) if (j < T) { const float a = wsum(qS[j][t] * qS[j][t]), c = wsum(kS[j][t] * kS[j][t]); if (!ln) { RQ[wp][j] = a; RK[wp][j] = c; } }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < TM; j++) if (j < T) {
      const float qq = RQ[0][j] + RQ[1][j] + RQ[2][j] + RQ[3][j], kk = RK[0][j] + RK[1][j] + RK[2][j] + RK[3][j];
      qS[j][t] *= rsqrtf(qq + 1e-6f) * 0.08838834764831845f; kS[j][t] *= rsqrtf(kk + 1e-6f);
    }
  }

  if (PH == 0 && (stage & 4) && t == 0) Pp[(size_t)blockIdx.x * 8 + 1] = (float)(clock64() - ck0);
  for (int j = 0; j < TM; j++) { KQT[t][2 * j] = j < T ? kS[j][t] : 0.f; KQT[t][2 * j + 1] = j < T ? qS[j][t] : 0.f; }
  if constexpr (PH == 1) {
    __syncthreads(); const int g = blockIdx.x % RS, i0 = g * (128 / RS), i1 = i0 + 128 / RS; float ak[TM], aq[TM];
#pragma unroll
    for (int j = 0; j < TM; j++) ak[j] = aq[j] = 0;
    const float* s = S + (size_t)u * 16384;
#pragma unroll 4
    for (int i = i0; i < i1; i++) {
      const float z = s[i * 128 + t]; const float4* kq = reinterpret_cast<const float4*>(&KQT[i][0]);
#pragma unroll
      for (int jj = 0; jj < TM / 2; jj++) { const float4 c = kq[jj]; ak[2 * jj] += z * c.x; aq[2 * jj] += z * c.y; ak[2 * jj + 1] += z * c.z; aq[2 * jj + 1] += z * c.w; }
    }
    float* o = Pp + (size_t)blockIdx.x * 2 * TM * 128;
    #pragma unroll
    for (int j = 0; j < TM; j++) if (j < T) { o[j * 128 + t] = ak[j]; o[(TM + j) * 128 + t] = aq[j]; }
    return;
  } else {
  if (t < T) { const bf* X = x + ((size_t)r * T + t) * XW; const float al = f(X[8208 + h]) + dt[h]; G[t] = A[h] * log1pf(expf(al)); BE[t] = rb(sig(f(X[8192 + h]))); }
  __syncthreads();
  if (t == 0) { float a = 0; for (int j = 0; j < T; j++) { a += G[j]; G[j] = a; E[j] = expf(a); } }

  if (PH == 0 && (stage & 4) && t == 0) Pp[(size_t)blockIdx.x * 8 + 2] = (float)(clock64() - ck0);
  // pairwise dots among the new tokens (m <= j) and against the old log
  if constexpr (PF) {   // one token j per warp iteration: all m <= j dots at once, reduced together (same per-value summation order as wsum)
    for (int j = wp; j < T; j += 4) {
      float v[2 * TM];
#pragma unroll
      for (int m = 0; m < 2 * TM; m++) v[m] = 0.f;
#pragma unroll
      for (int q = 0; q < 4; q++) { const int i = ln + 32 * q; const float kj = kS[j][i], qj = qS[j][i];
#pragma unroll
        for (int m = 0; m < TM; m++) if (m <= j) { const float km = kS[m][i]; v[m] += km * kj; v[TM + m] += km * qj; } }
      int idx = 0;
#pragma unroll
      for (int n = 2 * TM, off = 16; n > 1; n >>= 1, off >>= 1) {
        const bool up = ln & off;
#pragma unroll
        for (int q = 0; q < n / 2; q++) { const float snd = up ? v[q] : v[q + n / 2], kp = up ? v[q + n / 2] : v[q]; v[q] = kp + __shfl_xor_sync(0xffffffff, snd, off); }
        if (up) idx += n / 2;
      }
      float r = v[0];
#pragma unroll
      for (int off = 8 / TM; off >= 1; off >>= 1) r += __shfl_xor_sync(0xffffffff, r, off);
      if (!(ln & (32 / (2 * TM) - 1))) { if (idx < TM) { if (idx <= j) KK[idx][j] = r; } else if (idx - TM <= j) KQ[idx - TM][j] = r; }
    }
  } else
  for (int pr = wp; pr < T * T; pr += 4) {
    const int m = pr / T, j = pr % T; if (m > j) continue; float a = 0, e = 0;
    for (int i = ln; i < 128; i += 32) { a += kS[m][i] * kS[j][i]; e += kS[m][i] * qS[j][i]; }
    a = wsum(a); e = wsum(e); if (!ln) { KK[m][j] = a; KQ[m][j] = e; }
  }

  if (PH == 0 && (stage & 4) && t == 0) Pp[(size_t)blockIdx.x * 8 + 3] = (float)(clock64() - ck0);
  float (*LKs)[129] = reinterpret_cast<float (*)[129]>(LKd);
  if (TM > 8 || !(stage & 1)) {   // warp-reduction path (TM 16: shared memory too small for staging; big batches: keeps occupancy)
    constexpr int NP = PF ? KL / 4 : 1; float pre[NP][4], pw[NP];   // this warp's log rows (i = wp + 4 k), all loads issued before any use
    if constexpr (PF) {
#pragma unroll
    for (int k = 0; k < KL / 4; k++) { const int i = wp + 4 * k; if (i < p) { const float* lk = LK + ((size_t)u * KL + i) * 128;
#pragma unroll
      for (int q = 0; q < 4; q++) pre[k][q] = lk[ln + 32 * q]; pw[k] = W[u * KL + i]; } } }
#pragma unroll
    for (int k = 0; k < KL / 4; k++) { const int i = wp + 4 * k; if (i >= p) break;   // one log row per warp iteration, all T dots at once (same summation order)
      float lv[4], a[TM], e[TM];
#pragma unroll
      for (int q = 0; q < 4; q++) lv[q] = PF ? pre[PF ? k : 0][q] : LK[((size_t)u * KL + i) * 128 + ln + 32 * q];
#pragma unroll
      for (int j = 0; j < TM; j++) if (j < T) { a[j] = 0; e[j] = 0;
#pragma unroll
        for (int q = 0; q < 4; q++) { a[j] += lv[q] * kS[j][ln + 32 * q]; e[j] += lv[q] * qS[j][ln + 32 * q]; } }
      {   // reduce the 2*TM values at once (butterfly: each step halves the values a lane keeps), then a plain tail
        float v[2 * TM];
#pragma unroll
        for (int j = 0; j < TM; j++) { v[j] = j < T ? a[j] : 0.f; v[TM + j] = j < T ? e[j] : 0.f; }
        int idx = 0;
#pragma unroll
        for (int n = 2 * TM, off = 16; n > 1; n >>= 1, off >>= 1) {
          const bool up = ln & off;
#pragma unroll
          for (int q = 0; q < n / 2; q++) { const float snd = up ? v[q] : v[q + n / 2], kp = up ? v[q + n / 2] : v[q]; v[q] = kp + __shfl_xor_sync(0xffffffff, snd, off); }
          if (up) idx += n / 2;
        }
        float r = v[0];
#pragma unroll
        for (int off = 8 / TM; off >= 1; off >>= 1) r += __shfl_xor_sync(0xffffffff, r, off);   // tail over the 32 / (2 TM) lanes sharing idx
        if (!(ln & (32 / (2 * TM) - 1))) { const float w = PF ? pw[PF ? k : 0] : W[u * KL + i]; if (idx < TM) { if (idx < T) OK_[i][idx] = w * r; } else if (idx - TM < T) OQ[i][idx - TM] = w * r; }
      }
    }
  } else {   // old log: stage LK rows in shared memory (one coalesced pass), then each thread computes whole (i, j) dots
    const float* lk = LK + (size_t)u * KL * 128;
#pragma unroll 8
    for (int i = 0; i < p; i++) LKs[i][t] = lk[i * 128 + t];
    __syncthreads();
    for (int e = t; e < p * T; e += 128) {
      const int i = e / T, j = e % T; float a = 0, q = 0;
#pragma unroll 8
      for (int c = 0; c < 128; c++) { const float l = LKs[i][c]; a += l * KQT[c][2 * j]; q += l * KQT[c][2 * j + 1]; }
      const float w = W[u * KL + i]; OK_[i][j] = w * a; OQ[i][j] = w * q;
    }
  }
  __syncthreads();

  if (PH == 0 && (stage & 4) && t == 0) Pp[(size_t)blockIdx.x * 8 + 4] = (float)(clock64() - ck0);
  float ak[TM], aq[TM];
#pragma unroll
  for (int j = 0; j < TM; j++) ak[j] = aq[j] = 0;
  const float* s = S + (size_t)u * 16384;
  if constexpr (PH == 2) {
    for (int g = 0; g < RS; g++) { const float* o = Pp + ((size_t)u * RS + g) * 2 * TM * 128;
#pragma unroll
      for (int j = 0; j < TM; j++) if (j < T) { ak[j] += o[j * 128 + t]; aq[j] += o[(TM + j) * 128 + t]; } }
  } else if (stage & 2) {   /* debug: skip the S pass (timing only) */
  } else if (T == TM) {
#pragma unroll (kSU)
    for (int i = 0; i < 128; i++) {
      const float z = s[i * 128 + t]; const float4* kq = reinterpret_cast<const float4*>(&KQT[i][0]);
#pragma unroll
      for (int jj = 0; jj < TM / 2; jj++) { const float4 c = kq[jj]; ak[2 * jj] += z * c.x; aq[2 * jj] += z * c.y; ak[2 * jj + 1] += z * c.z; aq[2 * jj + 1] += z * c.w; }
    }
  } else {
#pragma unroll 4
    for (int i = 0; i < 128; i++) {
      const float z = s[i * 128 + t]; const float4* kq = reinterpret_cast<const float4*>(&KQT[i][0]);
#pragma unroll
      for (int jj = 0; jj < TM / 2; jj++) if (2 * jj < T) { const float4 c = kq[jj]; ak[2 * jj] += z * c.x; aq[2 * jj] += z * c.y; ak[2 * jj + 1] += z * c.z; aq[2 * jj + 1] += z * c.w; }
    }
  }

  if (PH == 0 && (stage & 4) && t == 0) Pp[(size_t)blockIdx.x * 8 + 5] = (float)(clock64() - ck0);
  const float c0 = C[u];
#pragma unroll
  for (int j = 0; j < TM; j++) { ak[j] *= c0; aq[j] *= c0; }
#pragma unroll (kLU)
  for (int i = 0; i < p; i++) {
    const float d = LD[((size_t)u * KL + i) * 128 + t];
#pragma unroll
    for (int j = 0; j < TM; j++) if (j < T) { ak[j] += OK_[i][j] * d; aq[j] += OQ[i][j] * d; }
  }

  if (PH == 0 && (stage & 4) && t == 0) Pp[(size_t)blockIdx.x * 8 + 6] = (float)(clock64() - ck0);
  float d[TM], o[TM];
#pragma unroll
  for (int j = 0; j < TM; j++) if (j < T) {
    float a = ak[j] * E[j], e = aq[j] * E[j];
#pragma unroll
    for (int m = 0; m < TM; m++) if (m < j) { const float w = expf(G[j] - G[m]); a += w * KK[m][j] * d[m]; e += w * KQ[m][j] * d[m]; }
    d[j] = (v[j] - a) * BE[j]; o[j] = rb(e + KQ[j][j] * d[j]);
  }
  #pragma unroll
  for (int j = 0; j < TM; j++) if (j < T) { const float a = wsum(o[j] * o[j]); if (!ln) RQ[wp][j] = a; }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < TM; j++) if (j < T) {
    const float nr = rsqrtf((RQ[0][j] + RQ[1][j] + RQ[2][j] + RQ[3][j]) / 128 + 1e-6f); const size_t row = (size_t)r * T + j;
    O[row * 2048 + h * 128 + t] = b(rb(rb(o[j] * nr) * gn[t]) * (PF ? gt[PF ? j : 0] : silu(f(x[row * XW + 6144 + h * 128 + t]))));
    LK[((size_t)u * KL + p + j) * 128 + t] = kS[j][t]; LD[((size_t)u * KL + p + j) * 128 + t] = d[j];
  }
  if (t < T) TG[u * 16 + t] = G[t];
  if (PH == 0 && (stage & 4) && t == 0) Pp[(size_t)blockIdx.x * 8 + 7] = (float)(clock64() - ck0);

  }
}

template <int TM, int KL>
__global__ void __launch_bounds__(512) gdnc(const bf* x, int T, bf* conv, float* __restrict__ S, const float* __restrict__ LK, const float* __restrict__ LD,
    float* W, float* C, const int* plen, int* plen_next, const int* nacc, const float* TG) {
  // 512 threads: column t = tid % 128, row quarter tq = tid / 128 (the fold streams 32 rows of S per thread instead of 128)
  __shared__ float w[KL], lk[KL][128];
  const int u = blockIdx.x, t = threadIdx.x & 127, tq = threadIdx.x >> 7, r = u / 16, h = u % 16, p = plen[r], n = nacc[r];
  if (n == 0) { if (h == 0 && threadIdx.x == 0) plen_next[r] = p; return; }
  const float g = TG[u * 16 + n - 1], e = expf(g);
  if (tq == 0) {
    for (int i = 0; i < 3; i++) {             // conv state = last 3 inputs of [old ; x_0..x_{n-1}]
      const int c = i * 2048 + h * 128 + t; bf* s = conv + ((size_t)r * 6144 + c) * 3; bf q[3] = {s[0], s[1], s[2]};
      for (int j = 0; j < n; j++) { q[0] = q[1]; q[1] = q[2]; q[2] = x[((size_t)r * T + j) * XW + c]; }
      s[0] = q[0]; s[1] = q[1]; s[2] = q[2];
    }
    if (t < p) w[t] = W[u * KL + t] * e; else if (t < p + n) w[t] = expf(g - TG[u * 16 + t - p]);
  }
  __syncthreads();
  const int pn = p + n; const float c = C[u] * e;
  if (pn > KL - T) {                         // fold: S = c*S + sum_i w_i LK_i LD_i^T
    for (int i = tq; i < KL; i += 4) lk[i][t] = i < pn ? LK[((size_t)u * KL + i) * 128 + t] : 0.f;
    float dl[KL];
#pragma unroll
    for (int i = 0; i < KL; i++) dl[i] = i < pn ? LD[((size_t)u * KL + i) * 128 + t] * w[i] : 0.f;
    __syncthreads();
    float* s = S + (size_t)u * 16384;
#pragma unroll 2
    for (int j = tq * 32; j < tq * 32 + 32; j++) { float z = s[j * 128 + t] * c;
#pragma unroll
      for (int i = 0; i < KL; i++) z += lk[i][j] * dl[i];
      s[j * 128 + t] = z; }
    if (!threadIdx.x) C[u] = 1.f;
    if (h == 0 && !threadIdx.x) plen_next[r] = 0;
  } else if (tq == 0) {
    if (t < pn) W[u * KL + t] = w[t];
    if (!t) C[u] = c;
    if (h == 0 && !t) plen_next[r] = pn;
  }
}

// Attention glue for T tokens per slot. Row R = r*T + j sits at cache position len[r]+j, rope position len[r]+delta[r]+j.
// x = [q,gate]x8 | k x2 | v x2 (5120). Writes Q (bf16, rotated) [R, 8, 256] and K/V rows into cache [B, L, 2, 256].
template <bool Q8>
__global__ void __launch_bounds__(256) attnpreT(const bf* x, const float* qn, const float* kn, const bf* ct, const bf* stb, const int* len, const int* delta, int L, int T, bf* Q, bf* K, bf* V, int R,
    int8_t* K8, int8_t* V8, float* KS, float* VS) {
  __shared__ float red[8], y[64], mx[2][8]; const int t = threadIdx.x; int u = blockIdx.x; const bool isq = u < R * 8; if (!isq) u -= R * 8;
  const int H = isq ? 8 : 2, row = u / H, h = u % H, r = row / T, j = row % T; const bf* p = x + (size_t)row * 5120 + (isq ? h * 512 : 4096 + h * 256);
  float a = f(p[t]); float s2 = a * a; s2 = wsum(s2); if (!(t & 31)) red[t >> 5] = s2; __syncthreads();
  float ss = 0; for (int i = 0; i < 8; i++) ss += red[i]; const float s = rsqrtf(ss / 256 + 1e-6f); a = rb(a * s * (isq ? qn : kn)[t]);
  if (t < 64) y[t] = a; __syncthreads();
  if (t < 64) { const int jj = (len[r] + delta[r] + j) * 32 + (t & 31); a = rb(rb(a * f(ct[jj])) + rb((t < 32 ? -y[t + 32] : y[t - 32]) * f(stb[jj]))); }
  const int pos = min(len[r] + j, L - 1);
  if (isq) Q[(((size_t)row * 4 + (h & 3)) * 2 + (h >> 2)) * 256 + t] = b(a); else { const size_t o = (((size_t)r * L + pos) * 2 + h) * 256 + t, o16 = Q8 ? ((size_t)row * 2 + h) * 256 + t : o; K[o16] = b(a); V[o16] = p[512 + t];
    if constexpr (Q8) {   // int8 shadow row (symmetric, per token and kv head; same formula as tri_attn.quant8)
      const float kv = f(b(a)), vv = f(p[512 + t]); float km = fabsf(kv), vm = fabsf(vv);
      for (int w = 16; w; w >>= 1) { km = fmaxf(km, __shfl_xor_sync(0xffffffff, km, w)); vm = fmaxf(vm, __shfl_xor_sync(0xffffffff, vm, w)); }
      if (!(t & 31)) { mx[0][t >> 5] = km; mx[1][t >> 5] = vm; } __syncthreads();
      km = mx[0][0]; vm = mx[1][0]; for (int i = 1; i < 8; i++) { km = fmaxf(km, mx[0][i]); vm = fmaxf(vm, mx[1][i]); }
      const float ka = fmaxf(km, 1e-8f) / 127.f, va = fmaxf(vm, 1e-8f) / 127.f;
      K8[o] = (int8_t)fminf(fmaxf(rintf(kv / ka), -127.f), 127.f); V8[o] = (int8_t)fminf(fmaxf(rintf(vv / va), -127.f), 127.f);
      if (!t) { KS[((size_t)r * L + pos) * 2 + h] = ka; VS[((size_t)r * L + pos) * 2 + h] = va; }
    } }
}
// O = rb(attn) * rb(sigmoid(gate)); A [R, 8, 256] bf16
__global__ void gate8(const bf* A, const bf* x, bf* O) {
  const size_t u = blockIdx.x; const int t = threadIdx.x, r = u / 8, h = u % 8;
  O[u * 256 + t] = b(f(A[u * 256 + t]) * rb(sig(f(x[(size_t)r * 5120 + h * 512 + 256 + t]))));
}

// Merge the prefix attention (FA over cache rows < len, GQA-packed, with LSE) with the causal part over the T new rows, then gate.
// A, Qp: [(row*4+g), kvh, 256] bf16; LSE [2, R*4] f32. Output O [R, 2048] bf16.
__global__ void __launch_bounds__(256) attnmix(const bf* A, const float* LSE, const bf* Qp, const bf* K, const bf* V, const int* len, int L, int T, const bf* x, bf* O, int R, int newbuf) {
  __shared__ float red[8]; const int u = blockIdx.x, t = threadIdx.x, row = u / 8, h = u % 8, kvh = h >> 2, g = h & 3, r = row / T, j = row % T;
  const size_t pr = (size_t)row * 4 + g, qi = (pr * 2 + kvh) * 256 + t; const float q = f(Qp[qi]); const float l1 = LSE[(size_t)kvh * R * 4 + pr];
  float sc[16];
  for (int i = 0; i <= j; i++) {
    const size_t o = (((size_t)r * L + (newbuf ? 0 : len[r]) + i) * 2 + kvh) * 256 + t; float d = wsum(q * f(K[o]));
    if (!(t & 31)) red[t >> 5] = d; __syncthreads(); float a = 0; for (int w = 0; w < 8; w++) a += red[w]; __syncthreads(); sc[i] = a * 0.0625f;
  }
  float m = l1; for (int i = 0; i <= j; i++) m = fmaxf(m, sc[i]);
  const float e1 = expf(l1 - m); float num = e1 * f(A[qi]), den = e1;
  for (int i = 0; i <= j; i++) { const float e = expf(sc[i] - m); den += e; num += e * f(V[(((size_t)r * L + (newbuf ? 0 : len[r]) + i) * 2 + kvh) * 256 + t]); }
  O[(size_t)row * 2048 + h * 256 + t] = b(rb(num / den) * rb(sig(f(x[(size_t)row * 5120 + h * 512 + 256 + t]))));
}
#define P(x, T) ((T*)(x).data_ptr())
#define ST at::cuda::getCurrentCUDAStream()
typedef at::Tensor Te;
#ifndef KLC
#define KLC 32
#endif
constexpr int TM_ = 16, KL_ = KLC;
void gdnv_(Te x, int64_t T, Te conv, Te cw, Te A, Te dt, Te gn, Te S, Te LK, Te LD, Te W, Te C, Te plen, Te TG, Te O, Te Pp, int64_t RS, int64_t stage) {
  const int stg = ((stage & 1) && T <= 8) | (stage & 6);
  TORCH_CHECK(LK.size(1) == KL_ && T <= TM_ && TG.size(1) == 16 && S.scalar_type() == at::kFloat && 128 % RS == 0);
  const int n = plen.size(0) * 16;
#define GA P(x, bf), T, P(conv, bf), P(cw, float), P(A, float), P(dt, float), P(gn, float), P(S, float), P(LK, float), P(LD, float), P(W, float), P(C, float), P(plen, int), P(TG, float), P(O, bf), P(Pp, float), (int)RS, stg
#define GV(M) if (RS <= 1) gdnv<M, KL_, 0><<<n, 128, (stg & 1) ? KL_ * 129 * 4 : 0, ST>>>(GA); else { TORCH_CHECK(Pp.numel() >= (int64_t)n * RS * 2 * M * 128); gdnv<M, KL_, 1><<<n * RS, 128, 0, ST>>>(GA); gdnv<M, KL_, 2><<<n, 128, stg ? KL_ * 129 * 4 : 0, ST>>>(GA); }
  if (T <= 2) { GV(2); } else if (T <= 4) { GV(4); } else if (T <= 8) { GV(8); } else { GV(16); }
}
void gdnc_(Te x, int64_t T, Te conv, Te S, Te LK, Te LD, Te W, Te C, Te plen, Te plen_next, Te nacc, Te TG) {
  const int n = plen.size(0) * 16;
  gdnc<TM_, KL_><<<n, 512, 0, ST>>>(P(x, bf), T, P(conv, bf), P(S, float), P(LK, float), P(LD, float), P(W, float), P(C, float), P(plen, int), P(plen_next, int), P(nacc, int), P(TG, float));
}
void attnpreT_(Te x, Te qn, Te kn, Te ct, Te stb, Te len, Te delta, int64_t T, Te Q, Te K, Te V) { int R = x.size(0); attnpreT<false><<<R * 10, 256, 0, ST>>>(P(x, bf), P(qn, float), P(kn, float), P(ct, bf), P(stb, bf), P(len, int), P(delta, int), K.size(1), T, P(Q, bf), P(K, bf), P(V, bf), R, nullptr, nullptr, nullptr, nullptr); }
void attnpreT8_(Te x, Te qn, Te kn, Te ct, Te stb, Te len, Te delta, int64_t T, Te Q, Te K, Te V, Te K8, Te V8, Te KS, Te VS) { int R = x.size(0); attnpreT<true><<<R * 10, 256, 0, ST>>>(P(x, bf), P(qn, float), P(kn, float), P(ct, bf), P(stb, bf), P(len, int), P(delta, int), K8.size(1), T, P(Q, bf), P(K, bf), P(V, bf), R, K8.data_ptr<int8_t>(), V8.data_ptr<int8_t>(), P(KS, float), P(VS, float)); }
void attnmix_(Te A, Te LSE, Te Qp, Te K, Te V, Te len, int64_t T, Te x, Te O, int64_t newbuf) { int R = x.size(0); attnmix<<<R * 8, 256, 0, ST>>>(P(A, bf), P(LSE, float), P(Qp, bf), P(K, bf), P(V, bf), P(len, int), K.size(1), T, P(x, bf), P(O, bf), R, (int)newbuf); }
void gate8_(Te A, Te x, Te O) { gate8<<<x.size(0) * 8, 256, 0, ST>>>(P(A, bf), P(x, bf), P(O, bf)); }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gdnv", &gdnv_); m.def("gdnc", &gdnc_); m.def("attnpreT", &attnpreT_); m.def("attnpreT8", &attnpreT8_); m.def("gate8", &gate8_); m.def("attnmix", &attnmix_); }
