// attnx: the drafter's image cross-attention (K block tokens per slot, 8 query heads of 128 on 2 K/V heads, static int8 image rows) in one kernel.
// Replaces the q norm, the packing of the heads, tri_attn _xpart8 + _merge and the unpacking. x = output of the q projection [rows, 1024], O = input of the o projection [rows, 1024].
// Same method as attnz2 (bounded scores with a fixed shift, asynchronous copies into two buffers, operand tile layouts), rounds of 64 rows.
// Block = (chunk of image rows, slot, K/V head). There is no merge kernel: every block stores its partial sums and counts itself; the last one of a (slot, head) adds them up in
// chunk order (so the result does not depend on who is last) and writes the output. Blocks never wait for each other.
#pragma once
#include "attnz3_core.cuh"
namespace attnz {
constexpr int XD = 128, XR = 64; constexpr float XS = 0.08838834764831845f;   // 128^-0.5
struct XArgs {
  const bf* x; const float* qn; const uint8_t* K8; const uint8_t* V8; const float* SC; const int* len;   // K8 [B, 2, L, 128] bytes k + 128, V8 [B, 2, L/16, 4, 32, 16] tiles, SC [B, 2, L, 2]
  float* PA; float* DN; int* CT; bf* O; const uint8_t* act; float knmax; int L, CH, NC, ns, K;            // PA [NC, B, 2, 4 K, 128], DN [NC, B, 2, 4 K], CT [B, 2] zero between calls
};
struct XBuf { uint8_t K[XR * XD]; uint8_t V[XR * XD]; float SC[XR][2]; };
template <int TM> struct XSm { hf QF[4 * TM][XD]; XBuf buf[2]; uint4 PB[TM / 4][4][32]; float CS[4 * TM], RD[4][4 * TM]; int last; };   // K 8: 47 KB
template <int TM, int MINB>
__global__ void __launch_bounds__(128, MINB) xattn(const XArgs a) {
  constexpr int MT = TM / 4, M = 4 * TM;
  ATTNZ_DYN(dyn); XSm<TM>& sm = *reinterpret_cast<XSm<TM>*>(dyn);
  const int u = blockIdx.x % (2 * a.ns), c = blockIdx.x / (2 * a.ns), r = u >> 1, kh = u & 1, t = threadIdx.x, ln = t & 31, w = t >> 5, g = ln >> 2, q = ln & 3, K = a.K;
  if (a.act && !a.act[r]) return;
  const int n = a.len[r], nc = n > a.CH ? (n + a.CH - 1) / a.CH : 1, k0 = c * a.CH; if (c >= nc) return;
  const int ke = n < k0 + a.CH ? n : k0 + a.CH; const size_t sh = (size_t)r * 2 + kh; const uint8_t* K8 = a.K8 + sh * a.L * XD; const uint8_t* V8 = a.V8 + sh * a.L * XD; const float2* SC = reinterpret_cast<const float2*>(a.SC) + sh * a.L; const bf* X = a.x + (size_t)r * K * 1024;
#pragma unroll
  for (int i = 0; i < M / 8; i++) { const int e = t + 128 * i, m = e >> 4, j = m >> 2; if (j < K) cp16(&sm.QF[m][8 * (e & 15)], X + (size_t)j * 1024 + (kh * 4 + (m & 3)) * XD + 8 * (e & 15)); }
  cp_commit();
  auto fetch = [&](int k, int b_) { XBuf& y = sm.buf[b_];
#pragma unroll
    for (int i = 0; i < 4; i++) { const int e = (t + 128 * i) * 16; cp16(y.K + e, K8 + (size_t)k * XD + e); cp16(y.V + e, V8 + (size_t)k * XD + e); }
    if (t < 32) cp16(&y.SC[2 * t], SC + k + 2 * t);
    cp_commit(); };
  fetch(k0, 0); if (k0 + XR < ke) fetch(k0 + XR, 1); else cp_commit();
  const float4 wn = reinterpret_cast<const float4*>(a.qn)[ln]; cp_wait(2); __syncthreads();
  {   // ---- queries in place: raw bf16 -> rms norm * weight (bf16), stored as fp16; one warp per query, 4 dims per lane, all TM queries of a warp side by side
    float v[TM][4], s0[TM], s2[TM];
#pragma unroll
    for (int i = 0; i < TM; i++) { const int m = w + 4 * i; const uint2 z = *reinterpret_cast<const uint2*>(&sm.QF[m][4 * ln]); const uint32_t zw[2] = {z.x, z.y}; s0[i] = 0;
#pragma unroll
      for (int e = 0; e < 4; e++) { bf y; *reinterpret_cast<uint16_t*>(&y) = (uint16_t)(zw[e >> 1] >> (16 * (e & 1))); v[i][e] = (m >> 2) < K ? f(y) : 0.f; s0[i] += v[i][e] * v[i][e]; } }
    allsum<TM>(s0);
#pragma unroll
    for (int i = 0; i < TM; i++) { hf* o = &sm.QF[w + 4 * i][4 * ln]; const float r_ = rsqrtf(s0[i] / XD + 1e-6f); s2[i] = 0; const float qw[4] = {wn.x, wn.y, wn.z, wn.w};
#pragma unroll
      for (int e = 0; e < 4; e++) { v[i][e] = rb(v[i][e] * r_ * qw[e]); o[e] = __float2half(v[i][e]); s2[i] += v[i][e] * v[i][e]; } }
    allsum<TM>(s2); if (!ln)
#pragma unroll
      for (int i = 0; i < TM; i++) sm.CS[w + 4 * i] = sqrtf(s2[i]) * a.knmax;   // |q k| 128^-0.5 <= |q| max(kn), because |k| <= 128^0.5 max(kn)
  }
  cp_wait(1); __syncthreads();
  float4 acc[MT][4]; float den[MT][2], cs[MT][2];
#pragma unroll
  for (int m = 0; m < MT; m++) { den[m][0] = den[m][1] = 0; cs[m][0] = TOP - sm.CS[16 * m + g]; cs[m][1] = TOP - sm.CS[16 * m + g + 8];
#pragma unroll
    for (int i = 0; i < 4; i++) acc[m][i] = make_float4(0, 0, 0, 0); }
  for (int k = k0, ib = 0; k < ke; k += XR, ib ^= 1) {   // ---- warp w scores rows 16 w .. 16 w + 15 of the round and accumulates V dims 32 w .. 32 w + 31
    const XBuf& y = sm.buf[ib]; float4 sc[MT][2], sp[MT][2][4];   // four independent sums per score tile
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int e = 0; e < 4; e++) sp[m][0][e] = sp[m][1][e] = make_float4(0, 0, 0, 0);
    const uint8_t* kp = y.K + (16 * w + 4 * (g >> 1) + (g & 1)) * XD + 16 * q;
#pragma unroll
    for (int i = 0; i < 2; i++) { const uint4 ka = *reinterpret_cast<const uint4*>(kp + 64 * i), kb = *reinterpret_cast<const uint4*>(kp + 2 * XD + 64 * i); const uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kb.x, kb.y, kb.z, kb.w}; uint4 q0[MT][2], q1[MT][2];
#pragma unroll
      for (int m = 0; m < MT; m++)
#pragma unroll
        for (int e = 0; e < 2; e++) { q0[m][e] = *reinterpret_cast<const uint4*>(&sm.QF[16 * m + g][64 * i + 16 * q + 8 * e]); q1[m][e] = *reinterpret_cast<const uint4*>(&sm.QF[16 * m + g + 8][64 * i + 16 * q + 8 * e]); }
#pragma unroll
      for (int e = 0; e < 4; e++) { const uint32_t a0 = i2h(wa[e], LO), a1 = i2h(wa[e], HI), b0 = i2h(wb[e], LO), b1 = i2h(wb[e], HI);
#pragma unroll
        for (int m = 0; m < MT; m++) { const uint4 y0 = q0[m][e >> 1], y1 = q1[m][e >> 1]; const uint32_t o0 = e & 1 ? y0.z : y0.x, o1 = e & 1 ? y1.z : y1.x, o2 = e & 1 ? y0.w : y0.y, o3 = e & 1 ? y1.w : y1.y; mma(sp[m][0][e], o0, o1, o2, o3, a0, a1); mma(sp[m][1][e], o0, o1, o2, o3, b0, b1); } } }
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int s = 0; s < 2; s++) { const float4* p = sp[m][s]; sc[m][s] = make_float4((p[0].x + p[1].x) + (p[2].x + p[3].x), (p[0].y + p[1].y) + (p[2].y + p[3].y), (p[0].z + p[1].z) + (p[2].z + p[3].z), (p[0].w + p[1].w) + (p[2].w + p[3].w)); }
    float4 sv[2];
#pragma unroll
    for (int s = 0; s < 2; s++) sv[s] = *reinterpret_cast<const float4*>(&y.SC[16 * w + 4 * q + 2 * s]);
#pragma unroll
    for (int m = 0; m < MT; m++) { uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 2; s++) { const int row = k + 16 * w + 4 * q + 2 * s; const float f0 = sv[s].x * XS, f1 = sv[s].z * XS; const bool ok0 = row < ke, ok1 = row + 1 < ke;
        const float p0 = ok0 ? expf(sc[m][s].x * f0 + cs[m][0]) : 0.f, p1 = ok1 ? expf(sc[m][s].y * f1 + cs[m][0]) : 0.f, p2 = ok0 ? expf(sc[m][s].z * f0 + cs[m][1]) : 0.f, p3 = ok1 ? expf(sc[m][s].w * f1 + cs[m][1]) : 0.f;
        den[m][0] += p0 + p1; den[m][1] += p2 + p3; o[2 * s] = pkb(ok0 ? p0 * sv[s].y : 0.f, ok1 ? p1 * sv[s].w : 0.f); o[2 * s + 1] = pkb(ok0 ? p2 * sv[s].y : 0.f, ok1 ? p3 * sv[s].w : 0.f); }
      sm.PB[m][w][ln] = make_uint4(o[0], o[1], o[2], o[3]); }
    __syncthreads();
#pragma unroll
    for (int e2 = 0; e2 < 4; e2++) { uint4 A[MT];
#pragma unroll
      for (int m = 0; m < MT; m++) A[m] = sm.PB[m][e2][ln];
      const uint4 z = *reinterpret_cast<const uint4*>(y.V + e2 * 2048 + w * 512 + ln * 16); const uint32_t wv[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
      for (int e = 0; e < 4; e++) { const uint32_t b0 = i2b(wv[e], LO), b1 = i2b(wv[e], HI);
#pragma unroll
        for (int m = 0; m < MT; m++) mma_bf(acc[m][e], A[m].x, A[m].y, A[m].z, A[m].w, b0, b1); } }
    if (k + XR < ke) { cp_wait(0); __syncthreads(); if (k + 2 * XR < ke) fetch(k + 2 * XR, ib); }
  }
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int e = 0; e < 2; e++) { float v = den[m][e]; v += __shfl_xor_sync(~0u, v, 1); v += __shfl_xor_sync(~0u, v, 2); if (!q) sm.RD[w][16 * m + g + 8 * e] = v; }
  __syncthreads();
  auto part = [&](int c2, int qy) { return ((size_t)c2 * 2 * a.ns + u) * 4 * K + qy; };
  if (nc > 1) {   // ---- store the partial sums, then count this block; the last one goes on
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int e = 0; e < 2; e++) { const int qy = 16 * m + g + 8 * e; if (qy >= 4 * K) continue; float4* o = reinterpret_cast<float4*>(a.PA + part(c, qy) * XD + 32 * w + 8 * q); const float4* y = acc[m];
        o[0] = e ? make_float4(y[0].z, y[1].z, y[2].z, y[3].z) : make_float4(y[0].x, y[1].x, y[2].x, y[3].x); o[1] = e ? make_float4(y[0].w, y[1].w, y[2].w, y[3].w) : make_float4(y[0].y, y[1].y, y[2].y, y[3].y); }
    if (t < 4 * K) a.DN[part(c, t)] = sm.RD[0][t] + sm.RD[1][t] + sm.RD[2][t] + sm.RD[3][t];
    __threadfence(); __syncthreads();
    if (t == 0) { const int o = atomicAdd(a.CT + u, 1); sm.last = o == nc - 1; if (sm.last) a.CT[u] = 0; }
    __syncthreads(); if (!sm.last) return; __threadfence();
  }
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int e = 0; e < 2; e++) { const int qy = 16 * m + g + 8 * e; if (qy >= 4 * K) continue; float4 s0 = make_float4(0, 0, 0, 0), s1 = s0; float dn = 0; const float4* y = acc[m];
      if (nc == 1) { s0 = e ? make_float4(y[0].z, y[1].z, y[2].z, y[3].z) : make_float4(y[0].x, y[1].x, y[2].x, y[3].x); s1 = e ? make_float4(y[0].w, y[1].w, y[2].w, y[3].w) : make_float4(y[0].y, y[1].y, y[2].y, y[3].y); dn = sm.RD[0][qy] + sm.RD[1][qy] + sm.RD[2][qy] + sm.RD[3][qy]; }
      else for (int c2 = 0; c2 < nc; c2++) { const float4* p = reinterpret_cast<const float4*>(a.PA + part(c2, qy) * XD + 32 * w + 8 * q); const float4 z0 = p[0], z1 = p[1]; dn += a.DN[part(c2, qy)]; s0.x += z0.x; s0.y += z0.y; s0.z += z0.z; s0.w += z0.w; s1.x += z1.x; s1.y += z1.y; s1.z += z1.z; s1.w += z1.w; }
      const float id = dn > 0.f ? 1.f / dn : 0.f; *reinterpret_cast<uint4*>(a.O + ((size_t)r * K + (qy >> 2)) * 1024 + (kh * 4 + (qy & 3)) * XD + 32 * w + 8 * q) = make_uint4(pkb(s0.x * id, s0.y * id), pkb(s0.z * id, s0.w * id), pkb(s1.x * id, s1.y * id), pkb(s1.z * id, s1.w * id)); }
}
#ifdef GDNZ_HOST
inline int gox(const XArgs& a, int, cudaStream_t) { const int N = a.NC * 2 * a.ns; if (a.K <= 4) emu::run(N, [&] { xattn<4, 1>(a); }); else if (a.K <= 8) emu::run(N, [&] { xattn<8, 1>(a); }); else return -1; return 0; }
#else
inline int gox(const XArgs& a, int, cudaStream_t st) {
  const int N = a.NC * 2 * a.ns; static_assert(sizeof(XSm<8>) <= 49152, "needs the shared memory opt-in");
  if (a.K <= 4) xattn<4, 3><<<N, 128, sizeof(XSm<4>), st>>>(a); else if (a.K <= 8) xattn<8, 3><<<N, 128, sizeof(XSm<8>), st>>>(a); else return -1;
  const cudaError_t e = cudaGetLastError(); return e == cudaSuccess ? 0 : 1000 + (int)e;
}
#endif
}  // namespace attnz
