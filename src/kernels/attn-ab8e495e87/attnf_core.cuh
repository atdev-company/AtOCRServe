// attnf: full attention of the speculative decode step (T new rows per slot, 8 query heads on 2 K/V heads of 256) in ONE kernel that reads far fewer bytes than the prefix holds.
// Near field / far field over rounds of 16 prefix rows:
//   1. every round is scored with the UPPER NIBBLE of its int8 keys (128 of 520 bytes per row) and int8 queries: weight of the round for each of the 4 T queries;
//   2. a round that holds >= eps of the weight of ANY of the queries is near: its lower key nibbles and its V rows are read and it counts exactly (int8 K, V);
//   3. all other rounds are far: summed weight x mean V row of the round (one stored int8 row per round).
// eps = 0 makes every round near: the result is then plain int8 attention. Recent rounds (from the first one without a mean row to the end) are always near.
// Integer tensor cores for the scores: 32 key dims per instruction, no conversion of the keys, and the queries stay in registers (attnz read them from shared memory for every 16 rows).
// Fixed shift as in attnz2: scores are bounded by c = |q| max(k_norm weight), p = 2^(log2(e) (s - c + 40)), no running maximum, partial sums add up.
// The T new rows are normalized, rotated, rounded to int8 (as every later step will read them), stored, and take part like all other rows, with the causal mask.
// Block = (chunk of rounds, slot, K/V head). The last chunk also owns the recent rounds and the new rows. With several chunks the last block to finish adds up the partial sums
// in chunk order (as attnx) and writes the output; eps is then relative to the weight inside the chunk (conservative: more near rounds, never fewer).
// Layouts: KH KL [B, 2, L, 128]: word l of a row holds the upper / lower nibbles of the bytes k + 128 of dims 8 l .. 8 l + 7 (bits 8 b + 4 z: dim 8 l + 4 z + b). SK SV [B, 2, L] scales.
// V8 [B, 2, L/16, 8, 32, 16] tiles as in attnz2. VM [B, 2, L/256, 8, 32, 16]: mean rows in the same tile layout, SM [B, 2, L/16] their scales. NM [B, 2] rounds with a mean row (see rdnm).
#pragma once
#include "attnz2_core.cuh"
namespace attnz {
constexpr float L2E = 1.4426950408889634f;
#ifdef GDNZ_HOST
using emu::mma_su;
inline uint64_t ld64(const uint64_t* p) { return *p; }
#else
__device__ __forceinline__ void mma_su(int4& c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ uint64_t ld64(const uint64_t* p) { return *reinterpret_cast<const volatile uint64_t*>(p); }
#endif
struct FArgs {
  const bf* x; const float* qn; const float* kn; const bf* ct; const bf* st; uint8_t* KH; uint8_t* KL; uint8_t* V8; float* SK; float* SV; uint8_t* VM; float* SM; uint64_t* NM; const int* len; const int* delta;
  float* PA; float* DN; int* CT; bf* O; const uint8_t* act; float knmax, eps; int L, CH, NC, ns, T;   // PA [NC, B, 2, 4 T, 256], DN [NC, B, 2, 4 T], CT [B, 2] zero between calls
};
struct NBuf { uint8_t KH[2][16][128], KL[2][16][128], V[2][4096]; float SK[2][16], SV[2][16]; };   // two near rounds, or the mean rows of 2 x 16 far rounds (V, SV)
struct CBuf { uint8_t KH[64][128]; float SK[64]; };                                                // upper nibbles of 4 rounds
template <int TM> struct FSm {
  union { NBuf n; CBuf c[2]; } ar[2]; union { hf QF[4 * TM][D]; uint4 MS[TM / 4][16][32]; }; uint4 PB[TM / 4][2][32]; bf RT[TM][2][32]; float CS[4 * TM], QS[4 * TM], RD[4][4 * TM]; int QI[4 * TM]; uint16_t NR[TM / 4][16]; int last;
};
// NM word: low 20 bits rounds with a mean row now, next 20 bits the count before the last update, upper bits the length at which it was updated. A block that starts after the update of
// the same step still sees the old count, so all chunks of a step agree.
__device__ __forceinline__ int rdnm(uint64_t v, int n) { return (int)((v >> 40) == (uint64_t)n + 1 ? (v >> 20) & 0xFFFFF : v & 0xFFFFF); }
template <int TM, int MINB>
__global__ void __launch_bounds__(128, MINB) nearfar(const FArgs a) {
  constexpr int MT = TM / 4, M = 4 * TM, SN = MT == 1 ? 1 : 2;
  ATTNZ_DYN(dyn); FSm<TM>& sm = *reinterpret_cast<FSm<TM>*>(dyn);
  const int u = blockIdx.x % (2 * a.ns), c = blockIdx.x / (2 * a.ns), r = u >> 1, kh = u & 1, t = threadIdx.x, ln = t & 31, w = t >> 5, g = ln >> 2, q = ln & 3, T = a.T;
  const int mt = MT == 1 ? 0 : w & 1, hs = w >> 1;   // this warp serves query tile mt (queries g, g + 8 of 16) and round hs of a near unit
  if (a.act && !a.act[r]) return;
#ifdef ATTNZ_CLK
  float ck[8] = {0, 0, 0, 0, 0, 0, 0, 0}; int nn_ = 0; long long ct_ = clock64();
#endif
  const int n = a.len[r], nm = rdnm(ld64(a.NM + u), n), cap = a.CH >> 4, nc = nm > cap ? (nm + cap - 1) / cap : 1; if (c >= nc) return;
  const int rc = ((nm + nc - 1) / nc + 15) & ~15, lo = c * rc < nm ? c * rc : nm, hi = lo + rc < nm ? lo + rc : nm, nf = hi - lo, nb = (nf + 3) >> 2, nrb = (nf + 15) >> 4; const bool last = c == nc - 1;
  const int rend = (((n + T < a.L ? n + T : a.L) - 1) >> 4) + 1, nrec = last ? rend - nm : 0, ncm = n >> 4;   // recent rounds nm .. rend - 1 (at most 3), complete ones < ncm
  const size_t o0 = (size_t)u * a.L; uint8_t *KH = a.KH + o0 * 128, *KL = a.KL + o0 * 128, *V8 = a.V8 + o0 * D, *VM = a.VM + o0 * 16; float *SK = a.SK + o0, *SV = a.SV + o0, *SMg = a.SM + (o0 >> 4); const bf* X = a.x + (size_t)r * T * XW;
  auto waitn = [](int k) { if (k <= 0) { cp_wait(0); } else if (k == 1) { cp_wait(1); } else { cp_wait(2); } };
  auto fetchN = [&](int ib, int kind, int i0, int i1) { NBuf& y = sm.ar[ib].n;   // kind 0: rounds i0, i1; kind 1: mean rows of the 16-round groups i0, i1 of this chunk; -1: none
#pragma unroll
    for (int s = 0; s < 2; s++) { const int id = s ? i1 : i0; if (id < 0) continue; const uint8_t* v = kind ? VM + (size_t)((lo >> 4) + id) * 4096 : V8 + (size_t)id * 4096; cp16(y.V[s] + 16 * t, v + 16 * t); cp16(y.V[s] + 2048 + 16 * t, v + 2048 + 16 * t);
      if (kind) { if (t < 4) cp16(&y.SV[s][4 * t], SMg + lo + id * 16 + 4 * t); }
      else { cp16(y.KH[s][0] + 16 * t, KH + (size_t)id * 2048 + 16 * t); cp16(y.KL[s][0] + 16 * t, KL + (size_t)id * 2048 + 16 * t); if (t < 4) cp16(&y.SK[s][4 * t], SK + id * 16 + 4 * t); else if (t < 8) cp16(&y.SV[s][4 * (t - 4)], SV + id * 16 + 4 * (t - 4)); } }
    cp_commit(); };
  auto cb = [&](int k) -> CBuf& { return sm.ar[(k & 2) ? 0 : 1].c[k & 1]; };
  auto fetchC = [&](int k) { CBuf& y = cb(k); const size_t row = (size_t)lo * 16 + k * 64;   // batch k of 4 rounds
#pragma unroll
    for (int i = 0; i < 4; i++) { const int e = (t + 128 * i) * 16; cp16(y.KH[0] + e, KH + row * 128 + e); }
    if (t < 16) cp16(&y.SK[4 * t], SK + row + 4 * t);
    cp_commit(); };
  // ---- copies in flight: raw queries + rotation tables | recent rounds | first batches of upper nibbles
#pragma unroll
  for (int i = 0; i < M / 4; i++) { const int e = t + 128 * i, m = e >> 5, j = m >> 2; if (j < T) cp16(&sm.QF[m][8 * (e & 31)], X + (size_t)j * XW + (kh * 4 + (m & 3)) * 512 + 8 * (e & 31)); }
  if (t < 8 * T) { const int j = t >> 3, i = t & 3; cp16(&sm.RT[j][(t >> 2) & 1][8 * i], ((t & 4) ? a.st : a.ct) + (size_t)(n + a.delta[r] + j) * 32 + 8 * i); }
  cp_commit(); if (nrec > 0) fetchN(0, 0, nm, nrec > 1 ? nm + 1 : -1); if (nrec > 2) fetchN(1, 0, nm + 2, -1);
  int ni = 0;   // batches issued
  if (nrec <= 2) while (ni < nb && ni < 2) fetchC(ni++);
  uint4 nk[MT], nv[MT];
  if (last)
#pragma unroll
    for (int i = 0; i < MT; i++) { const int j = w + 4 * i; if (j < T) { const bf* p = X + (size_t)j * XW + 4096 + kh * D + 8 * ln; nk[i] = *reinterpret_cast<const uint4*>(p); nv[i] = *reinterpret_cast<const uint4*>(p + 512); } }
  waitn(ni); __syncthreads(); CK(0)   // queries, tables and recent rounds are here
  // ---- queries: norm, rotation, int8 (in place, the first 256 bytes of each row); one warp per query
#pragma unroll
  for (int i = 0; i < TM; i++) { const int m = w + 4 * i, j = m >> 2; float v[8], s = 0, mx = 0; int si = 0; const uint4 z = *reinterpret_cast<const uint4*>(&sm.QF[m][8 * ln]);
    if (j < T) normrope2(z, a.qn, sm.RT[j], v); else
#pragma unroll
      for (int e = 0; e < 8; e++) v[e] = 0;
#pragma unroll
    for (int e = 0; e < 8; e++) { s += v[e] * v[e]; mx = fmaxf(mx, fabsf(v[e])); }
    s = sqrtf(wsum(s)) * a.knmax; mx = fmaxf(wmax(mx), 1e-8f) / 127.f; const float im = 1.f / mx; uint32_t o[2] = {0, 0};
#pragma unroll
    for (int e = 0; e < 8; e++) { const int y = (int)rintf(v[e] * im); si += y; o[e >> 2] |= (uint32_t)(y & 0xff) << (8 * (e & 3)); }
    reinterpret_cast<uint2*>(&sm.QF[m][0])[ln] = make_uint2(o[0], o[1]); const float sf = wsum((float)si); if (!ln) { sm.CS[m] = s; sm.QS[m] = mx; sm.QI[m] = (int)sf; } }
  if (last) {   // ---- new rows: K nibbles, V bytes, into the buffers and into the cache
#pragma unroll
    for (int i = 0; i < MT; i++) { const int j = w + 4 * i, pos = n + j; if (j >= T || pos >= a.L) continue;
      float k[8]; normrope2(nk[i], a.kn, sm.RT[j], k); const uint32_t vw[4] = {nv[i].x, nv[i].y, nv[i].z, nv[i].w}; float v[8], km = 0, vm = 0;
#pragma unroll
      for (int e = 0; e < 8; e++) { bf y; *reinterpret_cast<uint16_t*>(&y) = (uint16_t)(vw[e >> 1] >> (16 * (e & 1))); v[e] = f(y); km = fmaxf(km, fabsf(k[e])); vm = fmaxf(vm, fabsf(v[e])); }
      km = fmaxf(wmax(km), 1e-8f) / 127.f; vm = fmaxf(wmax(vm), 1e-8f) / 127.f; const int e0 = (pos >> 4) - nm, s = e0 & 1, row = pos & 15; NBuf& y = sm.ar[e0 >> 1].n; uint32_t hw = 0, lw = 0;
#pragma unroll
      for (int e = 0; e < 8; e++) { const uint32_t kb = (uint32_t)((int)fminf(fmaxf(rintf(k[e] / km), -127.f), 127.f) + 128), sh = 8 * (e & 3) + (e & 4); hw |= (kb >> 4) << sh; lw |= (kb & 15) << sh;
        const int d = 8 * (ln & 3) + e; y.V[s][(ln >> 2) * 512 + ((d >> 2) * 4 + (row >> 2)) * 16 + (d & 3) * 4 + (row & 3)] = (uint8_t)((int)fminf(fmaxf(rintf(v[e] / vm), -127.f), 127.f) + 128); }
      reinterpret_cast<uint32_t*>(y.KH[s][row])[ln] = hw; reinterpret_cast<uint32_t*>(y.KL[s][row])[ln] = lw; reinterpret_cast<uint32_t*>(KH + (size_t)pos * 128)[ln] = hw; reinterpret_cast<uint32_t*>(KL + (size_t)pos * 128)[ln] = lw;
      if (!ln) { y.SK[s][row] = km; y.SV[s][row] = vm; SK[pos] = km; SV[pos] = vm; } }
  }
  __syncthreads();
  uint32_t qa[8][4]; float fq[2], cq[2]; int iq[2], jq[2];   // operands of query rows g, g + 8 for the 8 steps of 32 dims; dims of step 4 j + e: 128 j + 32 q + 8 e + (0..3 | 4..7)
#pragma unroll
  for (int e = 0; e < 2; e++) { const int qy = 16 * mt + g + 8 * e; const uint8_t* p = reinterpret_cast<const uint8_t*>(&sm.QF[qy][0]) + 32 * q; fq[e] = sm.QS[qy] * L2E; cq[e] = (TOP - sm.CS[qy]) * L2E; iq[e] = sm.QI[qy]; jq[e] = qy >> 2;
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
      for (int z = 0; z < 2; z++) { const uint4 y = *reinterpret_cast<const uint4*>(p + 128 * j + 16 * z); qa[4 * j + 2 * z][e] = y.x; qa[4 * j + 2 * z][2 + e] = y.y; qa[4 * j + 2 * z + 1][e] = y.z; qa[4 * j + 2 * z + 1][2 + e] = y.w; } }
  if (last) for (int ro = n >> 4; ro < rend; ro++) { const int e0 = ro - nm; const uint4* s = reinterpret_cast<const uint4*>(sm.ar[e0 >> 1].n.V[e0 & 1]); uint4* d = reinterpret_cast<uint4*>(V8 + (size_t)ro * 4096); d[t] = s[t]; d[t + 128] = s[t + 128]; }   // whole tiles: no partial writes
  __syncthreads(); CK(1)   // the query area is free now (it becomes MS)
  float4 acc[MT][8]; float den[2] = {0, 0}, dl = 0;
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int i = 0; i < 8; i++) acc[m][i] = make_float4(0, 0, 0, 0);
  auto putden = [&](float d0, float d1) { float v[2] = {d0, d1};
#pragma unroll
    for (int e = 0; e < 2; e++) { v[e] += __shfl_xor_sync(~0u, v[e], 1); v[e] += __shfl_xor_sync(~0u, v[e], 2); if (!q) sm.RD[w][16 * mt + g + 8 * e] = v[e]; } };
  auto getden = [&](int qy) { return MT == 1 ? sm.RD[0][qy] + sm.RD[1][qy] + sm.RD[2][qy] + sm.RD[3][qy] : sm.RD[qy >> 4][qy] + sm.RD[(qy >> 4) + 2][qy]; };
  auto valid = [&](int rb) { const int k = nf - 16 * rb; return k >= 16 ? 0xFFFF : k > 0 ? (1 << k) - 1 : 0; };
  auto nearm = [&](int rb) { return (int)(MT == 1 ? sm.NR[0][rb] : sm.NR[0][rb] | sm.NR[MT - 1][rb]); };
  for (int ph = last ? 0 : 1; ph < 2; ph++) {
    if (ph == 1) {   // ---- weights of all rounds from the upper nibbles: k + 128 ~ 16 H + 7.5
      while (ni < nb && ni < 3) fetchC(ni++);
      for (int k = 0; k < nb; k++) {
        CK(2) waitn(ni - 1 - k); __syncthreads(); CK(3) if (ni < nb) fetchC(ni++);   // batch k is here and everybody is done with batch k - 1: its buffer takes batch k + 3
        const CBuf& y = cb(k); float su[MT][2];
#pragma unroll
        for (int i = 0; i < MT; i++) { const int rr = MT == 1 ? w : 2 * hs + i; su[i][0] = su[i][1] = 0;
#pragma unroll
          for (int s = 0; s < 2; s++) { const uint8_t* kp = y.KH[16 * rr + 8 * s + g] + 16 * q; int4 z = make_int4(0, 0, 0, 0);
#pragma unroll
            for (int j = 0; j < 2; j++) { const uint4 kv = *reinterpret_cast<const uint4*>(kp + 64 * j); const uint32_t kw[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
              for (int e = 0; e < 4; e++) { const uint32_t* o = qa[4 * j + e]; mma_su(z, o[0], o[1], o[2], o[3], kw[e] & 0x0F0F0F0Fu, (kw[e] >> 4) & 0x0F0F0F0Fu); } }
            const float2 sk = *reinterpret_cast<const float2*>(&y.SK[16 * rr + 8 * s + 2 * q]); const float h0 = 7.53125f * (float)iq[0], h1 = 7.53125f * (float)iq[1];
            su[i][0] += exp2f(((float)z.x - h0) * (sk.x * fq[0]) + cq[0]) + exp2f(((float)z.y - h0) * (sk.y * fq[0]) + cq[0]); su[i][1] += exp2f(((float)z.z - h1) * (sk.x * fq[1]) + cq[1]) + exp2f(((float)z.w - h1) * (sk.y * fq[1]) + cq[1]); } }
        // sums over the 4 lanes of a row: T 8: lane q ends with round q >> 1, query half q & 1; T 4: query half q & 1
        float v[MT];
#pragma unroll
        for (int i = 0; i < MT; i++) { const float a0 = q & 1 ? su[i][1] : su[i][0], a1 = q & 1 ? su[i][0] : su[i][1]; v[i] = a0 + __shfl_xor_sync(~0u, a1, 1); }
        const float v0 = q & 2 ? v[MT - 1] : v[0], v1 = q & 2 ? v[0] : v[MT - 1], vs = v0 + __shfl_xor_sync(~0u, v1, 2); const int ro = 4 * k + (MT == 1 ? w : 2 * hs + (q >> 1));
        if (ro < nf && (MT == 2 || q < 2)) { const bf m = b(vs); reinterpret_cast<bf*>(&sm.MS[mt][ro >> 4][4 * g + ((ro >> 2) & 3)])[((ro & 2) << 1) + 2 * (q & 1) + (ro & 1)] = m; dl += f(m); }
      }
      // ---- which rounds are near?
      CK(2) putden(den[0] + (q & 1 || (MT == 1 && q > 1) ? 0.f : dl), den[1] + (!(q & 1) || (MT == 1 && q > 1) ? 0.f : dl)); __syncthreads();
      for (int i = w; i < MT * nrb; i += 4) { const int m = i % MT, rb = i / MT; const uint4 z = sm.MS[m][rb][ln]; const uint32_t zw[4] = {z.x, z.y, z.z, z.w}; const float th[2] = {16 * m + g < 4 * T ? a.eps * getden(16 * m + g) : 3e38f, 16 * m + g + 8 < 4 * T ? a.eps * getden(16 * m + g + 8) : 3e38f}; int o = 0;   // unused queries (T < TM) have no vote
#pragma unroll
        for (int k = 0; k < 4; k++) { bool y = false;
#pragma unroll
          for (int e = 0; e < 2; e++) { bf x; *reinterpret_cast<uint16_t*>(&x) = (uint16_t)(zw[(k & 2) + e] >> (16 * (k & 1))); y = y || f(x) >= th[e]; }
          const uint32_t bl = __ballot_sync(~0u, y);
#pragma unroll
          for (int p = 0; p < 4; p++) if (bl & (0x11111111u << p)) o |= 1 << (4 * p + k); }
        if (!ln) sm.NR[m][rb] = (uint16_t)o; }
      __syncthreads(); CK(4)
    }
    // ---- units of two near rounds, then units of 2 x 16 mean rows; two buffers
    int ir = 0, cm = nrb ? nearm(0) & valid(0) : 0, fr = 0;
    auto round_ = [&]() { while (!cm && ir + 1 < nrb) { ir++; cm = nearm(ir) & valid(ir); } if (!cm) return -1; const int k = __ffs(cm) - 1; cm &= cm - 1; return lo + 16 * ir + k; };
    auto group_ = [&]() { while (fr < nrb && !(valid(fr) & ~nearm(fr))) fr++; return fr < nrb ? fr++ : -1; };
    auto next = [&](int id[3]) { id[2] = 0; id[0] = round_(); id[1] = id[0] < 0 ? -1 : round_(); if (id[0] < 0) { id[2] = 1; id[0] = group_(); id[1] = id[0] < 0 ? -1 : group_(); } };
    int id[3] = {-1, -1, 0}, nx[3] = {-1, -1, 0};
    if (ph == 0) { id[0] = nm; id[1] = nrec > 1 ? nm + 1 : -1; nx[0] = nrec > 2 ? nm + 2 : -1; } else { next(id); if (id[0] >= 0) { fetchN(0, id[2], id[0], id[1]); next(nx); if (nx[0] >= 0) fetchN(1, nx[2], nx[0], nx[1]); } }
    for (int ib = 0; id[0] >= 0; ib ^= 1) {
      CK(5) if (ph == 1) { waitn(nx[0] >= 0 ? 1 : 0); __syncthreads(); } CK(6)
#ifdef ATTNZ_CLK
      if (ph == 1 && !id[2]) nn_ += id[1] < 0 ? 1 : 2;
#endif
      const NBuf& y = sm.ar[ib].n; const int rd = hs ? id[1] : id[0];
      if (!id[2]) {   // near: full int8 score, C fragments of two 8-row tiles = A fragment of the 16 x 16 tile of the V product
        uint32_t o[4] = {0, 0, 0, 0};
        if (rd >= 0)
#pragma unroll
          for (int s0 = 0; s0 < SN; s0++) { const int s = MT == 1 ? w & 1 : s0, rr = 4 * (g >> 1) + 2 * s + (g & 1), c0 = 4 * q + 2 * s; int4 z = make_int4(-128 * iq[0], -128 * iq[0], -128 * iq[1], -128 * iq[1]);
#pragma unroll
            for (int j = 0; j < 2; j++) { const uint4 hv = *reinterpret_cast<const uint4*>(y.KH[hs][rr] + 16 * q + 64 * j), lv = *reinterpret_cast<const uint4*>(y.KL[hs][rr] + 16 * q + 64 * j); const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w}, lw[4] = {lv.x, lv.y, lv.z, lv.w};
#pragma unroll
              for (int e = 0; e < 4; e++) { const uint32_t* p = qa[4 * j + e]; mma_su(z, p[0], p[1], p[2], p[3], ((hw[e] << 4) & 0xF0F0F0F0u) | (lw[e] & 0x0F0F0F0Fu), (hw[e] & 0xF0F0F0F0u) | ((lw[e] >> 4) & 0x0F0F0F0Fu)); } }
            const float2 sk = *reinterpret_cast<const float2*>(&y.SK[hs][c0]), sv = *reinterpret_cast<const float2*>(&y.SV[hs][c0]); const int d = 16 * rd + c0 - n;   // row - n: old rows < 0, new row i is seen by queries of rows >= i
            const float k0 = sk.x * 0.0625f, k1 = sk.y * 0.0625f;
            const float p0 = d <= jq[0] ? exp2f((float)z.x * (k0 * fq[0]) + cq[0]) : 0.f, p1 = d + 1 <= jq[0] ? exp2f((float)z.y * (k1 * fq[0]) + cq[0]) : 0.f, p2 = d <= jq[1] ? exp2f((float)z.z * (k0 * fq[1]) + cq[1]) : 0.f, p3 = d + 1 <= jq[1] ? exp2f((float)z.w * (k1 * fq[1]) + cq[1]) : 0.f;
            den[0] += p0 + p1; den[1] += p2 + p3; o[2 * s0] = pkb(p0 * sv.x, p1 * sv.y); o[2 * s0 + 1] = pkb(p2 * sv.x, p3 * sv.y); }
        if (MT == 1) reinterpret_cast<uint2*>(&sm.PB[0][hs][ln])[w & 1] = make_uint2(o[0], o[1]); else sm.PB[mt][hs][ln] = make_uint4(o[0], o[1], o[2], o[3]);
      } else if (MT == 2 || !(w & 1)) {   // far: summed weights of 16 rounds, near ones masked out
        uint32_t o[4] = {0, 0, 0, 0};
        if (rd >= 0) { const uint4 z = sm.MS[mt][rd][ln]; const uint32_t zw[4] = {z.x, z.y, z.z, z.w}; const int fm = (valid(rd) & ~nearm(rd)) >> (4 * q); const float4 s4 = *reinterpret_cast<const float4*>(&y.SV[hs][4 * q]); const float sv[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
          for (int e = 0; e < 2; e++) { float v[4];
#pragma unroll
            for (int k = 0; k < 4; k++) { bf x; *reinterpret_cast<uint16_t*>(&x) = (uint16_t)(zw[(k & 2) + e] >> (16 * (k & 1))); v[k] = (fm >> k) & 1 ? f(x) : 0.f; den[e] += v[k]; v[k] = v[k] > 0.f ? v[k] * sv[k] : 0.f; }
            o[e] = pkb(v[0], v[1]); o[2 + e] = pkb(v[2], v[3]); } }
        sm.PB[mt][hs][ln] = make_uint4(o[0], o[1], o[2], o[3]);
      }
      __syncthreads();
#pragma unroll
      for (int e2 = 0; e2 < 2; e2++) { if ((e2 ? id[1] : id[0]) < 0) continue; uint4 A[MT];   // this warp accumulates V dims 64 w .. 64 w + 63
#pragma unroll
        for (int m = 0; m < MT; m++) A[m] = sm.PB[m][e2][ln];
#pragma unroll
        for (int i = 0; i < 2; i++) { const uint4 z = *reinterpret_cast<const uint4*>(y.V[e2] + (2 * w + i) * 512 + ln * 16); const uint32_t wv[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
          for (int e = 0; e < 4; e++) { const uint32_t b0 = i2b(wv[e], LO), b1 = i2b(wv[e], HI);
#pragma unroll
            for (int m = 0; m < MT; m++) mma_bf(acc[m][4 * i + e], A[m].x, A[m].y, A[m].z, A[m].w, b0, b1); } } }
      if (ph == 0)
#pragma unroll
        for (int s = 0; s < 2; s++) { const int R = id[s]; if (R < 0 || R >= ncm) continue;   // a recent round is complete now: store its mean row (used from the next step on)
          const float4 s4 = *reinterpret_cast<const float4*>(&y.SV[s][4 * q]); float mx = fmaxf(fmaxf(s4.x, s4.y), fmaxf(s4.z, s4.w)); mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
#pragma unroll
          for (int i = 0; i < 2; i++) { const uint4 z = *reinterpret_cast<const uint4*>(y.V[s] + (2 * w + i) * 512 + ln * 16); const uint32_t wv[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
            for (int e = 0; e < 4; e++) { const uint32_t v4 = wv[e]; float v = ((int)(v4 & 0xff) - 128) * s4.x + ((int)((v4 >> 8) & 0xff) - 128) * s4.y + ((int)((v4 >> 16) & 0xff) - 128) * s4.z + ((int)(v4 >> 24) - 128) * s4.w; v += __shfl_xor_sync(~0u, v, 1); v += __shfl_xor_sync(~0u, v, 2);
              if (!q) VM[(size_t)(R >> 4) * 4096 + (2 * w + i) * 512 + (4 * g + ((R & 15) >> 2)) * 16 + 4 * e + (R & 3)] = (uint8_t)((int)fminf(fmaxf(rintf(v / (16.f * mx)), -127.f), 127.f) + 128); } }
          if (!t) SMg[R] = mx; }
      __syncthreads(); id[0] = nx[0]; id[1] = nx[1]; id[2] = nx[2]; nx[0] = nx[1] = -1;
      if (ph == 1 && id[0] >= 0) { next(nx); if (nx[0] >= 0) fetchN(ib, nx[2], nx[0], nx[1]); }   // everybody is done with this buffer: refill it
    }
  }
  CK(5)
  if (last && !t && ncm > nm) *reinterpret_cast<volatile uint64_t*>(a.NM + u) = (uint64_t)(n + 1) << 40 | (uint64_t)nm << 20 | (uint64_t)ncm;
  putden(den[0], den[1]); __syncthreads();
  auto part = [&](int c2, int qy) { return ((size_t)c2 * 2 * a.ns + u) * 4 * T + qy; };
  if (nc > 1) {   // ---- store the partial sums, then count this block; the last one goes on
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int e = 0; e < 2; e++) { const int qy = 16 * m + g + 8 * e; if (qy >= 4 * T) continue; float* o = a.PA + part(c, qy) * D + 64 * w + 8 * q;
#pragma unroll
        for (int i = 0; i < 2; i++) { const float4* y = &acc[m][4 * i]; reinterpret_cast<float4*>(o + 32 * i)[0] = e ? make_float4(y[0].z, y[1].z, y[2].z, y[3].z) : make_float4(y[0].x, y[1].x, y[2].x, y[3].x); reinterpret_cast<float4*>(o + 32 * i)[1] = e ? make_float4(y[0].w, y[1].w, y[2].w, y[3].w) : make_float4(y[0].y, y[1].y, y[2].y, y[3].y); } }
    if (t < 4 * T) a.DN[part(c, t)] = getden(t);
    __threadfence(); __syncthreads();
    if (t == 0) { const int o = atomicAdd(a.CT + u, 1); sm.last = o == nc - 1; if (sm.last) a.CT[u] = 0; }
    __syncthreads(); if (!sm.last) return; __threadfence();
  }
  uint4 gt[MT][2][2];   // gate values, all loads before the first use
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int e = 0; e < 2; e++)
#pragma unroll
      for (int i = 0; i < 2; i++) { const int qy = 16 * m + g + 8 * e; if (qy < 4 * T) gt[m][e][i] = *reinterpret_cast<const uint4*>(X + (size_t)(qy >> 2) * XW + (kh * 4 + (qy & 3)) * 512 + 256 + 64 * w + 32 * i + 8 * q); }
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int e = 0; e < 2; e++) { const int qy = 16 * m + g + 8 * e; if (qy >= 4 * T) continue; float dn = 0; if (nc == 1) dn = getden(qy); else for (int c2 = 0; c2 < nc; c2++) dn += a.DN[part(c2, qy)]; const float iv = dn > 0.f ? 1.f / dn : 0.f;
#pragma unroll
      for (int i = 0; i < 2; i++) { const float4* y = &acc[m][4 * i]; float v[8];
        if (nc == 1)
#pragma unroll
          for (int k = 0; k < 4; k++) { v[k] = e ? y[k].z : y[k].x; v[4 + k] = e ? y[k].w : y[k].y; }
        else {
#pragma unroll
          for (int k = 0; k < 8; k++) v[k] = 0;
          for (int c2 = 0; c2 < nc; c2++) { const float4* p = reinterpret_cast<const float4*>(a.PA + part(c2, qy) * D + 64 * w + 8 * q + 32 * i); const float4 z0 = p[0], z1 = p[1]; v[0] += z0.x; v[1] += z0.y; v[2] += z0.z; v[3] += z0.w; v[4] += z1.x; v[5] += z1.y; v[6] += z1.z; v[7] += z1.w; } }
        const uint4 z = gt[m][e][i]; const uint32_t zw[4] = {z.x, z.y, z.z, z.w}; uint32_t o[4];
#pragma unroll
        for (int k = 0; k < 4; k++) { bf g0, g1; *reinterpret_cast<uint16_t*>(&g0) = (uint16_t)zw[k]; *reinterpret_cast<uint16_t*>(&g1) = (uint16_t)(zw[k] >> 16); o[k] = pkb(rb(v[2 * k] * iv) * rb(sig(f(g0))), rb(v[2 * k + 1] * iv) * rb(sig(f(g1)))); }
        *reinterpret_cast<uint4*>(a.O + ((size_t)r * T + (qy >> 2)) * 2048 + (kh * 4 + (qy & 3)) * D + 64 * w + 32 * i + 8 * q) = make_uint4(o[0], o[1], o[2], o[3]); } }
#ifdef ATTNZ_CLK
  CK(7) if (t == 0) { float* o = a.DN + ((size_t)a.NC * 2 * a.ns) * 4 * T + ((size_t)c * 2 * a.ns + u) * 10;   // first trip, queries + new rows, upper scores, waiting for them, choice, units (recent, near, far), waiting for them, output; far-eligible rounds, near ones
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = ck[i]; o[8] = (float)nf; o[9] = (float)nn_; }
#endif
}
#ifdef GDNZ_HOST
inline int gof(const FArgs& a, int, cudaStream_t) { const int N = a.NC * 2 * a.ns; if (a.T <= 4) emu::run(N, [&] { nearfar<4, 1>(a); }); else if (a.T <= 8) emu::run(N, [&] { nearfar<8, 1>(a); }); else return -1; return 0; }
#else
template <int TM, int MINB> inline void lpf(const FArgs& a, int N, cudaStream_t st) { cudaFuncSetAttribute(nearfar<TM, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(FSm<TM>)); nearfar<TM, MINB><<<N, 128, sizeof(FSm<TM>), st>>>(a); }
inline int gof(const FArgs& a, int minb, cudaStream_t st) {
  const int N = a.NC * 2 * a.ns; static_assert(sizeof(FSm<8>) <= 54613, "3 blocks per SM");
  if (a.T <= 4) lpf<4, 3>(a, N, st); else if (a.T <= 8) lpf<8, 3>(a, N, st); else return -1;
  const cudaError_t e = cudaGetLastError(); return e == cudaSuccess ? 0 : 1000 + (int)e;
}
#endif
}  // namespace attnz
