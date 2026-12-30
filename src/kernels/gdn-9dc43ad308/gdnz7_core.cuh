// gdnz: GDN mixer for speculative decoding, one kernel, no commit pass. Replaces gdnv + gdnc of src/csrc/spec.cu.
// (gdnz6 = gdnz5 as a pipeline: a fixed number of blocks, each of which works through many heads and loads the data of its next head while it computes the current one. In gdnz5 every block began with a
// memory round trip, 9,500 of its 22,000 cycles, and only four blocks fit on an SM. Same state, interface and math. BITS = 8: a plain step reads the upper 8 bits of S; 12: all of S.)
// (gdnz7 = gdnz6, 12 bits only, with a fold in one pass. gdnz6 unpacks, scales and sums all 16,384 values of S twice, first for the column scales, then for the codes: 3,670 instructions per warp, which is what a fold
// waits for. Here the log keys carry the factor 1 / r_new, so the sum is S_ij / r_i; the values of 64 channels at a time stay in registers as fp16 (32 per lane), are the operands of the output product, give the column
// scales and are then turned into codes. Same state format as gdnz5 / gdnz6; the codes differ in the last place.)
// Pipeline of head k (three groups of asynchronous copies per head, each into a buffer that head k-1 has just given up):
//   A  new rows (q, k, v), conv history, scalars, log scales, r and c of S      issued after the convolution of head k-1
//   B  key log                                                                  issued after the products with the key log and S (or the fold) of head k-1
//   C  S                                                                        issued after the recurrence of head k-1
// A block only works on heads with its own head number blockIdx % 16, so conv weights, decay constants and norm weights are loaded once. The W / 16 blocks of a head number share a counter (CT): every block starts with two
// slots of its own and then takes the next free one; slots that will fold come first, because a folding head takes more than twice as long and would otherwise be what everybody waits for at the end.
// (First version: fixed lists. 246 us per layer at 256 slots, T 8, although the heads add up to 174.)
//
// State of one (slot, head) after pos committed tokens:   S_true = e^{L} S + sum_{base <= i < pos} e^{L - L_i} |k_i|^-1 k_i d_i^T,   L = L_{pos-1}
//   S     S_ij = r_i c_j (Z_ij - 2056) / 16, Z a 12-bit code: upper 8 bits in SH, lower 4 in SL, both in the operand order of the tensor-core instruction. A plain step uses r_i c_j (SH_ij - 128); the row
//         scales go into the key / query operands, the column scales onto the result. When folding, the scales of the new S must be known before the first value is written (S is streamed once), so
//         r comes from the old r and the norms of the log entries, c = max_i |S_ij| / r_i / 127 from the new values themselves.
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
  uint8_t* SH; uint8_t* SL; hf* LK; hf* LD; float* LW; bf* CV; int* HB; float* RC; int* CT;     // SH [B*16, 32, 32, 16], SL [B*16, 16, 32, 16], LK [B*16, KL, 128], LD [B*16, KL/2, 128, 2], LW [B*16, KL, 4], CV [B, CR, 6144], HB [B*16, 2], RC [B*16, 3, 128] = r, c, (gdnz5: m), CT [16 counters, 16 flags (zero between calls), 16 x 32 words: the queues]
  const int* pos; bf* O; const uint8_t* act;                                         // pos [B], O [B*T, 2048], act [B] or null (0: slot skipped)
  const int* off;                                                                    // [B+1] or null: slot r owns rows off[r] .. off[r+1]-1 of x and O, 0 (slot skipped) to 8 of them; rows from off[ns] on are never read
};
// two bytes u = v + 128 -> two exact fp16 values v: 0x6600 | u is 1536 + u (last place 1)
#ifdef GDNZ_HOST
__device__ __forceinline__ uint32_t i2h(uint32_t w, uint32_t sel) { const uint32_t h = __byte_perm(w, 0x66666666u, sel); return (uint32_t)_cvtss_sh(_cvtsh_ss(h & 0xffff) - 1664.f, 0) | (uint32_t)_cvtss_sh(_cvtsh_ss(h >> 16) - 1664.f, 0) << 16; }
#else
__device__ __forceinline__ uint32_t i2h(uint32_t w, uint32_t sel) { const uint32_t h = __byte_perm(w, 0x66666666u, sel), c = 0xE680E680u; const half2 r = __hadd2(*reinterpret_cast<const half2*>(&h), *reinterpret_cast<const half2*>(&c)); return *reinterpret_cast<const uint32_t*>(&r); }
#endif
constexpr uint32_t LO = 0x4140u, HI = 0x4342u;   // bytes 0,1 / 2,3 of a word
__device__ __forceinline__ float wmax(float x) { for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, o)); return x; }
__device__ __forceinline__ uint32_t fbits(float x) {
#ifdef GDNZ_HOST
  uint32_t v; memcpy(&v, &x, 4); return v;
#else
  return __float_as_uint(x);
#endif
}
// volatile loads of 16 and 8 bytes from shared memory: ptxas must not keep their results for a second use
#ifdef GDNZ_HOST
__device__ __forceinline__ uint4 v16(const void* p) { uint4 r; memcpy(&r, p, 16); return r; }
__device__ __forceinline__ uint2 v8(const void* p) { uint2 r; memcpy(&r, p, 8); return r; }
__device__ __forceinline__ float fl(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
#else
__device__ __forceinline__ uint4 v16(const void* p) { uint4 r; asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((uint32_t)__cvta_generic_to_shared(p))); return r; }
__device__ __forceinline__ uint2 v8(const void* p) { uint2 r; asm volatile("ld.volatile.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"((uint32_t)__cvta_generic_to_shared(p))); return r; }
__device__ __forceinline__ float fl(uint32_t u) { return __uint_as_float(u); }
#endif
// a 12-bit code in the low (sel 0x7410) or high (0x7432) half of w -> code - 2056, exactly, without a conversion instruction: 0x4B000000 | code is 2^23 + code
__device__ __forceinline__ float code(uint32_t w, uint32_t sel) { const uint32_t u = __byte_perm(w, 0x4B000000u, sel);
#ifdef GDNZ_HOST
  float x; memcpy(&x, &u, 4); return x - 8390664.f;
#else
  return __uint_as_float(u) - 8390664.f;
#endif
}
// + 1/16 of the two nibbles (value + 8) in bits 0-3 and 4-7 of l, exactly, in fp16
#ifdef GDNZ_HOST
__device__ __forceinline__ uint32_t addlo(uint32_t a, uint32_t l) { const float x = _cvtsh_ss(a & 0xffff) + ((int)(l & 15) - 8) * .0625f, y = _cvtsh_ss(a >> 16) + ((int)((l >> 4) & 15) - 8) * .0625f; return pk(x, y); }
#define GDNZ_NEW 1
#else
__device__ __forceinline__ uint32_t addlo(uint32_t a, uint32_t l) {   // 0x4C00 | n << 6 is 16 + n in fp16 (last place 1/64); minus 24, times 1/16; the sum has 11 significant bits: exact
  const uint32_t n = 0x4C004C00u | ((l & 15u) << 6) | ((l & 0xF0u) << 18), c = 0xCE00CE00u, s = 0x2C002C00u; const half2 v = __hadd2(*reinterpret_cast<const half2*>(&n), *reinterpret_cast<const half2*>(&c)), r = __hfma2(v, *reinterpret_cast<const half2*>(&s), *reinterpret_cast<const half2*>(&a)); return *reinterpret_cast<const uint32_t*>(&r); }
#endif
#ifdef GDNZ_CLK
#define GDNZ_ALL true
#else
#define GDNZ_ALL false
#endif
// Key of column c = 2 q + b + 8 s of S tile kt: 32 (kt/2) + 8 q + 4 (kt%2) + 2 s + b: the keys one lane needs from tiles 2m, 2m+1 are 8 contiguous ones.
// Value channel of row g + 8 s of row tile m (m = 0, 1) of warp w: 32 w + 4 g + 2 m + s.
// SH, SL: unit = tiles k = 2 kp, 2 kp + 1 of row tile m: one 16-byte load per lane, bytes in the order (row g: keys 0,1) (row g+8: keys 0,1) (row g: keys 2,3) (row g+8: keys 2,3) per tile,
// keys counted from 32 kp + 8 q + 4 (k % 2). SL: 4 bits per value in the same order, two units per 16 bytes.
template <int TM, int BITS> struct Sm {   // shared memory of a block; T 8: 54 KB, three blocks per SM
  struct __align__(16) { bf X[3][TM][128], E[3][3][128], Z[2][TM][8]; float4 LW[32]; } IN;    // group A
  __align__(16) hf KQ[2 * TM][128];
  union __align__(16) { hf K[32][128]; uint32_t W[128][16]; } LG;                              // group B: key log; in a folding step then its weighted keys: W[key][4 (e % 4) + e / 4] = entries 2e, 2e + 1, so that a lane reads its four pairs with one load
  union __align__(16) { float2 AC[TM][128]; uint4 S[4][8][32]; } FB;                          // group C: [warp][unit] upper bits of S, later the products
  struct __align__(16) { hf KR[2 * TM][128]; } FA;                                            // q, k times the row scales of the S they meet (folding step: of the new one)
  __align__(16) uint4 LP[4][4][32];                                                           // lower bits of S (group C)
  __align__(16) float2 LQ[TM][TM];                                                            // [j][m]: decayed normalized k_m.k_j, k_m.q_j
  union __align__(16) { float DT[32][2 * TM]; struct { float RS[128]; } F; } D;      // plain step: products with the key log; folding step: e^L r_old / r_new / 16
  float GR[2 * TM][2 * TM], WS[32], DN[32], G[TM], E[TM], BE[TM], red[4][2 * TM], RM[4]; int ctl[2]; uint32_t Q[32]; int nc[4], nn;   // Q, nc: the queue (4 classes x 8 words of 32 slots, entries per class); nn: slot after the next
};
struct Yes { static constexpr bool value = true; }; struct No { static constexpr bool value = false; };
struct Hd { int u, r, T, row0, pos, base; bool dead; };      // head u = 16 slot + head number, its rows, and where its log stands
struct Sc { float r; float4 c; };                           // row scale of key t, column scales of this lane's channels: plain loads, kept in registers
template <int TX, bool PK, int BITS> struct Wk {              // one block: its head number, the constants of that head, its queue. TX: largest number of rows per slot (4 or 8)
  static constexpr int KL = 32, CR = 16;
  const Args& a; const int T_, NU, W; Sm<TX, BITS>& sm; const int h, gi, GN, t, ln, w, g, q, ch0; const float gn, Ah, dth; int cnt, dyn0, stop;
  __device__ __forceinline__ Wk(const Args& a_, int T, int NU_, int W_, Sm<TX, BITS>& sm_) : a(a_), T_(T), NU(NU_), W(W_), sm(sm_), h(blockIdx.x & 15), gi(blockIdx.x >> 4), GN(W_ >> 4), t(threadIdx.x), ln(threadIdx.x & 31), w(threadIdx.x >> 5),
    g((threadIdx.x & 31) >> 2), q(threadIdx.x & 3), ch0(32 * (threadIdx.x >> 5) + 4 * ((threadIdx.x & 31) >> 2)), gn(a_.gn[threadIdx.x]), Ah(a_.A[blockIdx.x & 15]), dth(a_.dt[blockIdx.x & 15]) {}
  __device__ __forceinline__ int rows(int r) const { return PK ? a.off[r + 1] - a.off[r] : T_; }
  // ---- the queue of this head number. Four classes, the longest work first: folding with 5 to 8 rows, folding with 1 to 4, not folding with 5 to 8, with 1 to 4; 8 words of 32 slots each. The order is made by the
  // first block of the group and published in CT: the counters it depends on (HB) change as soon as somebody finishes a head, so a block that starts late would see another order and heads would be served twice or never.
  __device__ __forceinline__ void queue() {
    uint32_t* QL = reinterpret_cast<uint32_t*>(a.CT) + 32 + h * 32; volatile int* rdy = a.CT + 16 + h;
    if (gi == 0) {
#pragma unroll
      for (int k = 0; k < 2; k++) { const int r = t + 128 * k; int c = -1; if (r < (NU >> 4) && (!a.act || GDNZ_ALL || a.act[r]) && rows(r) > 0) { const int2 z = reinterpret_cast<const int2*>(a.HB)[r * 16 + h]; const int n = rows(r); c = (z.y == 0 && a.pos[r] - z.x + n > KL ? 0 : 2) + (n > 4 ? 0 : 1); }
#pragma unroll
        for (int l = 0; l < 4; l++) { const uint32_t m = __ballot_sync(~0u, c == l); if (!ln) { sm.Q[8 * l + w + 4 * k] = m; QL[8 * l + w + 4 * k] = m; } } }
      __threadfence(); __syncthreads(); if (t == 0) { __threadfence(); *rdy = 1; }
    } else {   // the first 16 blocks are the first to be started, so this wait is short and cannot be circular
      if (t == 0) while (*rdy == 0) {}
      __threadfence(); __syncthreads(); if (t < 32) sm.Q[t] = reinterpret_cast<volatile uint32_t*>(QL)[t]; }
    __syncthreads(); cnt = 0;
#pragma unroll
    for (int l = 0; l < 4; l++) { int c = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) c += __popc(sm.Q[8 * l + i]);
      if (t == 0) sm.nc[l] = c; cnt += c; }
    __syncthreads(); dyn0 = 2 * GN; stop = (cnt > dyn0 ? cnt - dyn0 : 0) + GN - 1;   // every block draws numbers until it gets one beyond the list: stop is the last number drawn in this call
  }
  __device__ __forceinline__ int entry(int k) const { if (k >= cnt) return -1; int l = 0; while (k >= sm.nc[l]) k -= sm.nc[l++]; const uint32_t* m = sm.Q + 8 * l; for (int i = 0; i < 8; i++) { const int c = __popc(m[i]); if (k < c) { uint32_t v = m[i]; for (; k > 0; k--) v &= v - 1; return (32 * i + __ffs((int)v) - 1) * 16 + h; } k -= c; } return -1; }
  __device__ __forceinline__ int draw() const { const int v = atomicAdd(a.CT + h, 1); if (v == stop) { a.CT[16 + h] = 0; a.CT[h] = 0; } return entry(dyn0 + v); }   // the last number: every block has read the order, reset for the next call
  __device__ __forceinline__ Hd header(int u) const { Hd y; y.u = u; if (u < 0) return y; y.r = u >> 4; y.T = rows(y.r); y.row0 = PK ? a.off[y.r] : y.r * T_; y.pos = a.pos[y.r]; const int2 z = reinterpret_cast<const int2*>(a.HB)[u]; y.base = z.x; y.dead = z.y != 0; return y; }
  __device__ __forceinline__ int offs(const Hd& y, int s) const { const int o = s - (int)((unsigned)y.base % KL); return o < 0 ? o + KL : o; }   // age rank of ring slot s; valid entry iff rank < p
  __device__ __forceinline__ void groupA(const Hd& y) const { auto& IN = sm.IN; if (y.u >= 0) { const bf* X = a.x + (size_t)y.row0 * XW; const int j = t >> 4, e = 8 * (t & 15);
      if (j < y.T)
#pragma unroll
        for (int i = 0; i < 3; i++) cp16(&IN.X[i][j][e], X + (size_t)j * XW + i * 2048 + h * 128 + e);
#pragma unroll
      for (int k = 0; k < 2; k++) { const int z = t + 128 * k, m = z / 48, i = (z >> 4) % 3; if (z < 144) cp16(&IN.E[i][m][e], a.CV + ((size_t)y.r * CR + ((y.pos - 3 + m) & (CR - 1))) * 6144 + i * 2048 + h * 128 + e); }
      if ((t >> 1) < y.T) cp16(&IN.Z[t & 1][t >> 1][0], X + (size_t)(t >> 1) * XW + 8192 + 16 * (t & 1) + (h & 8));
      if (t < KL) cp16(&IN.LW[t], reinterpret_cast<const float4*>(a.LW) + (size_t)y.u * KL + t); }
    cp_commit(); }
  __device__ __forceinline__ void groupB(const Hd& y) const { if (y.u >= 0) { const hf* LK = a.LK + (size_t)y.u * KL * 128; const int p = y.pos - y.base;
#pragma unroll
      for (int i = 0; i < 4; i++) { const int e_ = t + 128 * i, s_ = e_ >> 4; if (offs(y, s_) < p) cp16(&sm.LG.K[s_][8 * (e_ & 15)], LK + s_ * 128 + 8 * (e_ & 15)); } }
    cp_commit(); }
  __device__ __forceinline__ void groupC(const Hd& y) const { if (y.u >= 0 && !y.dead) { const uint4 *SH = reinterpret_cast<const uint4*>(a.SH) + (size_t)y.u * 1024 + w * 256 + ln, *SL = reinterpret_cast<const uint4*>(a.SL) + (size_t)y.u * 512 + w * 128 + ln; 
#pragma unroll
      for (int k = 0; k < 8; k++) cp16(&sm.FB.S[w][k][ln], SH + k * 32);
#pragma unroll
      for (int k = 0; k < 4; k++) cp16(&sm.LP[w][k][ln], SL + k * 32); }
    cp_commit(); }
  __device__ __forceinline__ Sc scales(const Hd& y) const { Sc z; z.r = 0; z.c = make_float4(0, 0, 0, 0); if (y.u >= 0 && !y.dead) { const float* RC = a.RC + (size_t)y.u * 384; z.r = RC[t]; z.c = *reinterpret_cast<const float4*>(RC + 128 + ch0); } return z; }
  __device__ __forceinline__ void run() {
    queue(); Hd cu = header(entry(gi)), nx = header(entry(gi + GN)); groupA(cu); groupB(cu); groupC(cu); Sc cs_ = scales(cu), ns_; bool more = true;
    if (cu.u < 0 && t == 0) draw();   // no work: this block still draws its one number beyond the list
    for (int nn = 0; cu.u >= 0; cu = nx, nx = header(nn), cs_ = ns_, more = nn >= 0) { if (PK && cu.T <= 4) nn = head<4>(cu, nx, cs_, ns_, more); else nn = head<TX>(cu, nx, cs_, ns_, more); }
    cp_wait(0);
  }
  // ---- one head: TM = 4 or 8, the number of rows the code is laid out for; returns the slot after the next
  template <int TM> __device__ __forceinline__ int head(const Hd& cu, Hd& nx, const Sc& cs_, Sc& ns_, const bool more) const {
  constexpr int N2 = 2 * TM, NT = N2 / 8, ET = KL / 16; int nn = -1;   // columns c = 2 j + (0: k_j, 1: q_j); NT mma column tiles; ET log tiles
  auto &IN = sm.IN; auto &KQ = sm.KQ; auto &LG = sm.LG; auto &FB = sm.FB; auto &FA = sm.FA; auto &LP = sm.LP; auto &LQ = sm.LQ; auto &GR = sm.GR; auto &DT = sm.D.DT; auto &RS = sm.D.F.RS; auto &WS = sm.WS; auto &DN = sm.DN; auto &G = sm.G; auto &E = sm.E; auto &BE = sm.BE; auto &red = sm.red; auto &RM = sm.RM; auto &ctl = sm.ctl;
  hf (*LS)[128] = LG.K; uint32_t (*LKt)[16] = LG.W; float2 (*AC)[128] = FB.AC;
#ifdef GDNZ_CLK
  float ck[8] = {0, 0, 0, 0, 0, 0, 0, 0}; long long ct_ = clock64();
#endif
  const int u = cu.u, r = cu.r, T = cu.T, pos = cu.pos, p = cu.pos - cu.base; const size_t row0 = cu.row0; const bool dead = cu.dead, full = p + T > KL; auto off = [&](int s) { return offs(cu, s); };
  uint4 *SH = reinterpret_cast<uint4*>(a.SH) + (size_t)u * 1024 + w * 256 + ln, *SL = reinterpret_cast<uint4*>(a.SL) + (size_t)u * 512 + w * 128 + ln; float* RC = a.RC + (size_t)u * 384; const hf* LD = a.LD + (size_t)u * KL * 128; const bf* X = a.x + row0 * XW;
  cp_wait(2); __syncthreads();   // group A of this head; everybody has left the previous head
  CK(0)
  const float rt = cs_.r; const float4 co = cs_.c;
  const float Lc = p > 0 ? IN.LW[(unsigned)(pos - 1) % KL].x : 0.f;
  float Lt = 0; bool neg = false;
  if (t < KL) { float s = 0, d2 = 0; if (off(t) < p) { const float4 z = IN.LW[t]; Lt = Lc - z.x; neg = Lt < GDNZ_THETA; s = expf(Lt) * z.y; d2 = z.z; } WS[t] = s; DN[t] = d2; }
  // ---- causal conv (window 4), SiLU.  The weights are loaded for every head anew (they stay in L1): 12 registers less during the fold
  float v[TM]; float4 cc[3];
#pragma unroll
  for (int i = 0; i < 3; i++) cc[i] = reinterpret_cast<const float4*>(a.cw)[i * 2048 + h * 128 + t];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    float e0 = f(IN.E[i][0][t]), e1 = f(IN.E[i][1][t]), e2 = f(IN.E[i][2][t]);
#pragma unroll
    for (int j = 0; j < TM; j++) {
      const bf xj = IN.X[i][j][t]; const float n = j < T ? f(xj) : 0.f, y = rb(silu(rb(e0 * cc[i].x + e1 * cc[i].y + e2 * cc[i].z + n * cc[i].w)));
      if (i < 2) { const int c = 2 * j + 1 - i; KQ[c][t] = __float2half(y); if (!full) FA.KR[c][t] = __float2half(y * rt); } else v[j] = y;
      e0 = e1; e1 = e2; e2 = n;
    }
  }
  if ((t >> 4) < TM && (t >> 4) < T) { const int j = t >> 4, e = 8 * (t & 15);   // the new rows go into the history ring as they came, 16 bytes at a time
#pragma unroll
    for (int i = 0; i < 3; i++) *reinterpret_cast<uint4*>(a.CV + ((size_t)r * CR + ((pos + j) & (CR - 1))) * 6144 + i * 2048 + h * 128 + e) = *reinterpret_cast<const uint4*>(&IN.X[i][j][e]); }
  if (t < TM) { float gg = 0, be = 0; if (t < T) { gg = Ah * log1pf(expf(f(IN.Z[1][t][h & 7]) + dth)); be = rb(sig(f(IN.Z[0][t][h & 7]))); } G[t] = gg; BE[t] = be; }
  if (w == 0) { const int n = __popc(__ballot_sync(~0u, neg)); if (!ln) ctl[0] = n; }
  cp_wait(1);   // group B: the key log
  __syncthreads(); groupA(nx); CK(3)   // conv done, the input buffer belongs to the next head
  // ---- fold / drop decision (committed entries only, so it never has to be undone)
  const int drop = (dead || Lc < GDNZ_THETA) ? ctl[0] : 0;   // negligible entries (weight < e^THETA); only if S itself is negligible
  const bool nodead = !(dead || Lc < GDNZ_THETA), fold = (nodead ? p : p - drop) + T > KL;
  if (t == 0) { float s = 0; for (int j = 0; j < TM; j++) { s += G[j]; G[j] = s; E[j] = expf(s); } }
  const float Cb = dead ? 0.f : expf(Lc); float rn = 0;
  if (fold) {   // row scales of the new S: r_new^2 = (e^L r)^2 + sum_e (w_e k_e)^2 |d_e|^2 / 128, largest one = 1; weighted keys / r_new in place of the raw ones; q, k times r_new for the product with S / r_new
    float y[KL]; rn = Cb * rt; rn *= rn;
#pragma unroll
    for (int i = 0; i < KL; i++) { y[i] = off(i) < p ? __half2float(LS[i][t]) * WS[i] : 0.f; rn += y[i] * y[i] * DN[i]; }
    rn = sqrtf(rn); const float m_ = wmax(rn); if (!ln) RM[w] = m_;
    __syncthreads();   // everybody has read the raw keys
    rn = fmaxf(rn / fmaxf(fmaxf(fmaxf(RM[0], RM[1]), fmaxf(RM[2], RM[3])), 1e-20f), 1e-5f); const float ri = 1.f / rn; RS[t] = Cb * rt * ri * 0.0625f;
#pragma unroll
    for (int j = 0; j < 4; j++) *reinterpret_cast<uint4*>(&LKt[t][4 * j]) = make_uint4(pk(y[2 * j] * ri, y[2 * j + 1] * ri), pk(y[2 * j + 8] * ri, y[2 * j + 9] * ri), pk(y[2 * j + 16] * ri, y[2 * j + 17] * ri), pk(y[2 * j + 24] * ri, y[2 * j + 25] * ri));
#pragma unroll
    for (int c = 0; c < N2; c++) FA.KR[c][t] = __float2half(__half2float(KQ[c][t]) * rn);
  }
  // ---- B fragments of [k|q]; Gram matrix (warp 0), dots with the old log (warps 1..ET)
  uint32_t B[NT][8][2];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int m = 0; m < 4; m++) { const uint4 z = *reinterpret_cast<const uint4*>(&KQ[8 * n + g][32 * m + 8 * q]); B[n][2 * m][0] = z.x; B[n][2 * m][1] = z.y; B[n][2 * m + 1][0] = z.z; B[n][2 * m + 1][1] = z.w; }
  const bool rd = nodead && !fold;   // a head whose S has just become negligible does not read it any more
  if (t == 96) sm.nn = more ? draw() : -1;   // the warp without small products fetches the slot after the next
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
      else if (!fold) { const int i = (w - 1) * 16 + g; DT[i][c0] = c[n].x; DT[i][c0 + 1] = c[n].y; DT[i + 8][c0] = c[n].z; DT[i + 8][c0 + 1] = c[n].w; }
    }
  }
  CK(1)   // fragments, Gram matrix, dots with the log (and the weighted keys if folding)
  // ---- S pass: 32 value channels per warp = 2 row tiles x 8 key tiles
  float4 C[2][NT];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int n = 0; n < NT; n++) C[m][n] = make_float4(0, 0, 0, 0);
  // ---- normalize the columns, add the log part: C += LD^T [e^{L - L_i} |k_i|^-1 dot_i,c n_c]
  auto columns = [&](auto plain_, const uint4 (&ld)[ET][2]) { constexpr bool P_ = decltype(plain_)::value;
    const float cs = P_ ? Cb : 1.f, cf[4] = {P_ ? co.x : 1.f, P_ ? co.y : 1.f, P_ ? co.z : 1.f, P_ ? co.w : 1.f};   // a plain block still owes the column scales
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const int c1 = 8 * n + 2 * q, c = 8 * n + g; const float s0 = rsqrtf(GR[c1][c1] + 1e-6f) * cs, s1 = rsqrtf(GR[c1 + 1][c1 + 1] + 1e-6f) * QS * cs, nc = rsqrtf(GR[c][c] + 1e-6f) * (g & 1 ? QS : 1.f);
#pragma unroll
      for (int m = 0; m < 2; m++) { C[m][n].x *= s0 * cf[2 * m]; C[m][n].y *= s1 * cf[2 * m]; C[m][n].z *= s0 * cf[2 * m + 1]; C[m][n].w *= s1 * cf[2 * m + 1]; }
      if (P_ && p > 0) {
#pragma unroll
        for (int et = 0; et < ET; et++) {
          const int i = 16 * et + 2 * q; const uint32_t b0_ = pk(DT[i][c] * WS[i] * nc, DT[i + 1][c] * WS[i + 1] * nc), b1_ = pk(DT[i + 8][c] * WS[i + 8] * nc, DT[i + 9][c] * WS[i + 9] * nc);
          mma(C[0][n], ld[et][0].x, ld[et][0].y, ld[et][1].x, ld[et][1].y, b0_, b1_); mma(C[1][n], ld[et][0].z, ld[et][0].w, ld[et][1].z, ld[et][1].w, b0_, b1_);
        }
      }
      const int j = 4 * n + q, ch = 32 * w + 4 * g;
      AC[j][ch] = make_float2(C[0][n].x, C[0][n].y); AC[j][ch + 1] = make_float2(C[0][n].z, C[0][n].w); AC[j][ch + 2] = make_float2(C[1][n].x, C[1][n].y); AC[j][ch + 3] = make_float2(C[1][n].z, C[1][n].w);
    }
  };
  // the two kinds of steps in separate branches, so that neither holds registers for the other
  if (!fold) {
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
    cp_wait(1);
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
      for (int kp = 0; kp < 4; kp++) { const uint4 z = FB.S[w][4 * m + kp][ln]; const uint32_t zw[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
        for (int b_ = 0; b_ < 2; b_++) { uint32_t a0 = i2h(zw[2 * b_], LO), a1 = i2h(zw[2 * b_], HI), a2 = i2h(zw[2 * b_ + 1], LO), a3 = i2h(zw[2 * b_ + 1], HI);
          if (BITS == 12) { const uint4 l4 = LP[w][2 * m + (kp >> 1)][ln]; const uint32_t l = b_ ? (kp & 1 ? l4.w : l4.y) : (kp & 1 ? l4.z : l4.x); a0 = addlo(a0, l); a1 = addlo(a1, l >> 8); a2 = addlo(a2, l >> 16); a3 = addlo(a3, l >> 24); }
#pragma unroll
          for (int n = 0; n < NT; n++) mma(C[m][n], a0, a1, a2, a3, B[n][2 * kp + b_][0], B[n][2 * kp + b_][1]); } }
  }
    cp_wait(1);   // group C, also when S was not used after all: no copy may land later, this memory gets a second use
    CK(2) __syncthreads(); CK(3) nn = sm.nn; groupB(nx); ns_ = scales(nx); CK(4)   // Gram matrix, dots ready, done with S; the log buffer belongs to the next head
    columns(Yes(), ld);
  } else {
    uint2 A[ET][2]; const float co_[4] = {co.x, co.y, co.z, co.w}; float cn[4];
    auto logs = [&](int m) {
#pragma unroll
      for (int et = 0; et < ET; et++)
#pragma unroll
        for (int s_ = 0; s_ < 2; s_++) { const int pr = 8 * et + q + 4 * s_; A[et][s_] = (off(2 * pr) < p || off(2 * pr + 1) < p) ? *reinterpret_cast<const uint2*>(LD + ((size_t)pr * 128 + 32 * w + 4 * g + 2 * m) * 2) : make_uint2(0, 0); } };
    logs(0);   // under way before the barrier
    CK(2) __syncthreads(); CK(3)   // Gram matrix, LKt ready
    // Registers are what limits this branch (170 per thread with three blocks per SM). v waits in the q rows of KQ, which nobody needs any more
#pragma unroll
    for (int j = 0; j < TM; j++) reinterpret_cast<bf&>(KQ[2 * j + 1][t]) = b(v[j]);   // v is a bf16 value: exact
    // S / r <- e^L (S r_old) / r_new + P / r_new, P = sum of the log; every lane has its own pieces of S, so there is no barrier in here
    cp_wait(1);   // group C (an empty one if S is dead: then RS = 0 and whatever stands in the buffers does not count)
    // values of one lane and tile: x, y of c0 = channel 0, keys 0, 1; z, w = channel 1; c1 the same for keys 2, 3
#pragma unroll
    for (int m = 0; m < 2; m++) { uint32_t val[8][4]; float mx0 = 0, mx1 = 0;   // both halves read the same keys, scales and queries, with volatile loads (v16, v8): otherwise ptxas keeps 100 words of the first half in registers for the second and spills them
#pragma unroll
      for (int kp = 0; kp < 4; kp++) { const uint4 hv = FB.S[w][4 * m + kp][ln], lv = LP[w][2 * m + (kp >> 1)][ln]; const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w}, lw[2] = {kp & 1 ? lv.z : lv.x, kp & 1 ? lv.w : lv.y};
#pragma unroll
        for (int b_ = 0; b_ < 2; b_++) { const int k = 2 * kp + b_, ka = 32 * kp + 8 * q + 4 * b_, ky = 32 * kp + 8 * (g >> 1) + 4 * b_ + (g & 1); const uint4 r4 = v16(RS + ka); const float rs[4] = {fl(r4.x), fl(r4.y), fl(r4.z), fl(r4.w)}; float v[8];
#pragma unroll
          for (int j = 0; j < 2; j++) {   // four 12-bit codes at a time, two per word: values 0, 2 and values 1, 3
            const uint32_t h4 = hw[2 * b_ + j], nb = __byte_perm(lw[b_], 0, j ? 0x4342u : 0x4140u), c02 = ((h4 << 4) & 0x0FF00FF0u) | (nb & 0x000F000Fu), c13 = ((h4 >> 4) & 0x0FF00FF0u) | ((nb >> 4) & 0x000F000Fu); const float f0 = rs[2 * j], f1 = rs[2 * j + 1];
            v[4 * j] = code(c02, 0x7410u) * (f0 * co_[2 * m]); v[4 * j + 1] = code(c13, 0x7410u) * (f1 * co_[2 * m]); v[4 * j + 2] = code(c02, 0x7432u) * (f0 * co_[2 * m + 1]); v[4 * j + 3] = code(c13, 0x7432u) * (f1 * co_[2 * m + 1]); }
          float4 c0 = make_float4(v[0], v[1], v[2], v[3]), c1 = make_float4(v[4], v[5], v[6], v[7]);
          const uint4 l0 = v16(&LKt[ky][4 * q]), l1 = v16(&LKt[ky + 2][4 * q]);
          mma(c0, A[0][0].x, A[0][0].y, A[0][1].x, A[0][1].y, l0.x, l0.y); mma(c1, A[0][0].x, A[0][0].y, A[0][1].x, A[0][1].y, l1.x, l1.y); mma(c0, A[1][0].x, A[1][0].y, A[1][1].x, A[1][1].y, l0.z, l0.w); mma(c1, A[1][0].x, A[1][0].y, A[1][1].x, A[1][1].y, l1.z, l1.w);
          mx0 = fmaxf(fmaxf(mx0, fmaxf(fabsf(c0.x), fabsf(c0.y))), fmaxf(fabsf(c1.x), fabsf(c1.y))); mx1 = fmaxf(fmaxf(mx1, fmaxf(fabsf(c0.z), fabsf(c0.w))), fmaxf(fabsf(c1.z), fabsf(c1.w)));
          val[k][0] = pk(c0.x, c0.y); val[k][1] = pk(c0.z, c0.w); val[k][2] = pk(c1.x, c1.y); val[k][3] = pk(c1.z, c1.w);
#pragma unroll
          for (int n = 0; n < NT; n++) { const uint2 qk = v8(&FA.KR[8 * n + g][32 * kp + 8 * q + 4 * b_]); mma(C[m][n], val[k][0], val[k][1], val[k][2], val[k][3], qk.x, qk.y); } } }
      mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
      cn[2 * m] = fmaxf(mx0, 1e-20f) / 127.f; cn[2 * m + 1] = fmaxf(mx1, 1e-20f) / 127.f; const float i0 = 16.f / cn[2 * m], i1 = 16.f / cn[2 * m + 1]; uint32_t lo[4]; if (m == 0) logs(1);   // in flight while the codes of the first half are made
#pragma unroll
      for (int kp = 0; kp < 4; kp++) { uint32_t o[4];
#pragma unroll
        for (int b_ = 0; b_ < 2; b_++) { uint32_t nb[2];
#pragma unroll
          for (int j = 0; j < 2; j++) {   // 1.5 * 2^23 + 2056: the rounded code stands in the low 16 bits; |z| <= 2033
            const float2 u = up(val[2 * kp + b_][2 * j]), z = up(val[2 * kp + b_][2 * j + 1]); const uint32_t a02 = __byte_perm(fbits(u.x * i0 + 12584968.f), fbits(z.x * i1 + 12584968.f), 0x5410u), a13 = __byte_perm(fbits(u.y * i0 + 12584968.f), fbits(z.y * i1 + 12584968.f), 0x5410u);
            o[2 * b_ + j] = ((a02 >> 4) & 0x00FF00FFu) | ((a13 << 4) & 0xFF00FF00u); nb[j] = (a02 & 0x000F000Fu) | ((a13 << 4) & 0x00F000F0u); }
          lo[2 * (kp & 1) + b_] = __byte_perm(nb[0], nb[1], 0x6420u); }
        SH[(4 * m + kp) * 32] = make_uint4(o[0], o[1], o[2], o[3]); if (kp & 1) SL[(2 * m + (kp >> 1)) * 32] = make_uint4(lo[0], lo[1], lo[2], lo[3]); } }
    RC[t] = rn; if (!q) *reinterpret_cast<float4*>(RC + 128 + ch0) = make_float4(cn[0], cn[1], cn[2], cn[3]);
    __syncthreads();   // everybody is done with S: the products take its place
#pragma unroll
    for (int j = 0; j < TM; j++) v[j] = f(reinterpret_cast<const bf&>(KQ[2 * j + 1][t]));
    nn = sm.nn; groupB(nx); ns_ = scales(nx); CK(4) const uint4 none[ET][2] = {}; columns(No(), none);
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
  {   // |o_j|^2, |d_j|^2 of this warp's 32 channels: N2 sums at once, halved in every step; lane l ends with sum l % N2 ... by its upper bits
    float s[N2];
#pragma unroll
    for (int j = 0; j < TM; j++) { s[j] = o[j] * o[j]; s[TM + j] = d[j] * d[j]; }
    int n = N2, bit = 16;
#pragma unroll
    for (int k = 0; k < (TM == 8 ? 4 : 3); k++) { n >>= 1;
#pragma unroll
      for (int i = 0; i < n; i++) { const bool up_ = ln & bit; const float snd = up_ ? s[i] : s[i + n], kp_ = up_ ? s[i + n] : s[i]; s[i] = kp_ + __shfl_xor_sync(~0u, snd, bit); }
      bit >>= 1; }
#pragma unroll
    for (; bit; bit >>= 1) s[0] += __shfl_xor_sync(~0u, s[0], bit);
    constexpr int LOW = 32 / N2; if (ln % LOW == 0) red[w][ln / LOW] = s[0];   // lane's upper bits = index of its sum
  }
  __syncthreads(); groupC(nx); CK(6)   // recurrence, norm; the S buffer belongs to the next head
  float Ln = fold ? 0.f : Lc; float4* LWo = reinterpret_cast<float4*>(a.LW) + (size_t)u * KL;
  if (!fold && !nodead && Lc < -64.f) { Ln = 0.f; if (t < KL && off(t) >= drop && off(t) < p) LWo[t].x = -Lt; }   // dead head: move the origin of L so that it stays small
#pragma unroll
  for (int j = 0; j < TM; j++) if (j < T) {
    const float nr = rsqrtf((red[0][j] + red[1][j] + red[2][j] + red[3][j]) / 128 + 1e-6f); const int s = (unsigned)(pos + j) % KL;
    a.O[(row0 + j) * 2048 + h * 128 + t] = b(rb(rb(o[j] * nr) * gn) * silu(f(gz[j])));
    a.LD[((size_t)u * KL + (s & ~1)) * 128 + 2 * t + (s & 1)] = __float2half(d[j]);
    if (t < 16) reinterpret_cast<uint4*>(a.LK)[((size_t)u * KL + s) * 16 + t] = *reinterpret_cast<const uint4*>(&KQ[2 * j][8 * t]);
  }
  if (t < T) LWo[(unsigned)(pos + t) % KL] = make_float4(Ln + G[t], rsqrtf(GR[2 * t][2 * t] + 1e-6f), (red[0][TM + t] + red[1][TM + t] + red[2][TM + t] + red[3][TM + t]) / 128, 0.f);
  if (t == 0) { const int nb = fold ? pos : cu.base + drop, nd = fold ? 0 : !nodead; if (nb != cu.base || nd != (int)dead) reinterpret_cast<int2*>(a.HB)[u] = make_int2(nb, nd); }
#ifdef GDNZ_CLK
  CK(7) if (t == 0) { float* o = reinterpret_cast<float*>(const_cast<uint8_t*>(a.act)) + (size_t)u * 10;
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = ck[i]; o[8] = fold; o[9] = dead; }
#endif
  return nn;
  }
};
template <int TX, int MINB, bool PK, int BITS>
__global__ void __launch_bounds__(128, MINB) verify(const Args a, const int T_, const int NU, const int W) {
  static_assert(TX == 4 || TX == 8, "TX"); static_assert(BITS == 12, "BITS");
  GDNZ_DYN(dyn); Wk<TX, PK, BITS> k(a, T_, NU, W, *reinterpret_cast<Sm<TX, BITS>*>(dyn)); k.run();
}
inline int launched() {
#ifdef GDNZ_HOST
  return 0;
#else
  const cudaError_t e = cudaGetLastError(); return e == cudaSuccess ? 0 : 1000 + (int)e;   // a launch that fails is silent otherwise: O would keep old data
#endif
}
// ns = number of slots served by this call: slots 0 .. ns-1 of the state buffers, which may be allocated for more slots. T and ns may change from call to call. a.off != null: rows per slot from off, T is ignored. bits: 12
inline int launch(const Args& a, int ns, int T, int KL, int CR, int bits, int, cudaStream_t st) {
  if (KL != 32 || CR != 16 || bits != 12) return -1;
  const int NU = ns * 16; if (ns > 256) return -1;
#ifdef GDNZ_HOST
  const char* ew = getenv("GDNZ_W"); int W = ew ? atoi(ew) : 32; if (W > NU) W = NU;
#define GM(TM, P, BITS) { emu::run(W, [&] { verify<TM, 1, P, BITS>(a, T, NU, W); }); return launched(); }
#else
  int dev = 0, sms = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev); int W = sms * 3 / 16 * 16; if (W > NU) W = NU;   // three blocks per SM, a multiple of 16
#define GM(TM, P, BITS) { static_assert(sizeof(Sm<TM, BITS>) <= 54613, "three blocks per SM"); cudaFuncSetAttribute(verify<TM, 3, P, BITS>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Sm<TM, BITS>)); verify<TM, 3, P, BITS><<<W, 128, sizeof(Sm<TM, BITS>), st>>>(a, T, NU, W); return launched(); }
#endif
#define GB(TM, P) GM(TM, P, 12)
  if (a.off) GB(8, true)
  if (T <= 4) GB(4, false)
  if (T <= 8) GB(8, false)
  return -1;
#undef GB
#undef GM
}
}  // namespace gdnz
