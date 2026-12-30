// gdnz: GDN mixer for speculative decoding, one kernel, no commit pass. Replaces gdnv + gdnc of src/csrc/spec.cu.
// (gdnz9 = the exact kernel gdnz3 as a pipeline: same state (S in fp16 plus a 16-bit residual), same arithmetic in the same order, outputs and state bit-identical to gdnz3. From gdnz6 it has the queue and the copies
// ahead of time, from gdnz8 the small number of memory instructions: a fixed number of blocks, each of which works through many heads and loads the data of its next head while it computes the current one.)
// Pipeline of head k (three groups of asynchronous copies per head, each into a buffer that head k-1 has just given up):
//   A  new rows (q, k, v), conv history, scalars, log scales                    issued after the convolution of head k-1
//   B  key log                                                                  issued after the products with the key log and S (or the fold) of head k-1
//   C  S                                                                        issued after the recurrence of head k-1
// S has 16 tiles of 512 bytes per warp, but only 14 fit into shared memory. A plain step takes the last two with ordinary loads while the small products run. A folding step needs the residuals as well (32 tiles): the buffer
// is a ring of 7 tiles + residuals; every lane refills its own 16 bytes as soon as it has read them, so there is no barrier.
// A block only works on heads with its own head number blockIdx % 16, so decay constants and norm weights are loaded once. The first head of a block is fixed (slot = number of the block in its group of W / 16) and starts at
// once; meanwhile the first block of the group puts the other slots in order, those that will fold first, because a folding head takes twice as long and would otherwise be what everybody waits for at the end. The second head
// comes from that list by position, all further ones from a shared counter (CT). With at most as many heads as blocks (up to 20 slots) there is no list.
//
// State of one (slot, head) after pos committed tokens:   S_true = e^{L} S + sum_{base <= i < pos} e^{L - L_i} |k_i|^-1 k_i d_i^T,   L = L_{pos-1}
//   S     fp16 in the operand order of the tensor-core instruction (SH), and the residual (S_true - fp16) * 4096 in fp16 (SL), touched only when folding.
//   log   ring of KL entries indexed by absolute position % KL: k_i raw (a bf16 value, exact in fp16), d_i fp16 (entry pairs interleaved), LW: L_i = decay (log) accumulated since the last fold,
//         |k_i|^-1.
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
// -DGDNZ_TL: time line of the blocks instead; `act` is then uint64 [blocks, 8]: start, order of the queue known, first head done, end (ns), heads, SM
#ifdef GDNZ_TL
__device__ __forceinline__ uint64_t gtime() { uint64_t x; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(x)); return x; }
__device__ __forceinline__ uint32_t smid() { uint32_t x; asm volatile("mov.u32 %0, %%smid;" : "=r"(x)); return x; }
#endif
#ifdef GDNZ_CLK
#define CK(i) { const long long now_ = clock64(); ck[i] += (float)(now_ - ct_); ct_ = now_; }
#else
#define CK(i)
#endif
struct Args {
  const bf* x; const float* cw; const float* A; const float* dt; const float* gn;   // x [B*T, 8224], cw [6144, 4], A dt [16], gn [128]
  hf* SH; hf* SL; hf* LK; hf* LD; float* LW; bf* CV; int* HB; int* CT;     // SH, SL [B*16, 64, 32, 8], LK [B*16, KL, 128], LD [B*16, KL/2, 128, 2], LW [B*16, KL, 2], CV [B, CR, 6144], HB [B*16, 2], CT [16 counters, 16 flags (zero between calls), 16 x 32 words: the queues]
  const int* pos; bf* O; const uint8_t* act;                                         // pos [B], O [B*T, 2048], act [B] or null (0: slot skipped)
  const int* off;                                                                    // [B+1] or null: slot r owns rows off[r] .. off[r+1]-1 of x and O, 0 (slot skipped) to 8 of them; rows from off[ns] on are never read
};
// volatile loads of 16 bytes from global and shared memory, 8 bytes from shared memory: ptxas neither moves them nor keeps their results for a second use
#ifdef GDNZ_HOST
__device__ __forceinline__ uint4 v16(const void* p) { uint4 r; memcpy(&r, p, 16); return r; }
__device__ __forceinline__ uint2 v8(const void* p) { uint2 r; memcpy(&r, p, 8); return r; }
__device__ __forceinline__ uint4 g16(const void* p) { return v16(p); }
__device__ __forceinline__ float fl(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
#else
__device__ __forceinline__ uint4 v16(const void* p) { uint4 r; asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((uint32_t)__cvta_generic_to_shared(p))); return r; }
__device__ __forceinline__ uint2 v8(const void* p) { uint2 r; asm volatile("ld.volatile.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"((uint32_t)__cvta_generic_to_shared(p))); return r; }
__device__ __forceinline__ uint4 g16(const void* p) { uint4 r; asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ float fl(uint32_t u) { return __uint_as_float(u); }
#endif
__device__ __forceinline__ uint32_t pkb(float lo, float hi) {   // two bf16 values
#ifdef GDNZ_HOST
  return (uint32_t)b(lo).x | (uint32_t)b(hi).x << 16;
#else
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
#endif
}
__device__ __forceinline__ float bup(uint32_t w, int hi) { return fl(hi ? w & 0xffff0000u : w << 16); }   // one of two packed bf16 values
#if defined(GDNZ_CLK) || defined(GDNZ_TL)
#define GDNZ_ALL true
#else
#define GDNZ_ALL false
#endif
// Key of column c = 2 q + b + 8 s of S tile kt: 32 (kt/2) + 8 q + 4 (kt%2) + 2 s + b: the keys one lane needs from tiles 2m, 2m+1 are 8 contiguous ones.
// Value channel of row g + 8 s of row tile m (m = 0, 1) of warp w: 32 w + 4 g + 2 m + s.
constexpr int NS = 14;       // tiles of S per warp in shared memory
template <int TM> struct Sm {   // shared memory of a block; T 8: 53 KB, three blocks per SM
  struct __align__(16) { bf X[3][3 + TM][128], Z[2][TM][8]; float2 LW[32]; } IN;                // group A.  X: the last 3 rows of the conv history, then the new rows
  __align__(16) hf KQ[2 * TM][128];
  union __align__(16) { hf K[32][128]; uint32_t W[128][16]; } LG;                              // group B: key log; in a folding step then its weighted keys: W[key][4 (e % 4) + e / 4] = entries 2e, 2e + 1, so that a lane reads its four pairs with one load
  union __align__(16) { float2 AC[TM][128]; uint4 S[NS][4][32]; } FB;                          // group C: [tile][warp] of S, later the products
  __align__(16) float2 LQ[TM][TM];                                                            // [j][m]: decayed normalized k_m.k_j, k_m.q_j
  union __align__(16) { float DT[2 * TM][32]; bf V[TM][128]; } D;                             // plain step: weighted products with the key log, [new row's q or k][entry]; folding step: v waits here
  float GR[2 * TM][2 * TM], G[TM], E[TM], BE[TM]; __align__(16) float WS[32]; __align__(16) float red[TM][4]; int ctl[2]; uint32_t Q[32]; int nc[4], nn;   // Q, nc: the queue (4 classes x 8 words of 32 slots, entries per class); nn: slot after the next
};
// N sums at once over the 32 lanes, halved in every step: lane l ends with sum number (upper log2 N bits of l) in s[0]
template <int N> __device__ __forceinline__ void halves(float* s, int bit, int ln) {
  if constexpr (N > 1) { constexpr int H = N / 2; const bool up_ = ln & bit;
#pragma unroll
    for (int i = 0; i < H; i++) { const float snd = up_ ? s[i] : s[i + H], kp_ = up_ ? s[i + H] : s[i]; s[i] = kp_ + __shfl_xor_sync(~0u, snd, bit); }
    halves<H>(s, bit >> 1, ln);
  } else {
#pragma unroll 5
    for (; bit; bit >>= 1) s[0] += __shfl_xor_sync(~0u, s[0], bit); }
}
__device__ __forceinline__ void unpack8(float4& c0, float4& c1, const uint4& z) { const float2 a = up(z.x), b = up(z.y), c = up(z.z), d = up(z.w); c0 = make_float4(a.x, a.y, b.x, b.y); c1 = make_float4(c.x, c.y, d.x, d.y); }
struct Yes { static constexpr bool value = true; }; struct No { static constexpr bool value = false; };
struct Hd { int u, r, T, row0, pos, base; bool dead, full; };      // head u = 16 slot + head number, its rows, where its log stands, whether the log has room for the new rows
template <int TX, bool PK, bool FT> struct Wk {              // one block: its head number, the constants of that head, its queue. TX: largest number of rows per slot (4 or 8); FT: every slot has exactly TX rows
  static constexpr int KL = 32, CR = 16;
  const Args& a; const int T_, NU, W; Sm<TX>& sm; const int h, gi, GN, t, ln, w, g, q, ch0; const float2 gn2; const float Ah, dth; int cnt, dyn0, stop; bool fresh;   // fresh: the order has not been read yet
 
  __device__ __forceinline__ Wk(const Args& a_, int T, int NU_, int W_, Sm<TX>& sm_) : a(a_), T_(T), NU(NU_), W(W_), sm(sm_), h(blockIdx.x & 15), gi(blockIdx.x >> 4), GN(W_ >> 4), t(threadIdx.x), ln(threadIdx.x & 31), w(threadIdx.x >> 5),
    g((threadIdx.x & 31) >> 2), q(threadIdx.x & 3), ch0(32 * (threadIdx.x >> 5) + 4 * ((threadIdx.x & 31) >> 2)), gn2(*reinterpret_cast<const float2*>(a_.gn + (threadIdx.x & ~1))), Ah(a_.A[blockIdx.x & 15]), dth(a_.dt[blockIdx.x & 15]) {}
  __device__ __forceinline__ int rows(int r) const { return FT ? TX : PK ? a.off[r + 1] - a.off[r] : T_; }
  __device__ __forceinline__ bool active(int r) const { return (!a.act || GDNZ_ALL || a.act[r]) && rows(r) > 0; }
  // ---- the queue of this head number: the slots from GN on (slot gi < GN is the first head of block gi; if there are not more heads than blocks, there is no queue). Four classes, the longest work first: folding with
  // 5 to 8 rows, folding with 1 to 4, not folding with 5 to 8, with 1 to 4; 8 words of 32 slots each. The order is made by the first block of the group before anything else and published in CT: the counters it depends
  // on (HB) change as soon as somebody finishes a head, so a block that starts late would see another order and heads would be served twice or never.
  __device__ __forceinline__ void publish() const { uint32_t* QL = reinterpret_cast<uint32_t*>(a.CT) + 32 + h * 32;
#pragma unroll
    for (int k = 0; k < 2; k++) { const int r = t + 128 * k; int c = -1; if (r >= GN && r < (NU >> 4) && active(r)) { const int2 z = reinterpret_cast<const int2*>(a.HB)[r * 16 + h]; const int n = rows(r); c = (z.y == 0 && a.pos[r] - z.x + n > KL ? 0 : 2) + (n > 4 ? 0 : 1); }
#pragma unroll
      for (int l = 0; l < 4; l++) { const uint32_t m = __ballot_sync(~0u, c == l); if (!ln) QL[8 * l + w + 4 * k] = m; } }
    __threadfence(); __syncthreads(); if (t == 0) { __threadfence(); *(volatile int*)(a.CT + 16 + h) = 1; } }
  __device__ __forceinline__ void order() {   // the 16 publishing blocks are the first to be started, so this wait is short and cannot be circular
    if (t == 0) while (*(volatile int*)(a.CT + 16 + h) == 0) {}
    __threadfence(); __syncthreads(); if (t < 32) sm.Q[t] = reinterpret_cast<volatile uint32_t*>(a.CT)[32 + h * 32 + t];
    __syncthreads(); cnt = 0;
#pragma unroll
    for (int l = 0; l < 4; l++) { int c = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) c += __popc(sm.Q[8 * l + i]);
      if (t == 0) sm.nc[l] = c; cnt += c; }
    __syncthreads(); dyn0 = GN; stop = (cnt > dyn0 ? cnt - dyn0 : 0) + GN - 1;   // every block draws numbers until it gets one beyond the list: stop is the last number drawn in this call
  }
  __device__ __forceinline__ int entry(int k) const { if (k >= cnt) return -1; int l = 0; while (k >= sm.nc[l]) k -= sm.nc[l++]; const uint32_t* m = sm.Q + 8 * l; for (int i = 0; i < 8; i++) { const int c = __popc(m[i]); if (k < c) { uint32_t v = m[i]; for (; k > 0; k--) v &= v - 1; return (32 * i + __ffs((int)v) - 1) * 16 + h; } k -= c; } return -1; }
  __device__ __forceinline__ int draw() const { const int v = atomicAdd(a.CT + h, 1); if (v == stop) { a.CT[16 + h] = 0; a.CT[h] = 0; } return entry(dyn0 + v); }   // the last number: every block has read the order, reset for the next call
  __device__ __forceinline__ Hd header(int u) const { Hd y; y.u = u; if (u < 0) return y; y.r = u >> 4; y.T = rows(y.r); y.row0 = PK ? a.off[y.r] : y.r * T_; y.pos = a.pos[y.r]; const int2 z = reinterpret_cast<const int2*>(a.HB)[u]; y.base = z.x; y.dead = z.y != 0; y.full = y.pos - z.x + y.T > KL; return y; }
  __device__ __forceinline__ int offs(const Hd& y, int s) const { return (s - y.base) & (KL - 1); }   // age rank of ring slot s; valid entry iff rank < p
  __device__ __forceinline__ void groupA(const Hd& y) const { auto& IN = sm.IN; if (y.u >= 0) { const bf* X = a.x + (size_t)y.row0 * XW; const int j = t >> 4, e = 8 * (t & 15);
      if (j < y.T)
#pragma unroll
        for (int i = 0; i < 3; i++) cp16(&IN.X[i][3 + j][e], X + (size_t)j * XW + i * 2048 + h * 128 + e);
#pragma unroll
      for (int k = 0; k < 2; k++) { const int z = t + 128 * k, m = z / 48, i = (z >> 4) % 3; if (z < 144) cp16(&IN.X[i][m][e], a.CV + ((size_t)y.r * CR + ((y.pos - 3 + m) & (CR - 1))) * 6144 + i * 2048 + h * 128 + e); }
      if ((t >> 1) < y.T) cp16(&IN.Z[t & 1][t >> 1][0], X + (size_t)(t >> 1) * XW + 8192 + 16 * (t & 1) + (h & 8));
      if (t < KL / 2) cp16(&IN.LW[2 * t], reinterpret_cast<const float2*>(a.LW) + (size_t)y.u * KL + 2 * t); }
    cp_commit(); }
  __device__ __forceinline__ void groupB(const Hd& y) const { if (y.u >= 0) { const hf* LK = a.LK + (size_t)y.u * KL * 128; const int p = y.pos - y.base;
#pragma unroll
      for (int i = 0; i < 4; i++) { const int e_ = t + 128 * i, s_ = e_ >> 4; if (offs(y, s_) < p) cp16(&sm.LG.K[s_][8 * (e_ & 15)], LK + s_ * 128 + 8 * (e_ & 15)); } }
    cp_commit(); }
  // tile i = 8 m + k of S for this lane: row tile m (of two), key tile k. Full log: the first 7 tiles of the folding order (sq) with their residuals, side by side; else tiles 0-13
  static __device__ __forceinline__ int sq(int s) { return 8 * (s & 1) + (s >> 1); }
  __device__ __forceinline__ const uint4* tile(const hf* S, int u, int i) const { return reinterpret_cast<const uint4*>(S) + (size_t)u * 2048 + w * 512 + i * 32 + ln; }
  __device__ __forceinline__ void groupC(const Hd& y) const { if (y.u >= 0 && !y.dead) { const uint4* H = tile(a.SH, y.u, 0); uint4* d = &sm.FB.S[0][w][ln];   // one address each and constant distances
      if (y.full) { const uint4* L = tile(a.SL, y.u, 0);
#pragma unroll
        for (int i = 0; i < NS / 2; i++) { cp16(d + 256 * i, H + 32 * sq(i)); cp16(d + 256 * i + 128, L + 32 * sq(i)); } }
      else
#pragma unroll
        for (int i = 0; i < NS; i++) cp16(d + 128 * i, H + 32 * i); }
    cp_commit(); }
  __device__ __forceinline__ void run() {
#ifdef GDNZ_TL
    uint64_t t0 = gtime(), t1 = 0, t2 = 0; int hn = 0;
#endif
    fresh = NU > W; if (fresh && gi == 0) publish();
#ifdef GDNZ_TL
    t1 = gtime();
#endif
    Hd cu = header(active(gi) ? gi * 16 + h : -1), nx = header(-1); bool more = false; groupA(cu); groupB(cu); groupC(cu);
    if (cu.u < 0 && fresh) {   // slot gi is idle: begin with the list. A block without any work still draws its one number beyond the list
      order(); fresh = false; cu = header(entry(gi)); groupA(cu); groupB(cu); groupC(cu); if (t == 0) sm.nn = draw(); __syncthreads(); const int e = sm.nn; nx = header(e); more = e >= 0; }
    for (int nn = 0; cu.u >= 0; cu = nx, nx = header(nn), more = nn >= 0) { if (PK && cu.T <= 4) nn = head<4>(cu, nx, more); else nn = head<TX>(cu, nx, more);
#ifdef GDNZ_TL
      if (!hn++) t2 = gtime();
#endif
    }
    cp_wait(0);
#ifdef GDNZ_TL
    __syncthreads(); if (t == 0) { uint64_t* o = reinterpret_cast<uint64_t*>(const_cast<uint8_t*>(a.act)) + (size_t)blockIdx.x * 8; o[0] = t0; o[1] = t1; o[2] = t2; o[3] = gtime(); o[4] = hn; o[5] = smid(); }
#endif
  }
  // ---- one head: TM = 4 or 8, the number of rows the code is laid out for; returns the slot after the next
  template <int TM> __device__ __forceinline__ int head(const Hd& cu, Hd& nx, bool more) {
  constexpr int N2 = 2 * TM, NT = N2 / 8, ET = KL / 16; int nn = -1;   // columns c = 2 j + (0: k_j, 1: q_j); NT mma column tiles; ET log tiles
  auto &IN = sm.IN; auto &KQ = sm.KQ; auto &LG = sm.LG; auto &FB = sm.FB; auto &LQ = sm.LQ; auto &GR = sm.GR; auto &DT = sm.D.DT; auto &WS = sm.WS; auto &G = sm.G; auto &E = sm.E; auto &BE = sm.BE; auto &red = sm.red; auto &ctl = sm.ctl;
  hf (*LS)[128] = LG.K; uint32_t (*LKt)[16] = LG.W; float2 (*AC)[128] = FB.AC;
#ifdef GDNZ_CLK
  float ck[8] = {0, 0, 0, 0, 0, 0, 0, 0}; long long ct_ = clock64();
#endif
  const int u = cu.u, r = cu.r, T = FT ? TM : cu.T, pos = cu.pos, p = cu.pos - cu.base; const size_t row0 = cu.row0; const bool dead = cu.dead; auto off = [&](int s) { return offs(cu, s); };
  const hf* LD = a.LD + (size_t)u * KL * 128; const bf* X = a.x + row0 * XW;
  cp_wait(2); __syncthreads();   // group A of this head; everybody has left the previous head
  CK(0)
  const float Lc = p > 0 ? IN.LW[(unsigned)(pos - 1) % KL].x : 0.f;
  float Lt = 0; bool neg = false;
  if (t < KL) { float s = 0; if (off(t) < p) { const float2 z = IN.LW[t]; Lt = Lc - z.x; neg = Lt < GDNZ_THETA; s = expf(Lt) * z.y; } WS[t] = s; }
  // ---- causal conv (window 4), SiLU.  The weights are loaded for every head anew (they stay in L1): 12 registers less during the fold
  float v[TM]; const float4* cw = reinterpret_cast<const float4*>(a.cw) + h * 128;
  {   // v: channel t, all rows
    const float4 cc = cw[2 * 2048 + t]; float e0 = f(IN.X[2][0][t]), e1 = f(IN.X[2][1][t]), e2 = f(IN.X[2][2][t]);
#pragma unroll
    for (int j = 0; j < TM; j++) { const bf xj = IN.X[2][3 + j][t]; const float n = j < T ? f(xj) : 0.f; v[j] = rb(silu(rb(e0 * cc.x + e1 * cc.y + e2 * cc.z + n * cc.w))); e0 = e1; e1 = e2; e2 = n; }
  }
  {   // q, k: keys t2, t2 + 1 of the first (even threads) or second half of the rows, two values per load and store
    const int t2 = t & ~1, j0 = t & 1 ? TM / 2 : 0;
#pragma unroll
    for (int i = 0; i < 2; i++) { const float4 ca = cw[i * 2048 + t2], cb = cw[i * 2048 + t2 + 1]; float x0[TM / 2 + 3], x1[TM / 2 + 3];
#pragma unroll
      for (int k = 0; k < TM / 2 + 3; k++) { const uint32_t z = *reinterpret_cast<const uint32_t*>(&IN.X[i][j0 + k][t2]); const bool in = j0 + k - 3 < T; x0[k] = in ? bup(z, 0) : 0.f; x1[k] = in ? bup(z, 1) : 0.f; }
#pragma unroll
      for (int k = 0; k < TM / 2; k++) { const float y0 = rb(silu(rb(x0[k] * ca.x + x0[k + 1] * ca.y + x0[k + 2] * ca.z + x0[k + 3] * ca.w))), y1 = rb(silu(rb(x1[k] * cb.x + x1[k + 1] * cb.y + x1[k + 2] * cb.z + x1[k + 3] * cb.w))); const int c = 2 * (j0 + k) + 1 - i;
        *reinterpret_cast<uint32_t*>(&KQ[c][t2]) = pk(y0, y1); } }
  }
  if ((t >> 4) < TM && (t >> 4) < T) { const int j = t >> 4, e = 8 * (t & 15);   // the new rows go into the history ring as they came, 16 bytes at a time
#pragma unroll
    for (int i = 0; i < 3; i++) *reinterpret_cast<uint4*>(a.CV + ((size_t)r * CR + ((pos + j) & (CR - 1))) * 6144 + i * 2048 + h * 128 + e) = *reinterpret_cast<const uint4*>(&IN.X[i][3 + j][e]); }
  if (t < TM) { float gg = 0, be = 0; if (t < T) { gg = Ah * log1pf(expf(f(IN.Z[1][t][h & 7]) + dth)); be = rb(sig(f(IN.Z[0][t][h & 7]))); } G[t] = gg; BE[t] = be; }
  if (w == 0) { const int n = __popc(__ballot_sync(~0u, neg)); if (!ln) ctl[0] = n; }
  const bool nodead = !(dead || Lc < GDNZ_THETA), rd = !dead && !cu.full;   // rd: S is read as it is, its first tiles are in the buffer
  uint4 zd[2]; zd[0] = rd ? g16(tile(a.SH, u, NS)) : make_uint4(0, 0, 0, 0); zd[1] = rd ? g16(tile(a.SH, u, NS + 1)) : make_uint4(0, 0, 0, 0);
  uint4 ld[ET][2];   // d of the log for this lane's channels: under way while the small products run
#pragma unroll
  for (int et = 0; et < ET; et++)
#pragma unroll
    for (int s = 0; s < 2; s++) { const int pr = 8 * et + q + 4 * s; ld[et][s] = (off(2 * pr) < p || off(2 * pr + 1) < p) ? g16(LD + ((size_t)pr * 128 + 32 * w + 4 * g) * 2) : make_uint4(0, 0, 0, 0); }
  cp_wait(1);   // group B: the key log
  __syncthreads(); if (fresh) { order(); fresh = false; nx = header(entry(gi)); more = true; }   // only in the first head of a block
  groupA(nx); CK(3)   // conv done, the input buffer belongs to the next head
  // ---- fold / drop decision (committed entries only, so it never has to be undone)
  const int drop = (dead || Lc < GDNZ_THETA) ? ctl[0] : 0;   // negligible entries (weight < e^THETA); only if S itself is negligible
  const bool fold = (nodead ? p : p - drop) + T > KL;   // with S alive: exactly the heads with a full log (cu.full)
  if (t == 0) { float s = 0; for (int j = 0; j < TM; j++) { s += G[j]; G[j] = s; E[j] = expf(s); } }
  const float Cb = dead ? 0.f : expf(Lc);
  if (fold) {   // weighted keys in place of the raw ones: a thread takes the keys t2, t2 + 1 and entries 0-15 (even threads) or 16-31
    constexpr int HK = KL / 2; const int t2 = t & ~1, i0 = t & 1 ? HK : 0; float ya[HK], yb[HK];
#pragma unroll
    for (int k = 0; k < HK; k++) { const int i = i0 + k; const uint32_t z = off(i) < p ? *reinterpret_cast<const uint32_t*>(&LS[i][t2]) : 0u; const float2 k2 = up(z); const float ws = WS[i]; ya[k] = k2.x * ws; yb[k] = k2.y * ws; }
    __syncthreads();   // everybody has read the raw keys
#pragma unroll
    for (int j = 0; j < 4; j++) {   // LKt[key][4 j ..]: entry pairs j, j + 4 (even threads) or j + 8, j + 12 (odd threads)
      *reinterpret_cast<uint2*>(&LKt[t2][4 * j + (t & 1 ? 2 : 0)]) = make_uint2(pk(ya[2 * j], ya[2 * j + 1]), pk(ya[2 * j + 8], ya[2 * j + 9]));
      *reinterpret_cast<uint2*>(&LKt[t2 + 1][4 * j + (t & 1 ? 2 : 0)]) = make_uint2(pk(yb[2 * j], yb[2 * j + 1]), pk(yb[2 * j + 8], yb[2 * j + 9])); }
  }
  // ---- B fragments of [k|q]; Gram matrix (warp 0), dots with the old log (warps 1..ET)
  uint32_t B[NT][8][2];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int m = 0; m < 4; m++) { const uint4 z = *reinterpret_cast<const uint4*>(&KQ[8 * n + g][32 * m + 8 * q]); B[n][2 * m][0] = z.x; B[n][2 * m][1] = z.y; B[n][2 * m + 1][0] = z.z; B[n][2 * m + 1][1] = z.w; }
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
      else if (!fold) { const int i = (w - 1) * 16 + g; const float w0 = WS[i], w8 = WS[i + 8]; DT[c0][i] = c[n].x * w0; DT[c0 + 1][i] = c[n].y * w0; DT[c0][i + 8] = c[n].z * w8; DT[c0 + 1][i + 8] = c[n].w * w8; }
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
    const float cs = P_ ? Cb : 1.f;
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const int c1 = 8 * n + 2 * q, c = 8 * n + g; const float s0 = rsqrtf(GR[c1][c1] + 1e-6f) * cs, s1 = rsqrtf(GR[c1 + 1][c1 + 1] + 1e-6f) * QS * cs, nc = rsqrtf(GR[c][c] + 1e-6f) * (g & 1 ? QS : 1.f);
#pragma unroll
      for (int m = 0; m < 2; m++) { C[m][n].x *= s0; C[m][n].y *= s1; C[m][n].z *= s0; C[m][n].w *= s1; }
      if (P_ && p > 0) {
#pragma unroll
        for (int et = 0; et < ET; et++) {
          const int i = 16 * et + 2 * q; const float2 u0 = *reinterpret_cast<const float2*>(&DT[c][i]), u1 = *reinterpret_cast<const float2*>(&DT[c][i + 8]); const uint32_t b0_ = pk(u0.x * nc, u0.y * nc), b1_ = pk(u1.x * nc, u1.y * nc);
          mma(C[0][n], ld[et][0].x, ld[et][0].y, ld[et][1].x, ld[et][1].y, b0_, b1_); mma(C[1][n], ld[et][0].z, ld[et][0].w, ld[et][1].z, ld[et][1].w, b0_, b1_);
        }
      }
      const int j = 4 * n + q, ch = 32 * w + 4 * g;
      AC[j][ch] = make_float2(C[0][n].x, C[0][n].y); AC[j][ch + 1] = make_float2(C[0][n].z, C[0][n].w); AC[j][ch + 2] = make_float2(C[1][n].x, C[1][n].y); AC[j][ch + 3] = make_float2(C[1][n].z, C[1][n].w);
    }
  };
  // the two kinds of steps in separate branches, so that neither holds registers for the other
  if (!fold) {
  auto product = [&](int i, const uint4& z) {
#pragma unroll
    for (int n = 0; n < NT; n++) mma(C[i >> 3][n], z.x, z.y, z.z, z.w, B[n][i & 7][0], B[n][i & 7][1]); };
  if (rd) {
    cp_wait(1);
#pragma unroll
    for (int i = 0; i < 16; i++) product(i, i < NS ? FB.S[i < NS ? i : 0][w][ln] : zd[i < NS ? 0 : i - NS]);
  } else if (!dead) {   // seldom: full log, but S has just become negligible and there is no fold. The buffer holds the wrong tiles; like gdnz3, read S this last time
#pragma unroll
    for (int i = 0; i < 16; i++) product(i, g16(tile(a.SH, u, i)));
  }
    cp_wait(1);   // group C, also when S was not used after all: no copy may land later, this memory gets a second use
    CK(2) __syncthreads(); CK(3) nn = sm.nn; groupB(nx); CK(4)   // Gram matrix, dots ready, done with S; the log buffer belongs to the next head
    columns(Yes(), ld);
  } else {
    // S <- e^L (S + residual) + P, P = sum of the log; both row tiles of a key tile side by side: they share the weighted keys. B holds k, q
    const uint4 no = make_uint4(0, 0, 0, 0);
    auto waitn = [](int k) { if (k <= 0) { cp_wait(0); } else if (k == 1) { cp_wait(1); } else if (k == 2) { cp_wait(2); } else if (k == 3) { cp_wait(3); } else if (k == 4) { cp_wait(4); } else if (k == 5) { cp_wait(5); } else { cp_wait(6); } };
    CK(2) __syncthreads(); CK(3)   // Gram matrix, LKt ready
    cp_wait(1);   // group C (an empty one if S is dead: its buffer is not read then)
#pragma unroll
    for (int k = 0; k < 8; k++) { const int ky = 32 * (k >> 1) + 8 * (g >> 1) + 4 * (k & 1) + (g & 1); const uint4 l0 = v16(&LKt[ky][4 * q]), l1 = v16(&LKt[ky + 2][4 * q]);
#pragma unroll
      for (int m = 0; m < 2; m++) { const int s = 2 * k + m, i = sq(s), at = 2 * (s % 7), s1 = s + 7, i1 = sq(s1);   // s-th tile of the folding order
        if (s >= 7) waitn(15 - s);   // its copies: at most 6 later ones may be under way
        const uint4 hv = dead ? no : v16(&FB.S[at][w][ln]), lv = dead ? no : v16(&FB.S[at + 1][w][ln]);
        if (s1 < 16) { if (!dead) { cp16(&FB.S[at][w][ln], tile(a.SH, u, i1)); cp16(&FB.S[at + 1][w][ln], tile(a.SL, u, i1)); } cp_commit(); }
        float4 c0, c1, r0, r1; unpack8(c0, c1, hv); unpack8(r0, r1, lv); constexpr float e_ = 1.f / 4096;
        c0 = make_float4((c0.x + r0.x * e_) * Cb, (c0.y + r0.y * e_) * Cb, (c0.z + r0.z * e_) * Cb, (c0.w + r0.w * e_) * Cb); c1 = make_float4((c1.x + r1.x * e_) * Cb, (c1.y + r1.y * e_) * Cb, (c1.z + r1.z * e_) * Cb, (c1.w + r1.w * e_) * Cb);
        const uint32_t a00 = m ? ld[0][0].z : ld[0][0].x, a01 = m ? ld[0][0].w : ld[0][0].y, a02 = m ? ld[0][1].z : ld[0][1].x, a03 = m ? ld[0][1].w : ld[0][1].y, a10 = m ? ld[1][0].z : ld[1][0].x, a11 = m ? ld[1][0].w : ld[1][0].y, a12 = m ? ld[1][1].z : ld[1][1].x, a13 = m ? ld[1][1].w : ld[1][1].y;
        mma(c0, a00, a01, a02, a03, l0.x, l0.y); mma(c1, a00, a01, a02, a03, l1.x, l1.y); mma(c0, a10, a11, a12, a13, l0.z, l0.w); mma(c1, a10, a11, a12, a13, l1.z, l1.w);
        const uint4 o = make_uint4(pk(c0.x, c0.y), pk(c0.z, c0.w), pk(c1.x, c1.y), pk(c1.z, c1.w)); float4 o0, o1; unpack8(o0, o1, o);
        *const_cast<uint4*>(tile(a.SH, u, i)) = o;
        *const_cast<uint4*>(tile(a.SL, u, i)) = make_uint4(pk((c0.x - o0.x) * 4096.f, (c0.y - o0.y) * 4096.f), pk((c0.z - o0.z) * 4096.f, (c0.w - o0.w) * 4096.f), pk((c1.x - o1.x) * 4096.f, (c1.y - o1.y) * 4096.f), pk((c1.z - o1.z) * 4096.f, (c1.w - o1.w) * 4096.f));
#pragma unroll
        for (int n = 0; n < NT; n++) mma(C[m][n], o.x, o.y, o.z, o.w, B[n][k][0], B[n][k][1]); } }
    __syncthreads();   // everybody is done with S: the products take its place
    nn = sm.nn; groupB(nx); CK(4) const uint4 none[ET][2] = {}; columns(No(), none);
  }
  if (t < TM * TM) { const int j = t / TM, m = t % TM; if (m <= j) { const float s = expf(G[j] - G[m]) * rsqrtf(GR[2 * m][2 * m] + 1e-6f); LQ[j][m] = make_float2(s * rsqrtf(GR[2 * j][2 * j] + 1e-6f) * GR[2 * m][2 * j], s * rsqrtf(GR[2 * j + 1][2 * j + 1] + 1e-6f) * QS * GR[2 * m][2 * j + 1]); } }
  uint32_t gz[TM / 2]; const int c2 = t & ~1, jh = t & 1 ? TM / 2 : 0;   // gate values of channels c2, c2 + 1 for the first (even lanes) or second half of the rows
#pragma unroll
  for (int k = 0; k < TM / 2; k++) gz[k] = jh + k < T ? *reinterpret_cast<const uint32_t*>(X + (size_t)(jh + k) * XW + 6144 + h * 128 + c2) : 0u;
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
  {   // |o_j|^2 of this warp's 32 channels: TM sums at once, halved in every step
    float s[TM];
#pragma unroll
    for (int j = 0; j < TM; j++) s[j] = o[j] * o[j];
    halves<TM>(s, 16, ln);
    constexpr int LOW = 32 / TM; if (ln % LOW == 0) red[ln / LOW][w] = s[0];   // lane's upper bits = index of its sum
  }
  __syncthreads(); groupC(nx); CK(6)   // recurrence, norm; the S buffer belongs to the next head
  float Ln = fold ? 0.f : Lc; float2* LWo = reinterpret_cast<float2*>(a.LW) + (size_t)u * KL;
  if (!fold && !nodead && Lc < -64.f) { Ln = 0.f; if (t < KL && off(t) >= drop && off(t) < p) LWo[t].x = -Lt; }   // dead head: move the origin of L so that it stays small
#pragma unroll
  for (int k = 0; k < TM / 2; k++) {   // O: neighbouring lanes swap half of their rows and write two channels at once
    const int j = jh + k; const float mine = t & 1 ? o[k + TM / 2] : o[k], got = __shfl_xor_sync(~0u, t & 1 ? o[k] : o[k + TM / 2], 1), oa = t & 1 ? got : mine, ob = t & 1 ? mine : got;
    if (j < T) { const float4 z = *reinterpret_cast<const float4*>(red[j]); const float nr = rsqrtf((z.x + z.y + z.z + z.w) / 128 + 1e-6f);
      *reinterpret_cast<uint32_t*>(a.O + (row0 + j) * 2048 + h * 128 + c2) = pkb(rb(rb(oa * nr) * gn2.x) * silu(bup(gz[k], 0)), rb(rb(ob * nr) * gn2.y) * silu(bup(gz[k], 1))); } }
  {   // d into the log, entry pairs of the ring together: rows (0, 1), (2, 3) .. or, at an odd position, (0), (1, 2) .. (TM - 1)
    const int od = pos & 1; const uint32_t p0 = (uint32_t)(pos - od); char* LDo = reinterpret_cast<char*>(a.LD + (size_t)u * KL * 128 + 2 * t); auto at = [&](int k) { return LDo + ((p0 + 2 * k) & (KL - 2)) * 256u; };
    if (FT && !od) {
#pragma unroll
      for (int k = 0; k < TM / 2; k++) *reinterpret_cast<uint32_t*>(at(k)) = pk(d[2 * k], d[2 * k + 1]);
    } else {
#pragma unroll
      for (int j = 0; j < TM; j++) if (j < T) { const int e = od + j; const bool first = !(e & 1), pair = first && j + 1 < T; if (j && !first && j < T) continue;   // the second of a pair went with the first
        char* q_ = at(e >> 1); if (pair) *reinterpret_cast<uint32_t*>(q_) = pk(d[j], d[(j + 1) % TM]); else reinterpret_cast<hf*>(q_)[e & 1] = __float2half(d[j]); }
    }
  }
  if (t < 16) { char* LKo = reinterpret_cast<char*>(a.LK + (size_t)u * KL * 128 + 8 * t);
#pragma unroll
    for (int j = 0; j < TM; j++) if (j < T) *reinterpret_cast<uint4*>(LKo + (((uint32_t)(pos + j)) & (KL - 1)) * 256u) = *reinterpret_cast<const uint4*>(&KQ[2 * j][8 * t]); }
  if (t < T) LWo[(unsigned)(pos + t) % KL] = make_float2(Ln + G[t], rsqrtf(GR[2 * t][2 * t] + 1e-6f));
  if (t == 0) { const int nb = fold ? pos : cu.base + drop, nd = fold ? 0 : !nodead; if (nb != cu.base || nd != (int)dead) reinterpret_cast<int2*>(a.HB)[u] = make_int2(nb, nd); }
#ifdef GDNZ_CLK
  CK(7) if (t == 0) { float* o = reinterpret_cast<float*>(const_cast<uint8_t*>(a.act)) + (size_t)u * 10;
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = ck[i]; o[8] = fold; o[9] = dead; }
#endif
  return nn;
  }
};
template <int TX, int MINB, bool PK, bool FT>
__global__ void __launch_bounds__(128, MINB) verify(const Args a, const int T_, const int NU, const int W) {
  static_assert(TX == 4 || TX == 8, "TX");
  GDNZ_DYN(dyn); Wk<TX, PK, FT> k(a, T_, NU, W, *reinterpret_cast<Sm<TX>*>(dyn)); k.run();
}
inline int launched() {
#ifdef GDNZ_HOST
  return 0;
#else
  const cudaError_t e = cudaGetLastError(); return e == cudaSuccess ? 0 : 1000 + (int)e;   // a launch that fails is silent otherwise: O would keep old data
#endif
}
// ns = number of slots served by this call: slots 0 .. ns-1 of the state buffers, which may be allocated for more slots. T and ns may change from call to call. a.off != null: rows per slot from off, T is ignored. rb: bits of the residual, 16
inline int launch(const Args& a, int ns, int T, int KL, int CR, int rb, int, cudaStream_t st) {
  if (KL != 32 || CR != 16 || rb != 16) return -1;
  const int NU = ns * 16; if (ns > 256) return -1;
#ifdef GDNZ_HOST
  const char* ew = getenv("GDNZ_W"); int W = ew ? atoi(ew) : 32; if (W > NU) W = NU;
#define GM(TM, P, F) { emu::run(W, [&] { verify<TM, 1, P, F>(a, T, NU, W); }); return launched(); }
#else
  int dev = 0, sms = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev); int W = sms * 3 / 16 * 16; if (W > NU) W = NU;   // three blocks per SM, a multiple of 16
#define GM(TM, P, F) { static_assert(sizeof(Sm<TM>) <= 54613, "three blocks per SM"); cudaFuncSetAttribute(verify<TM, 3, P, F>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Sm<TM>)); verify<TM, 3, P, F><<<W, 128, sizeof(Sm<TM>), st>>>(a, T, NU, W); return launched(); }
#endif
  if (a.off) GM(8, true, false)
  if (T == 8) GM(8, false, true)
  if (T == 4) GM(4, false, true)
  if (T < 4) GM(4, false, false)
  if (T < 8) GM(8, false, false)
  return -1;
#undef GM
}
}  // namespace gdnz
