// Vocabulary scan for lm_head argmax on A100 without computing the logits (docs/zero/head.md).
//
// scan   bounds every logit from 32-byte chunks with integer tensor cores: N4 chunks of int4 (64 N4 - 8 leading principal directions of h, plus 8 digits that carry the
//        token's mean logit) and N1 chunks of sign codes (256 random directions each) for the rest of h. Both accumulators start at + kappa sigma of their own error
//        (int4 rounding: constant in score units; bit count: sqrt(n) / 2 bits), so every token competes with an optimistic bound scaled to its own norm. Nothing is stored per token: every lane and column keeps the best
//        (bound, token) of its own vocabulary subset in one int32.
// pick   rescores each row's best winner (and the guess) with the full bf16 vectors, then appends every other winner whose bound reaches that exact logit to one
//        global pair list;  rerank  rescores the pairs, spread evenly over the GPU;  finish  decodes the tokens. Launch shapes are fixed, work follows the list length.
// spread, rescan (strict mode)  a token that lost against a better bound of its own subset was never seen by pick. If its bound reaches the line, so does the bound of its winner: it is enough to scan the slices
//        with a winner in reach again (1 of 108 for a typical row) and to list the losers in reach; a second rerank rescores them. Then every token whose bound reaches the line has been rescored.
//
// Fragments (mma.m16n8, 32 bytes of each vector per chunk), pre-shuffled per lane:
//   QA [Mg][32 lanes][NC][4] u32   queries, 16 rows per group        TB [G][32 lanes][NC][2] u32   tokens, 8 per group; 32 tokens (4 groups) form a tile
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
using std::min; using std::max;
typedef uint32_t u32; typedef uint64_t u64; typedef uint16_t u16;
#define DI __device__ __forceinline__

template <int BITS> DI void mma(int* d, const u32* a, const u32* b, const int* c) {
  if constexpr (BITS == 1)   // d += popc(a ^ b): with one side stored complemented this counts the agreeing bits
    asm("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
  else
    asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

template <int NC> DI void ldA(u32 (&A)[NC][4], const u32* __restrict__ QA, int grp, int l) {
#pragma unroll
  for (int c = 0; c < NC; c++) { const uint4 v = *reinterpret_cast<const uint4*>(QA + (((size_t)grp * 32 + l) * NC + c) * 4); A[c][0] = v.x; A[c][1] = v.y; A[c][2] = v.z; A[c][3] = v.w; }
}
template <int NC> DI void ldB(u32 (&B)[NC][2], const u32* __restrict__ TB, int g, int l) {
  const u32* p = TB + ((size_t)g * 32 + l) * NC * 2;
  if constexpr (NC % 2 == 0) {
#pragma unroll
    for (int c = 0; c < NC; c += 2) { const uint4 v = *reinterpret_cast<const uint4*>(p + c * 2); B[c][0] = v.x; B[c][1] = v.y; B[c + 1][0] = v.z; B[c + 1][1] = v.w; }
  } else {                                                // odd chunk count: records are only 8-byte aligned
#pragma unroll
    for (int c = 0; c < NC; c++) { const uint2 v = *reinterpret_cast<const uint2*>(p + c * 2); B[c][0] = v.x; B[c][1] = v.y; }
  }
}

// ---- the scan ------------------------------------------------------------------------------------------------------------------------------
// key(i, t) = (a4.q4 + GG[tile].z * s[i] + k4) * GG[tile].x + (agreeing bits + hb) * (PW[i] * GG[tile].y)  (both weights multiples of 1024, 2^18 = one score unit), low 10 bits =
// token group inside the slice. A row is spread over 4 lanes x 2 columns, each with its own maximum: slices * 8 disjoint vocabulary subsets per row, OUT [M][slices][8].
// Token position of key j of a slice: (k0(slice) * 4 + (key & 1023)) * 8 + j  (needs <= 256 tiles per slice).
// Measured on A100: time = 8.4 clocks per tensor op + 2 clocks per other instruction and sub-core, nothing overlaps. Hence: whole tiles (4 groups) unrolled, a ring of R token
// buffers instead of register copies, tile constants once per tile, accumulator starts kept as live register quads (loaded from memory, else they are rebuilt for every group).
// Grid (row blocks, slices): the row blocks of one slice run together and share its table lines in L2. A warp owns QG groups of 16 rows, the last one possibly fewer: groups >= Mg
// are loaded from the last valid group and never stored.
//   SQ [Mg][32][4] = {s, s, s', s'} and PQ [Mg][32][2] = {PW, PW'}: constants of the two rows of each lane;  KQ = {k4 x 4, hb x 4}
template <int N4, int N1, int QG, int R>
__global__ void scan(const u32* __restrict__ QA, const int4* __restrict__ SQ, const int2* __restrict__ PQ, const u32* __restrict__ TB, const int4* __restrict__ GG, const int4* __restrict__ KQ, int tiles, int Mg, int* __restrict__ OUT) {
  constexpr int NC = N4 + N1; const int w = threadIdx.x >> 5, l = threadIdx.x & 31, q0 = (blockIdx.x * (blockDim.x >> 5) + w) * QG;
  if (q0 >= Mg) return;
  u32 A[QG][NC][4], B[R][NC][2]; int sq[QG][4], pq[QG][2], m[QG][4], t[QG][4], wt[QG][2], hb[4], kq[4];
  const int s = blockIdx.y, S = gridDim.y, k0 = (int)((long long)tiles * s / S), k1 = (int)((long long)tiles * (s + 1) / S);
#pragma unroll
  for (int q = 0; q < QG; q++) { const int gq = min(q0 + q, Mg - 1); ldA<NC>(A[q], QA, gq, l); const int4 a = SQ[gq * 32 + l]; sq[q][0] = a.x; sq[q][1] = a.y; sq[q][2] = a.z; sq[q][3] = a.w; const int2 b = PQ[gq * 32 + l]; pq[q][0] = b.x; pq[q][1] = b.y;
    m[q][0] = m[q][1] = m[q][2] = m[q][3] = INT32_MIN; }
  { const int4 a = KQ[0], b = KQ[1]; kq[0] = a.x; kq[1] = a.y; kq[2] = a.z; kq[3] = a.w; hb[0] = b.x; hb[1] = b.y; hb[2] = b.z; hb[3] = b.w; }
#pragma unroll
  for (int j = 0; j < R; j++) ldB<NC>(B[j], TB, k0 * 4 + j, l);
  int4 gn = GG[k0];
  for (int k = k0; k < k1; k++) {
    const int4 gg = gn; const bool more = k + 1 < k1; if (more) gn = GG[k + 1];
#pragma unroll
    for (int q = 0; q < QG; q++) {
#pragma unroll
      for (int i = 0; i < 4; i++) t[q][i] = gg.z * sq[q][i] + kq[i];
      wt[q][0] = (pq[q][0] * gg.y) & ~1023; wt[q][1] = (pq[q][1] * gg.y) & ~1023;
    }
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int cd = (k - k0) * 4 + u; u32 (&b)[NC][2] = B[u % R]; int d[QG][4], e[QG][4];
#pragma unroll
      for (int c = 0; c < (N4 > N1 ? N4 : N1); c++)
#pragma unroll
        for (int q = 0; q < QG; q++) {
          if (c < N4) mma<4>(d[q], A[q][c], b[c], c ? d[q] : t[q]);
          if (c < N1) mma<1>(e[q], A[q][N4 + c], b[N4 + c], c ? e[q] : hb);
        }
      if (u + R < 4 || more) ldB<NC>(b, TB, k * 4 + u + R, l);
#pragma unroll
      for (int q = 0; q < QG; q++)
#pragma unroll
        for (int i = 0; i < 4; i++) m[q][i] = max(m[q][i], d[q][i] * gg.x + (e[q][i] * wt[q][i >> 1] + cd));
    }
  }
#pragma unroll
  for (int q = 0; q < QG; q++) if (q0 + q < Mg) {      // the last warp may own fewer than QG groups
    const size_t r = (q0 + q) * 16 + (l >> 2); int2* o = reinterpret_cast<int2*>(OUT + (r * S + s) * 8) + (l & 3); int2* o8 = reinterpret_cast<int2*>(OUT + ((r + 8) * S + s) * 8) + (l & 3);
    *o = make_int2(m[q][0], m[q][1]); *o8 = make_int2(m[q][2], m[q][3]);
  }
}

// ---- exact logits ----------------------------------------------------------------------------------------------------------------------
DI float bf(u32 hi16) { return __uint_as_float(hi16); }
DI float rbf(float v) { u32 x = __float_as_uint(v); x += 0x7fff + ((x >> 16) & 1); return __uint_as_float(x & 0xffff0000u); }   // fp32 -> bf16, nearest even
DI u64 mkkey(float v, u32 tok) { const u32 x = __float_as_uint(v + 0.f); return ((u64)(x ^ ((u32)((int)x >> 31) | 0x80000000u)) << 32) | (u32)~tok; }   // larger logit wins, ties -> lowest token id
struct Row { uint4 v[4]; };                                    // one warp holds a full 1024-d bf16 vector, 32 values per lane
DI Row ldrow(const u16* p, int l) { Row r;
#pragma unroll
  for (int j = 0; j < 4; j++) r.v[j] = *reinterpret_cast<const uint4*>(p + j * 256 + l * 8);
  return r; }
DI float wsum(float s) {
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  return s; }
DI float dot(const Row& a, const Row& b) {
  float s = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) { const u32 x[4] = {a.v[j].x, a.v[j].y, a.v[j].z, a.v[j].w}, y[4] = {b.v[j].x, b.v[j].y, b.v[j].z, b.v[j].w};
#pragma unroll
    for (int i = 0; i < 4; i++) { s = __fmaf_rn(bf(x[i] << 16), bf(y[i] << 16), s); s = __fmaf_rn(bf(x[i] & 0xffff0000u), bf(y[i] & 0xffff0000u), s); } }
  return wsum(s);
}
DI float dotf(const Row& a, const float* m, int l) {           // with an fp32 vector
  float4 f[8]; float s = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) { f[2 * j] = *reinterpret_cast<const float4*>(m + j * 256 + l * 8); f[2 * j + 1] = *reinterpret_cast<const float4*>(m + j * 256 + l * 8 + 4); }
#pragma unroll
  for (int j = 0; j < 4; j++) { const uint4 v = a.v[j]; const float4 p = f[2 * j], q = f[2 * j + 1];
    s += bf(v.x << 16) * p.x + bf(v.x & 0xffff0000u) * p.y + bf(v.y << 16) * p.z + bf(v.y & 0xffff0000u) * p.w + bf(v.z << 16) * q.x + bf(v.z & 0xffff0000u) * q.y + bf(v.w << 16) * q.z + bf(v.w & 0xffff0000u) * q.w; }
  return wsum(s);
}

// ---- pick: one warp per row, all S * 8 winners of the row in registers -----------------------------------------------------------------
// sb = best exact logit of {best winner, guess};  a token that beats sb has a bound above (sb - mean logit) * RK - slack (score units, 2^18 key units each), so every winner
// above that line goes to the pair list (row << 18 | token position). Exact logits are rounded to bf16 and among the rescored tokens ties go to the lowest id, the rule of
// F.linear + argmax. This pass only rescores the best token of each vocabulary subset, strict mode adds the others. A block holds whole slots of T rows: rows behind a row whose
// guess is beaten are never used, add no pairs and return the best token found so far, which need not be the maximum.
// lowest bound (key units) that a token can have and still tie with or beat the exact logit sb: one bf16 step below it, because a token with the same rounded logit may lie that far below.
// sb is the rounded logit. widen = 2 in the first pass: the step doubles at powers of two, so with it the line of the first pass is never above the line of a later, larger sb. Hence every subset winner that reaches
// the final line is in the first list, and rescan only has to list the losers.
DI int line(float sb, float mu, float rk, float slack, int rnd, float widen) {
  const float ulp = rnd ? __uint_as_float((__float_as_uint(rbf(sb)) & 0x7f800000u) - (7u << 23)) : 0.f, tf = (sb - mu - max(slack, widen * ulp)) * rk * 262144.f;
  return tf < -2.1e9f ? INT32_MIN + 1 : tf < 2.1e9f ? (int)tf : INT32_MAX; }      // NaN: nothing is in reach
template <int NK>
__global__ void pick(const int* __restrict__ OUT, int S, int tiles, int M, const int* __restrict__ perm, const u16* __restrict__ H, const u16* __restrict__ W, const long long* __restrict__ guess, const float* __restrict__ wm,
                     const float* __restrict__ RK, float slack, int rnd, int T, u64* __restrict__ best, u32* __restrict__ pairs, u32* np, int* __restrict__ ncand, float* __restrict__ MU, int* __restrict__ BN) {
  __shared__ int sg[16], sy[16];
  if (BN && blockIdx.x == 0) for (int i = threadIdx.x; i < S; i += blockDim.x) BN[i] = 0;               // strict mode: empty buckets
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5, r = blockIdx.x * nw + w, n = S * 2; int k[NK * 4], tot = 0; u32 off[NK * 4]; const bool on = r < M;
  if (on) {
    const uint4* o = reinterpret_cast<const uint4*>(OUT + (size_t)r * S * 8); const u16* h = H + (size_t)r * 1024;
#pragma unroll
    for (int i = 0; i < NK; i++) { const int j = i * 32 + l; if (j < n) { const uint4 v = o[j]; k[i * 4] = v.x; k[i * 4 + 1] = v.y; k[i * 4 + 2] = v.z; k[i * 4 + 3] = v.w; } else k[i * 4] = k[i * 4 + 1] = k[i * 4 + 2] = k[i * 4 + 3] = INT32_MIN; }
    const Row hv = ldrow(h, l); const float mu = dotf(hv, wm, l); int mx = k[0], mi = 0;
#pragma unroll
    for (int i = 1; i < NK * 4; i++) if (k[i] > mx) { mx = k[i]; mi = i; }
    int gm = mx;
#pragma unroll
    for (int q = 16; q; q >>= 1) gm = max(gm, __shfl_xor_sync(~0u, gm, q));
    auto pos = [&](int i, int key) { const int j = ((i >> 2) * 32 + l) * 4 + (i & 3); return ((int)((long long)tiles * (j >> 3) / S) * 4 + (key & 1023)) * 8 + (j & 7); };
    const int src = __ffs(__ballot_sync(~0u, mx == gm)) - 1; int t1 = l == src ? perm[pos(mi, mx)] : 0; t1 = __shfl_sync(~0u, t1, src); const int gr = guess ? (int)guess[r] : -1, g = gr < tiles * 32 ? gr : -1;                    // an id outside the vocabulary counts as no guess
    const Row w1 = ldrow(W + (size_t)t1 * 1024, l); float sb = dot(hv, w1); u64 b = mkkey(rnd ? rbf(sb) : sb, t1);
    if (g >= 0 && g != t1) { const Row w2 = ldrow(W + (size_t)g * 1024, l); const float s = dot(hv, w2); const u64 c = mkkey(rnd ? rbf(s) : s, g); b = c > b ? c : b; sb = max(sb, s); }
    const int th = line(rnd ? rbf(sb) : sb, mu, RK[r], slack, rnd, 2.f);                                               // from the rounded logit, as in spread: then this line is never above the line there
    if (l == src) k[mi] = INT32_MIN;                                                                                    // already rescored
    int c = 0;
#pragma unroll
    for (int i = 0; i < NK * 4; i++) c += k[i] >= th;
    tot = c;
#pragma unroll
    for (int q = 16; q; q >>= 1) tot += __shfl_xor_sync(~0u, tot, q);
    if (l == 0) { best[r] = b; if (ncand) ncand[r] = tot + 1; if (MU) MU[r] = mu; sg[w] = g; sy[w] = (int)~(u32)b; }
#pragma unroll
    for (int i = 0; i < NK * 4; i++) off[i] = k[i] >= th ? ((u32)r << 18) | (u32)pos(i, k[i]) : ~0u;
  }
  if (T > 1) __syncthreads(); else __syncwarp();
  if (on && tot) {
    bool need = true;
    for (int j = w - w % T; j < w; j++) if (sg[j] >= 0 && sy[j] != sg[j]) need = false;                                 // a guess that is beaten by an exact logit is wrong, whatever the maximum turns out to be
    if (need) {
      u32 p = l == 0 ? atomicAdd(np, (u32)tot) : 0; p = __shfl_sync(~0u, p, 0);
#pragma unroll
      for (int i = 0; i < NK * 4; i++) { const u32 m = __ballot_sync(~0u, off[i] != ~0u); if (off[i] != ~0u) pairs[p + __popc(m & ((1u << l) - 1))] = off[i]; p += __popc(m); }
    }
  }
}
__global__ void rerank(const u32* __restrict__ pairs, const u32* __restrict__ np, u32 cap, const int* __restrict__ perm, const u16* __restrict__ H, const u16* __restrict__ W, int rnd, u64* best) {
  const u32 l = threadIdx.x & 31, nw = blockDim.x >> 5, n = min(*np, cap);
  for (u32 p = blockIdx.x * nw + (threadIdx.x >> 5); p < n; p += gridDim.x * nw) {
    const u32 v = pairs[p], r = v >> 18; const Row a = ldrow(H + (size_t)r * 1024, l); const int t = perm[v & 0x3ffff]; const Row b = ldrow(W + (size_t)t * 1024, l); const float s = dot(a, b);
    if (l == 0) atomicMax((unsigned long long*)best + r, (unsigned long long)mkkey(rnd ? rbf(s) : s, t));
  }
}
// ---- strict mode ---------------------------------------------------------------------------------------------------------------------------
// spread  one warp per row, after the first rerank. TH = line of the row for the best exact logit so far; the row enters the bucket BK [slices][M] of every slice in which a winner reaches the line (BN = bucket sizes).
//         The entry that opens a new group of 16 rows of a bucket creates a work item (slice << 16 | group) in IT (length cn[2]). Rows behind a row whose guess is beaten are dropped, as in pick.
template <int NK>
__global__ void spread(const int* __restrict__ OUT, int S, int M, const float* __restrict__ MU, const float* __restrict__ RK, float slack, int rnd, int T, const long long* __restrict__ guess, int V, const u64* __restrict__ best, int* __restrict__ TH,
                       int* __restrict__ BK, int* __restrict__ BN, u32* __restrict__ IT, u32* cn) {
  __shared__ int sg[16], sy[16];
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5, r = blockIdx.x * nw + w; const bool on = r < M; int th = 0;
  if (on) { const u64 b = best[r]; const u32 y = (u32)(b >> 32); th = line(__uint_as_float(y >> 31 ? y ^ 0x80000000u : ~y), MU[r], RK[r], slack, rnd, 1.f);
    if (l == 0) { const int g = guess ? (int)guess[r] : -1; TH[r] = th; sg[w] = g < V ? g : -1; sy[w] = (int)~(u32)b; } }
  if (T > 1) __syncthreads(); else __syncwarp();
  if (!on) return;
  for (int j = w - w % T; j < w; j++) if (sg[j] >= 0 && sy[j] != sg[j]) return;
  const uint4* o = reinterpret_cast<const uint4*>(OUT + (size_t)r * S * 8); uint4 v[NK]; const uint4 none = make_uint4(0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u);
#pragma unroll
  for (int i = 0; i < NK; i++) v[i] = i * 32 + l < S * 2 ? o[i * 32 + l] : none;                          // two uint4 per slice, in neighbouring lanes; all loads issued together
#pragma unroll
  for (int i = 0; i < NK; i++) {
    int in = max(max((int)v[i].x, (int)v[i].y), max((int)v[i].z, (int)v[i].w)) >= th; in |= __shfl_xor_sync(~0u, in, 1);
    if (in && !(l & 1)) { const int s = (i * 32 + l) >> 1, n = atomicAdd(BN + s, 1); BK[(size_t)s * M + n] = r; if (!(n & 15)) IT[atomicAdd(cn + 2, 1u)] = (u32)s << 16 | (u32)(n >> 4); }
  }
}
// rescan  scans the listed slices again for the rows of their buckets, 16 rows at a time, with the same arithmetic as scan: every token that is not the winner of its subset and whose bound reaches the line of the row goes to
//         the pair list (length cn[1], at most cap entries are written). The warps share the items, each cut into parts (runs of tiles).
//         Hits are collected per warp and written out in batches with one atomic each: a warp with an uncertain row has a hit in most tiles, and waiting for the shared counter at every hit was most of the running time.
template <int N4, int N1, int R>
__global__ void rescan(const u32* __restrict__ QA, const int* __restrict__ SQ, const int* __restrict__ PQ, const u32* __restrict__ TB, const int4* __restrict__ GG, const int4* __restrict__ KQ, int tiles, int S, int parts, const int* __restrict__ OUT,
                       const int* __restrict__ TH, const int* __restrict__ BK, const int* __restrict__ BN, const u32* __restrict__ IT, int M, u32* cn, u32* __restrict__ pairs, u32 cap) {
  constexpr int NC = N4 + N1, CB = 256; __shared__ u32 buf[4][CB]; const int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5, n = cn[2] * parts; int nb = 0; const u32 below = (1u << l) - 1u;      // nw <= 4
  auto flush = [&]() {                                  // all lanes together
    if (!nb) return;
    __syncwarp(); u32 o = l == 0 ? atomicAdd(cn + 1, (u32)nb) : 0u; o = __shfl_sync(~0u, o, 0);
    for (int i = l; i < nb; i += 32) if (o + (u32)i < cap) pairs[o + i] = buf[w][i];
    __syncwarp(); nb = 0; };
  for (int p = blockIdx.x * nw + (threadIdx.x >> 5); p < n; p += gridDim.x * nw) {
    const u32 it = IT[p / parts]; const int y = p % parts, s = it >> 16, g = (it & 0xffff) * 16, c = BN[s] - g, i0 = l >> 2, i1 = i0 + 8, *bk = BK + (size_t)s * M + g, r0 = i0 < c ? bk[i0] : -1, r1 = i1 < c ? bk[i1] : -1;
    const int ka = (int)((long long)tiles * s / S), kb = (int)((long long)tiles * (s + 1) / S), k0 = ka + (kb - ka) * y / parts, k1 = ka + (kb - ka) * (y + 1) / parts; if (k0 >= k1) continue;
    const int q0 = max(r0, 0), q1 = r1 >= 0 ? r1 : q0, h0 = (q0 >> 3) & 1, h1 = (q1 >> 3) & 1; const size_t e0 = (size_t)(q0 >> 4) * 32 + (q0 & 7) * 4 + (l & 3), e1 = (size_t)(q1 >> 4) * 32 + (q1 & 7) * 4 + (l & 3); u32 A[NC][4], B[R][NC][2];      // where scan keeps the codes of these rows
#pragma unroll
    for (int c = 0; c < NC; c++) { const u32 *a = QA + (e0 * NC + c) * 4 + h0, *b = QA + (e1 * NC + c) * 4 + h1; A[c][0] = a[0]; A[c][2] = a[2]; A[c][1] = b[0]; A[c][3] = b[2]; }
    const int s0 = SQ[e0 * 4 + h0 * 2], s1 = SQ[e1 * 4 + h1 * 2], w0 = PQ[e0 * 2 + h0], w1 = PQ[e1 * 2 + h1], t0 = r0 >= 0 ? TH[r0] : INT32_MAX, t1 = r1 >= 0 ? TH[r1] : INT32_MAX;
    const int2 b0 = *reinterpret_cast<const int2*>(OUT + ((size_t)q0 * S + s) * 8 + (l & 3) * 2), b1 = *reinterpret_cast<const int2*>(OUT + ((size_t)q1 * S + s) * 8 + (l & 3) * 2);      // winners of the four subsets of this lane
    int hb[4], kq[4], t[4]; { const int4 a = KQ[0], b = KQ[1]; kq[0] = a.x; kq[1] = a.y; kq[2] = a.z; kq[3] = a.w; hb[0] = b.x; hb[1] = b.y; hb[2] = b.z; hb[3] = b.w; }
#pragma unroll
    for (int j = 0; j < R; j++) ldB<NC>(B[j], TB, k0 * 4 + j, l);
    int4 gn = GG[k0];
    for (int k = k0; k < k1; k++) {
      const int4 gg = gn; const bool more = k + 1 < k1; if (more) gn = GG[k + 1];
      t[0] = gg.z * s0 + kq[0]; t[1] = gg.z * s0 + kq[1]; t[2] = gg.z * s1 + kq[2]; t[3] = gg.z * s1 + kq[3]; const int v0 = (w0 * gg.y) & ~1023, v1 = (w1 * gg.y) & ~1023;
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int cd = (k - ka) * 4 + u; u32 (&b)[NC][2] = B[u % R]; int d[4], e[4];
#pragma unroll
        for (int c = 0; c < (N4 > N1 ? N4 : N1); c++) { if (c < N4) mma<4>(d, A[c], b[c], c ? d : t); if (c < N1) mma<1>(e, A[N4 + c], b[N4 + c], c ? e : hb); }
        if (u + R < 4 || more) ldB<NC>(b, TB, k * 4 + u + R, l);
        const int k0_ = d[0] * gg.x + (e[0] * v0 + cd), k1_ = d[1] * gg.x + (e[1] * v0 + cd), k2_ = d[2] * gg.x + (e[2] * v1 + cd), k3_ = d[3] * gg.x + (e[3] * v1 + cd);
        if (__any_sync(~0u, (k0_ >= t0) | (k1_ >= t0) | (k2_ >= t1) | (k3_ >= t1))) {
          const bool x0 = k0_ >= t0 && k0_ != b0.x, x1 = k1_ >= t0 && k1_ != b0.y, x2 = k2_ >= t1 && k2_ != b1.x, x3 = k3_ >= t1 && k3_ != b1.y; const u32 j = (u32)((k * 4 + u) * 8 + (l & 3) * 2);
          const u32 m0 = __ballot_sync(~0u, x0), m1 = __ballot_sync(~0u, x1), m2 = __ballot_sync(~0u, x2), m3 = __ballot_sync(~0u, x3); const int c0 = nb, c1 = c0 + __popc(m0), c2 = c1 + __popc(m1), c3 = c2 + __popc(m2);
          if (x0) buf[w][c0 + __popc(m0 & below)] = ((u32)r0 << 18) | j;
          if (x1) buf[w][c1 + __popc(m1 & below)] = ((u32)r0 << 18) | (j + 1);
          if (x2) buf[w][c2 + __popc(m2 & below)] = ((u32)r1 << 18) | j;
          if (x3) buf[w][c3 + __popc(m3 & below)] = ((u32)r1 << 18) | (j + 1);
          nb = c3 + __popc(m3); if (nb > CB - 128) flush();                                                    // one group of 8 tokens adds at most 128
        }
      }
    }
    flush();
  }
}
__global__ void finish(const u64* __restrict__ best, int M, long long* __restrict__ Y) { const int r = blockIdx.x * blockDim.x + threadIdx.x; if (r < M) Y[r] = (long long)(u32)~(u32)best[r]; }

// ---- query codes ---------------------------------------------------------------------------------------------------------------------------
// X [M, D] bf16 = h.Bq, D = 64 n4 - 8 int4 directions + 256 n1 sign directions; MB = mean.Bq.  One warp per row, lane l makes the words with index = l mod 32.
//   int4 step dq = D0 / s with the largest s = 1..7 that does not clip the row's maximum; the 8 digits of the mean logit are all s;  SC = s, RK = s / (da D0) (score units
//   per logit), PW = 2^18 / 1024 * RK * w1 * |x1| = weight of one agreeing bit per unit of residual norm (2^-10) (stored per lane: SQ, PQ); b2 > 0 (one chain):
//   dq >= b2 |x1|, so that one int4 unit is worth at least one agreeing bit; without sign codes |x1|^2 = |h - mean|^2 - |x4|^2
template <int J4, int J1>
__global__ void preph(const u16* __restrict__ X, const float* __restrict__ MB, const u16* __restrict__ H, const float* __restrict__ mean, int M, int n4, int n1, float D0, float ida, float w1, float b2, u32* __restrict__ QA, int* __restrict__ SQ, float* __restrict__ RK,
                      int* __restrict__ PQ, u32* np) {
  const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), l = threadIdx.x & 31, W4 = 8 * n4 - 1, W1 = 8 * n1, D4 = W4 * 8, D = D4 + W1 * 32, NC = n4 + n1; constexpr int JS = J1 * 4, JH = J1 ? 0 : 4, JJ = J4 + JS + JH;
  if (blockIdx.x == 0 && threadIdx.x == 0) np[0] = np[1] = np[2] = np[3] = 0;                             // list lengths: pairs of the first pass, pairs of the second pass, work items
  if (r >= M) return;
  const u16* x = X + (size_t)r * D; const u16* h = H + (size_t)r * 1024; uint4 v[JJ]; float4 m[2 * JJ]; float y[JJ][8]; const uint4 z4 = make_uint4(0, 0, 0, 0); const float4 z = make_float4(0, 0, 0, 0);
#pragma unroll
  for (int j = 0; j < JJ; j++) {                                                                         // [int4 words][4 pieces of each sign word][h itself when there is no sign code]
    const bool q4 = j < J4, sg = !q4 && j < J4 + JS; const int id = l + 32 * (q4 ? j : (j - J4) >> 2), o = q4 ? id * 8 : sg ? D4 + id * 32 + ((j - J4) & 3) * 8 : (j - J4) * 256 + l * 8; const bool on = q4 ? id < W4 : sg ? id < W1 : true;
    const u16* a = q4 || sg ? x : h; const float* b = q4 || sg ? MB : mean; v[j] = on ? *reinterpret_cast<const uint4*>(a + o) : z4; m[2 * j] = on ? *reinterpret_cast<const float4*>(b + o) : z; m[2 * j + 1] = on ? *reinterpret_cast<const float4*>(b + o + 4) : z;
  }
#pragma unroll
  for (int j = 0; j < JJ; j++) { const uint4 q = v[j]; const float4 a = m[2 * j], b = m[2 * j + 1];
    y[j][0] = bf(q.x << 16) - a.x; y[j][1] = bf(q.x & 0xffff0000u) - a.y; y[j][2] = bf(q.y << 16) - a.z; y[j][3] = bf(q.y & 0xffff0000u) - a.w; y[j][4] = bf(q.z << 16) - b.x; y[j][5] = bf(q.z & 0xffff0000u) - b.y; y[j][6] = bf(q.w << 16) - b.z; y[j][7] = bf(q.w & 0xffff0000u) - b.w; }
  float a = 0, n4s = 0, b = 0;
#pragma unroll
  for (int j = 0; j < JJ; j++)
#pragma unroll
    for (int i = 0; i < 8; i++) { const float t = y[j][i]; if (j < J4) { a = max(a, fabsf(t)); n4s = __fmaf_rn(t, t, n4s); } else b = __fmaf_rn(t, t, b); }
  if (!J1) b -= n4s;
#pragma unroll
  for (int o = 16; o; o >>= 1) { a = max(a, __shfl_xor_sync(~0u, a, o)); b += __shfl_xor_sync(~0u, b, o); }
  const float nx = sqrtf(max(b, 0.f)); const int sc = max(1, min(7, (int)(D0 / max(a * (1.f / 7.49f) + 1e-20f, b2 * nx)))); const float iq = sc / D0, rk = iq * ida; u32* q = QA + (size_t)(r >> 4) * 32 * NC * 4;
  auto put = [&](int c0, int id, u32 w) { q[(((r & 7) * 4 + (id & 3)) * NC + c0 + (id >> 3)) * 4 + ((id >> 2) & 1) * 2 + ((r >> 3) & 1)] = w; };
#pragma unroll
  for (int j = 0; j < J4; j++) { const int id = l + 32 * j; u32 w = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) w |= ((u32)max(-7, min(7, __float2int_rn(y[j][i] * iq))) & 15u) << (4 * i);
    if (id == W4) w = 0x11111111u * sc;
    if (id <= W4) put(0, id, w); }
#pragma unroll
  for (int j = 0; j < J1; j++) { const int id = l + 32 * j; u32 w = 0;
#pragma unroll
    for (int i = 0; i < 32; i++) w |= (u32)(y[J4 + j * 4 + (i >> 3)][i & 7] > 0.f) << i;
    if (id < W1) put(n4, id, ~w); }                                                                      // complemented: popc(a ^ b) counts agreeing bits
  if (l == 0) RK[r] = rk;
  if (l < 4) { const size_t e = (size_t)(r >> 4) * 32 + (r & 7) * 4 + l; const int hi = (r >> 3) & 1; SQ[e * 4 + hi * 2] = SQ[e * 4 + hi * 2 + 1] = sc; PQ[e * 2 + hi] = __float2int_rn(w1 * nx * rk * 256.f); }      // the 4 lanes that hold this row in the scan
}

#define ST ((cudaStream_t)stream)
#define RET return (int)cudaGetLastError()
extern "C" {
int hs_scan(int n4, int n1, int qg, int ring, const void* QA, const void* SQ, const void* PQ, const void* TB, const void* GG, const void* KQ, int tiles, int Mg, void* OUT, int slices, int nw, void* stream) {
#define S1(a, b, q, r) if (n4 == a && n1 == b && qg == q && ring == r) { scan<a, b, q, r><<<dim3((Mg + nw * q - 1) / (nw * q), slices), nw * 32, 0, ST>>>((const u32*)QA, (const int4*)SQ, (const int2*)PQ, (const u32*)TB, (const int4*)GG, (const int4*)KQ, tiles, Mg, (int*)OUT); RET; }
#define S2(a, b) S1(a, b, 1, 4) S1(a, b, 2, 4) S1(a, b, 3, 2) S1(a, b, 4, 2)
  S2(3, 3) S2(4, 4)
  return -1;
}
int hs_pick(const void* OUT, int S, int tiles, int M, const void* perm, const void* H, const void* W, const void* guess, const void* wm, const void* RK, float slack, int rnd, int T, void* best, void* pairs, void* np, void* nc, void* MU, void* BN, int nw, void* stream) {
#define P1(k) pick<k><<<(M + nw - 1) / nw, nw * 32, 0, ST>>>((const int*)OUT, S, tiles, M, (const int*)perm, (const u16*)H, (const u16*)W, (const long long*)guess, (const float*)wm, (const float*)RK, slack, rnd, T, (u64*)best, (u32*)pairs, (u32*)np, (int*)nc, (float*)MU, (int*)BN)
  if (S <= 112) P1(7); else if (S <= 224) P1(14); else if (S <= 432) P1(27); else return -1;
  RET;
}
int hs_rerank(const void* pairs, const void* np, u32 cap, const void* perm, const void* H, const void* W, int rnd, void* best, int blocks, int nw, void* stream) { rerank<<<blocks, nw * 32, 0, ST>>>((const u32*)pairs, (const u32*)np, cap, (const int*)perm, (const u16*)H, (const u16*)W, rnd, (u64*)best); RET; }
int hs_spread(const void* OUT, int S, int M, const void* MU, const void* RK, float slack, int rnd, int T, const void* guess, int V, const void* best, void* TH, void* BK, void* BN, void* IT, void* cn, int nw, void* stream) {
#define D1(k) spread<k><<<(M + nw - 1) / nw, nw * 32, 0, ST>>>((const int*)OUT, S, M, (const float*)MU, (const float*)RK, slack, rnd, T, (const long long*)guess, V, (const u64*)best, (int*)TH, (int*)BK, (int*)BN, (u32*)IT, (u32*)cn)
  if (S <= 112) D1(7); else if (S <= 224) D1(14); else if (S <= 432) D1(27); else return -1;
  RET;
}
int hs_rescan(int n4, int n1, const void* QA, const void* SQ, const void* PQ, const void* TB, const void* GG, const void* KQ, int tiles, int S, int parts, const void* OUT, const void* TH, const void* BK, const void* BN, const void* IT, int M, void* cn, void* pairs,
              u32 cap, int blocks, int nw, void* stream) {
#define R1(a, b) if (n4 == a && n1 == b) { rescan<a, b, 4><<<blocks, nw * 32, 0, ST>>>((const u32*)QA, (const int*)SQ, (const int*)PQ, (const u32*)TB, (const int4*)GG, (const int4*)KQ, tiles, S, parts, (const int*)OUT, (const int*)TH, (const int*)BK, (const int*)BN, (const u32*)IT, M, (u32*)cn, (u32*)pairs, cap); RET; }
  R1(3, 3) R1(4, 4)
  return -1;
}
int hs_finish(const void* best, int M, void* Y, void* stream) { finish<<<(M + 255) / 256, 256, 0, ST>>>((const u64*)best, M, (long long*)Y); RET; }
int hs_preph(const void* X, const void* MB, const void* H, const void* mean, int M, int n4, int n1, float D0, float ida, float w1, float b2, void* QA, void* SQ, void* RK, void* PQ, void* np, int nw, void* stream) {
  const int j4 = (n4 + 3) / 4, j1 = (n1 + 3) / 4;
#define Q1(a, b) if (j4 == a && j1 == b) { preph<a, b><<<(M + nw - 1) / nw, nw * 32, 0, ST>>>((const u16*)X, (const float*)MB, (const u16*)H, (const float*)mean, M, n4, n1, D0, ida, w1, b2, (u32*)QA, (int*)SQ, (float*)RK, (int*)PQ, (u32*)np); RET; }
  Q1(1, 1) Q1(2, 1)
  return -1;
}
}
