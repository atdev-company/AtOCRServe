// zg5: C[M, 8F] = A[M,K] * W^T with a constant W ([F][K/16][2 k-halves][8 n][8 k] fragment strips), exact work grid over 108 SMs. Same math and options as zg2.cu,
// but with a lean inner loop: zg2 spent ~970 clocks per 32-wide k step and warp on address arithmetic and flags, against ~570 on the products.
//   - all pointers advance by constants; divisions only when a tile changes; lane-dependent shared-memory offsets are computed once
//   - everything else is issued in the shadow of the products: an HMMA occupies the tensor core for 8 clocks but only one issue slot. The loop body is straight-line code:
//       step 0 products (fragments already in registers) | copies of unit u + AH, fragments of step 1, flag sample
//       step 1 products                                  | publish progress, fragments of step 0 of unit u + 1
//     zg3 had these parts in basic blocks of their own; both warps of a sub-core then left the tensor core idle for ~200 of 1,250 clocks.
//   - progress counters instead of barriers: prog[w] = p means "units < p are consumed by warp w, and the copies it issued for units <= p + 1 have landed". Unit u + 1 may be read, and the
//     slot of unit u - 1 refilled, when all prog >= u.
// Grid: 108 CTAs = mg (row groups) x ng (column groups) x kg (k groups); a CTA owns mt row tiles of 64 WF rows and F / ng column fragments in nt tiles of <= FM.
// EPI 0: bf16 row-major. 1: SwiGLU (even fragments gate, odd up), writes [M, 4F]. 2: fp16 slices [kg][M][8F]. 3: argmax per row (u64 key, atomicMax). RED 1: in-kernel sum of the kg parts.
// Activation layouts: al = 0 row-major [M][lda]; al = 1 strips [M/16][K/32][1 KB = 16 rows x 32 k in the shared-memory order below], the layout a producer kernel should write
// (copies are then complete 128-byte lines on both sides). ol = 1: the bf16 output (EPI 0/1) is written as such strips.
#include "common.cuh"
#ifndef ORD
#define ORD 0
#endif
#ifndef DBG
#define DBG 0   // 1 no A copies, 2 no B copies, 4 no products, 8 phase clocks into part[]
#endif
constexpr int KS = 32, KC = 4, KI = 2;
// x / d for the small integers of the work grid = __umulhi(x, magic) with magic = ceil(2^32 / d) from the host (exact for x < 2^23, d <= 216): integer divisions and tables in the
// constant bank both cost > 1,000 clocks at start-up. nt / wq: tiles and tile width for the two possible shares (floor, ceil) of a column group.
struct Arg3 { const u16* A; const u16* W; u16* C; float* part; int* cnt; int M, K, F, lda, ldc, mg, ng, kg, mt, FM, al, ol, pf; long long sA[4], sB[5]; u32 m_nk, m_k, m_n; int FQ, nqf, nt[2], wq[2]; int dl[4]; };   // sA / sB: distance (elements) between the copies one warp issues, i * NW row groups / column fragments
template <int I> DI void cpa16_if(u32 sh, const void* p, int n) { asm volatile("{\n .reg .pred q;\n setp.gt.s32 q, %2, %3;\n @q cp.async.cg.shared.global [%0], [%1], 16;\n}\n" :: "r"(sh), "l"(p), "r"(n), "n"(I)); }   // copy if n > I
DI int dv(u32 x, u32 m) { return m == 0xffffffffu ? x : __umulhi(x, m); }   // x / d, magic 2^32 - 1 stands for d = 1
DI float rbf(float x) { return bf_lo(pack_bf(x, 0.f)); }
DI float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DI float rcpa(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
// one packed bf16 pair (columns 2j, 2j + 1 of a fragment, one lane): gates g[2], ups v[2]. silu(x) = x / (1 + 2^(-x log2 e)); gates below -21 give < 2e-8 and are clamped, so that the product of the denominators fits fp32.
// The two columns share one reciprocal. They are always the same two, so the bits of an output do not depend on tile borders, staggering or the row block (sharing it among 4 columns of two fragments did: another partner, another last bit).
DI u32 swiglu2(const float* g, const float* v) {
  const u32 a = pack_bf(g[0], g[1]), p = pack_bf(v[0], v[1]); const float x0 = fmaxf(bf_lo(a), -21.f), x1 = fmaxf(bf_hi(a), -21.f), d0 = 1.f + ex2(x0 * -1.4426950408889634f), d1 = 1.f + ex2(x1 * -1.4426950408889634f), r = rcpa(d0 * d1);
  const u32 s = pack_bf(x0 * (r * d1), x1 * (r * d0)); return pack_bf(bf_lo(s) * bf_lo(p), bf_hi(s) * bf_hi(p));
}

// WM: warps along the rows (4 = whole SM, 8 warps, tile 64 WF x 8 FM; 2 = half an SM, 4 warps, one per sub-core: leaves registers and shared memory for a second kernel)
template <int WF, int ST, int NFM, bool FP16, int EPI, int RED, int WM, int NLO>   // NLO .. NFM: column fragments per warp that this instantiation supports
__global__ void __launch_bounds__(WM * 64, 1) zg5(Arg3 g) {
  extern __shared__ __align__(1024) unsigned char sh[];
#if DBG & 8   // time line of a block (warp 0, lane 0): globaltimer at start / end, clocks at: set-up done, first copies issued, first data there, tile ends, end
  long long tl_[8], g0_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0_)); const long long c0_ = clock64(); for (int i = 0; i < 8; i++) tl_[i] = 0;
#define TL(i) tl_[i] = clock64() - c0_;
#else
#define TL(i)
#endif
  constexpr int NW = WM * 2, BM = 16 * WM * WF, AB = BM * KS * 2, FS = EPI == 1 ? 2 : 1, AH = ST - 2, SCR = 256 * (NFM / FS);
  const u32 SB = AB + g.FM * 512, base = s32(sh), send = base + SB * ST; const int t = threadIdx.x, w = t >> 5, l = t & 31, wm = w % WM, wn = w / WM, r8 = l & 7, q4 = l >> 3, pf = l % NW;
  const int cta = blockIdx.x, KB = g.K / KS, im = dv(cta, g.m_nk), r_ = cta - im * g.ng * g.kg, in = dv(r_, g.m_k), ik = r_ - in * g.kg;
  const int kb0 = dv(ik * KB, g.m_k), nk = dv((ik + 1) * KB, g.m_k) - kb0, q0 = dv(in * g.FQ, g.m_n), nq = dv((in + 1) * g.FQ, g.m_n) - q0;
  const int big = nq > g.nqf, nt = g.nt[big], wq = g.wq[big], rq = nq - wq * nt, mt = im < g.mg ? g.mt : 0;
  // the first rq column tiles are one step wider; interior borders are shifted by dl[row group & 3] steps so that the row groups do not store their tiles at the same moment
  // (all SMs together can store only 1.9 TB/s = 12.5 B/clk each, one SM alone 25.6)
  const int dj = g.dl[im & 3]; auto fr = [&](int j) { return (q0 + j * wq + (j < rq ? j : rq) + (j > 0 && j < nt ? dj : 0)) * FS; };
  // lane constants
  // A in shared memory: row r, 16-byte chunk c -> line r >> 1, slot ((r & 1) * 4 + c) ^ ((r >> 1) & 3). 8 consecutive lanes of a copy fill one 128-byte line, the 8 rows of
  // an ldmatrix block still sit in 8 different bank groups. (Scattering the chunks of a row over 4 lines, as zg2 did, made the copies 4x slower than the tensor work.)
  auto oa = [&](int rr, int cc) { return (u32)((rr >> 1) * 128 + ((((rr & 1) << 2) | cc) ^ ((rr >> 1) & 3)) * 16); };
  const u32 dA = w * 512 + (g.al ? l * 16 : oa(l >> 2, l & 3)), dB = AB + w * 512 + l * 16;
  const u32 oA0 = wm * WF * 1024 + oa((q4 & 1) * 8 + r8, q4 >> 1), oA1 = wm * WF * 1024 + oa((q4 & 1) * 8 + r8, 2 + (q4 >> 1));
  const u32 oB = AB + (q4 >> 1) * 512 + (q4 & 1) * 128 + (r8 << 4);
  volatile int* prog = reinterpret_cast<volatile int*>(sh + SB * ST + SCR * NW); if (l == 0) prog[w] = 0;
  // ---- loader: runs AH units ahead of the products, across tile boundaries
  const int incA = g.al ? 512 : KS; const u16 *pA = nullptr, *pB = nullptr; int li = 0, lj = 0, lk = 0, nA = 0, nB = 0, left = mt * nt * nk; u32 ls = base;
  auto ltile = [&]() {                                                                        // A must have its rows allocated up to a multiple of 8 (16 for strips)
    const int f0 = fr(lj), nf = fr(lj + 1) - f0, r0 = (im * g.mt + li) * BM + w * 8; nB = (nf - w + NW - 1) / NW; nA = r0 < g.M ? (g.M - r0 + NW * 8 - 1) / (NW * 8) : 0; lk = nk;
    pB = g.W + (size_t)(f0 + w) * 8 * g.K + (size_t)kb0 * KS * 8 + l * 8;
    pA = g.al ? g.A + ((size_t)(r0 >> 4) * KB + kb0) * 512 + ((r0 >> 3) & 1) * 256 + l * 8 : g.A + (size_t)(r0 + (l >> 2)) * g.lda + kb0 * KS + (l & 3) * 8;
  };
  auto next = [&]() { left -= nk; if (left > 0) { if (++lj == nt) { lj = 0; li++; } ltile(); } else nA = nB = 0; };          // loader moves to the next tile (or has nothing left)
  constexpr int NBC = WM == 4 ? 3 : 5;
  auto copyA = [&](auto I) { if (!(DBG & 1)) cpa16_if<decltype(I)::value>(ls + dA + decltype(I)::value * NW * KC * 128, pA + g.sA[decltype(I)::value], nA); };
  auto copyB = [&](auto I) { if (!(DBG & 2)) cpa16_if<decltype(I)::value>(ls + dB + decltype(I)::value * NW * 512, pB + g.sB[decltype(I)::value], nB); };
  auto step = [&]() { cp_commit(); pA += incA; pB += KS * 8; ls += SB; if (ls == send) ls = base; };
  float c[WF][NFM][4]; float bv[WF][2]; int bi[WF][2];
  if constexpr (EPI == 3) {
#pragma unroll
    for (int i = 0; i < WF; i++)
#pragma unroll
      for (int h8 = 0; h8 < 2; h8++) { bv[i][h8] = -INFINITY; bi[i][h8] = 0x7fffffff; }
  }
  TL(0) if (left > 0) ltile(); else nA = nB = 0;
#define IC(x) std::integral_constant<int, x>{}
#pragma unroll 1
  for (int u = 0; u < AH; u++) { copyA(IC(0)); copyA(IC(1)); copyA(IC(2)); if constexpr (WF > 3) copyA(IC(3)); copyB(IC(0)); copyB(IC(1)); copyB(IC(2)); if constexpr (NBC > 3) { copyB(IC(3)); copyB(IC(4)); } step(); }
  TL(1) cp_wait<AH - 2>(); __syncthreads(); TL(2)                                               // units 0 and 1 are in shared memory
  int u = 0; u32 cs = base; u32 a[2][WF][4], b[2][NFM][2];
  auto h_of = [&](int nf) { return FS == 2 ? ((nf / 2 + 1) / 2) * 2 : (nf + 1) / 2; };         // fragments of the first warp of a pair
  auto fragA = [&](int s, int f, u32 slot) { ldm4(a[s][f], slot + (s ? oA1 : oA0) + f * 1024); };
  auto fragB = [&](auto NFC, int s, int q, u32 slot, u32 fb) {                                    // pair q (fragments 2q, 2q + 1) of step s; the last one of an odd width alone
    if (2 * q + 1 < decltype(NFC)::value) ldm4p(b[s][2 * q][0], b[s][2 * q][1], b[s][2 * q + 1][0], b[s][2 * q + 1][1], slot + fb + oB + q * 1024 + s * 256);
    else ldm2p(b[s][2 * q][0], b[s][2 * q][1], slot + fb + AB + (q4 & 1) * 128 + (r8 << 4) + q * 1024 + s * 256);
  };
  for (int mi = 0; mi < mt; mi++)
#pragma unroll 1
    for (int j = 0; j < nt; j++) {
      const int f0 = fr(j), nf = fr(j + 1) - f0, h = h_of(nf), mf = wn ? nf - h : h; const u32 fb = wn ? h * 512 : 0;
#pragma unroll
      for (int i = 0; i < WF; i++)
#pragma unroll
        for (int y = 0; y < NFM; y++)
#pragma unroll
          for (int x = 0; x < 4; x++) c[i][y][x] = 0.f;
      auto run = [&](auto NFC) {                                                                 // the hot loop, NFW column fragments per warp
        constexpr int NFW = decltype(NFC)::value, NH = NFW * WF, QB = (NFW + 1) / 2;
#pragma unroll
        for (int f = 0; f < WF; f++) fragA(0, f, cs);                                            // fragments of the tile's first step (not carried across the epilogue: registers)
#pragma unroll
        for (int q = 0; q < QB; q++) fragB(NFC, 0, q, cs, fb);
        int k = 0;
#pragma unroll 1
        for (int part = 0; part < 2; part++) {                                                   // the loader reaches the next tile AH units before the products do
          const int ke = part ? nk : nk - AH;
#pragma unroll 1
          for (; k < ke; k++) {
            int pv = 0; const u32 cn = cs + SB == send ? base : cs + SB;
            auto shadowA = [&](int n) {
              // order of the shadow work: ORD 0 copies, then fragments of step 1; 1 fragments first; 2 alternating
              constexpr int F = WF + QB, C = 7 + (NBC > 3 ? 2 : 0);                              // fragment loads, copies (some are no-ops)
              auto frag = [&](int i) { if (i >= 0 && i < WF) fragA(1, i, cs); if (i >= WF && i < F) fragB(NFC, 1, i - WF, cs, fb); };
              auto copy = [&](int i) {
                if (i == 0) copyA(IC(0)); if (i == 1) copyA(IC(1)); if (i == 2) copyA(IC(2)); if (i == 3 && WF > 3) copyA(IC(3)); if (i == 4) copyB(IC(0)); if (i == 5) copyB(IC(1)); if (i == 6) copyB(IC(2));
                if (NBC > 3) { if (i == 7) copyB(IC(3)); if (i == 8) copyB(IC(4)); }
              };
              if (ORD == 0) { if (n < C) copy(n); if (n == C) step(); frag(n - C - 1); }
              if (ORD == 1) { frag(n); if (n >= F && n < F + C) copy(n - F); if (n == F + C) step(); }
              if (ORD == 2) { if (n % 2 == 0) copy(n / 2); else frag(n / 2); if (n == 2 * (F > C ? F : C)) step(); }
              if (n == (ORD == 2 ? 2 * (F > C ? F : C) : F + C) + 1) pv = prog[pf];
            };
            constexpr int NA_ = ORD == 2 ? 2 * (WF + QB > 9 ? WF + QB : 9) + 2 : 11 + WF + QB, NB_ = 1 + WF + QB;
#pragma unroll
            for (int n = 0; n < (NH > NA_ ? NH : NA_); n++) { if (n < NH && !(DBG & 4)) mma16816<FP16>(c[n % WF][n / WF], a[0][n % WF], b[0][n / WF]); shadowA(n); }
            bool ok = __all_sync(~0u, pv >= u); while (!ok) ok = __all_sync(~0u, prog[pf] >= u);
            auto shadowB = [&](int n) {
              if (n == 0) { cp_wait<AH - 2>(); if (l == 0) prog[w] = u + 1; }
              if (n >= 1 && n < 1 + WF) fragA(0, n - 1, cn); if (n >= 1 + WF && n < 1 + WF + QB) fragB(NFC, 0, n - 1 - WF, cn, fb);
            };
#pragma unroll
            for (int n = 0; n < (NH > NB_ ? NH : NB_); n++) { if (n < NH && !(DBG & 4)) mma16816<FP16>(c[n % WF][n / WF], a[1][n % WF], b[1][n / WF]); shadowB(n); }
            u++; cs = cn;
          }
          if (part == 0) next();
        }
        if (j < 2) { TL(3 + j * 2) }
      // ---- end of a tile
      bool store = true;
      if constexpr (RED == 1) {
        const int ntm = g.nt[1] > g.nt[0] ? g.nt[1] : g.nt[0], ti = (im * g.ng + in) * g.mt * ntm + mi * nt + j; int* cn = g.cnt + (ti * NW + w) * 2; int old = 0; if (l == 0) old = atomicAdd(cn, 1); old = __shfl_sync(~0u, old, 0);
        auto slot = [&](int p) { return reinterpret_cast<float4*>(g.part) + ((size_t)(ti * g.kg + p) * NW + w) * (WF * NFM * 32); };
        if (old != g.kg - 1) {
          store = false; float4* o = slot(ik);
#pragma unroll
          for (int i = 0; i < WF; i++)
#pragma unroll
            for (int y = 0; y < NFM; y++) if (y < NFW) o[(i * NFM + y) * 32 + l] = make_float4(c[i][y][0], c[i][y][1], c[i][y][2], c[i][y][3]);
          __threadfence(); if (l == 0) atomicAdd(cn + 1, 1);
        } else {
          volatile int* dn = cn + 1; if (l == 0) while (*dn != g.kg - 1) ; __syncwarp(); __threadfence();
#pragma unroll
          for (int i = 0; i < WF; i++)                                                           // fixed order p = 0 .. kg-1 whoever is last: deterministic sums
#pragma unroll
            for (int y0 = 0; y0 < NFM; y0 += 3) {
              float s[3][4];
#pragma unroll
              for (int y = 0; y < 3; y++)
#pragma unroll
                for (int x = 0; x < 4; x++) s[y][x] = 0.f;
              for (int p = 0; p < g.kg; p++) {
                if (p == ik) {
#pragma unroll
                  for (int y = 0; y < 3; y++) if (y0 + y < NFM)
#pragma unroll
                    for (int x = 0; x < 4; x++) s[y][x] += c[i][y0 + y][x];
                } else {
                  const float4* o = slot(p) + (i * NFM + y0) * 32 + l; float4 v[3];
#pragma unroll
                  for (int y = 0; y < 3; y++) if (y0 + y < NFW) v[y] = o[y * 32]; else v[y] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                  for (int y = 0; y < 3; y++) { s[y][0] += v[y].x; s[y][1] += v[y].y; s[y][2] += v[y].z; s[y][3] += v[y].w; }
                }
              }
#pragma unroll
              for (int y = 0; y < 3; y++) if (y0 + y < NFM)
#pragma unroll
                for (int x = 0; x < 4; x++) c[i][y0 + y][x] = s[y][x];
            }
          if (l == 0) { cn[0] = 0; cn[1] = 0; }
        }
      }
      const int row0 = (im * g.mt + mi) * BM + wm * WF * 16; constexpr int nc = NFW / FS; unsigned char* sc = sh + SB * ST + w * SCR; const int col0 = (f0 + (wn ? h : 0)) / FS * 8;
      auto rotate = [&]() {                                                                      // tile-end code must stay small: it runs once per tile, straight-line copies of it miss the instruction cache
#pragma unroll
        for (int y = 0; y < NFW; y++)
#pragma unroll
          for (int x = 0; x < 4; x++) {
#pragma unroll
            for (int i = 0; i + 1 < WF; i++) c[i][y][x] = c[i + 1][y][x];
          }
      };
      if constexpr (EPI == 3) {                                                                 // tiles come in increasing column order: strict > keeps the lowest index
        const int col = col0 + (l & 3) * 2;
#pragma unroll 1
        for (int i = 0; i < WF; i++) {
#pragma unroll
          for (int h8 = 0; h8 < 2; h8++) {
            float v = bv[0][h8]; int k = bi[0][h8];
#pragma unroll
            for (int y = 0; y < NFW; y++) { const u32 p = pack_bf(c[0][y][h8 * 2], c[0][y][h8 * 2 + 1]); const float v0 = bf_lo(p), v1 = bf_hi(p); if (v0 > v) { v = v0; k = col + y * 8; } if (v1 > v) { v = v1; k = col + y * 8 + 1; } }
            if (j == nt - 1) {                                                                   // last column tile of this row tile: publish
              int o = __float_as_int(v); o = o >= 0 ? o : (int)(0x80000000u - (u32)o); if (v == 0.f) o = 0;                      // order-preserving, -0 == +0
              unsigned long long key = ((unsigned long long)((u32)o ^ 0x80000000u) << 32) | (0xffffffffu - (u32)k);
#pragma unroll
              for (int d = 1; d < 4; d <<= 1) { const unsigned long long k2 = __shfl_xor_sync(~0u, key, d); key = key > k2 ? key : k2; }
              const int row = row0 + i * 16 + h8 * 8 + (l >> 2); if (!(l & 3) && row < g.M) atomicMax(reinterpret_cast<unsigned long long*>(g.C) + row, key);
              v = -INFINITY; k = 0x7fffffff;
            }
#pragma unroll
            for (int q = 0; q + 1 < WF; q++) { bv[q][h8] = bv[q + 1][h8]; bi[q][h8] = bi[q + 1][h8]; }
            bv[WF - 1][h8] = v; bi[WF - 1][h8] = k;
          }
          rotate();
        }
      } else if (store) {
        // 16 rows x nc chunks of 8 columns at a time through a conflict-free scratch: lanes hold 2 columns of 2 rows, complete 128-byte lines leave the SM
        const bool ol = EPI != 2 && g.ol; u16* p = (EPI == 2 ? g.C + (size_t)ik * g.M * g.ldc : g.C) + (ol ? (size_t)(row0 >> 4) * (g.ldc / KS) * 512 : (size_t)row0 * g.ldc);
        const int dp = ol ? g.ldc / KS * 512 : 16 * g.ldc; int left16 = g.M - row0;
        // three lane patterns: rows 0-3 and 4-7 x chunks 0-7 (8 consecutive lanes = one 128-byte line), and chunks 8.. of odd tile widths
        auto dst = [&](int h8, int r, int y) { const int cl = col0 + y * 8; return ol ? (cl >> 5) * 512 + (int)oa(h8 * 8 + r, (cl >> 3) & 3) / 2 : (h8 * 8 + r) * g.ldc + cl; };
        const int d0 = dst(0, q4, r8), d1 = dst(0, 4 + q4, r8), d2 = dst(1, q4, r8), d3 = dst(1, 4 + q4, r8), e0 = dst(0, r8, 8 + q4), e1 = dst(1, r8, 8 + q4);
#pragma unroll 1
        for (int i = 0; i < WF; i++) {
#pragma unroll
          for (int h8 = 0; h8 < 2; h8++) {
            auto scr = [&](int y, u32 v) { *reinterpret_cast<u32*>(sc + (h8 * nc + y) * 128 + ((((l >> 2) ^ y) & 7) << 4) + ((l & 3) << 2)) = v; }; const int x = h8 * 2;
            if constexpr (EPI == 1) {
#pragma unroll
              for (int y = 0; y < nc; y++) scr(y, swiglu2(&c[0][2 * y][x], &c[0][2 * y + 1][x]));
            } else {
#pragma unroll
              for (int y = 0; y < nc; y++) scr(y, EPI == 2 ? pack_hf(c[0][y][x], c[0][y][x + 1]) : pack_bf(c[0][y][x], c[0][y][x + 1]));
            }
          }
          __syncwarp();
          auto put = [&](int h8, int r, int y, int d) { if (h8 * 8 + r < left16 && y < nc) *reinterpret_cast<uint4*>(p + d) = *reinterpret_cast<const uint4*>(sc + (h8 * nc + y) * 128 + (((r ^ y) & 7) << 4)); };
          put(0, q4, r8, d0); put(0, 4 + q4, r8, d1); put(1, q4, r8, d2); put(1, 4 + q4, r8, d3); if constexpr (nc > 8) { put(0, r8, 8 + q4, e0); put(1, r8, 8 + q4, e1); }
          __syncwarp(); p += dp; left16 -= 16; rotate();
        }
      }
      };
      switch (mf) {
#define SC(X) case X: if constexpr (X <= NFM && X >= NLO && (FS == 1 || X % 2 == 0)) run(std::integral_constant<int, X>{}); break;
        SC(2) SC(3) SC(4) SC(5) SC(6) SC(7) SC(8) SC(9) SC(10) default: break;
      }
      if (j < 2) { TL(4 + j * 2) }
    }
#if DBG & 8
  if (threadIdx.x == 0) { long long g1_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1_)); long long* o = reinterpret_cast<long long*>(g.part) + blockIdx.x * 10; for (int i = 0; i < 7; i++) o[i] = tl_[i]; o[7] = clock64() - c0_; o[8] = g0_; o[9] = g1_; }
#endif
}

__global__ void k_ids(unsigned long long* key, long long* id, int M) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < M) { id[i] = 0xffffffffu - (u32)key[i]; key[i] = 0; } }   // keys -> token ids + reset
extern "C" {
void ids(unsigned long long* key, long long* id, int M, cudaStream_t st) { k_ids<<<(M + 255) / 256, 256, 0, st>>>(key, id, M); }
__global__ void k_arr2(const u16* W, u16* O, int F, int K) {                                   // W [8F, K] row-major -> fragment strips
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= 8LL * F * K) return;
  const int f = i / (8LL * K); const long long r = i - 8LL * f * K; const int kb = r >> 7, e = r & 127; O[i] = W[(size_t)(f * 8 + ((e >> 3) & 7)) * K + kb * 16 + (e >> 6) * 8 + (e & 7)];
}
__global__ void k_strip(const u16* A, u16* O, int M, int K, int lda) {                          // block = 16 rows; lanes 4 per row and 32-wide step
  const int l = threadIdx.x & 31, r = (threadIdx.x >> 5) * 8 + (l >> 2), cc = l & 3, row = blockIdx.x * 16 + r; const uint4* a = reinterpret_cast<const uint4*>(A + (size_t)(row < M ? row : M - 1) * lda + cc * 8);
  uint4* o = reinterpret_cast<uint4*>(O + (size_t)blockIdx.x * (K / KS) * 512 + ((r >> 1) * 128 + ((((r & 1) << 2) | cc) ^ ((r >> 1) & 3)) * 16) / 2); for (int u = 0; u < K / KS; u++) o[u * 64] = a[u * 4];
}
void strip_(const u16* A, u16* O, int M, int K, int lda, cudaStream_t st) { k_strip<<<(M + 15) / 16, 64, 0, st>>>(A, O, M, K, lda); }
void arrange2(const u16* W, u16* O, int F, int K, cudaStream_t st) { k_arr2<<<(8LL * F * K + 255) / 256, 256, 0, st>>>(W, O, F, K); }
int zgemm2(const u16* A, const u16* W, u16* C, float* part, int* cnt, int M, int K, int F, int lda, int ldc, int mg, int ng, int kg, int mt, int FM, int wf, int stg, int nfm, int fp16, int sync, int epi, int al, int ol, int nostag, cudaStream_t st) {
  Arg3 g{A, W, C, part, cnt, M, K, F, lda, ldc, mg, ng, kg, mt, FM, al, ol, 0}; const int nw_ = sync == 2 ? 4 : 8;
  if (mg * ng * kg > 216 || kg > 8) return -2;
  { auto mag = [](int d) { return d == 1 ? 0xffffffffu : (u32)((0x100000000ull + d - 1) / d); }; const int fs = epi == 1 ? 2 : 1; g.FQ = F / fs; g.m_nk = mag(ng * kg); g.m_k = mag(kg); g.m_n = mag(ng); g.nqf = g.FQ / ng;
    for (int i = 0; i < 2; i++) { const int nq = i ? (g.FQ + ng - 1) / ng : g.FQ / ng; g.nt[i] = nq ? (nq * fs + FM - 1) / FM : 0; g.wq[i] = nq ? nq / g.nt[i] : 0; } }
  {   // stagger: allowed shifts keep every tile within FM fragments; both parities of a column group (nq = floor or ceil) must allow it
    const int fs = epi == 1 ? 2 : 1, FQ = F / fs, W_ = FM / fs; int lo = -1, hi = 1;
    for (int nq : {FQ / ng, (FQ + ng - 1) / ng}) { const int nt = (nq * fs + FM - 1) / FM; if (nt < 2 || epi == 3) { lo = hi = 0; break; } const int wq = nq / nt, rq = nq - wq * nt, w0 = wq + (rq > 0), w1 = wq; while (w0 + hi > W_ || w1 - hi < 4 / fs) hi--; while (w1 - lo > W_ || w0 + lo < 4 / fs) lo++; }
    if (lo > hi || nostag) lo = hi = 0; g.dl[0] = lo; g.dl[1] = 0; g.dl[2] = hi; g.dl[3] = lo == 0 ? hi : hi == 0 ? lo : 0;
  }
  for (int i = 0; i < 4; i++) g.sA[i] = al ? (long long)i * (nw_ / 2) * (K / KS) * 512 : (long long)i * nw_ * 8 * lda;
  for (int i = 0; i < 5; i++) g.sB[i] = (long long)i * nw_ * 8 * K; const int red = kg > 1 && epi != 2;   // sync: 1 = whole-SM footprint, 2 = half-SM footprint
  int wmin = 99; { const int fs = epi == 1 ? 2 : 1; for (int q : {g.nqf, g.nqf + 1}) if (q <= (g.FQ + ng - 1) / ng && q > 0) { const int b = q > g.nqf, sh = g.nt[b] > 1 ? 1 : 0; int nf = (g.wq[b] - sh * (g.dl[0] || g.dl[2])) * fs; wmin = min(wmin, fs == 2 ? nf / 4 * 2 : nf / 2); } }
#define V(WF, NFM, EP, RD, WM, NLO) if (wf == WF && nfm == NFM && epi == EP && red == RD && sync == (WM == 4 ? 1 : 2) && wmin >= NLO) { \
    constexpr int ST_ = WM == 4 ? 5 : 4;   /* half-SM blocks: 4 stages, else two of them (2 x 94 KB) do not fit into the 164 KB of an SM */ \
    const int sm = (16 * WM * WF * KS * 2 + FM * 512) * ST_ + 256 * (NFM / (EP == 1 ? 2 : 1)) * WM * 2 + 64; auto* k = zg5<WF, ST_, NFM, false, EP, RD, WM, NLO>; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); \
    k<<<mg * ng * kg, WM * 64, sm, st>>>(g); return cudaGetLastError(); }
  if (stg != 5 || fp16) return -1;
#ifdef ONLY1
  V(4, 9, 0, 0, 4, 5)
#else
  V(4, 9, 0, 0, 4, 5) V(4, 10, 1, 0, 4, 6) V(4, 9, 2, 0, 4, 5) V(4, 9, 3, 0, 4, 7) V(3, 9, 0, 0, 4, 5) V(3, 10, 1, 0, 4, 6) V(3, 9, 3, 0, 4, 7)          // the wide tiles of the usual grids
  V(4, 9, 0, 0, 4, 2) V(4, 10, 1, 0, 4, 2) V(4, 9, 2, 0, 4, 2) V(4, 9, 3, 0, 4, 2) V(3, 9, 0, 0, 4, 2) V(3, 10, 1, 0, 4, 2) V(3, 9, 3, 0, 4, 2) V(4, 9, 0, 1, 4, 2) V(3, 9, 0, 1, 4, 2) V(4, 10, 1, 1, 4, 2) V(3, 10, 1, 1, 4, 2)
  V(4, 9, 0, 0, 2, 2) V(4, 9, 2, 0, 2, 2) V(4, 10, 1, 0, 2, 2) V(4, 9, 3, 0, 2, 2) V(4, 9, 0, 1, 2, 2) V(4, 10, 1, 1, 2, 2)
#endif
  return -1;
}
}
