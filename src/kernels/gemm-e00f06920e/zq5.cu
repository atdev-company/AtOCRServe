// zq5: int8 x int8 products with constant weights, derived from zg5.cu (same work grid, loader, progress counters and hot loop; read the comments there). Differences:
//   - instruction m16n8k32 (s8 x s8 -> s32). Its register words are those of m16n8k16 with 4 k BYTES per word, so everything that moves operands counts k in byte pairs: K here = k bytes / 2, layouts unchanged
//   - integer accumulators: a K split adds without rounding
//   - every k part of a K split may have its own row factors: part p reads rs[p * rsk + row] (rsk = 0: the same for all). Free, because each part has its own epilogue
//   - y = sum * cs[column] * rs[row]; cs travels to shared memory with the first copies of a tile, rs (null = 1) too
//   - EPI 0: bf16 output (row-major or strips).  1: SwiGLU, bf16, or with Q8 = 1 int8 strips (the reciprocal range of each hidden unit is part of the up columns' cs).  2: fp16 slices of a K split
// int8 strips: [M/16][K/64][1 KB = 16 rows x 64 k bytes], row r, 16-byte chunk c at line r >> 1, slot ((r & 1) * 4 + c) ^ ((r >> 1) & 3): the al = 1 layout of zg5 with byte pairs as elements.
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
DI void imma8(int* c, const u32* a, const u32* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DI u32 q8(float x) { int r; asm("cvt.rni.s32.f32 %0, %1;" : "=r"(r) : "f"(x)); return (u32)(r < -127 ? -127 : r > 127 ? 127 : r) & 255u; }
struct Arg3 { const float *cs, *rs; const u16* A; const u16* W; u16* C; float* part; int* cnt; int M, K, F, lda, ldc, mg, ng, kg, mt, FM, al, ol, pf; long long sA[4], sB[5]; u32 m_nk, m_k, m_n; int FQ, nqf, nt[2], wq[2]; int dl[4]; int rsk; };   // sA / sB: distance (elements) between the copies one warp issues, i * NW row groups / column fragments
template <int I> DI void cpa16_if(u32 sh, const void* p, int n) { asm volatile("{\n .reg .pred q;\n setp.gt.s32 q, %2, %3;\n @q cp.async.cg.shared.global [%0], [%1], 16;\n}\n" :: "r"(sh), "l"(p), "r"(n), "n"(I)); }   // copy if n > I
DI int dv(u32 x, u32 m) { return m == 0xffffffffu ? x : __umulhi(x, m); }   // x / d, magic 2^32 - 1 stands for d = 1
DI float rbf(float x) { return bf_lo(pack_bf(x, 0.f)); }
DI float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DI float rcpa(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
// silu(g) * v without intermediate rounding: g / (1 + 2^(-g log2 e)); g below -21 gives < 2e-8 and is clamped, so that the product of the denominators fits fp32. The two columns of a lane share one reciprocal; they are always the
// same two, so the bits do not depend on tile borders, staggering or the row block
DI void swiglu2(const float* g, const float* v, float* o) {
  const float x0 = fmaxf(g[0], -21.f), x1 = fmaxf(g[1], -21.f), d0 = 1.f + ex2(x0 * -1.4426950408889634f), d1 = 1.f + ex2(x1 * -1.4426950408889634f), r = rcpa(d0 * d1); o[0] = x0 * (r * d1) * v[0]; o[1] = x1 * (r * d0) * v[1];
}

// WM: warps along the rows (4 = whole SM, 8 warps, tile 64 WF x 8 FM; 2 = half an SM, 4 warps, one per sub-core: leaves registers and shared memory for a second kernel)
template <int WF, int ST, int NFM, int Q8, int EPI, int RED, int WM, int NLO>   // NLO .. NFM: column fragments per warp that this instantiation supports
__global__ void __launch_bounds__(WM * 64, 1) zq5(Arg3 g) {
  extern __shared__ __align__(1024) unsigned char sh[];
#if DBG & 8   // time line of a block (warp 0, lane 0): globaltimer at start / end, clocks at: set-up done, first copies issued, first data there, tile ends, end
  long long tl_[8], g0_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0_)); const long long c0_ = clock64(); for (int i = 0; i < 8; i++) tl_[i] = 0;
#define TL(i) tl_[i] = clock64() - c0_;
#else
#define TL(i)
#endif
  constexpr int NW = WM * 2, BM = 16 * WM * WF, AB = BM * KS * 2, FS = EPI == 1 ? 2 : 1, AH = ST - 2, SCR = 256 * (NFM / FS), SCL = 320 + 256;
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
  volatile int* prog = reinterpret_cast<volatile int*>(sh + SB * ST + SCR * NW + SCL * NW); if (l == 0) prog[w] = 0;
  unsigned char* sl = sh + SB * ST + SCR * NW + w * SCL;                                      // scales of this warp: 80 columns, 64 rows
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
  int c[WF][NFM][4];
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
          for (int x = 0; x < 4; x++) c[i][y][x] = 0;
      auto run = [&](auto NFC) {                                                                 // the hot loop, NFW column fragments per warp
        constexpr int NFW = decltype(NFC)::value, NH = NFW * WF, QB = (NFW + 1) / 2;
        cpa16_if<0>(s32(sl) + l * 16, g.cs + (size_t)(f0 + (wn ? h : 0)) * 8 + l * 4, l < 20 ? 1 : 0);                                   // joins the copy group that is open now, long finished at the tile's end
        { const int r0 = (im * g.mt + mi) * BM + wm * WF * 16 + l * 4; if (g.rs) cpa16_if<0>(s32(sl) + 320 + l * 16, g.rs + (size_t)ik * g.rsk + r0, l < 16 && r0 < g.M ? 1 : 0); }          // only rows that exist: a tile may reach beyond M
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
            for (int n = 0; n < (NH > NA_ ? NH : NA_); n++) { if (n < NH && !(DBG & 4)) imma8(c[n % WF][n / WF], a[0][n % WF], b[0][n / WF]); shadowA(n); }
            bool ok = __all_sync(~0u, pv >= u); while (!ok) ok = __all_sync(~0u, prog[pf] >= u);
            auto shadowB = [&](int n) {
              if (n == 0) { cp_wait<AH - 2>(); if (l == 0) prog[w] = u + 1; }
              if (n >= 1 && n < 1 + WF) fragA(0, n - 1, cn); if (n >= 1 + WF && n < 1 + WF + QB) fragB(NFC, 0, n - 1 - WF, cn, fb);
            };
#pragma unroll
            for (int n = 0; n < (NH > NB_ ? NH : NB_); n++) { if (n < NH && !(DBG & 4)) imma8(c[n % WF][n / WF], a[1][n % WF], b[1][n / WF]); shadowB(n); }
            u++; cs = cn;
          }
          if (part == 0) next();
        }
        if (j < 2) { TL(3 + j * 2) }
      // ---- end of a tile
      bool store = true;
      if constexpr (RED == 1) {
        const int ntm = g.nt[1] > g.nt[0] ? g.nt[1] : g.nt[0], ti = (im * g.ng + in) * g.mt * ntm + mi * nt + j; int* cn = g.cnt + (ti * NW + w) * 2; int old = 0; if (l == 0) old = atomicAdd(cn, 1); old = __shfl_sync(~0u, old, 0);
        auto slot = [&](int p) { return reinterpret_cast<int4*>(g.part) + ((size_t)(ti * g.kg + p) * NW + w) * (WF * NFM * 32); };
        if (old != g.kg - 1) {
          store = false; int4* o = slot(ik);
#pragma unroll
          for (int i = 0; i < WF; i++)
#pragma unroll
            for (int y = 0; y < NFM; y++) if (y < NFW) o[(i * NFM + y) * 32 + l] = make_int4(c[i][y][0], c[i][y][1], c[i][y][2], c[i][y][3]);
          __threadfence(); if (l == 0) atomicAdd(cn + 1, 1);
        } else {
          volatile int* dn = cn + 1; if (l == 0) while (*dn != g.kg - 1) ; __syncwarp(); __threadfence();
#pragma unroll
          for (int i = 0; i < WF; i++)                                                           // fixed order p = 0 .. kg-1 whoever is last: deterministic sums
#pragma unroll
            for (int y0 = 0; y0 < NFM; y0 += 3) {
              int s[3][4];
#pragma unroll
              for (int y = 0; y < 3; y++)
#pragma unroll
                for (int x = 0; x < 4; x++) s[y][x] = 0;
              for (int p = 0; p < g.kg; p++) {
                if (p == ik) {
#pragma unroll
                  for (int y = 0; y < 3; y++) if (y0 + y < NFM)
#pragma unroll
                    for (int x = 0; x < 4; x++) s[y][x] += c[i][y0 + y][x];
                } else {
                  const int4* o = slot(p) + (i * NFM + y0) * 32 + l; int4 v[3];
#pragma unroll
                  for (int y = 0; y < 3; y++) if (y0 + y < NFW) v[y] = o[y * 32]; else v[y] = make_int4(0, 0, 0, 0);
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
      if (store) {
        // 16 rows x nc fragments of 8 columns at a time through a conflict-free scratch; lanes hold 2 columns of 2 rows. bf16: 16 bytes per row and fragment, int8: 8 bytes
        float fc[NFW][2], fr_[WF][2]; const float2* sp = reinterpret_cast<const float2*>(sl) + (l & 3);
#pragma unroll
        for (int y = 0; y < NFW; y++) { const float2 v = sp[y * 4]; fc[y][0] = v.x; fc[y][1] = v.y; }
#pragma unroll
        for (int i = 0; i < WF; i++) { const float* q = reinterpret_cast<const float*>(sl + 320) + i * 16 + (l >> 2); fr_[i][0] = g.rs ? q[0] : 1.f; fr_[i][1] = g.rs ? q[8] : 1.f; }
        auto val = [&](int y, int x, float r) { return (float)c[0][y][x] * (fc[y][x & 1] * r); };
        const bool ol = EPI != 2 && g.ol; u16* p = (EPI == 2 ? g.C + (size_t)ik * g.M * g.ldc : g.C) + (Q8 ? (size_t)(row0 >> 4) * (g.ldc / 64) * 512 : ol ? (size_t)(row0 >> 4) * (g.ldc / KS) * 512 : (size_t)row0 * g.ldc);
        const int dp = Q8 ? g.ldc / 64 * 512 : ol ? g.ldc / KS * 512 : 16 * g.ldc; int left16 = g.M - row0;
        // byte offsets / 2 in the output. Three lane patterns: rows 0-3 and 4-7 x fragments 0-7, and fragments 8.. of odd tile widths
        auto dst = [&](int h8, int r, int y) { const int cl = col0 + y * 8, rr = h8 * 8 + r; return Q8 ? (cl >> 6) * 512 + ((int)oa(rr, (cl >> 4) & 3) + (cl & 8)) / 2 : ol ? (cl >> 5) * 512 + (int)oa(rr, (cl >> 3) & 3) / 2 : rr * g.ldc + cl; };
        const int d0 = dst(0, q4, r8), d1 = dst(0, 4 + q4, r8), d2 = dst(1, q4, r8), d3 = dst(1, 4 + q4, r8), e0 = dst(0, r8, 8 + q4), e1 = dst(1, r8, 8 + q4);
#pragma unroll 1
        for (int i = 0; i < WF; i++) {
          const float rr_[2] = {fr_[0][0], fr_[0][1]};
#pragma unroll
          for (int h8 = 0; h8 < 2; h8++) {
            auto at = [&](int y) { return sc + (h8 * nc + y) * 128 + ((((l >> 2) ^ y) & 7) << 4) + (l & 3) * (Q8 ? 2 : 4); }; const int x = h8 * 2; const float r = rr_[h8];
            if constexpr (EPI == 1) {
#pragma unroll
              for (int y = 0; y < nc; y++) { const float gg[2] = {val(2 * y, x, r), val(2 * y, x + 1, r)}, vv[2] = {val(2 * y + 1, x, r), val(2 * y + 1, x + 1, r)}; float o[2]; swiglu2(gg, vv, o);
                if constexpr (Q8 == 1) *reinterpret_cast<u16*>(at(y)) = (u16)(q8(o[0]) | q8(o[1]) << 8); else *reinterpret_cast<u32*>(at(y)) = pack_bf(o[0], o[1]); }
            } else {
#pragma unroll
              for (int y = 0; y < nc; y++) { const float a_ = val(y, x, r), b_ = val(y, x + 1, r); if constexpr (Q8 == 1) *reinterpret_cast<u16*>(at(y)) = (u16)(q8(a_) | q8(b_) << 8); else *reinterpret_cast<u32*>(at(y)) = EPI == 2 ? pack_hf(a_, b_) : pack_bf(a_, b_); }
            }
          }
          __syncwarp();
          auto put = [&](int h8, int r, int y, int d) { if (h8 * 8 + r < left16 && y < nc) { const unsigned char* q = sc + (h8 * nc + y) * 128 + (((r ^ y) & 7) << 4); if constexpr (Q8 == 1) *reinterpret_cast<uint2*>(p + d) = *reinterpret_cast<const uint2*>(q); else *reinterpret_cast<uint4*>(p + d) = *reinterpret_cast<const uint4*>(q); } };
          put(0, q4, r8, d0); put(0, 4 + q4, r8, d1); put(1, q4, r8, d2); put(1, 4 + q4, r8, d3); if constexpr (nc > 8) { put(0, r8, 8 + q4, e0); put(1, r8, 8 + q4, e1); }
          __syncwarp(); p += dp; left16 -= 16; rotate();
#pragma unroll
          for (int q = 0; q + 1 < WF; q++) { fr_[q][0] = fr_[q + 1][0]; fr_[q][1] = fr_[q + 1][1]; }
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

extern "C" {
// K = k bytes / 2, F = output columns / 8; cs: N floats + 80 spare, in the fragment order of W (gate / up interleaved like W for SwiGLU). Returns -1 not instantiated, -2 grid limits
int zq5_run(const u16* A, const u16* W, const float* cs, const float* rs, u16* C, float* part, int* cnt, int M, int K, int F, int lda, int ldc, int mg, int ng, int kg, int mt, int FM, int wf, int nfm, int sync, int epi, int q8o, int al, int ol, int nostag, int rsk, cudaStream_t st) {
  Arg3 g{cs, rs, A, W, C, part, cnt, M, K, F, lda, ldc, mg, ng, kg, mt, FM, al, ol, 0}; const int nw_ = sync == 2 ? 4 : 8; g.rsk = rsk;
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
#define V(WF, NFM, EP, RD, Q, NLO) if (wf == WF && nfm == NFM && epi == EP && red == RD && q8o == Q && sync == 1 && wmin >= NLO) { \
    const int sm = (16 * 4 * WF * KS * 2 + FM * 512) * 5 + 256 * (NFM / (EP == 1 ? 2 : 1)) * 8 + 576 * 8 + 64; auto* k = zq5<WF, 5, NFM, Q, EP, RD, 4, NLO>; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); \
    k<<<mg * ng * kg, 256, sm, st>>>(g); return cudaGetLastError(); }
  V(4, 10, 0, 0, 0, 6) V(4, 10, 0, 0, 0, 2) V(4, 9, 0, 0, 0, 5) V(4, 10, 1, 0, 0, 6) V(4, 10, 1, 0, 1, 6) V(4, 9, 2, 0, 0, 5) V(3, 9, 0, 0, 0, 5) V(3, 10, 1, 0, 1, 6) V(3, 10, 1, 0, 0, 6)
  V(4, 9, 0, 0, 0, 2) V(4, 10, 1, 0, 0, 2) V(4, 10, 1, 0, 1, 2) V(4, 9, 2, 0, 0, 2) V(3, 9, 0, 0, 0, 2) V(3, 10, 1, 0, 1, 2) V(3, 10, 1, 0, 0, 2) V(4, 9, 0, 1, 0, 2)
  return -1;
}
}
