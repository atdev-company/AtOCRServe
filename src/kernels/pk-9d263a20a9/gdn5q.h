// GDN layer, fifth version. What the cycle profiles of gdn3 / gdn4 taught: a warp issues about 0.25 instructions per clock however its work is interleaved, so overlap has to come from more warps with simple
// roles; and two thirds of the instructions were the causal conv + SiLU, done on 16 SMs per page. Hence
//   in5   in_proj GEMM whose epilogue also does conv + SiLU (q, k, v), SiLU (gate z) and the sums of squares of q and k: this kernel runs on all SMs and its ALUs are idle anyway
//   fix5  the first 3 rows of every block of in5 lack their history (it belongs to another block): recomputed from saved raw rows; also the start of a piece that continues a conv state
//   gdn5  12 warps: 8 only run the recurrence (16 value dims each), 4 prepare the next chunk (gates, K K^T, Q K^T, block inverses)
// Act tiles (the output of in5, same place as the raw tiles before): q, k, z as A tiles [token][dim], v transposed as A tile [dim][token], a and b raw.
// This copy (10x line) adds: in5<KT, true> = int8 product, gdn5 with qc [2048] = 1 / step of every input channel of out_proj = int8 output
#pragma once   // included inside a namespace: the headers it needs (../gdn_common.h, core8.h) come first
constexpr int NC3 = 384;                                  // conv column tiles: 16 heads x (q 8 | k 8 | v 8)
// Side tables, one int per row tile: hs = slot of a fix-up at the first 3 rows (-1: none), ks = slot of a raw copy for the conv state export, ps = 1: first row tile of a piece (history 0).
// RB [slot][0: last 3 rows before the tile, 1: its first 3 rows][NC3][row][j] = words of columns 2j,+1 | 2j+8,+9.  RS [slot][NC3][32] raw A tiles.  NQ [row tile][head][q, k][half of the 128 dims][16 rows] sums of squares
struct In5 { const float4* cw; const int *hs, *ks, *ps; uint2* RB; uint4* RS; float* NQ; };
template <int KT, bool Q8 = false>
__global__ void __launch_bounds__(128, 2) in5(const uint4* __restrict__ A, const uint4* __restrict__ W, const float2* __restrict__ st, int M, uint4* __restrict__ O, In5 s, int GN, int mo, int csel, const float* __restrict__ cs = nullptr) {   // Q8: A int8 tiles, st = row scales [row tile][8] of k_nq, cs [N * 16] = scale per output column   // blocks of 128 rows x 128 columns = one (head, type); 2x2 warps of 64x64
  constexpr int MT = 4, NT = 4; __shared__ float SS[128]; __shared__ uint2 CR[8][131][4];   // CR [column tile][3 + row][j]: raw values, 256 contiguous bytes per half tile, so the history of a row is the same address minus 32, 64, 96 bytes
  const int T = threadIdx.x, t = T & 31, w = T >> 5, wn = w & 1, wm = w >> 1, g = t >> 2, j = t & 3, bq = blockIdx.x % GN, bm = blockIdx.x / GN, bn = csel ? (bq < 32 ? (bq >> 1) * 4 + 1 + (bq & 1) : 64) : bq;
  const int mb = mo + bm * 8, m0 = mb + wm * MT, n0 = bn * 8 + wn * NT, h = bn >> 2, ty = bn < 64 ? bn & 3 : 4; const bool on = m0 < M && n0 < NX;
  if (!Q8 && mb * 16 + T < M * 16) SS[T] = rsqrtf(get_stats(st, NCW, mb * 16 + T).y * (1.f / 1024) + 1e-6f);
  float c[MT][NT][2][4]; if (on) { if constexpr (Q8) core8f<MT, NT, KT / 2>(A + (size_t)m0 * (KT / 2) * 32 + t, W + (size_t)n0 * (KT / 2) * 32 + t, c, cs + n0 * 16 + 2 * j); else core<MT, NT, KT>(A + (size_t)m0 * KT * 32 + t, W + (size_t)n0 * KT * 32 + t, c); }
  if (!Q8) __syncthreads();
#pragma unroll
  for (int i = 0; i < MT; i++) { const float2 rs = Q8 ? st[(size_t)min(m0 + i, M - 1) * 8 + g] : make_float2(SS[(wm * MT + i) * 16 + g], SS[(wm * MT + i) * 16 + g + 8]); const float s0 = rs.x, s1 = rs.y;
#pragma unroll
    for (int d = 0; d < NT; d++)
#pragma unroll
      for (int nb = 0; nb < 2; nb++) { float* p = c[i][d][nb]; p[0] *= s0; p[1] *= s0; p[2] *= s1; p[3] *= s1; } }
  if (ty >= 3) { if (!on) return;   // gate z: activated; a, b: raw
    if (ty == 3) {
#pragma unroll
      for (int i = 0; i < MT * NT * 8; i++) { float& v = c[i / (NT * 8)][(i >> 3) % NT][(i >> 2) & 1][i & 3]; v = silu(rb(v)); } }
#pragma unroll
    for (int i = 0; i < MT; i++) if (m0 + i < M)
#pragma unroll
      for (int d = 0; d < NT; d++) if (n0 + d < NX) stg(O + ((size_t)(m0 + i) * NX + n0 + d) * 32 + t, packt(c[i][d]));
    return; }
  // raw values to shared memory; raw rows that other places need to global memory
  const int c3 = h * 24 + ty * 8 + wn * NT;
#pragma unroll
  for (int i = 0; i < MT; i++) { const int rt = m0 + i; const bool in = rt < M; const int s0 = in ? s.hs[rt] : -1, s1 = in ? s.hs[rt + 1] : -1, s2 = in ? s.ks[rt] : -1;
#pragma unroll
    for (int d = 0; d < NT; d++) { const uint4 v = packt(c[i][d]); uint2* p = &CR[wn * NT + d][3 + (wm * MT + i) * 16 + g][j]; p[0] = make_uint2(v.x, v.z); p[32] = make_uint2(v.y, v.w);
      if (s0 >= 0 && g < 3) s.RB[(((size_t)s0 * 2 + 1) * NC3 + c3 + d) * 12 + g * 4 + j] = make_uint2(v.x, v.z);
      if (s1 >= 0 && g > 4) s.RB[(((size_t)s1 * 2) * NC3 + c3 + d) * 12 + (g - 5) * 4 + j] = make_uint2(v.y, v.w);
      if (s2 >= 0) stg(s.RS + ((size_t)s2 * NC3 + c3 + d) * 32 + t, v); } }
  if (wm == 0 && t < 12)
#pragma unroll
    for (int d = 0; d < NT; d++) CR[wn * NT + d][t >> 2][j] = make_uint2(0, 0);   // rows in front of the block: right for the start of a piece, otherwise repaired by fix5
  __syncthreads(); if (!on) return;
  uint32_t k1[MT], k2[MT], k3[MT]; float sq[MT][2];
#pragma unroll
  for (int i = 0; i < MT; i++) { const bool f = m0 + i < M && s.ps[m0 + i]; k1[i] = f && g < 1 ? 0u : ~0u; k2[i] = f && g < 2 ? 0u : ~0u; k3[i] = f && g < 3 ? 0u : ~0u; sq[i][0] = sq[i][1] = 0.f; }
#pragma unroll
  for (int d = 0; d < NT; d++) { const float4* wp = s.cw + (h * 3 + ty) * 128 + (wn * NT + d) * 16 + 2 * j; const float4 w0 = wp[0], w1 = wp[1], w2 = wp[8], w3 = wp[9]; const uint2* p = &CR[wn * NT + d][3 + wm * MT * 16 + g][j];
#pragma unroll
    for (int i = 0; i < MT; i++) if (m0 + i < M) { uint32_t o[2][2];
#pragma unroll
      for (int hf = 0; hf < 2; hf++) { const uint2* r = p + (i * 16 + hf * 8) * 4; const uint2 a = r[0]; uint2 b = r[-4], e = r[-8], f = r[-12]; if (!hf) { b.x &= k1[i]; b.y &= k1[i]; e.x &= k2[i]; e.y &= k2[i]; f.x &= k3[i]; f.y &= k3[i]; }
#define CV(W, F, q) silu(fma_(W.w, F(a.q), fma_(W.z, F(b.q), fma_(W.y, F(e.q), W.x * F(f.q)))))
        const uint32_t y0 = pack(CV(w0, lo, x), CV(w1, hi, x)), y1 = pack(CV(w2, lo, y), CV(w3, hi, y)); o[hf][0] = y0; o[hf][1] = y1;
        if (ty < 2) sq[i][hf] += lo(y0) * lo(y0) + hi(y0) * hi(y0) + lo(y1) * lo(y1) + hi(y1) * hi(y1); }
      uint4 v = make_uint4(o[0][0], o[1][0], o[0][1], o[1][1]); if (ty == 2) v = swapyz(transpose_tile(v, t));
      stg(O + ((size_t)(m0 + i) * NX + n0 + d) * 32 + t, v); } }
  if (ty < 2)
#pragma unroll
    for (int i = 0; i < MT; i++) { float a = sq[i][0], b = sq[i][1]; a += shx(a, 1); a += shx(a, 2); b += shx(b, 1); b += shx(b, 2);
      if (j == 0 && m0 + i < M) { float* q = s.NQ + (((size_t)(m0 + i) * 16 + h) * 4 + ty * 2 + wn) * 16 + g; q[0] = a; q[8] = b; } }
}
// job = {row tile, source of the 3 tokens before it: 0 = RB, 1 = conv state C0 of page z, 2 = constant history OC, page, 0}; block = slot * 16 + head, warp = q, k, v
__global__ void __launch_bounds__(96) fix5(const int4* __restrict__ jobs, In5 s, const __nv_bfloat16* __restrict__ C0, const __nv_bfloat16* __restrict__ OC, uint4* __restrict__ O) {
  const int t = threadIdx.x & 31, ty = threadIdx.x >> 5, d = t >> 2, j = t & 3, sl = blockIdx.x >> 4, h = blockIdx.x & 15; const int4 J = jobs[sl]; uint2 r[6]; const uint2* rb = s.RB + ((size_t)sl * 2 * NC3 + h * 24 + ty * 8 + d) * 12 + j;
#pragma unroll
  for (int i = 0; i < 3; i++) r[3 + i] = rb[NC3 * 12 + i * 4];
  if (J.y == 0) {
#pragma unroll
    for (int i = 0; i < 3; i++) r[i] = rb[i * 4]; }
  else { const __nv_bfloat16* p = (J.y == 1 ? C0 + (size_t)J.z * 6144 * 3 : OC) + (ty * 2048 + h * 128 + d * 16 + 2 * j) * 3;
#pragma unroll
    for (int i = 0; i < 3; i++) r[i] = make_uint2(pack(__bfloat162float(p[i]), __bfloat162float(p[3 + i])), pack(__bfloat162float(p[24 + i]), __bfloat162float(p[27 + i]))); }
  const float4* wp = s.cw + (h * 3 + ty) * 128 + d * 16 + 2 * j; const float4 w0 = wp[0], w1 = wp[1], w2 = wp[8], w3 = wp[9]; uint4* tile = O + ((size_t)J.x * NX + h * 32 + ty * 8 + d) * 32;
#pragma unroll
  for (int i = 0; i < 3; i++) { const uint2 a = r[3 + i], b = r[2 + i], e = r[1 + i], f = r[i]; const uint32_t y0 = pack(CV(w0, lo, x), CV(w1, hi, x)), y1 = pack(CV(w2, lo, y), CV(w3, hi, y));
    if (ty < 2) { uint32_t* o = (uint32_t*)(tile + i * 4 + j); o[0] = y0; o[2] = y1; const float e4 = lo(y0) * lo(y0) + hi(y0) * hi(y0) + lo(y1) * lo(y1) + hi(y1) * hi(y1); float q = 0.f;   // the order of in5 (tile after tile, then the 4 lanes), so that a row gets the same bits wherever the block borders fall
#pragma unroll
      for (int k = 0; k < 4; k++) q += __shfl_sync(0xffffffffu, e4, (t & 16) | (k << 2) | j);
      q += shx(q, 1); q += shx(q, 2);
      if ((t & 15) == 0) s.NQ[(((size_t)J.x * 16 + h) * 4 + ty * 2 + (t >> 4)) * 16 + i] = q; }
    else {   // transposed tile: row = dim, column = token i < 3
      const uint16_t v[4] = {(uint16_t)y0, (uint16_t)(y0 >> 16), (uint16_t)y1, (uint16_t)(y1 >> 16)};
#pragma unroll
      for (int k = 0; k < 4; k++) { const int dm = 2 * j + (k & 1) + (k >> 1) * 8; ((uint16_t*)(tile + (dm & 7) * 4 + (i >> 1)))[(dm >> 3) * 2 + (i & 1)] = v[k]; } } }
}
// conv state export from the saved raw tiles: the last 3 raw tokens of every page. job = {slot of the row tile that holds token n - 3 (the next slot holds the following tile), n, head, page}
__global__ void __launch_bounds__(192) conv5(const uint32_t* __restrict__ RS, const int4* __restrict__ jobs, __nv_bfloat16* __restrict__ C, const __nv_bfloat16* C0) {
  const int T = threadIdx.x, pr = T & 63, ty = T >> 6; const int4 J = jobs[blockIdx.x]; const size_t c = (size_t)J.w * 6144 + ty * 2048 + J.z * 128 + pr * 2; const int b0 = max(J.y - 3, 0) >> 4;
#pragma unroll
  for (int i = 0; i < 3; i++) { const int tok = J.y - 3 + i; __nv_bfloat162 x; x.x = x.y = __float2bfloat16(0.f);
    if (tok >= 0) x = *(const __nv_bfloat162*)(RS + ((((size_t)J.x + (tok >> 4) - b0) * NC3 + J.z * 24 + (T >> 3)) * 32 + (tok & 7) * 4 + (pr & 3)) * 4 + ((pr >> 2) & 1) * 2 + ((tok >> 3) & 1));
    else if (C0) { x.x = C0[c * 3 + 3 + tok]; x.y = C0[(c + 1) * 3 + 3 + tok]; }
    C[c * 3 + i] = x.x; C[(c + 1) * 3 + i] = x.y; }
}

struct G5Buf { uint4 K[4][8][32], KT[8][4][32], Q[4][8][32], L[4][4][32], Am[4][4][32], R[4][32]; float2 C12[64], C45[64]; float C3[64], G[64], Be[64], RK[64], GS[4], pad[4]; };
struct Gdn5Sh { G5Buf b[2]; float LDT[4][16][16], PS[8][64], NR[64]; };   // 143 KB
static_assert(sizeof(Gdn5Sh) <= 163840);
extern __shared__ __align__(16) char gdn5_sh[];
struct G5Ctx { const uint4* X; const float* NQ; size_t rt0; int n, h, t, w, g, j; float adec, dtb; bool i8 = false; float4 qv = {0, 0, 0, 0}; };   // qv: qc of this scan lane's dims 2j, 2j+1, 2j+8, 2j+9
DI void qsts128(uint4* p, const uint4& v) { asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"((uint32_t)__cvta_generic_to_shared(p)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)); }
DI void qstt(uint4* tile, int t, const uint4& v) { qsts128(tile + t, v); }   // tiles in shared memory in fragment order, plain 128-bit loads (word-major tiles read with ldmatrix were 3 % slower)
DI uint4 qldt(const uint4* tile, int t) { return lds(tile + t); }
DI void qbar_all() { asm volatile("bar.sync 0, 384;" ::: "memory"); }     // both roles
DI void qbar_local() { asm volatile("bar.sync 1, 128;" ::: "memory"); }   // warps 8-11
DI void qbar_scan() { asm volatile("bar.sync 2, 256;" ::: "memory"); }    // warps 0-7
#ifdef GPROF
__device__ uint32_t g_prof5[12][64][16];
extern "C" void gdn_prof5(uint32_t* o) { cudaMemcpyFromSymbol(o, g_prof5, sizeof(g_prof5)); }
#define ST5(i, ch) { if (blockIdx.x == 0 && t == 0 && (ch) < 64) { uint32_t c_; asm volatile("mov.u32 %0, %%clock;" : "=r"(c_)); g_prof5[w][ch][i] = c_; } }
#else
#define ST5(i, ch)
#endif
#define Z5(a, N) { _Pragma("unroll") for (int z_ = 0; z_ < (N) * 8; z_++) a[z_ >> 3][(z_ >> 2) & 1][z_ & 3] = 0.f; }

// products of the K rows (tile RT) with K rows 0 .. RT and of the Q rows (tile 3 - RT) with K rows 0 .. 3 - RT: always 5 tiles
template <int RT, bool OUT> DI void qg5_prod(const uint4 (&ka)[8], const uint4 (&qa)[8], G5Buf& B, int t, float (&f)[5][2][4]) {
#pragma unroll
  for (int k = 0; k < 8; k++) {
#pragma unroll
    for (int q = 0; q < 4; q++) if (q <= RT || (OUT && q <= 3 - RT)) { const uint4 b = qldt(B.K[q][k], t); if (q <= RT) hm2(f[q], ka[k], b); if (OUT && q <= 3 - RT) hm2(f[RT + 1 + q], qa[k], b); } }
}
// role "local" (warps 8-11, one row tile of 16 tokens each): everything the scan of the chunk c0 .. c0 + 63 needs, into buffer B
template <bool OUT, int KIND> DI void qg5_local(const G5Ctx& c, Gdn5Sh& sh, G5Buf& B, int c0) {
  const int t = c.t, g = c.g, j = c.j, w = c.w, RT = w - 8, RQ = 3 - RT, r = t & 15, tok = RT * 16 + r, gt = c0 + tok; const size_t rt = c.rt0 + (c0 >> 4); uint4 ka[8], qa[8]; ST5(0, c0 >> 6)
  const uint4 *X = c.X + ((rt + RT) * NX + c.h * 32) * 32 + t, *Y = c.X + ((rt + RQ) * NX + c.h * 32) * 32 + t; const float* nq = c.NQ + ((rt + RT) * 16 + c.h) * 64 + r;
  const __nv_bfloat16* ab = (const __nv_bfloat16*)(c.X + ((rt + RT) * NX + 512) * 32 + (r & 7) * 4 + ((c.h & 7) >> 1)) + ((c.h >> 3) * 2 + (r >> 3)) * 2 + (c.h & 1);   // b; a is one tile further
#pragma unroll
  for (int d = 0; d < 8; d++) { ka[d] = ldg(X + (8 + d) * 32); if (OUT) qa[d] = ldg(Y + d * 32); else qa[d] = ka[d]; }
  const float b_ = __bfloat162float(ab[0]), a_ = __bfloat162float(ab[256]), nQ = nq[0] + nq[16], nK = nq[32] + nq[48]; float s = 0, be = 0;
  if (gt < c.n) { s = c.adec * log1pf(expf(a_ + c.dtb)) * LOG2E; be = rb(rcp(1.f + ex2(-LOG2E * b_))); }
  const float rk2 = rcp(nK + 1e-6f), rq = 0.08838834764831845f * rsqrtf(nQ + 1e-6f);
#pragma unroll
  for (int o = 1; o < 16; o <<= 1) { const float u = __shfl_up_sync(0xffffffffu, s, o); if (r >= o) s += u; }   // cumulative log2 decay inside the row tile
  if (t == 15) B.GS[RT] = s; if (t < 16) { B.Be[tok] = be; B.RK[tok] = rk2; }
#pragma unroll
  for (int d = 0; d < 8; d++) { qstt(B.K[RT][d], t, swapyz(ka[d])); if (OUT) qstt(B.Q[RQ][d], t, swapyz(qa[d])); qstt(B.KT[d][RT], t, transpose_tile(ka[d], t)); }
  ST5(1, c0 >> 6) qbar_local(); ST5(2, c0 >> 6)
  float Gl = 0, G0 = 0;
#pragma unroll
  for (int q = 0; q < 4; q++) { const float x = B.GS[q]; if (q < RT) G0 += x; Gl += x; }
  const float G = G0 + s, eg = ex2(G); if (t < 16) { B.G[tok] = G; B.C12[tok] = make_float2(KIND == 2 ? 0.f : sqrtf(rk2) * be, -be * rk2 * eg); B.C3[tok] = ex2(Gl - G); B.C45[tok] = make_float2(eg, rq); }
  float f[5][2][4]; Z5(f, 5)
  switch (RT) { case 0: qg5_prod<0, OUT>(ka, qa, B, t, f); break; case 1: qg5_prod<1, OUT>(ka, qa, B, t, f); break; case 2: qg5_prod<2, OUT>(ka, qa, B, t, f); break; default: qg5_prod<3, OUT>(ka, qa, B, t, f); }
  ST5(3, c0 >> 6) qbar_local(); ST5(4, c0 >> 6)   // G of all 64 tokens
#pragma unroll
  for (int n = 0; n < 5; n++) { const bool kk = n <= RT; if (!OUT && !kk) break; const int R = kk ? RT : RQ, q = kk ? n : n - RT - 1; float Gi[2], bi[2];
#pragma unroll
    for (int rr = 0; rr < 2; rr++) { const int i = R * 16 + g + 8 * rr; Gi[rr] = B.G[i]; bi[rr] = kk ? -B.Be[i] * B.RK[i] : 1.f; }
#pragma unroll
    for (int nb = 0; nb < 2; nb++) { const float2 Gj = *(const float2*)&B.G[q * 16 + nb * 8 + 2 * j];
#pragma unroll
      for (int rr = 0; rr < 2; rr++) { f[n][nb][rr * 2] *= ex2(Gi[rr] - Gj.x) * bi[rr]; f[n][nb][rr * 2 + 1] *= ex2(Gi[rr] - Gj.y) * bi[rr]; } }
    if (q == R) {
#pragma unroll
      for (int i = 0; i < 8; i++) { const int jx = (i >> 2) * 8 + 2 * j + (i & 1), ii = g + 8 * ((i >> 1) & 1); if (jx > ii - (kk ? 1 : 0)) f[n][i >> 2][i & 3] = 0.f; if (kk) sh.LDT[RT][jx][ii] = f[n][i >> 2][i & 3]; } }
    if (!(kk && q == R)) qstt((kk ? B.L : B.Am)[R][q], t, swapyz(packt(f[n]))); }
  __syncwarp(); float x[16]; const float4* LD = (const float4*)sh.LDT[RT];   // right-looking inverse of the unit lower triangular 16x16 tile, one column per lane
#pragma unroll
  for (int i = 0; i < 16; i++) x[i] = i == r ? 1.f : 0.f;
#pragma unroll
  for (int k = 0; k < 15; k++)
#pragma unroll
    for (int i4 = 0; i4 < 4; i4++) if (i4 * 4 + 3 > k) { const float4 l = LD[k * 4 + i4]; const float lv[4] = {l.x, l.y, l.z, l.w};
#pragma unroll
      for (int i = 0; i < 4; i++) if (i4 * 4 + i > k) x[i4 * 4 + i] += lv[i] * x[k]; }
  if (t < 16) { __nv_bfloat16* o = (__nv_bfloat16*)B.R[RT] + ((r & 7) >> 1) * 8 + (r >> 3) * 2 + (r & 1);   // element (row i, column r) of a B tile
#pragma unroll
    for (int i = 0; i < 16; i++) o[(i & 7) * 32 + (i >> 3) * 4] = __float2bfloat16(x[i]); }
  ST5(5, c0 >> 6)
}
// role "scan" (warps 0-7, 16 value dims each): S^T K^T and S^T Q^T, block solve (right-looking: the updates of S, of the outputs and of the later blocks hide the latency of the chain), S^T += d^T K, output
template <bool OUT, int KIND> DI void qg5_scan(const G5Ctx& c, Gdn5Sh& sh, const G5Buf& B, float (&st)[8][2][4], uint4* O, const float (&gw)[2], int c0) {
  const int t = c.t, w = c.w, g = c.g, j = c.j, h = c.h, nv = min(64, c.n - c0), T = w * 32 + t; const size_t rt = c.rt0 + (c0 >> 4); float ev[4][2][4], ov[4][2][4]; Z5(ev, 4) Z5(ov, 4) ST5(0, c0 >> 6)
  if (c0 + 128 < c.n) { const char* p = (const char*)(c.X + ((rt + 8 + (T >> 6)) * NX + h * 32) * 32) + (T & 63) * 256; pfl2(p); pfl2(p + 128); }   // act tiles of chunk c + 2: DRAM -> L2 (4 row tiles x 32 tiles x 4 lines)
  uint4 v4[4];
#pragma unroll
  for (int b = 0; b < 4; b++) { if constexpr (KIND == 2) v4[b] = make_uint4(0, 0, 0, 0); else v4[b] = ldg(c.X + ((rt + b) * NX + h * 32 + 16 + w) * 32 + t); }
#pragma unroll
  for (int k = 0; k < 8; k++) { const uint4 a = packt(st[k]);
#pragma unroll
    for (int q = 0; q < 4; q++) { hm2(ev[q], a, qldt(B.K[q][k], t)); if constexpr (OUT) hm2(ov[q], a, qldt(B.Q[q][k], t)); } }
  ST5(1, c0 >> 6)
  const float el = ex2(B.G[63]);
#pragma unroll
  for (int i = 0; i < 64; i++) st[i >> 3][(i >> 2) & 1][i & 3] *= el;
#pragma unroll
  for (int b = 0; b < 4; b++) { const uint4 v = v4[b]; const uint32_t vv[2][2] = {{v.x, v.y}, {v.z, v.w}};
#pragma unroll
    for (int nb = 0; nb < 2; nb++) { const float4 x = *(const float4*)&B.C12[b * 16 + nb * 8 + 2 * j]; const float4 y = *(const float4*)&B.C45[b * 16 + nb * 8 + 2 * j];
#pragma unroll
      for (int rr = 0; rr < 2; rr++) { float* p = &ev[b][nb][rr * 2]; p[0] = p[0] * x.y + lo(vv[nb][rr]) * x.x; p[1] = p[1] * x.w + hi(vv[nb][rr]) * x.z; if constexpr (OUT) { ov[b][nb][rr * 2] *= y.x; ov[b][nb][rr * 2 + 1] *= y.z; } } } }
  ST5(2, c0 >> 6)
#pragma unroll
  for (int b = 0; b < 4; b++) { const uint4 e = packt(ev[b]);
#pragma unroll
    for (int i = 0; i < 8; i++) ev[b][i >> 2][i & 3] = 0.f;
    hm2(ev[b], e, qldt(B.R[b], t)); const uint4 d = packt(ev[b]);
#pragma unroll
    for (int q = b + 1; q < 4; q++) hm2(ev[q], d, qldt(B.L[q][b], t));
#pragma unroll
    for (int nb = 0; nb < 2; nb++) { const float2 x = *(const float2*)&B.C3[b * 16 + nb * 8 + 2 * j]; float* p = ev[b][nb]; p[0] *= x.x; p[1] *= x.y; p[2] *= x.x; p[3] *= x.y; }
    const uint4 d2 = packt(ev[b]);
    if constexpr (OUT)
#pragma unroll
      for (int q = b; q < 4; q++) hm2(ov[q], d, qldt(B.Am[q][b], t));
#pragma unroll
    for (int k = 0; k < 8; k++) hm2(st[k], d2, qldt(B.KT[k][b], t)); }
  ST5(3, c0 >> 6)
  if constexpr (OUT && KIND > 0) {
#pragma unroll
    for (int b = 0; b < 4; b++) if (b * 16 < nv) {
#pragma unroll
      for (int nb = 0; nb < 2; nb++) { const float4 x = *(const float4*)&B.C45[b * 16 + nb * 8 + 2 * j]; float* p = ov[b][nb]; p[0] *= x.y; p[1] *= x.w; p[2] *= x.y; p[3] *= x.w; }
      const uint4 y = packt(ov[b]); stg(O + ((rt + b) * 128 + h * 8 + w) * 32 + t, KIND == 2 ? transpose_tile(y, t) : y); }
  }
  if constexpr (OUT && KIND == 0) { uint4 z[4]; float sq[16];
#pragma unroll
    for (int b = 0; b < 4; b++) z[b] = ldg(c.X + ((rt + b) * NX + h * 32 + 24 + w) * 32 + t);
#pragma unroll
    for (int b = 0; b < 4; b++)
#pragma unroll
      for (int nb = 0; nb < 2; nb++) { const float4 x = *(const float4*)&B.C45[b * 16 + nb * 8 + 2 * j]; float* p = ov[b][nb]; const uint32_t u = pack(p[0] * x.y, p[1] * x.w), v = pack(p[2] * x.y, p[3] * x.w); p[0] = lo(u); p[1] = hi(u); p[2] = lo(v); p[3] = hi(v);
        sq[b * 4 + nb * 2] = p[0] * p[0] + p[2] * p[2]; sq[b * 4 + nb * 2 + 1] = p[1] * p[1] + p[3] * p[3]; }
    redscat<16, 16, 3>(sq);
#pragma unroll
    for (int e = 0; e < 2; e++) { const int q = 2 * g + e; sh.PS[w][(q >> 2) * 16 + ((q >> 1) & 1) * 8 + 2 * j + (q & 1)] = sq[e]; }
    qbar_scan();
    if (w >= 6) { const int i = (w - 6) * 32 + t; float a = 0;
#pragma unroll
      for (int k = 0; k < 8; k++) a += sh.PS[k][i]; sh.NR[i] = rsqrtf(a * (1.f / 128) + 1e-6f); }
    qbar_scan(); ST5(4, c0 >> 6)
#pragma unroll
    for (int b = 0; b < 4; b++) if (b * 16 < nv) {
#pragma unroll
      for (int nb = 0; nb < 2; nb++) { const float2 x = *(const float2*)&sh.NR[b * 16 + nb * 8 + 2 * j]; float* p = ov[b][nb]; p[0] *= x.x * gw[0]; p[1] *= x.y * gw[0]; p[2] *= x.x * gw[1]; p[3] *= x.y * gw[1]; }
      const uint4 y = swapyz(transpose_tile(packt(ov[b]), t)), x = z[b];
#define M5(f) pack(lo(y.f) * lo(x.f), hi(y.f) * hi(x.f))
      if (c.i8) { const float4 q = c.qv; const uint2 u = {by4(cl(lo(y.x) * lo(x.x) * q.x), cl(hi(y.x) * hi(x.x) * q.y), cl(lo(y.z) * lo(x.z) * q.z), cl(hi(y.z) * hi(x.z) * q.w)), by4(cl(lo(y.y) * lo(x.y) * q.x), cl(hi(y.y) * hi(x.y) * q.y), cl(lo(y.w) * lo(x.w) * q.z), cl(hi(y.w) * hi(x.w) * q.w))};
        *((uint2*)(O + ((rt + b) * 64 + h * 4 + (w >> 1)) * 32 + t) + (w & 1)) = u; }   // int8 tile = the tiles of two neighbouring warps
      else stg(O + ((rt + b) * 128 + h * 8 + w) * 32 + t, make_uint4(M5(x), M5(y), M5(z), M5(w))); }
  }
  ST5(5, c0 >> 6)
}
template <bool OUT, int KIND> DI void qg5_piece(const G5Ctx& cx, Gdn5Sh& sh, float (&st)[8][2][4], uint4* O, const float (&gw)[2]) {
  if (cx.w >= 8) qg5_local<OUT, KIND>(cx, sh, sh.b[0], 0);
  qbar_all();
  for (int c0 = 0, cur = 0; c0 < cx.n; c0 += 64, cur ^= 1) {
    if (cx.w < 8) qg5_scan<OUT, KIND>(cx, sh, sh.b[cur], st, O, gw, c0); else if (c0 + 64 < cx.n) qg5_local<OUT, KIND>(cx, sh, sh.b[cur ^ 1], c0 + 64);
    qbar_all(); }
}
DI void qst5_load(float (&st)[8][2][4], const float* s, int w, int g, int j) {   // s [key dim][value dim]
#pragma unroll
  for (int i = 0; i < 64; i++) st[i >> 3][(i >> 2) & 1][i & 3] = s[((i >> 3) * 16 + ((i >> 2) & 1) * 8 + 2 * j + (i & 1)) * 128 + w * 16 + g + 8 * ((i >> 1) & 1)];
}
DI void qst5_store(const float (&st)[8][2][4], float* s, int w, int g, int j) {
#pragma unroll
  for (int i = 0; i < 64; i++) s[((i >> 3) * 16 + ((i >> 2) & 1) * 8 + 2 * j + (i & 1)) * 128 + w * 16 + g + 8 * ((i >> 1) & 1)] = st[i >> 3][(i >> 2) & 1][i & 3];
}
// job = {first row tile, tokens, head, page}; sg, OA, OB: second piece of a page behind the constant prompt block ; FZ: the first piece only advances the state
template <bool FZ> __global__ void __launch_bounds__(384, 1) gdn5(const uint4* __restrict__ X, const int4* __restrict__ jobs, const float* __restrict__ Ad, const float* __restrict__ gn, const float* __restrict__ NQ, uint4* __restrict__ O, float* __restrict__ S, const float* S0, const int2* sg, const uint4* __restrict__ OA, const float* __restrict__ OB, const float* qc = nullptr) {
  Gdn5Sh& sh = *(Gdn5Sh*)gdn5_sh; const int T = threadIdx.x, t = T & 31, w = T >> 5, g = t >> 2, j = t & 3; const int4 J = jobs[blockIdx.x]; const int h = J.z; G5Ctx cx = {X, NQ, (size_t)J.x, J.y, h, t, w, g, j, Ad[h], Ad[16 + h]}; if (qc && w < 8) { cx.i8 = true; const float2 *f = (const float2*)(qc + h * 128 + w * 16 + 2 * j), a = f[0], b = f[4]; cx.qv = make_float4(a.x, a.y, b.x, b.y); }
  float st[8][2][4]; Z5(st, 8) if (S0 && w < 8) qst5_load(st, S0 + ((size_t)J.w * 16 + h) * 16384, w, g, j); const float gw[2] = {gn[(w & 7) * 16 + g], gn[(w & 7) * 16 + g + 8]};
  for (int piece = 0;; piece++) {
    if (FZ && piece == 0) qg5_piece<false, 0>(cx, sh, st, O, gw); else qg5_piece<true, 0>(cx, sh, st, O, gw);
    if (piece || !sg || !sg[J.w].y) break;
    if (w < 8) { uint4 a[8];   // S^T <- S^T A^T + B^T; meanwhile the local warps prepare the second piece
#pragma unroll
      for (int k = 0; k < 8; k++) a[k] = packt(st[k]);
      qst5_load(st, OB + (size_t)h * 16384, w, g, j);
#pragma unroll
      for (int q = 0; q < 8; q++)
#pragma unroll
        for (int k = 0; k < 8; k++) hm2(st[q], a[k], ldg(OA + (size_t)((h * 8 + q) * 8 + k) * 32 + t)); }
    cx.rt0 = sg[J.w].x; cx.n = sg[J.w].y; }
  if (w < 8) qst5_store(st, S + ((size_t)J.w * 16 + h) * 16384, w, g, j);
}
// ---- Segment-parallel scan: one page has only 16 independent chains (heads) for 108 SMs. A page is cut into G segments that run at the same time; every later segment s starts from S = 0 (values) and
// from S = I with v = 0 (the 128 unit columns). The recurrence is linear in the state, so with the true state S_s in front of the segment:
//     S_(s+1) = M_s S_s + H_s          o = o_values + o_units S_s          (exact; M_s, H_s = final states of the two runs)
// Blocks: pages x 16 x (1 + 2 (G - 1)): 1 page G = 3 -> 80, 2 pages G = 2 -> 96. (cuDNN, FlashQLA and Flash-GDN2 do a summary pass first and then run the segments again; here the units also emit outputs, so one pass is enough.)
constexpr int SEGMAX = 4;
DI void qst_load(float (&st)[8][2][4], const float* s, int w, int g, int j) {
#pragma unroll
  for (int k = 0; k < 8; k++)
#pragma unroll
    for (int i = 0; i < 8; i++) st[k][i >> 2][i & 3] = s[(k * 16 + (i >> 2) * 8 + 2 * j + (i & 1)) * 128 + w * 16 + g + 8 * ((i >> 1) & 1)];
}
DI void qst_store(const float (&st)[8][2][4], float* s, int w, int g, int j) {
#pragma unroll
  for (int k = 0; k < 8; k++)
#pragma unroll
    for (int i = 0; i < 8; i++) s[(k * 16 + (i >> 2) * 8 + 2 * j + (i & 1)) * 128 + w * 16 + g + 8 * ((i >> 1) & 1)] = st[k][i >> 2][i & 3];
}
DI uint4 qresidual(const float (&c)[2][4], const uint4& a) { const float r[2][4] = {{c[0][0] - lo(a.x), c[0][1] - hi(a.x), c[0][2] - lo(a.y), c[0][3] - hi(a.y)}, {c[1][0] - lo(a.z), c[1][1] - hi(a.z), c[1][2] - lo(a.w), c[1][3] - hi(a.w)}}; return packt(r); }   // what bf16 lost
// job = {segments, head, page, 0}: true state in front of every segment (SI [page 16 + head][segment][value tile][key tile] A tiles) and behind the last one (S). State and M are split into a high and a low bf16 part
__global__ void __launch_bounds__(256, 1) gseg_chain(const int4* __restrict__ jobs, const float* __restrict__ SS, const uint4* __restrict__ MT, uint4* __restrict__ SI, float* __restrict__ S) {
  const int T = threadIdx.x, t = T & 31, w = T >> 5, g = t >> 2, j = t & 3; const int4 J = jobs[blockIdx.x]; const size_t ph = (size_t)J.z * 16 + J.y; float st[8][2][4]; qst_load(st, SS + ph * SEGMAX * 16384, w, g, j);
  for (int s = 1; s < J.x; s++) { uint4 a[8], b[8]; const size_t si = ph * SEGMAX + s; const uint4* m = MT + si * 128 * 32 + t;
#pragma unroll
    for (int k = 0; k < 8; k++) { a[k] = packt(st[k]); b[k] = qresidual(st[k], a[k]); stg(SI + (si * 64 + w * 8 + k) * 32 + t, a[k]); }
    qst_load(st, SS + si * 16384, w, g, j);
#pragma unroll
    for (int q = 0; q < 8; q++)
#pragma unroll
      for (int k = 0; k < 8; k++) { const uint4 mh = ldg(m + (q * 8 + k) * 32); hm2(st[q], a[k], mh); hm2(st[q], b[k], mh); hm2(st[q], a[k], ldg(m + (64 + q * 8 + k) * 32)); } }
  qst_store(st, S + ph * 16384, w, g, j);
}
// job = {first row tile, tokens (<= 64), head | segment << 16, page}: o = o_values + o_units S_s, then the usual end of the layer (norm over the 128 value dims, output gate)
__global__ void __launch_bounds__(256, 2) gseg_fix(const uint4* __restrict__ X, const int4* __restrict__ jobs, const uint4* __restrict__ RV, const uint4* __restrict__ RK, const uint4* __restrict__ SI, const float* __restrict__ gn, uint4* __restrict__ O) {
  __shared__ float PS[8][64], NR[64]; const int T = threadIdx.x, t = T & 31, w = T >> 5, g = t >> 2, j = t & 3; const int4 J = jobs[blockIdx.x]; const int nv = J.y, h = J.z & 255, sgm = J.z >> 16; const size_t rt = J.x;
  const float gw[2] = {gn[w * 16 + g], gn[w * 16 + g + 8]}; const uint4* si = SI + ((((size_t)J.w * 16 + h) * SEGMAX + sgm) * 64 + w * 8) * 32 + t; uint4 a[8]; float ov[4][2][4];
#pragma unroll
  for (int k = 0; k < 8; k++) a[k] = ldg(si + k * 32);
#pragma unroll
  for (int b = 0; b < 4; b++) { const uint4 v = ldg(RV + ((rt + b) * 128 + h * 8 + w) * 32 + t); ov[b][0][0] = lo(v.x); ov[b][0][1] = hi(v.x); ov[b][0][2] = lo(v.y); ov[b][0][3] = hi(v.y); ov[b][1][0] = lo(v.z); ov[b][1][1] = hi(v.z); ov[b][1][2] = lo(v.w); ov[b][1][3] = hi(v.w); }
#pragma unroll
  for (int k = 0; k < 8; k++)
#pragma unroll
    for (int b = 0; b < 4; b++) hm2(ov[b], a[k], ldg(RK + ((rt + b) * 128 + h * 8 + k) * 32 + t));
  float sq[16];
#pragma unroll
  for (int b = 0; b < 4; b++)
#pragma unroll
    for (int nb = 0; nb < 2; nb++) { float* p = ov[b][nb]; const uint32_t u = pack(p[0], p[1]), v = pack(p[2], p[3]); p[0] = lo(u); p[1] = hi(u); p[2] = lo(v); p[3] = hi(v); sq[b * 4 + nb * 2] = p[0] * p[0] + p[2] * p[2]; sq[b * 4 + nb * 2 + 1] = p[1] * p[1] + p[3] * p[3]; }
  redscat<16, 16, 3>(sq);
#pragma unroll
  for (int e = 0; e < 2; e++) { const int q = 2 * g + e; PS[w][(q >> 2) * 16 + ((q >> 1) & 1) * 8 + 2 * j + (q & 1)] = sq[e]; }
  __syncthreads();
  if (w >= 6) { const int i = (w - 6) * 32 + t; float x = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) x += PS[k][i]; NR[i] = rsqrtf(x * (1.f / 128) + 1e-6f); }
  __syncthreads();
#pragma unroll
  for (int b = 0; b < 4; b++) if (b * 16 < nv) {
#pragma unroll
    for (int nb = 0; nb < 2; nb++) { const float2 c = *(const float2*)&NR[b * 16 + nb * 8 + 2 * j]; float* p = ov[b][nb]; p[0] *= c.x * gw[0]; p[1] *= c.y * gw[0]; p[2] *= c.x * gw[1]; p[3] *= c.y * gw[1]; }
    const uint4 y = swapyz(transpose_tile(packt(ov[b]), t)), x = ldg(X + ((rt + b) * NX + h * 32 + 24 + w) * 32 + t);
    stg(O + ((rt + b) * 128 + h * 8 + w) * 32 + t, make_uint4(M5(x), M5(y), M5(z), M5(w))); }
}
// one segment of a page : job = {first row tile, tokens, head | kind << 8 | segment << 16, page}; kind 0: true start state, final outputs | 1: values from S = 0, raw outputs | 2: the 128 unit columns, raw outputs. Chain and correction: gseg_chain, gseg_fix
__global__ void __launch_bounds__(384, 1) gdn5s(const uint4* __restrict__ X, const int4* __restrict__ jobs, const float* __restrict__ Ad, const float* __restrict__ gn, const float* __restrict__ NQ, uint4* __restrict__ O, uint4* __restrict__ RV, uint4* __restrict__ RK, float* __restrict__ SS, uint4* __restrict__ MT, const float* S0) {
  Gdn5Sh& sh = *(Gdn5Sh*)gdn5_sh; const int T = threadIdx.x, t = T & 31, w = T >> 5, g = t >> 2, j = t & 3; const int4 J = jobs[blockIdx.x]; const int h = J.z & 255, kind = (J.z >> 8) & 255, sgm = J.z >> 16; G5Ctx cx = {X, NQ, (size_t)J.x, J.y, h, t, w, g, j, Ad[h], Ad[16 + h]};
  float st[8][2][4]; Z5(st, 8) const float gw[2] = {gn[(w & 7) * 16 + g], gn[(w & 7) * 16 + g + 8]}; if (kind == 0 && S0 && w < 8) qst5_load(st, S0 + ((size_t)J.w * 16 + h) * 16384, w, g, j);
  if (kind == 2)
#pragma unroll
    for (int i = 0; i < 64; i++) st[i >> 3][(i >> 2) & 1][i & 3] = (i >> 3) * 16 + ((i >> 2) & 1) * 8 + 2 * j + (i & 1) == w * 16 + g + 8 * ((i >> 1) & 1) ? 1.f : 0.f;
  if (kind == 0) qg5_piece<true, 0>(cx, sh, st, O, gw); else if (kind == 1) qg5_piece<true, 1>(cx, sh, st, RV, gw); else qg5_piece<true, 2>(cx, sh, st, RK, gw);
  if (w >= 8) return; const size_t si = ((size_t)J.w * 16 + h) * SEGMAX + sgm;
  if (kind < 2) qst5_store(st, SS + si * 16384, w, g, j);
  else { uint4* m = MT + si * 128 * 32 + t;
#pragma unroll
    for (int k = 0; k < 8; k++) { const uint4 a = packt(st[k]); stg(m + (k * 8 + w) * 32, transpose_tile(a, t)); stg(m + (64 + k * 8 + w) * 32, transpose_tile(qresidual(st[k], a), t)); } }
}
