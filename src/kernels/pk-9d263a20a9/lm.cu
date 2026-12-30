// Stand-alone prefill of the text model (24 layers: 18 GDN + 6 full attention, hidden 1024) on fragment-native tiles. Pages are packed along the rows, each padded to 16 tokens.
// GDN layer:   in_proj GEMM [RMSNorm]  ->  gdn (conv + SiLU + norms + gates + block solve + state scan + gated norm, one block per head and page)
//              -> out_proj GEMM [+ residual, row stats]  ->  up GEMM [RMSNorm + SwiGLU]  ->  down GEMM [+ residual, row stats]
// Attention:   in_proj GEMM [RMSNorm + q/k norm + rope + layout]  ->  gqa (causal, output gate)  ->  out_proj ...
// RMSNorm(x) @ W is computed as s_r * (x @ (W * (1 + w))^T), s_r = 1/rms of the row from the partial sums left by the previous epilogue.
#include "gdn_common.h"

// EPI 0: store as is (GDN in_proj). EPI 1: SwiGLU, column tiles come as [gate gate up up] -> 2 output tiles. EPI 2: attention in_proj
template <int MT, int WM, int WN, int KT, int EPI>
DI void rms_body(const uint4* __restrict__ A, const uint4* __restrict__ W, const float2* __restrict__ st, int M, int N, uint4* __restrict__ O, uint4* __restrict__ OK, uint4* __restrict__ OG, const float4* __restrict__ rt, const float* __restrict__ nw, int MS, int mb, int bn, float* SS, float (*PS)[WN], bool zs) {
  constexpr int NT = 4; 
  const int T = threadIdx.x, t = T & 31, w = T >> 5, wn = w % WN, wm = w / WN, g = t >> 2, j = t & 3;
  const int m0 = mb + wm * MT, n0 = (bn * WN + wn) * NT, rb0 = mb * 16; const bool on = m0 < M && n0 < N;
  for (int r = T; r < WM * MT * 16; r += WM * WN * 32) if (rb0 + r < M * 16) SS[r] = rsqrtf(get_stats(st, NCW, rb0 + r).y * (1.f / 1024) + 1e-6f);
  float c[MT][NT][2][4]; if (on) core<MT, NT, KT>(A + (size_t)m0 * KT * 32 + t, W + (size_t)n0 * KT * 32 + t, c);
  __syncthreads(); if (!on && EPI != 2) return;
#pragma unroll
  for (int i = 0; i < MT; i++) { const float s0 = SS[(wm * MT + i) * 16 + g], s1 = SS[(wm * MT + i) * 16 + g + 8];
#pragma unroll
    for (int d = 0; d < NT; d++)
#pragma unroll
      for (int nb = 0; nb < 2; nb++) { float* p = c[i][d][nb]; p[0] *= s0; p[1] *= s0; p[2] *= s1; p[3] *= s1; } }
  if constexpr (EPI == 0) { if (zs && n0 < 512 && (n0 & 31) >= 24) {   // output gate of the GDN layer: activated here, where the ALUs are idle
#pragma unroll
      for (int i = 0; i < MT * NT * 8; i++) { float& v = c[i / (NT * 8)][(i >> 3) % NT][(i >> 2) & 1][i & 3]; v = silu(rb(v)); } }
#pragma unroll
    for (int i = 0; i < MT; i++) if (m0 + i < M)
#pragma unroll
      for (int d = 0; d < NT; d++) if (n0 + d < N) stg(O + ((size_t)(m0 + i) * N + n0 + d) * 32 + t, packt(c[i][d]));
  } else if constexpr (EPI == 1) {
#pragma unroll
    for (int i = 0; i < MT; i++) if (m0 + i < M)
#pragma unroll
      for (int d = 0; d < 2; d++) {
#pragma unroll
        for (int k = 0; k < 8; k++) c[i][d][k >> 2][k & 3] = silu(c[i][d][k >> 2][k & 3]) * c[i][d + 2][k >> 2][k & 3];
        stg(O + ((size_t)(m0 + i) * (N / 2) + n0 / 2 + d) * 32 + t, packt(c[i][d])); }
  } else {   // block = 16 column tiles = 256 dims: one of q head (0,2,..14), its gate (1,3,..15), k head (16, 17), v head (18, 19)
    static_assert(EPI != 2 || WN * NT == 16); const bool isq = bn < 16 && !(bn & 1), isg = bn < 16 && (bn & 1), isk = bn == 16 || bn == 17; const int h = bn < 16 ? bn >> 1 : bn & 1;
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
      for (int d = 0; d < NT; d++)
#pragma unroll
        for (int nb = 0; nb < 2; nb++) { float* p = c[i][d][nb]; const uint32_t a = pack(p[0], p[1]), b = pack(p[2], p[3]); p[0] = lo(a); p[1] = hi(a); p[2] = lo(b); p[3] = hi(b); }
    if (isq || isk) {   // RMSNorm over the 256 dims of the head: partial sums of the 4 warps meet in shared memory
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int rb = 0; rb < 2; rb++) { float a = 0;
#pragma unroll
          for (int d = 0; d < NT; d++)
#pragma unroll
            for (int nb = 0; nb < 2; nb++) a += c[i][d][nb][rb * 2] * c[i][d][nb][rb * 2] + c[i][d][nb][rb * 2 + 1] * c[i][d][nb][rb * 2 + 1];
          a += shx(a, 1); a += shx(a, 2); if (j == 0) PS[(wm * MT + i) * 16 + g + 8 * rb][wn] = a; }
    }
    __syncthreads(); if (!on) return;
    if (isq || isk) {
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int rb = 0; rb < 2; rb++) { const float* q = PS[(wm * MT + i) * 16 + g + 8 * rb]; float a = 0;
#pragma unroll
          for (int k = 0; k < WN; k++) a += q[k];
          a = rsqrtf(a * (1.f / 256) + 1e-6f);
#pragma unroll
          for (int d = 0; d < NT; d++)
#pragma unroll
            for (int nb = 0; nb < 2; nb++)
#pragma unroll
              for (int e = 0; e < 2; e++) c[i][d][nb][rb * 2 + e] *= a * nw[(isk ? 256 : 0) + (wn * NT + d) * 16 + nb * 8 + 2 * j + e]; }
      if (wn == 0) {   // partial rope: dims 0..63, pairs (x, x + 32)
#pragma unroll
        for (int i = 0; i < MT; i++) if (m0 + i < M)
#pragma unroll
          for (int d = 0; d < 2; d++) { const float4* r = rt + (size_t)((m0 + i) * 2 + d) * 128 + t;
#pragma unroll
            for (int nb = 0; nb < 2; nb++)
#pragma unroll
              for (int rb = 0; rb < 2; rb++) { const float4 cs = r[(nb * 2 + rb) * 32]; float *a = &c[i][d][nb][rb * 2], *b = &c[i][d + 2][nb][rb * 2];
                const float a0 = a[0], a1 = a[1], b0 = b[0], b1 = b[1]; a[0] = a0 * cs.x - b0 * cs.y; b[0] = b0 * cs.x + a0 * cs.y; a[1] = a1 * cs.z - b1 * cs.w; b[1] = b1 * cs.z + a1 * cs.w; } }
      }
    }
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
      for (int d = 0; d < NT; d++) { uint4 v = packt(c[i][d]); const size_t r = m0 + i; const int dd = wn * NT + d;
        if (!isq && !isg && !isk) v = transpose_tile(v, t);
        if (m0 + i < M) { if (isq) stg(O + (((size_t)(h >> 2) * MS + r) * 64 + (h & 3) * 16 + dd) * 32 + t, v); else if (isg) stg(OG + ((r * 8 + h) * 16 + dd) * 32 + t, v);
          else if (isk) stkv(OK + (((size_t)h * MS + r) * 32 + dd) * 32, t, swapyz(v)); else stkv(OK + (((size_t)h * MS + r) * 32 + 16 + dd) * 32, t, v); } }
  }
}
// rows [mo, M); MS: head stride of the q / K / V tile arrays (all rows of the forward); csel 1: only the k, v, b, a columns of the GDN in_proj (GN = 33 blocks), 2: only the K, V columns of the attention in_proj (GN = 4)
template <int MT, int WM, int WN, int KT, int EPI>
__global__ void __launch_bounds__(WM * WN * 32, 8 / (WM * WN)) g_rms(const uint4* __restrict__ A, const uint4* __restrict__ W, const float2* __restrict__ st, int M, int N, uint4* __restrict__ O, uint4* __restrict__ OK, uint4* __restrict__ OG, const float4* __restrict__ rt, const float* __restrict__ nw, int GN, int mo, int csel, int MS, bool zs = false, const int2* map = nullptr) {
  __shared__ float SS[WM * MT * 16]; __shared__ float PS[EPI == 2 ? WM * MT * 16 : 1][WN]; const int bq = blockIdx.x % GN, bn = csel == 1 ? (bq < 32 ? (bq >> 1) * 4 + 1 + (bq & 1) : 64) : csel == 2 ? bq + 16 : bq;
  int mb = mo + blockIdx.x / GN * WM * MT; if (map) { const int2 q = map[blockIdx.x / GN]; mb = q.x; M = q.y; }
  rms_body<MT, WM, WN, KT, EPI>(A, W, st, M, N, O, OK, OG, rt, nw, MS, mb, bn, SS, PS, zs);
}

// ---- Gated delta net, whole sequence of one head of one page. 8 warps, chunks of 64 tokens.
// The recurrence is independent per value dimension, so the state is kept transposed (S^T: rows = value dims, cols = key dims) in the fp32 accumulators of the warp that owns 16 value dims,
// and every product of the scan has those rows as its m index: S^T K^T, S^T Q^T, d^T L^T, d^T A^T, and S^T += d^T K. No state ever leaves the registers.
// With k, q un-normalised (as they leave the conv), r = 1/|k|, G = cumulative log decay in the chunk:
//   (I + L) d = r*beta*v - b*e^G * (K S)      L_ij = b_i e^(G_i - G_j) (k_i.k_j), j < i,  b = beta r^2       (d_i = r_i * delta_i of the sequential rule)
//   o_i = |q_i|^-1 128^-1/2 ( e^G_i q_i S + sum_{j<=i} e^(G_i - G_j) (q_i.k_j) d_j )        S <- e^G_last S + sum_j e^(G_last - G_j) k_j d_j
// (I + L) is solved by 16x16 blocks: only the 4 diagonal blocks are inverted (fp32).
#include "gdn5.h"
// ---- Text attention: 8 q heads, 2 kv heads, 256 dims, over a list of key segments. job = {first of two row tiles, first segment, segments, kv head | end tile of this piece << 8}.
// segment = {source, first tile, tokens, 0}: source 0 = rows of this forward (KV), 1 = K/V prefix of a running request (PKV), 2 = constant rows (CKV); tokens = -1: the piece the queries belong to (causal, up to their own row).
// 8 warps = 4 q heads x 2 halves of the 256 dims; a warp owns both row tiles, the two halves of a head exchange their partial scores through shared memory once per key tile (one barrier per pair).
// K and V tiles are word-major (stgw), staged through a ring of D key tiles (cp.async) and read with ldmatrix. Bit-identical to the earlier plain-load versions, 1.23 instead of 1.50 ms per page.
#define GT(x) rcp(1.f + ex2(-LOG2E * (x)))
DI void bar_pair(uint32_t id) { asm volatile("bar.sync %0, 64;" :: "r"(id) : "memory"); }   // the two warps of one q head only
extern __shared__ __align__(16) char gqa3_sh[];
DI uint4 ldsm3(uint32_t a) { uint4 r; asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a)); return r; }
template <int D>
__global__ void __launch_bounds__(256, 1) gqa3(const uint4* __restrict__ Q, const uint4* __restrict__ KV, const uint4* __restrict__ G, uint4* __restrict__ O, const int4* __restrict__ jobs, const int4* __restrict__ segs, int M, float off, int* bad, const uint4* __restrict__ PKV, int MP, const uint4* __restrict__ CKV, int MC) {
  const int T = threadIdx.x, t = T & 31, w = T >> 5, j = t & 3, g = t >> 2, qh = w >> 1, hf = w & 1; const int4 J = jobs[blockIdx.x]; const int row = J.x, u = J.w & 255, nr = min(2, (J.w >> 8) - row), send = J.y + J.z;
  auto& XS = *(float4(*)[2][8][2][2][32])(gqa3_sh + D * 16384); const uint32_t ring = (uint32_t)__cvta_generic_to_shared(gqa3_sh) + t * 16; uint4 q[2][8]; float o[2][8][2][4], sm[2][2] = {{0, 0}, {0, 0}}; const float sc = LOG2E / 16;
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int d = 0; d < 8; d++) { q[r][d] = ldg(Q + (((size_t)u * M + row + min(r, nr - 1)) * 64 + qh * 16 + hf * 8 + d) * 32 + t);
#pragma unroll
      for (int k = 0; k < 8; k++) o[r][d][k >> 2][k & 3] = 0.f; }
  int cs = J.y, cl = 0, wr = 0; const uint4* cp = nullptr;   // copy cursor: next segment, key tiles left in the current one, ring slot
  auto copy = [&]() {
    if (cl == 0 && cs < send) { const int4 sg = segs[cs++]; cl = sg.z < 0 ? row + nr - sg.y : (sg.z + 15) >> 4; cp = (sg.x == 0 ? KV + ((size_t)u * M + sg.y) * 1024 : sg.x == 1 ? PKV + ((size_t)u * MP + sg.y) * 1024 : CKV + ((size_t)u * MC + sg.y) * 1024) + w * 128 + t; }
    if (cl > 0) {
#pragma unroll
      for (int c = 0; c < 4; c++) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(ring + wr * 16384 + (w * 4 + c) * 512), "l"(cp + c * 32));
      cp += 1024; cl--; }
    asm volatile("cp.async.commit_group;" ::: "memory"); wr = wr + 1 == D ? 0 : wr + 1; };
  for (int i = 0; i < D - 1; i++) copy();
  asm volatile("cp.async.wait_group %0;" :: "n"(D - 2) : "memory"); __syncthreads();
  int rd = 0, buf = 0;
  for (int sgi = J.y; sgi < send; sgi++) { const int4 sg = segs[sgi]; const bool own = sg.z < 0; const int nk = own ? row + nr - sg.y : (sg.z + 15) >> 4;
    for (int kt = 0; kt < nk; kt++) { copy(); const uint32_t sl = ring + rd * 16384 + hf * 4096; float c[2][2][4]; uint4 a[2];
#pragma unroll
      for (int i = 0; i < 16; i++) c[i >> 3][(i >> 2) & 1][i & 3] = 0.f;
#pragma unroll
      for (int d = 0; d < 8; d++) { const uint4 b = ldsm3(sl + d * 512); hm2(c[0], q[0][d], b); hm2(c[1], q[1][d], b); }
#pragma unroll
      for (int r = 0; r < 2; r++)
#pragma unroll
        for (int nb = 0; nb < 2; nb++) XS[buf][w][r][nb][t] = make_float4(c[r][nb][0], c[r][nb][1], c[r][nb][2], c[r][nb][3]);
      bar_pair(1 + qh);
#pragma unroll
      for (int r = 0; r < 2; r++)
#pragma unroll
        for (int nb = 0; nb < 2; nb++) { const float4 x = XS[buf][w ^ 1][r][nb][t]; float* y = c[r][nb]; y[0] = ex2((y[0] + x.x) * sc + off); y[1] = ex2((y[1] + x.y) * sc + off); y[2] = ex2((y[2] + x.z) * sc + off); y[3] = ex2((y[3] + x.w) * sc + off); }
      if (kt >= nk - 2) {   // causal limit of the own rows / end of a foreign segment
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
          for (int i = 0; i < 8; i++) { const int kp = kt * 16 + (i >> 2) * 8 + 2 * j + (i & 1), lim = own ? (row + r - sg.y) * 16 + g + 8 * ((i >> 1) & 1) + 1 : sg.z; if (kp >= lim) c[r][i >> 2][i & 3] = 0.f; } }
#pragma unroll
      for (int r = 0; r < 2; r++) {
#pragma unroll
        for (int i = 0; i < 8; i++) sm[r][(i >> 1) & 1] += c[r][i >> 2][i & 3];
        a[r] = packt(c[r]); }
#pragma unroll
      for (int d = 0; d < 8; d++) { const uint4 b = ldsm3(sl + (16 + d) * 512); hm2(o[0][d], a[0], b); hm2(o[1][d], a[1], b); }
      rd = rd + 1 == D ? 0 : rd + 1; buf ^= 1; asm volatile("cp.async.wait_group %0;" :: "n"(D - 2) : "memory"); __syncthreads(); } }
#pragma unroll
  for (int r = 0; r < 2; r++) if (r < nr) {
#pragma unroll
    for (int i = 0; i < 2; i++) { float x = sm[r][i]; x += shx(x, 1); x += shx(x, 2); if (!(x < INFINITY && x > 0)) *bad = 2; sm[r][i] = 1.f / x; }
#pragma unroll
    for (int d = 0; d < 8; d++) { const size_t e = (((size_t)(row + r) * 8 + u * 4 + qh) * 16 + hf * 8 + d) * 32 + t; const uint4 z = ldg(G + e); float(*c)[4] = o[r][d]; const float s0 = sm[r][0], s1 = sm[r][1];
      stg(O + e, make_uint4(pack(c[0][0] * s0 * GT(lo(z.x)), c[0][1] * s0 * GT(hi(z.x))), pack(c[0][2] * s1 * GT(lo(z.y)), c[0][3] * s1 * GT(hi(z.y))), pack(c[1][0] * s0 * GT(lo(z.z)), c[1][1] * s0 * GT(hi(z.z))), pack(c[1][2] * s1 * GT(lo(z.w)), c[1][3] * s1 * GT(hi(z.w))))); } }
}

// ---- input embeddings: map[row] >= 0: row of the merger output tiles; -1: padding; <= -2: token id -(map + 2). Writes x tiles and the row stats. One block = one row tile
__global__ void __launch_bounds__(256) k_embed(const int* __restrict__ map, const uint32_t* __restrict__ F, const uint32_t* __restrict__ E, uint4* __restrict__ X, float2* __restrict__ st) {
  const int T = threadIdx.x, t = T & 31, w = T >> 5, g = t >> 2, j = t & 3, m = blockIdx.x, r[2] = {map[m * 16 + g], map[m * 16 + g + 8]};
#pragma unroll
  for (int q = 0; q < 2; q++) { float s[1][2][2] = {{{0, 0}, {0, 0}}}; const int cw = w * 2 + q;
#pragma unroll
    for (int d = 0; d < 4; d++) { const int ct = cw * 4 + d; uint32_t v[4];
#pragma unroll
      for (int e = 0; e < 4; e++) { const int a = r[e & 1], kb = e >> 1; uint32_t x = 0;
        if (a >= 0) x = F[((size_t)((a >> 4) * 64 + ct) * 32 + (a & 7) * 4 + j) * 4 + kb * 2 + ((a >> 3) & 1)]; else if (a < -1) x = E[(size_t)(-a - 2) * 512 + ct * 8 + kb * 4 + j];
        v[e] = x; s[0][e & 1][0] += lo(x) + hi(x); s[0][e & 1][1] += lo(x) * lo(x) + hi(x) * hi(x); }
      stg(X + ((size_t)m * 64 + ct) * 32 + t, make_uint4(v[0], v[1], v[2], v[3])); }
    put_stats<1>(st, NCW, m, 1 << 30, cw, s, t); }
}
// ---- K/V tiles -> row-major [kv head][token][256] bf16 (what the decode engine loads)
__global__ void __launch_bounds__(256) k_kv(const uint4* __restrict__ KV, uint32_t* __restrict__ K, __nv_bfloat16* __restrict__ V, int M) {
  const int T = threadIdx.x, t = T & 31, w = T >> 5, g = t >> 2, j = t & 3; const size_t b = blockIdx.x;   // b = kv head * M + row tile
#pragma unroll
  for (int q = 0; q < 2; q++) { const int d = w * 2 + q; const uint4 k = ldkv(KV + (b * 32 + d) * 32, t), v = ldkv(KV + (b * 32 + 16 + d) * 32, t);
    uint32_t* o = K + (b * 16 + g) * 128 + d * 8 + j; o[0] = k.x; o[4] = k.y; o[8 * 128] = k.z; o[8 * 128 + 4] = k.w;
    const uint32_t vv[4] = {v.x, v.y, v.z, v.w};   // B tile of V^T: rows = dims, cols = tokens
#pragma unroll
    for (int e = 0; e < 4; e++) { const int dim = d * 16 + g + 8 * (e >> 1), tok = 2 * j + 8 * (e & 1); const __nv_bfloat162 x = *(const __nv_bfloat162*)&vv[e]; V[(b * 16 + tok) * 256 + dim] = x.x; V[(b * 16 + tok + 1) * 256 + dim] = x.y; } }
}

// ---- drafter features: hidden state of selected rows, row-major: D [i][NF][1024] bf16, slot f. fn != null: apply the final RMSNorm (HF hidden_states[24] is the normed state). One block = 8 rows
__global__ void __launch_bounds__(256) k_rows(const uint32_t* __restrict__ X, const int* __restrict__ rows, int n, int f, int NF, uint32_t* __restrict__ D, const float2* __restrict__ st, const float2* __restrict__ fn) {
  const int T = threadIdx.x, i = blockIdx.x * 8 + (T >> 5), t = T & 31; if (i >= n) return; const int r = rows[i]; uint32_t* o = D + ((size_t)i * NF + f) * 512; const float s = fn ? rsqrtf(get_stats(st, NCW, r).y * (1.f / 1024) + 1e-6f) : 1.f;
  for (int q = t; q < 512; q += 32) { const int ct = q >> 3, e = q & 7; uint32_t x = X[((size_t)((r >> 4) * 64 + ct) * 32 + (r & 7) * 4 + (e & 3)) * 4 + (e >> 2) * 2 + ((r >> 3) & 1)];
    if (fn) { const float2 w = fn[q]; x = pack(lo(x) * s * w.x, hi(x) * s * w.y); } o[q] = x; }
}

// ---- argmax of every row over the full vocabulary. GEMM x @ (E * (1 + w_norm))^T without storing logits: every warp keeps the best of its 64 columns per row -> PV / PI [row][N/4], reduced by k_amax.
// Values are rounded to bf16 after the row scale and ties go to the lowest index, i.e. the same choice as torch.argmax on HF's bf16 logits.
template <int MT, int WM, int WN, int KT>
__global__ void __launch_bounds__(WM * WN * 32, 8 / (WM * WN)) g_argmax(const uint4* __restrict__ A, const uint4* __restrict__ W, const float2* __restrict__ st, int M, int N, int GN, float* __restrict__ PV, int* __restrict__ PI) {
  constexpr int NT = 4; const int T = threadIdx.x, t = T & 31, w = T >> 5, wn = w % WN, wm = w / WN, bn = blockIdx.x % GN, bm = blockIdx.x / GN, g = t >> 2, j = t & 3; const int m0 = (bm * WM + wm) * MT, n0 = (bn * WN + wn) * NT; if (m0 >= M || n0 >= N) return;
  float c[MT][NT][2][4]; core<MT, NT, KT>(A + (size_t)m0 * KT * 32 + t, W + (size_t)n0 * KT * 32 + t, c);
#pragma unroll
  for (int i = 0; i < MT; i++) if (m0 + i < M)
#pragma unroll
    for (int rb_ = 0; rb_ < 2; rb_++) { const int row = (m0 + i) * 16 + g + 8 * rb_; const float s = rsqrtf(get_stats(st, NCW, row).y * (1.f / 1024) + 1e-6f); float best = -INFINITY; int bi = 0;
#pragma unroll
      for (int d = 0; d < NT; d++)
#pragma unroll
        for (int nb = 0; nb < 2; nb++) { const uint32_t u = pack(c[i][d][nb][rb_ * 2] * s, c[i][d][nb][rb_ * 2 + 1] * s); const int k = (n0 + d) * 16 + nb * 8 + 2 * j; const float a = lo(u), b = hi(u); if (n0 + d < N) { if (a > best) { best = a; bi = k; } if (b > best) { best = b; bi = k + 1; } } }
#pragma unroll
      for (int o = 1; o < 4; o <<= 1) { const float v = shx(best, o); const int q = __shfl_xor_sync(0xffffffffu, bi, o); if (v > best || (v == best && q < bi)) { best = v; bi = q; } }
      if (j == 0) { PV[(size_t)row * ((N + 3) / 4) + n0 / 4] = best; PI[(size_t)row * ((N + 3) / 4) + n0 / 4] = bi; } }
}
__global__ void __launch_bounds__(256) k_amax(const float* __restrict__ PV, const int* __restrict__ PI, int n, int* __restrict__ out) {   // one block per row
  __shared__ float V[8]; __shared__ int I[8]; const size_t r = blockIdx.x; const int T = threadIdx.x; float v = -INFINITY; int q = 0x7fffffff;
  for (int i = T; i < n; i += 256) { const float a = PV[r * n + i]; const int b = PI[r * n + i]; if (a > v || (a == v && b < q)) { v = a; q = b; } }
  for (int o = 16; o; o >>= 1) { const float a = shx(v, o); const int b = __shfl_xor_sync(0xffffffffu, q, o); if (a > v || (a == v && b < q)) { v = a; q = b; } }
  if (!(T & 31)) { V[T >> 5] = v; I[T >> 5] = q; } __syncthreads();
  if (T == 0) { for (int i = 1; i < 8; i++) if (V[i] > v || (V[i] == v && I[i] < q)) { v = V[i]; q = I[i]; } out[r] = q; }
}

// ---- K/V prefix of a running request -> key tiles. Source element (kv head u, token k, dim d) = base[k * ST + u * SU + d]: decode engine slots ST 512, SU 256 (int8 + per-row scale, or bf16);
// this module's own output ST 256, SU rows * 256. Block (u, tile) writes the 16 K tiles and 16 transposed V tiles of 16 tokens; tokens >= n0 are zero (gqa masks them).
template <class E>
__global__ void __launch_bounds__(256) k_kvin(const E* __restrict__ K, const E* __restrict__ V, const float* __restrict__ KS, const float* __restrict__ VS, size_t ST, size_t SU, int n0, int NP, uint4* __restrict__ O, int MP, int pt0) {
  const int T = threadIdx.x, t = T & 31, w = T >> 5, g = t >> 2, j = t & 3, u = blockIdx.x / NP, kt = blockIdx.x % NP;
  auto rd = [&](const E* b, const float* sc, int k, int d) -> float { if (k >= n0) return 0.f; const E x = b[(size_t)k * ST + u * SU + d]; if constexpr (sizeof(E) == 1) return (float)x * sc[(size_t)k * 2 + u]; else return __bfloat162float(x); };
#pragma unroll
  for (int q = 0; q < 2; q++) { const int dt = w * 2 + q; uint32_t a[4], b[4];
#pragma unroll
    for (int e = 0; e < 4; e++) { const int rb_ = e >> 1, kb = e & 1, k = kt * 16 + g + 8 * rb_, d = dt * 16 + 2 * j + 8 * kb; a[e] = pack(rd(K, KS, k, d), rd(K, KS, k, d + 1));   // B tile: rows = tokens, cols = dims
      const int d2 = dt * 16 + g + 8 * rb_, k2 = kt * 16 + 2 * j + 8 * kb; b[e] = pack(rd(V, VS, k2, d2), rd(V, VS, k2 + 1, d2)); }                                                    // B tile of V^T: rows = dims, cols = tokens
    uint4* o = O + (((size_t)u * MP + pt0 + kt) * 32 + dt) * 32; stkv(o, t, make_uint4(a[0], a[1], a[2], a[3])); stkv(o + 16 * 32, t, make_uint4(b[0], b[1], b[2], b[3])); }
}

// ---- K/V tiles -> int8 rows in the layout of the decode engine's slots: K8 / V8 [token][kv head][256] int8, KS / VS [token][kv head] fp32, scale = max|x| / 127 per row (same rule as tri_attn.quant8)
__global__ void __launch_bounds__(256) k_kv8(const uint4* __restrict__ KV, int8_t* __restrict__ K8, int8_t* __restrict__ V8, float* __restrict__ KS, float* __restrict__ VS, int M) {
  __shared__ float mk[16][8], mv[16][8]; const int T = threadIdx.x, t = T & 31, w = T >> 5, g = t >> 2, j = t & 3, u = blockIdx.x / M; const size_t rt = blockIdx.x % M; uint4 k[2], v[2]; float a[2] = {0, 0}, b[4] = {0, 0, 0, 0};
#define AB(x) fmaxf(fabsf(lo(x)), fabsf(hi(x)))
#pragma unroll
  for (int q = 0; q < 2; q++) { const uint4* p = KV + (((size_t)u * M + rt) * 32 + w * 2 + q) * 32; k[q] = ldkv(p, t); v[q] = ldkv(p + 16 * 32, t);
    a[0] = fmaxf(a[0], fmaxf(AB(k[q].x), AB(k[q].y))); a[1] = fmaxf(a[1], fmaxf(AB(k[q].z), AB(k[q].w)));                                                                                   // tokens g, g + 8
    b[0] = fmaxf(b[0], fmaxf(fabsf(lo(v[q].x)), fabsf(lo(v[q].z)))); b[1] = fmaxf(b[1], fmaxf(fabsf(hi(v[q].x)), fabsf(hi(v[q].z)))); b[2] = fmaxf(b[2], fmaxf(fabsf(lo(v[q].y)), fabsf(lo(v[q].w)))); b[3] = fmaxf(b[3], fmaxf(fabsf(hi(v[q].y)), fabsf(hi(v[q].w)))); }   // tokens 2j, 2j+1, 2j+8, 2j+9
#pragma unroll
  for (int e = 0; e < 2; e++) { a[e] = fmaxf(a[e], shx(a[e], 1)); a[e] = fmaxf(a[e], shx(a[e], 2)); if (j == 0) mk[g + 8 * e][w] = a[e]; }
#pragma unroll
  for (int e = 0; e < 4; e++) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) b[e] = fmaxf(b[e], shx(b[e], o));
    if (g == 0) mv[2 * j + (e & 1) + 8 * (e >> 1)][w] = b[e]; }
  __syncthreads();
  auto mx = [](const float* p) { float m = 1e-8f; for (int i = 0; i < 8; i++) m = fmaxf(m, p[i]); return m; }; auto q8 = [](float x, float r) { return (int8_t)fminf(fmaxf(nearbyintf(x * r), -127.f), 127.f); };
#pragma unroll
  for (int e = 0; e < 2; e++) { const size_t tok = rt * 16 + g + 8 * e; const float m = mx(mk[g + 8 * e]), r = 127.f / m; if (w == 0 && j == 0) KS[tok * 2 + u] = m / 127.f;
#pragma unroll
    for (int q = 0; q < 2; q++) { const uint32_t x = e ? k[q].z : k[q].x, y = e ? k[q].w : k[q].y; int8_t* o = K8 + (tok * 2 + u) * 256 + (w * 2 + q) * 16 + 2 * j; o[0] = q8(lo(x), r); o[1] = q8(hi(x), r); o[8] = q8(lo(y), r); o[9] = q8(hi(y), r); } }
#pragma unroll
  for (int e = 0; e < 4; e++) { const int c = 2 * j + (e & 1) + 8 * (e >> 1); const size_t tok = rt * 16 + c; const float m = mx(mv[c]), r = 127.f / m; if (w == 0 && g == 0) VS[tok * 2 + u] = m / 127.f;
#pragma unroll
    for (int q = 0; q < 2; q++) { const uint32_t x = e & 2 ? v[q].y : v[q].x, y = e & 2 ? v[q].w : v[q].z; int8_t* o = V8 + (tok * 2 + u) * 256 + (w * 2 + q) * 16 + g; o[0] = q8(e & 1 ? hi(x) : lo(x), r); o[8] = q8(e & 1 ? hi(y) : lo(y), r); } }
}

constexpr int MAXP = 16;
struct PfxKV { const void *K, *V; const float *KS, *VS; };   // K/V prefix of one page in one attention layer (KS / VS null: bf16 source)
struct LmArgs {
  const int* emap; const uint4* feat; const uint32_t* emb; uint4 *x, *raw, *o, *u, *q, *kv, *g; float2* st; const float4* rope; const int4 *jg, *ja; int* bad; float* S; uint32_t* K; void *V, *C;
  const uint4 *w_in[24], *w_o[24], *w_up[24], *w_dn[24]; const float4* cw[24]; const float *ad[24], *gn[24], *nw[24]; int M, njg, nja, first, last, pages; float off; int nrows; const int* rows; uint32_t* D; int gvar;
  int slot[25];                                                                                      // slot[l] >= 0: export the input of layer l (24: normed output) as drafter feature
  const float2* fnorm; const uint4* w_head; float* PV; int *PI, *amax; int want_argmax;              // argmax of every row
  const float* S0; const void* C0; uint4* pkv; const int2* pj; int MP; int n0[MAXP], pt0[MAXP]; long long ST, SU; PfxKV pfx[MAXP][6]; int8_t *K8, *V8; float *KS, *VS; int shape, njc; const int4 *jc, *segs;   // jc: jobs of the conv state export (last piece of every page), segs: key segments
  const int2* sg; const uint4* ckv; int MC, pad_; const uint4* oa[24]; const float* ob[24]; const void* oc[24]; int fz, MA; const int4* ja2; int nja2, stag; const int4 *jsg, *jsm, *jsx; uint4 *RV, *RK, *SI, *MT; float* SS; int njs, njx, avar, nf;   // gdn5: side tables and buffers, see gdn5.h; jf: fix-up jobs, jc5: conv state export
  const int *hs, *ks, *ps; uint2* RB; uint4* RS; float* NQ; const int4 *jf, *jc5; int njc5, nbm; const int2* bmap; const int4* ja3; int nja3, pad6;   // nbm > 0: in the last layer only the block rows bmap and the attention jobs ja3 (text behind the image) are computed, all other rows just deliver K and V
     // segment-parallel GDN scan (njs = 0: off), see gdn3.h
    // fz, MA: see lm_body; ja2: attention jobs of the second pieces only.  constant prompt block: second piece per page, constant K/V tiles [6][2][MC][32 tiles], operators per GDN layer   // continuation: S0 / C0 like S / C; n0 = prefix tokens per page
};
extern "C" int lm_args_size() { return sizeof(LmArgs); }
#define ATT(n) gqa3<6><<<n, 256, 6 * 16384 + 32768, s>>>
template <int WM, int WN> static int lm_body(const LmArgs* a, void (*hook)(int), cudaStream_t s) {
  constexpr int MT = 4, NT = 4, TH = WM * WN * 32; const int M = a->M, GM = (M + WM * MT - 1) / (WM * MT); auto gn = [](int N) { return (N + WN * NT - 1) / (WN * NT); };
  static bool once = false; if (!once) { once = true; auto big = [](auto f, size_t n) { cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, n); }; big(gdn5<true>, sizeof(Gdn5Sh)); big(gdn5<false>, sizeof(Gdn5Sh)); big(gdn5s, sizeof(Gdn5Sh)); big(gqa3<6>, 6 * 16384 + 32768); }
  if (a->pages > MAXP || a->gvar != 5) return -2;
  if (a->first == 0 && (a->feat || a->S0)) k_embed<<<M, 256, 0, s>>>(a->emap, (const uint32_t*)a->feat, a->emb, a->x, a->st);
  int NF = 0; for (int l = 0; l < 25; l++) if (a->slot[l] >= 0) NF++;
  auto feat = [&](int l) { if (a->rows && a->slot[l] >= 0) k_rows<<<(a->nrows + 7) / 8, 256, 0, s>>>((const uint32_t*)a->x, a->rows, a->nrows, a->slot[l], NF, a->D, a->st, l == 24 ? a->fnorm : nullptr); };
  const int F = a->fz, MA = a->MA;   // from layer F on the first pieces (rows [0, MA)) only feed the state and the K/V rows; their hidden state stays what it is. Second pieces: rows [MA, M)
  for (int l = a->first; l < a->last; l++) {
    if (hook) hook(l);
    feat(l);
    const bool fr = l >= F && MA > 0; const int mo = fr ? MA : 0; auto GB = [&](int N, int MR = 4) { return (M - mo + WM * MR - 1) / (WM * MR) * gn(N); };   // blocks of a fused GEMM with N column tiles
    if (l % 4 != 3) { const size_t gi = l - l / 4, so = gi * a->pages * 16 * 16384, co = gi * a->pages * 6144 * 3; const float* S0 = a->S0 ? a->S0 + so : nullptr; const __nv_bfloat16* C0 = a->C0 ? (const __nv_bfloat16*)a->C0 + co : nullptr;
      const In5 in = {a->cw[l], a->hs, a->ks, a->ps, a->RB, a->RS, a->NQ}; const __nv_bfloat16* OC = (const __nv_bfloat16*)a->oc[l];
        if (fr) in5<64><<<(MA + 7) / 8 * 33, 128, 0, s>>>(a->x, a->w_in[l], a->st, MA, a->raw, in, 33, 0, 1);
        if (M > mo) in5<64><<<(M - mo + 7) / 8 * 65, 128, 0, s>>>(a->x, a->w_in[l], a->st, M, a->raw, in, 65, mo, 0);
        if (a->nf) fix5<<<a->nf * 16, 96, 0, s>>>(a->jf, in, C0, OC, a->raw);
        if (a->njs && !fr && !a->sg) { gdn5s<<<a->njs, 384, sizeof(Gdn5Sh), s>>>(a->raw, a->jsg, a->ad[l], a->gn[l], a->NQ, a->o, a->RV, a->RK, a->SS, a->MT, S0);
          gseg_chain<<<a->pages * 16, 256, 0, s>>>(a->jsm, a->SS, a->MT, a->SI, a->S + so); gseg_fix<<<a->njx, 256, 0, s>>>(a->raw, a->jsx, a->RV, a->RK, a->SI, a->gn[l], a->o); }
        else (fr ? gdn5<true> : gdn5<false>)<<<a->njg, 384, sizeof(Gdn5Sh), s>>>(a->raw, a->jg, a->ad[l], a->gn[l], a->NQ, a->o, a->S + so, S0, a->sg, a->oa[l], a->ob[l]);
        conv5<<<a->njc5, 192, 0, s>>>((const uint32_t*)a->RS, a->jc5, (__nv_bfloat16*)a->C + co, C0);
    } else { const int ai = l / 4;
      if (a->pkv) for (int p = 0; p < a->pages; p++) if (a->n0[p]) { const PfxKV& f = a->pfx[p][ai]; const int NP = (a->n0[p] + 15) / 16;
        if (f.KS) k_kvin<int8_t><<<2 * NP, 256, 0, s>>>((const int8_t*)f.K, (const int8_t*)f.V, f.KS, f.VS, a->ST, a->SU, a->n0[p], NP, a->pkv, a->MP, a->pt0[p]);
        else k_kvin<__nv_bfloat16><<<2 * NP, 256, 0, s>>>((const __nv_bfloat16*)f.K, (const __nv_bfloat16*)f.V, nullptr, nullptr, a->ST, a->SU, a->n0[p], NP, a->pkv, a->MP, a->pt0[p]); }
      if (fr) g_rms<4, 2, 4, 64, 2><<<(MA + 7) / 8 * 4, 256, 0, s>>>(a->x, a->w_in[l], a->st, MA, 320, a->q, a->kv, a->g, a->rope, a->nw[l], 4, 0, 2, M);
      if (l == 23 && a->nbm && !fr) {
        g_rms<4, 2, 4, 64, 2><<<(M + 7) / 8 * 4, 256, 0, s>>>(a->x, a->w_in[l], a->st, M, 320, a->q, a->kv, a->g, a->rope, a->nw[l], 4, 0, 2, M);
        g_rms<4, 2, 4, 64, 2><<<a->nbm * 16, 256, 0, s>>>(a->x, a->w_in[l], a->st, M, 320, a->q, a->kv, a->g, a->rope, a->nw[l], 16, 0, 0, M, false, a->bmap);
        ATT(a->nja3)(a->q, a->kv, a->g, a->o, a->ja3, a->segs, M, a->off, a->bad, a->pkv, a->MP, nullptr, a->MC); }
      else if (M > mo) { g_rms<4, 2, 4, 64, 2><<<(M - mo + 7) / 8 * 20, 256, 0, s>>>(a->x, a->w_in[l], a->st, M, 320, a->q, a->kv, a->g, a->rope, a->nw[l], 20, mo, 0, M);
        ATT(fr ? a->nja2 : a->nja)(a->q, a->kv, a->g, a->o, fr ? a->ja2 : a->ja, a->segs, M, a->off, a->bad, a->pkv, a->MP, a->ckv ? a->ckv + (size_t)ai * 2 * a->MC * 1024 : nullptr, a->MC); }
      k_kv<<<2 * M, 256, 0, s>>>(a->kv, a->K + (size_t)ai * 2 * M * 16 * 128, (__nv_bfloat16*)a->V + (size_t)ai * 2 * M * 16 * 256, M);
      if (a->K8) { const size_t r = (size_t)ai * M * 16 * 2; k_kv8<<<2 * M, 256, 0, s>>>(a->kv, a->K8 + r * 256, a->V8 + r * 256, a->KS + r, a->VS + r, M); }
    }
    if (M == mo) continue;
    if (l == 23 && a->nbm && !fr) { const int B = a->nbm;
      g_res<4, WM, WN, 128, NCW, false><<<B * gn(64), TH, 0, s>>>(a->o, a->w_o[l], nullptr, a->x, a->x, a->st, M, 64, gn(64), 0, a->bmap);
      g_rms<MT, WM, WN, 64, 1><<<B * gn(448), TH, 0, s>>>(a->x, a->w_up[l], a->st, M, 448, a->u, nullptr, nullptr, nullptr, nullptr, gn(448), 0, 0, M, false, a->bmap);
      g_res<4, WM, WN, 224, NCW, false><<<B * gn(64), TH, 0, s>>>(a->u, a->w_dn[l], nullptr, a->x, a->x, a->st, M, 64, gn(64), 0, a->bmap); continue; }
    const int mr = tall(M - mo, WM, gn(64));
    if (mr == 5) g_res<5, WM, WN, 128, NCW, false><<<GB(64, 5), TH, 0, s>>>(a->o, a->w_o[l], nullptr, a->x, a->x, a->st, M, 64, gn(64), mo);
    else g_res<4, WM, WN, 128, NCW, false><<<GB(64), TH, 0, s>>>(a->o, a->w_o[l], nullptr, a->x, a->x, a->st, M, 64, gn(64), mo);
    g_rms<MT, WM, WN, 64, 1><<<GB(448), TH, 0, s>>>(a->x, a->w_up[l], a->st, M, 448, a->u, nullptr, nullptr, nullptr, nullptr, gn(448), mo, 0, M);
    if (mr == 5) g_res<5, WM, WN, 224, NCW, false><<<GB(64, 5), TH, 0, s>>>(a->u, a->w_dn[l], nullptr, a->x, a->x, a->st, M, 64, gn(64), mo);
    else g_res<4, WM, WN, 224, NCW, false><<<GB(64), TH, 0, s>>>(a->u, a->w_dn[l], nullptr, a->x, a->x, a->st, M, 64, gn(64), mo);
  }
  if (a->last == 24) { feat(24);
    if (a->want_argmax) { constexpr int NV = 248320 / 16; g_argmax<MT, WM, WN, 64><<<GM * gn(NV), TH, 0, s>>>(a->x, a->w_head, a->st, M, NV, gn(NV), a->PV, a->PI); k_amax<<<M * 16, 256, 0, s>>>(a->PV, a->PI, NV / 4, a->amax); } }
  if (hook) hook(a->last); return cudaGetLastError();
}
extern "C" int lm_run(const LmArgs* a, void (*hook)(int), cudaStream_t s) { return lm_body<2, 2>(a, hook, s); }
