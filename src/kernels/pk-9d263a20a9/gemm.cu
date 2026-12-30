// Register-only GEMM on fragment-native tiles (see common.h). C[M][N] = A[M][K] * W[N][K]^T
//   A  [M/16][K/16][32] uint4, A tiles.   W [N/16][K/16][32] uint4, B tiles (rows = outputs n, cols = k).   C [M/16][N/16][32] uint4, A tiles.
// Warp = MT x NT tiles of 16x16 fp32 accumulators in registers. Block = WM x WN warps that share A rows / W columns through L1 (no shared memory, no barriers).
// Operands of step k+1 are loaded while step k is multiplied (two register buffers).
#include "common.h"
// TOUCH = D: every iteration one volatile 32-bit load per lane reads one cache line of the k tiles D, D+1 ahead (the block's 8 A tiles + 8 W tiles x 2 k tiles x 4 lines = 128 lines = one
// instruction per warp), so that the wide loads hit in L1. (prefetch.global.L1 only fills L2 on this GPU.)
template <int MT, int NT, int WM, int WN, int KT, int MINB, int PF, int ORD = 0, int TOUCH = 0>
__global__ void __launch_bounds__(WM * WN * 32, MINB) gemm(const uint4* __restrict__ A, const uint4* __restrict__ W, uint4* __restrict__ C, int M, int N, int GN) {
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, wn = w % WN, wm = w / WN, bn = blockIdx.x % GN, bm = blockIdx.x / GN;
  const int m0 = (bm * WM + wm) * MT, n0 = (bn * WN + wn) * NT; if (m0 >= M || n0 >= N) return;
  const uint4 *a = A + (size_t)m0 * KT * 32 + t, *b = W + (size_t)n0 * KT * 32 + t; float c[MT][NT][2][4];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int k = 0; k < 8; k++) c[i][j][k >> 2][k & 3] = 0.f;
  uint4 x[2][MT], y[2][NT];
#define LOAD(q, o) { _Pragma("unroll") for (int i = 0; i < MT; i++) x[q][i] = ldg(a + (i * KT + (o)) * 32); _Pragma("unroll") for (int j = 0; j < NT; j++) y[q][j] = ldg(b + (j * KT + (o)) * 32); }
#define MUL(q) { if constexpr (ORD == 1) { _Pragma("unroll") for (int i = 0; i < MT; i++) _Pragma("unroll") for (int j = 0; j < NT; j++) { hmma(c[i][j][0], x[q][i], y[q][j].x, y[q][j].y); hmma(c[i][j][1], x[q][i], y[q][j].z, y[q][j].w); } } else \
    _Pragma("unroll") for (int j = 0; j < NT; j++) _Pragma("unroll") for (int i = 0; i < MT; i++) { hmma(c[i][j][0], x[q][i], y[q][j].x, y[q][j].y); hmma(c[i][j][1], x[q][i], y[q][j].z, y[q][j].w); } }
  const uint32_t* tp = nullptr;
  if constexpr (TOUCH > 0) { constexpr int HA = WM * MT, HB = WN * NT, L = (HA + HB) * 2 * 4; const int id = threadIdx.x % L, ti = id >> 2, kk = ti / (HA + HB), q = ti % (HA + HB);   // line id -> (k tile, operand tile, line)
    const uint4* z = q < HA ? A + (size_t)(bm * HA + q) * KT * 32 : W + (size_t)(bn * HB + q - HA) * KT * 32; tp = (const uint32_t*)(z + (TOUCH + kk) * 32 + (id & 3) * 8); }
  LOAD(0, 0)
  for (int k = 0; k < KT; k += 2) {
    if constexpr (TOUCH > 0) { uint32_t junk; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(junk) : "l"(tp)); tp += 256; }
    if constexpr (PF > 0) { const int l = threadIdx.x & 7, r = (threadIdx.x >> 3) & 3; /* 8 lines of each tile row: touch step k+PF.. */ asm volatile("prefetch.global.L1 [%0];" :: "l"(a - t + (r * KT + k + PF) * 32 + l * 8)); asm volatile("prefetch.global.L1 [%0];" :: "l"(b - t + (r * KT + k + PF) * 32 + l * 8)); }
    LOAD(1, 1) MUL(0) a += 64; b += 64; LOAD(0, 0) MUL(1)
  }
  uint4* o = C + ((size_t)m0 * N + n0) * 32 + t;
#pragma unroll
  for (int i = 0; i < MT; i++) if (m0 + i < M)
#pragma unroll
    for (int j = 0; j < NT; j++) if (n0 + j < N) { const float *p = c[i][j][0], *q = c[i][j][1]; stg(o + ((size_t)i * N + j) * 32, make_uint4(pack(p[0], p[1]), pack(p[2], p[3]), pack(q[0], q[1]), pack(q[2], q[3]))); }
}
template <int MT, int NT, int WM, int WN, int KT, int MINB, int PF, int ORD = 0, int TOUCH = 0> static void go(const void* A, const void* W, void* C, int M, int N, cudaStream_t st) {
  const int GM = (M + WM * MT - 1) / (WM * MT), GN = (N + WN * NT - 1) / (WN * NT); gemm<MT, NT, WM, WN, KT, MINB, PF, ORD, TOUCH><<<GM * GN, WM * WN * 32, 0, st>>>((const uint4*)A, (const uint4*)W, (uint4*)C, M, N, GN);
}
// M, N, KT in tiles of 16. A / W must have one spare tile column of readable memory at the end (look-ahead load).
extern "C" int gemm_run(int var, void* A, void* W, void* C, int M, int N, int KT, cudaStream_t st) {
#define V(K) if (KT == K) switch (var) { \
    case 0: go<4, 4, 4, 2, K, 1, 0>(A, W, C, M, N, st); break; case 1: go<3, 4, 4, 3, K, 1, 0>(A, W, C, M, N, st); break; case 2: go<4, 4, 2, 2, K, 2, 0>(A, W, C, M, N, st); break; \
    case 3: go<4, 4, 4, 2, K, 1, 4>(A, W, C, M, N, st); break; case 4: go<4, 3, 3, 4, K, 1, 0>(A, W, C, M, N, st); break; case 5: go<4, 4, 2, 4, K, 1, 0>(A, W, C, M, N, st); break; case 6: go<5, 4, 2, 2, K, 2, 0>(A, W, C, M, N, st); break; case 7: go<4, 5, 2, 2, K, 2, 0>(A, W, C, M, N, st); break; case 8: go<3, 4, 2, 2, K, 3, 0>(A, W, C, M, N, st); break; \
    case 9: go<4, 4, 2, 2, K, 2, 0, 1>(A, W, C, M, N, st); break; case 10: go<4, 3, 2, 2, K, 3, 0>(A, W, C, M, N, st); break; case 11: go<4, 4, 2, 2, K, 2, 0, 0, 4>(A, W, C, M, N, st); break; case 12: go<4, 4, 2, 2, K, 2, 0, 0, 8>(A, W, C, M, N, st); break; case 13: go<5, 4, 2, 2, K, 2, 0, 0, 4>(A, W, C, M, N, st); break; default: return -1; }
  V(128) V(64) V(224) V(48) V(192) return cudaGetLastError();
}
