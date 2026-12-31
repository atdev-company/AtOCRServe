// int8 products on the fragment-native tiles (10x line): m16n8k32, twice the work per instruction, half as many k steps, the same bytes per step as bf16.
//   int8 A tile = 16 rows x 32 k: lane 4g + j owns  x = A[g][4j .. 4j+3]  y = A[g+8][4j ..]  z = A[g][16+4j ..]  w = A[g+8][16+4j ..];  B tile (weights): y and z swapped.
//   Order of k: an int8 tile is packed from the two bf16-type tiles of columns 32q .. 32q+31 without moving anything between lanes, so byte b of the word (half h, lane j) is column 32q + 16h + 2j + (b & 1) + 8 (b >> 1).
//   The weights are stored in the same order (perm8 in quant8.py).
#pragma once
#include "gemm_core.h"
DI void imma(int* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
template <int MT, int NT, int KT> DI void core8(const uint4* a, const uint4* b, int (&c)[MT][NT][2][4]) {   // KT = K / 32, even
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int k = 0; k < 8; k++) c[i][j][k >> 2][k & 3] = 0;
  uint4 x[2][MT], y[2][NT];
#define C8MUL(q) { _Pragma("unroll") for (int j = 0; j < NT; j++) _Pragma("unroll") for (int i = 0; i < MT; i++) { imma(c[i][j][0], x[q][i], y[q][j].x, y[q][j].y); imma(c[i][j][1], x[q][i], y[q][j].z, y[q][j].w); } }
  CLOAD(0, 0)
  for (int k = 0; k < KT; k += 2) { CLOAD(1, 1) C8MUL(0) a += 64; b += 64; CLOAD(0, 0) C8MUL(1) }
}
template <int MT, int NT, int KT, int D> DI void core8_deep(const uint4* a, const uint4* b, int (&c)[MT][NT][2][4]) {
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int k = 0; k < 8; k++) c[i][j][k >> 2][k & 3] = 0;
  uint4 x[D][MT], y[D][NT]; static_assert(KT % D == 0);
#pragma unroll
  for (int q = 0; q < D; q++) CLOAD(q, q)
  for (int k = 0; k < KT; k += D) { a += D * 32; b += D * 32;
#pragma unroll
    for (int q = 0; q < D; q++) { C8MUL(q) if (k + D < KT) CLOAD(q, q) } }
}
// the same, result as float times the scale of the output column (cs: this lane's columns 2j, 2j+1 of the first column tile, tiles 16 apart, second half 8 further)
template <int MT, int NT, int KT, int D = 0> DI void core8f(const uint4* a, const uint4* b, float (&c)[MT][NT][2][4], const float* cs) {   // D > 0: D k steps in flight (blocks with little work per step)
  int ci[MT][NT][2][4]; if constexpr (D > 0) core8_deep<MT, NT, KT, D>(a, b, ci); else core8<MT, NT, KT>(a, b, ci);
#pragma unroll
  for (int d = 0; d < NT; d++)
#pragma unroll
    for (int nb = 0; nb < 2; nb++) { const float2 s = *(const float2*)(cs + d * 16 + nb * 8);
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) c[i][d][nb][e] = (float)ci[i][d][nb][e] * (e & 1 ? s.y : s.x); }
}
// four values in [-127, 127] -> bytes. The magic number leaves the rounded integer in the low byte
DI uint32_t by4(float a, float b, float c, float d) {
  const float m = 12582912.f; const uint32_t x = __float_as_uint(a + m), y = __float_as_uint(b + m), z = __float_as_uint(c + m), w = __float_as_uint(d + m); return __byte_perm(__byte_perm(x, y, 0x0040), __byte_perm(z, w, 0x0040), 0x5410);
}
DI float cl(float x) { return fminf(fmaxf(x, -127.f), 127.f); }
// int8 tile from the epilogue values of two neighbouring bf16-type column tiles
DI uint4 pack8(const float (&a)[2][4], const float (&b)[2][4]) { return make_uint4(by4(a[0][0], a[0][1], a[1][0], a[1][1]), by4(a[0][2], a[0][3], a[1][2], a[1][3]), by4(b[0][0], b[0][1], b[1][0], b[1][1]), by4(b[0][2], b[0][3], b[1][2], b[1][3])); }
