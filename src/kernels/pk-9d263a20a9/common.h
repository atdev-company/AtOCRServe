// Shared helpers of the hand-built prefill kernels (A100 / sm_80).
//
// "Fragment-native" tile layout used by every tensor of this prefill:
//   a matrix X[R rows][C cols] is cut in 16x16 tiles; tile (r16, c16) is 512 bytes = 32 threads x uint4, addressed [r16][c16][thread].
//   thread t = 4*g + j (g = 0..7, j = 0..3) owns   x = X[g  ][2j, 2j+1]   y = X[g+8][2j, 2j+1]   z = X[g  ][2j+8, 2j+9]   w = X[g+8][2j+8, 2j+9]
//   That is exactly the A operand of mma.sync.m16n8k16 (rows = m, cols = k), and also two B operands (rows = n: {x,z} = n 0..7, {y,w} = n 8..15, cols = k),
//   and also the packed C result of two mma (cols 0..7 and 8..15). So one LDG.128 / STG.128 per warp moves 4 full cache lines, no permutation, no shared memory.
//   "A tile" = word order x y z w as above. "B tile" (keys, values, weights: the second mma operand) = the same tile with y and z swapped, so that each B operand
//   {xy} = n 0..7, {zw} = n 8..15 is an aligned register pair (otherwise the compiler emits 2 MOVs per mma).
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#define DI __device__ __forceinline__

DI void hmma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DI void hmma(float* c, const uint4& a, uint32_t b0, uint32_t b1) { hmma(c, a.x, a.y, a.z, a.w, b0, b1); }
DI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DI uint32_t pack(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DI float lo(uint32_t x) { return __uint_as_float(x << 16); }
DI float hi(uint32_t x) { return __uint_as_float(x & 0xffff0000u); }
DI uint4 ldg(const uint4* p) { uint4 r; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
DI void stg(uint4* p, const uint4& v) { asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)); }
DI float shx(float x, int o) { return __shfl_xor_sync(0xffffffffu, x, o); }
