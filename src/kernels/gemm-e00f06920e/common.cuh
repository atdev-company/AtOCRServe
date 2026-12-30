// Shared helpers of the gemm-area kernels (sm_80): tensor-core intrinsics as inline PTX, bf16/fp16 packing.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
typedef uint16_t u16; typedef uint32_t u32;
#define DI __device__ __forceinline__
template <bool FP16> DI void mma16816(float* c, const u32* a, const u32* b) {
  if constexpr (FP16) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  else asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DI u32 s32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DI void ldm4(u32* r, u32 addr) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr)); }
DI void ldm4p(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)); }
DI void ldm2p(u32& r0, u32& r1, u32 addr) { asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr)); }
DI void cpa16(u32 sh, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sh), "l"(g)); }
DI void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> DI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
DI void cp_wait_all() { asm volatile("cp.async.wait_all;\n"); }
DI u32 pack_bf(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }   // F2FP: 4x the rate of single conversions
DI u32 pack_hf(float lo, float hi) { u16 a, b; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(a) : "f"(lo)); asm("cvt.rn.f16.f32 %0, %1;" : "=h"(b) : "f"(hi)); return (u32)a | ((u32)b << 16); }
DI float bf_lo(u32 x) { return __int_as_float(x << 16); }
DI float bf_hi(u32 x) { return __int_as_float(x & 0xffff0000u); }
