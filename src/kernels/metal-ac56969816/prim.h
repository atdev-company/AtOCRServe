// Primitives of draft.cu and stream.cu, for the GPU and (-DHOST) for the fiber emulation of the GDN area (src/zb/gdn-decode/cuda_host_shim.h), which runs the same kernel source on the CPU.
#pragma once
#ifndef HOST
#include <cuda_runtime.h>
#include <cstdint>
#define DI __device__ __forceinline__
typedef uint16_t u16; typedef uint32_t u32; typedef u32 adr;
#define DYN_SHARED(n) extern __shared__ __align__(16) char n[]
#define LAUNCH(k, bl, nth, sm, st, ...) { if ((sm) > 49152) cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 163840); k<<<bl, nth, sm, st>>>(__VA_ARGS__); }      // more than 48 KB of shared memory needs the opt-in
#define LAST_ERROR (int)cudaGetLastError()
DI float bl(u32 x) { return __uint_as_float(x << 16); }
DI float bh(u32 x) { return __uint_as_float(x & 0xffff0000u); }
DI u32 pack(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DI float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DI adr sh(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DI void hmma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) { asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
DI void ld4(u32& r0, u32& r1, u32& r2, u32& r3, adr a) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a)); }
DI void ld4t(u32& r0, u32& r1, u32& r2, u32& r3, adr a) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a)); }
DI void ld2(u32& r0, u32& r1, adr a) { asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a)); }
DI uint4 ldg(const uint4* p) { uint4 r; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
DI uint4 ldgv(const uint4* p) { uint4 r; asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }      // never from L1: other SMs wrote it
DI void stg(uint4* p, const uint4& v) { asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)); }
DI void cpa(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sh(d)), "l"(s)); }
DI void cpa_commit() { asm volatile("cp.async.commit_group;"); }
DI void cpa_wait() { asm volatile("cp.async.wait_all;"); }
DI int from_lane0(int v) { return __shfl_sync(~0u, v, 0); }
#else
#include "../gdn-decode/cuda_host_shim.h"
#define DI inline
typedef uint16_t u16; typedef uint32_t u32; typedef uintptr_t adr;
#define DYN_SHARED(n) static __align__(1024) char n[196608]
namespace emu { inline Dim blockDim; }
using emu::blockDim;
#define LAUNCH(k, bl, nth, sm, st, ...) { emu::blockDim.x = (nth); emu::run(bl, [&] { k(__VA_ARGS__); }, nth); }
#define LAST_ERROR 0
inline float __uint_as_float(u32 x) { float r; memcpy(&r, &x, 4); return r; }
inline float bl(u32 x) { return __uint_as_float(x << 16); }
inline float bh(u32 x) { return __uint_as_float(x & 0xffff0000u); }
inline u32 pack(float lo, float hi) { return __float2bfloat16(lo).x | (u32)__float2bfloat16(hi).x << 16; }
inline float ex2(float x) { return exp2f(x); }
inline float rcp(float x) { return 1.f / x; }
inline adr sh(const void* p) { return (adr)p; }
inline void hmma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) { float4 f = make_float4(c[0], c[1], c[2], c[3]); emu::mma_bf(f, a0, a1, a2, a3, b0, b1); c[0] = f.x; c[1] = f.y; c[2] = f.z; c[3] = f.w; }
namespace emu { template <bool T, int N> inline void ldm_fn(Warp& w) { u16 m[4][8][8]; for (int q = 0; q < N; q++) for (int r = 0; r < 8; r++) memcpy(m[q][r], *(void**)w.in[q * 8 + r], 16);
  for (int l = 0; l < 32; l++) for (int q = 0; q < N; q++) { const int g = l >> 2, j = 2 * (l & 3); ((u32*)w.out[l])[q] = T ? m[q][j][g] | (u32)m[q][j + 1][g] << 16 : m[q][g][j] | (u32)m[q][g][j + 1] << 16; } }
struct Src { int v, s; }; }
inline void ld4(u32& r0, u32& r1, u32& r2, u32& r3, adr a) { u32 r[4]; emu::collect(10, &a, 8, r, 16, emu::ldm_fn<false, 4>); r0 = r[0]; r1 = r[1]; r2 = r[2]; r3 = r[3]; }
inline void ld4t(u32& r0, u32& r1, u32& r2, u32& r3, adr a) { u32 r[4]; emu::collect(11, &a, 8, r, 16, emu::ldm_fn<true, 4>); r0 = r[0]; r1 = r[1]; r2 = r[2]; r3 = r[3]; }
inline void ld2(u32& r0, u32& r1, adr a) { u32 r[2]; emu::collect(12, &a, 8, r, 8, emu::ldm_fn<false, 2>); r0 = r[0]; r1 = r[1]; }
inline uint4 ldg(const uint4* p) { return *p; }
inline uint4 ldgv(const uint4* p) { return *p; }
inline void stg(uint4* p, const uint4& v) { *p = v; }
inline void cpa(void* d, const void* s) { emu::cp16(d, s); }
inline void cpa_commit() { emu::cpg[threadIdx.x]++; }
inline void cpa_wait() { emu::cp_wait(0); }
inline int from_lane0(int v) { int r; emu::collect(13, &v, 4, &r, 4, [](emu::Warp& w) { for (int l = 0; l < 32; l++) *(int*)w.out[l] = *(int*)w.in[0]; }); return r; }
#endif
DI float shx(float x, int o) { return __shfl_xor_sync(0xffffffffu, x, o); }
DI float wsum(float x) {
#pragma unroll
  for (int o = 16; o; o >>= 1) x += shx(x, o); return x; }
