// Helpers shared by the GDN kernels and the text attention.
#pragma once
#include "gemm_core.h"
constexpr int NCW = 16, NX = 514;   // NX: in_proj output tiles per row tile = 16 heads x (q 8 | k 8 | v 8 | z 8) + b + a
constexpr float LOG2E = 1.4426950408889634f;
DI void hm2(float (&c)[2][4], const uint4& a, const uint4& b) { hmma(c[0], a.x, a.y, a.z, a.w, b.x, b.y); hmma(c[1], a.x, a.y, a.z, a.w, b.z, b.w); }   // A tile x B tile -> C tile
DI uint4 lds(const uint4* p) { uint4 r; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((uint32_t)__cvta_generic_to_shared(p))); return r; }
DI float rb(float x) { return lo(pack(x, 0.f)); }
// sum v[i] over the lanes that differ in the BITS index bits OFF, OFF/2, ...: afterwards v[0..N/2^BITS) holds the totals of the entries this lane is responsible for (entry index = those bits, high first)
template <int N, int OFF, int BITS> DI void redscat(float* v) {
  if constexpr (BITS > 0) { constexpr int H = N / 2; const bool up = threadIdx.x & OFF;
#pragma unroll
    for (int i = 0; i < H; i++) { const float k = up ? v[i + H] : v[i], s = up ? v[i] : v[i + H]; v[i] = k + shx(s, OFF); }
    redscat<H, OFF / 2, BITS - 1>(v); }
}
// Key / value tiles of the text attention are word-major: word m of lane t at [m][t], the order that ldmatrix reads
DI uint4 ldkv(const uint4* tile, int t) { const uint32_t* p = (const uint32_t*)tile + t; return make_uint4(p[0], p[32], p[64], p[96]); }
DI void stkv(uint4* tile, int t, const uint4& v) { stgw(tile, t, v); }
struct GCtx { const uint32_t* X; const float4* cw; const __nv_bfloat16* C0; int rt0, n, h, t, w, g, j; bool mid = false; };   // C0: raw qkv of the 3 tokens before this sequence (null: start of the prompt)
struct GRaw { uint32_t r[11]; };
