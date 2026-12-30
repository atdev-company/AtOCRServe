// Issue rate of mma.sync.m16n8 per data type on this GPU: chains of dependent mma in registers, no memory traffic.
#include <cuda_runtime.h>
#include <cstdint>
typedef uint32_t u32;
template <int T> __device__ __forceinline__ void op(u32* d, const u32* a, const u32* b, const u32* c) {
#define X(s) asm(s " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]))
  if constexpr (T == 16) { float* f = (float*)d; asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(((float*)c)[0]), "f"(((float*)c)[1]), "f"(((float*)c)[2]), "f"(((float*)c)[3])); }
  else if constexpr (T == 8) X("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32");
  else if constexpr (T == 4) X("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32");
  else if constexpr (T == 1) X("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc");
  else X("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc");
}
template <int T, int CH> __global__ void rate(const u32* src, int iters, u32* out) {
  const int l = threadIdx.x & 31; u32 a[CH][4], b[2][2], c[CH][4];
#pragma unroll
  for (int k = 0; k < CH; k++)
#pragma unroll
    for (int i = 0; i < 4; i++) { a[k][i] = src[(l + 32 * (i + 4 * k)) & 1023]; c[k][i] = 0; }
#pragma unroll
  for (int k = 0; k < 2; k++) { b[k][0] = src[l + 64 * k + 512]; b[k][1] = src[l + 64 * k + 544]; }
  for (int n = 0; n < iters; n++)
#pragma unroll
    for (int k = 0; k < CH; k++) op<T>(c[k], a[k], b[k & 1], c[k]);
  u32 s = 0;
#pragma unroll
  for (int k = 0; k < CH; k++)
#pragma unroll
    for (int i = 0; i < 4; i++) s ^= c[k][i];
  if (s == 0x12345678u) out[0] = s;
}
extern "C" int hs_rate(int type, int ch, const void* src, int iters, void* out, int blocks, int nw, void* stream) {
#define G(t, c) if (type == t && ch == c) rate<t, c><<<blocks, nw * 32, 0, (cudaStream_t)stream>>>((const u32*)src, iters, (u32*)out);
  G(16, 8) G(8, 8) G(4, 8) G(1, 8) G(2, 8) G(16, 4) G(8, 4) G(4, 4) G(1, 4)
  return (int)cudaGetLastError();
}
