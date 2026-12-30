// The accept phase of a decode step in two kinds of kernels (docs/zero/system.md): about 145 PyTorch launches, each at the minimum run time of a kernel, become 15.
//   sio_accept   compare drafts with the target's tokens, end of sequence, length limits, pending token, token history, ring stamps: exactly the integers of HView._accept + View.step
//   sio_admit    a page group enters its slots: pending token, length, limits, history, ring stamps, active flag, one launch for the group;  sio_ctxp: sio_ctx for the last C prompt rows of every page of a group
//   sio_ctx      drafter context of one layer: k rows -> RMS norm, rotary position, ring;  v rows -> ring.  Same formula and roundings as Drafter/_ctxkv except for the order of one fp32 sum (drafts only)
// Built with nvcc without -use_fast_math and with -fmad=false: PyTorch computes a * b + c * d with separate roundings.
#include <cuda_runtime.h>
#include <cstdint>
#define DI __device__ __forceinline__
typedef long long i64; typedef uint16_t u16;
DI float b2f(u16 x) { return __uint_as_float((uint32_t)x << 16); }
DI u16 f2b(float v) { uint32_t x = __float_as_uint(v); if (v != v) return 0x7fc0; x += 0x7fff + ((x >> 16) & 1); return (u16)(x >> 16); }      // nearest even, as c10::BFloat16
struct Acc { const i64 *ids, *yt; i64 *tok, *out; int* len; bool* act; int *nout, *hist, *hn; const int* lim; int* stamp; const i64* eos; int B, T, L, RL, HC, ne, os; };      // os: row stride of out; HC: of hist
__global__ void k_accept(const Acc a) {      // one thread per slot
  const int b = blockIdx.x * blockDim.x + threadIdx.x, T = a.T; if (b >= a.B) return;
  const bool on = a.act[b]; int len = a.len[b], hn = a.hn[b]; const i64 *ids = a.ids + (i64)b * T, *y = a.yt + (i64)b * T; i64* out = a.out + (i64)b * a.os; int* hist = a.hist + (i64)b * a.HC + hn; int* st = a.stamp + (i64)b * a.RL;
  int m = 0; while (m < T - 1 && ids[m + 1] == y[m]) m++;                  // accepted drafts
  int fe = T; for (int j = 0; j <= m && fe == T; j++) for (int k = 0; k < a.ne; k++) if (y[j] == a.eos[k]) fe = j;      // first end-of-sequence among the m + 1 valid tokens (they are y[0..m])
  const int room = max(0, a.L - 1 - T - len), ne = on ? min(min(m + 1, fe + 1), room) : 0, na = on ? min(m + 1, max(ne, 1)) : 0;
  for (int j = 0; j < T; j++) { const i64 e = j == m ? y[m] : j < T - 1 ? ids[j + 1] : y[T - 1]; out[j] = e; hist[j] = (int)e; st[(len + j) % a.RL] = len + j; }
  a.nout[b] = ne; a.hn[b] = hn + ne; if (na > 0) a.tok[b] = y[na - 1]; len += na; a.len[b] = len; a.act[b] = on && fe == T && len < a.L - 1 - T && len < a.lim[b];
}
struct Adm { const i64* tok; i64 b, n, delta, img, lim, more; };      // one page: first token (on the GPU), slot, prompt length, rope delta, image rows, length limit, more than one token wanted?
struct Slots { i64* tok; int *len, *delta, *plen, *culn, *lim, *hist, *hn, *stamp; bool* act; const i64* eos; int ne, HC, RL, C; };
__global__ void k_admit(const Adm* __restrict__ J, const Slots a) {      // one block per page
  const Adm j = J[blockIdx.x]; const int b = (int)j.b, t = threadIdx.x, n = (int)j.n; int* st = a.stamp + (i64)b * a.RL;
  if (t < a.RL) { const int p = n - 1 - (((n - 1 - t) % a.RL + a.RL) % a.RL); st[t] = p >= n - a.C ? p : -1000000; }      // the latest position <= n - 1 that lives in ring row t
  if (t == 0) { const i64 k = *j.tok; bool end = !j.more; for (int e = 0; e < a.ne; e++) end |= k == a.eos[e]; a.tok[b] = k; a.len[b] = n; a.delta[b] = (int)j.delta; a.plen[b] = 0; a.culn[b] = (int)j.img; a.lim[b] = (int)j.lim; a.hist[(i64)b * a.HC] = (int)k; a.hn[b] = 1; a.act[b] = !end; }
}
struct Ctx { const u16 *k, *v; const float *w, *c, *s; const int* len; u16 *dk, *dv; int B, T, RL; const Adm* J; int C; };      // J: rows = the last C prompt rows of page r / C.  k, v [B T, 8 heads, 128]; w norm weight [128]; c, s cos / sin [position, 128]; rings [B, RL, 8, 128]
__global__ void k_ctx(const Ctx a) {      // one block per row, one warp per head, 4 values per lane; len is still the old one
  const int r = blockIdx.x, b = a.J ? (int)a.J[r / a.C].b : r / a.T, pos = a.J ? (int)a.J[r / a.C].n - a.C + r % a.C : a.len[b] + r % a.T, h = threadIdx.x >> 5, l = threadIdx.x & 31; const size_t o = ((size_t)b * a.RL + pos % a.RL) * 1024 + h * 128 + l * 4, i = (size_t)r * 1024 + h * 128 + l * 4;
  float x[4], q = 0.f; for (int j = 0; j < 4; j++) { x[j] = b2f(a.k[i + j]); q += x[j] * x[j]; }
#pragma unroll
  for (int p = 16; p; p >>= 1) q += __shfl_xor_sync(~0u, q, p);
  const float n = rsqrtf(q / 128.f + 1e-6f); const float *w = a.w + l * 4, *c = a.c + (size_t)pos * 128 + l * 4, *s = a.s + (size_t)pos * 128 + l * 4; u16 e[4];
  for (int j = 0; j < 4; j++) { x[j] = b2f(f2b(x[j] * n * w[j])); }
  for (int j = 0; j < 4; j++) { const float y = __shfl_xor_sync(~0u, x[j], 16); const float u = x[j] * c[j], t = (l < 16 ? -y : y) * s[j]; e[j] = f2b(u + t); }
  *reinterpret_cast<uint2*>(a.dk + o) = make_uint2(e[0] | (uint32_t)e[1] << 16, e[2] | (uint32_t)e[3] << 16); *reinterpret_cast<uint2*>(a.dv + o) = *reinterpret_cast<const uint2*>(a.v + i);
}
extern "C" {
int sio_accept(const Acc* a, cudaStream_t st) { k_accept<<<(a->B + 127) / 128, 128, 0, st>>>(*a); return (int)cudaGetLastError(); }
int sio_ctx(const Ctx* a, cudaStream_t st) { k_ctx<<<a->J ? a->B * a->C : a->B * a->T, 256, 0, st>>>(*a); return (int)cudaGetLastError(); }      // with J: B = pages
int sio_admit(const void* J, int nj, const Slots* a, cudaStream_t st) { k_admit<<<nj, 128, 0, st>>>((const Adm*)J, *a); return (int)cudaGetLastError(); }
int sio_sizes() { return (int)(sizeof(Acc) * 1000000 + sizeof(Ctx) * 1000 + sizeof(Slots)); }
}
