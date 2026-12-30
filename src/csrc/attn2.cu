// attn_step v2: K and V rows of the next token are already in flight while the current one is computed (no V skipping: E07 showed it reads 98%+ anyway).
// Storage: bf16, or int8 with one f32 scale per row (KS / VS [R, KVH, L]).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
namespace {
constexpr int HD = 256, G = 4, E = 8;
typedef __nv_bfloat16 bf;
__device__ __forceinline__ float wsum(float x) { for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(~0u, x, o); return x; }
template <class T> struct St;
template <> struct St<bf> { typedef uint4 R; static __device__ __forceinline__ void un(R u, float* o) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) { o[2 * i] = __uint_as_float(w[i] << 16); o[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); } } };
template <> struct St<int8_t> { typedef uint2 R; static __device__ __forceinline__ void un(R u, float* o) {
#pragma unroll
  for (int i = 0; i < 4; i++) { o[i] = (float)(int8_t)(u.x >> (8 * i)); o[4 + i] = (float)(int8_t)(u.y >> (8 * i)); } } };
template <class T, int NW>
__global__ void part(const float* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V, const float* __restrict__ KS, const float* __restrict__ VS,
    const int* __restrict__ len, float* __restrict__ PO, float* __restrict__ PL, int L, int KVH, int NS, float scale) {
  typedef typename St<T>::R Rw; constexpr bool I8 = sizeof(T) == 1;
  __shared__ float sO[NW][G][HD]; __shared__ float sM[NW][G], sL[NW][G];
  const int u = blockIdx.x, sp = u % NS, rk = u / NS, r = rk / KVH, w = threadIdx.x >> 5, t = threadIdx.x & 31;
  const int n = len[r], per = (n + NS - 1) / NS, b = sp * per, e = min(n, b + per);
  float q[G][E], acc[G][E], M[G], S[G];
#pragma unroll
  for (int g = 0; g < G; g++) { M[g] = -1e30f; S[g] = 0;
#pragma unroll
    for (int i = 0; i < E; i++) { q[g][i] = Q[((size_t)rk * G + g) * HD + t * E + i] * scale; acc[g][i] = 0; } }
  const size_t base = (size_t)rk * L; const T *k = K + base * HD + t * E, *v = V + base * HD + t * E; const float *ks = KS + base, *vs = VS + base;
  int j = b + w; Rw kn, vn; float ksn = 1, vsn = 1;
  if (j < e) { kn = *(const Rw*)(k + (size_t)j * HD); vn = *(const Rw*)(v + (size_t)j * HD); if (I8) { ksn = ks[j]; vsn = vs[j]; } }
  while (j < e) {
    const Rw kc = kn, vc = vn; const float ksc = ksn, vsc = vsn; j += NW;
    if (j < e) { kn = *(const Rw*)(k + (size_t)j * HD); vn = *(const Rw*)(v + (size_t)j * HD); if (I8) { ksn = ks[j]; vsn = vs[j]; } }
    float x[E], s[G]; St<T>::un(kc, x);
#pragma unroll
    for (int g = 0; g < G; g++) { float a = 0;
#pragma unroll
      for (int i = 0; i < E; i++) a += q[g][i] * x[i];
      s[g] = a; }
#pragma unroll
    for (int g = 0; g < G; g++) s[g] = wsum(s[g]) * ksc;
    St<T>::un(vc, x);
#pragma unroll
    for (int g = 0; g < G; g++) {   // rescale only when the running max moves (rare after the first rows)
      if (s[g] > M[g]) { const float al = __expf(M[g] - s[g]); M[g] = s[g]; S[g] *= al;
#pragma unroll
        for (int i = 0; i < E; i++) acc[g][i] *= al; }
      const float p = __expf(s[g] - M[g]), pv = p * vsc; S[g] += p;
#pragma unroll
      for (int i = 0; i < E; i++) acc[g][i] += pv * x[i];
    }
  }
#pragma unroll
  for (int g = 0; g < G; g++) { if (!t) { sM[w][g] = M[g]; sL[w][g] = S[g]; }
#pragma unroll
    for (int i = 0; i < E; i++) sO[w][g][t * E + i] = acc[g][i]; }
  __syncthreads();
  for (int g = w; g < G; g += NW) {
    float m = -1e30f, l = 0, c[NW]; for (int i = 0; i < NW; i++) m = fmaxf(m, sM[i][g]);
    for (int i = 0; i < NW; i++) { c[i] = sL[i][g] > 0 ? __expf(sM[i][g] - m) : 0.f; l += c[i] * sL[i][g]; }
    const size_t o = ((size_t)rk * G + g) * NS + sp;
    for (int i = 0; i < E; i++) { float a = 0; for (int y = 0; y < NW; y++) a += c[y] * sO[y][g][t * E + i]; PO[o * HD + t * E + i] = l > 0 ? a / l : 0.f; }
    if (!t) PL[o] = l > 0 ? m + logf(l) : -INFINITY;
  }
}
// quantize one column: ck/cv [B*2, 256] bf16 -> row `pos` of the int8 cache
__global__ void qcol(const bf* ck, const bf* cv, const int* len, int8_t* K, int8_t* V, float* KS, float* VS, int L) {
  __shared__ float red[8]; const int u = blockIdx.x, t = threadIdx.x, pos = min(len[u / 2], L - 1); const size_t o = (size_t)u * L + pos;
  for (int z = 0; z < 2; z++) {
    const float x = __bfloat162float((z ? cv : ck)[u * 256 + t]); float m = fabsf(x); for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, i));
    if (!(t & 31)) red[t >> 5] = m; __syncthreads(); m = 0; for (int i = 0; i < 8; i++) m = fmaxf(m, red[i]); __syncthreads();
    const float s = m > 0 ? m / 127.f : 1.f; (z ? V : K)[o * 256 + t] = (int8_t)rintf(x / s); if (!t) (z ? VS : KS)[o] = s;
  }
}
typedef at::Tensor Te;
#define F(x) (x).data_ptr<float>()
template <class T> void go(Te Q, Te K, Te V, Te KS, Te VS, Te len, Te PO, Te PL, int NS, double sc, int NW) {
  auto st = at::cuda::getCurrentCUDAStream(); int R = K.size(0), H = K.size(1), L = K.size(2);
#define C(N) case N: part<T, N><<<R * H * NS, N * 32, 0, st>>>(F(Q), (const T*)K.data_ptr(), (const T*)V.data_ptr(), KS.numel() ? F(KS) : nullptr, VS.numel() ? F(VS) : nullptr, len.data_ptr<int>(), F(PO), F(PL), L, H, NS, sc); break;
  switch (NW) { C(1) C(2) C(4) default: TORCH_CHECK(false); }
}
void attn2(Te Q, Te K, Te V, Te KS, Te VS, Te len, Te PO, Te PL, int64_t NS, double sc, int64_t NW) {
  if (K.scalar_type() == at::kChar) go<int8_t>(Q, K, V, KS, VS, len, PO, PL, NS, sc, NW); else go<bf>(Q, K, V, KS, VS, len, PO, PL, NS, sc, NW); }
void qcol_(Te ck, Te cv, Te len, Te K, Te V, Te KS, Te VS) { qcol<<<K.size(0) * 2, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const bf*)ck.data_ptr(), (const bf*)cv.data_ptr(), len.data_ptr<int>(), K.data_ptr<int8_t>(), V.data_ptr<int8_t>(), F(KS), F(VS), K.size(2)); }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("attn2", &attn2); m.def("qcol", &qcol_); }
