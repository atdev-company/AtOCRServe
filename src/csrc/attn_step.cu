// One-query-per-request attention over a dense KV cache K,V[R][KVH][L][256] bf16, 4 query heads per KV head.
// CTA = (request, kv head, split), 4 warps; one warp = one key token, 32 threads x 8 dims. V of a token is read only if one of its
// 4 scores is within `cut` of a lower bound of the final max (cut=inf reads every V). `cnt` (optional) counts V rows read.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
namespace {
constexpr int HD = 256, G = 4, NW = 4, E = 8;
typedef __nv_bfloat16 bf;
__device__ __forceinline__ float wsum(float x) { for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(~0u, x, o); return x; }
__device__ __forceinline__ void rd(const bf* p, float* o) {
  uint4 u = *reinterpret_cast<const uint4*>(p); const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) { o[2 * i] = __uint_as_float(w[i] << 16); o[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
}
__global__ void __launch_bounds__(128) part(const float* __restrict__ Q, const bf* __restrict__ K, const bf* __restrict__ V, const int* __restrict__ len,
    float* PO, float* PL, int* cnt, int L, int KVH, int NS, float scale, float cut) {
  __shared__ float sO[NW][G][HD]; __shared__ float sM[NW][G], sL[NW][G]; __shared__ volatile float gm[G];
  const int u = blockIdx.x, sp = u % NS, rk = u / NS, kh = rk % KVH, r = rk / KVH, w = threadIdx.x >> 5, t = threadIdx.x & 31;
  const int n = len[r], per = (n + NS - 1) / NS, b = sp * per, e = min(n, b + per);
  float q[G][E], acc[G][E], M[G], S[G];
  for (int g = 0; g < G; g++) { M[g] = -INFINITY; S[g] = 0; for (int i = 0; i < E; i++) { q[g][i] = Q[((size_t)rk * G + g) * HD + t * E + i] * scale; acc[g][i] = 0; } }
  if (threadIdx.x < G) gm[threadIdx.x] = -INFINITY;
  __syncthreads();
  const bf *k = K + (size_t)rk * L * HD + t * E, *v = V + (size_t)rk * L * HD + t * E;
  int nr = 0;
  for (int j = b + w; j < e; j += NW) {
    float x[E], s[G]; rd(k + (size_t)j * HD, x);
    bool need = false;
#pragma unroll
    for (int g = 0; g < G; g++) { float a = 0; 
#pragma unroll
      for (int i = 0; i < E; i++) a += q[g][i] * x[i]; s[g] = wsum(a); }
    float lo[G];
#pragma unroll
    for (int g = 0; g < G; g++) { lo[g] = __shfl_sync(~0u, (float)gm[g], 0); need |= s[g] >= lo[g] - cut; }
    if (!need) continue;
    nr++;
    rd(v + (size_t)j * HD, x);
#pragma unroll
    for (int g = 0; g < G; g++) {
      if (s[g] > lo[g] && t == 0) gm[g] = s[g];
      float m = fmaxf(M[g], s[g]), al = M[g] == m ? 1.f : __expf(M[g] - m), p = __expf(s[g] - m); M[g] = m; S[g] = S[g] * al + p;
#pragma unroll
      for (int i = 0; i < E; i++) acc[g][i] = acc[g][i] * al + p * x[i];
    }
  }
  for (int g = 0; g < G; g++) { if (!t) { sM[w][g] = M[g]; sL[w][g] = S[g]; } for (int i = 0; i < E; i++) sO[w][g][t * E + i] = acc[g][i]; }
  if (cnt && !t) atomicAdd(cnt, nr);
  __syncthreads();
  const int g = w;   // warp g merges query head g
  float m = -INFINITY, l = 0; for (int i = 0; i < NW; i++) m = fmaxf(m, sM[i][g]);
  float c[NW]; for (int i = 0; i < NW; i++) { c[i] = sL[i][g] > 0 ? __expf(sM[i][g] - m) : 0.f; l += c[i] * sL[i][g]; }
  const size_t o = ((size_t)rk * G + g) * NS + sp;
  for (int i = 0; i < E; i++) { float a = 0; for (int j = 0; j < NW; j++) a += c[j] * sO[j][g][t * E + i]; PO[o * HD + t * E + i] = l > 0 ? a / l : 0.f; }
  if (!t) PL[o] = l > 0 ? m + logf(l) : -INFINITY;
}
__global__ void merge(const float* PO, const float* PL, float* O, int NS) {
  const size_t h = blockIdx.x; float m = -INFINITY, l = 0;
  for (int s = 0; s < NS; s++) m = fmaxf(m, PL[h * NS + s]);
  float a = 0;
  for (int s = 0; s < NS; s++) { float p = expf(PL[h * NS + s] - m); l += p; a += p * PO[(h * NS + s) * HD + threadIdx.x]; }
  O[h * HD + threadIdx.x] = a / l;
}
// Q[R, KVH*4, 256] f32, K/V [R, KVH, L, 256] bf16, len[R] = valid tokens (current one included)
void attn_step(at::Tensor Q, at::Tensor K, at::Tensor V, at::Tensor len, at::Tensor PO, at::Tensor PL, at::Tensor O, int64_t NS, double scale, double cut, c10::optional<at::Tensor> cnt) {
  auto st = at::cuda::getCurrentCUDAStream(); int R = Q.size(0), KVH = K.size(1), L = K.size(2);
  part<<<R * KVH * (int)NS, 128, 0, st>>>(Q.data_ptr<float>(), (const bf*)K.data_ptr(), (const bf*)V.data_ptr(), len.data_ptr<int>(), PO.data_ptr<float>(), PL.data_ptr<float>(),
      cnt ? cnt->data_ptr<int>() : nullptr, L, KVH, NS, scale, cut);
  if (O.numel()) merge<<<R * KVH * G, HD, 0, st>>>(PO.data_ptr<float>(), PL.data_ptr<float>(), O.data_ptr<float>(), NS);
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("attn_step", &attn_step); }
