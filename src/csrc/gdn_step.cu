// One-token GDN state step. CTA = (request, head), 128 threads = value columns.
// True state = c * S + sum_{i<p} w_i * k_i d_i^T. The log (k_i, d_i, w_i) is folded into S every KLOG steps (KLOG=0: write S every step).
// Math per token (same order as the HF recurrent reference): S*=decay; delta=beta*(v-S^T k); S+=k delta^T; out=S^T q.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
namespace {
constexpr int D = 128;
__device__ __forceinline__ float ld(float x) { return x; }
__device__ __forceinline__ float ld(__half x) { return __half2float(x); }
__device__ __forceinline__ float ld(__nv_bfloat16 x) { return __bfloat162float(x); }
template <class T> __device__ __forceinline__ T st(float x);
template <> __device__ __forceinline__ float st<float>(float x) { return x; }
template <> __device__ __forceinline__ __half st<__half>(float x) { return __float2half(x); }
template <> __device__ __forceinline__ __nv_bfloat16 st<__nv_bfloat16>(float x) { return __float2bfloat16(x); }
template <class T, int KLOG>
__global__ void __launch_bounds__(128) step(T* __restrict__ S, float* LK, float* LD, float* W, float* C, const int* phase,
    const float* Q, const float* K, const float* V, const float* G, const float* B, float* O) {
  __shared__ float k[D], q[D], ak[KLOG ? KLOG : 1], aq[KLOG ? KLOG : 1], w[KLOG ? KLOG : 1], red[8];
  const int u = blockIdx.x, t = threadIdx.x;
  T* s = S + (size_t)u * D * D;
  const int p = KLOG ? *phase : 0;
  k[t] = K[u * D + t]; q[t] = Q[u * D + t];
  const float decay = expf(G[u]), c = (KLOG ? C[u] : 1.f) * decay;
  __syncthreads();
  auto wsum = [](float x) { for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(~0u, x, o); return x; };
  if (KLOG) {                                   // one warp per group of log rows: k_i.k and k_i.q
    for (int i = t >> 5; i < p; i += 4) {
      float a = 0, b = 0; const float* lk = LK + ((size_t)u * KLOG + i) * D;
      for (int j = t & 31; j < D; j += 32) { float x = lk[j]; a += x * k[j]; b += x * q[j]; }
      a = wsum(a); b = wsum(b);
      if (!(t & 31)) { float wi = W[u * KLOG + i] * decay; w[i] = wi; ak[i] = wi * a; aq[i] = wi * b; }
    }
  }
  float kq = wsum(k[t] * q[t]); if (!(t & 31)) red[t >> 5] = kq;
  __syncthreads();
  kq = red[0] + red[1] + red[2] + red[3];
  float a = 0, o = 0;
  for (int i = 0; i < D; i += 4) {
    float x0 = ld(s[i * D + t]), x1 = ld(s[(i + 1) * D + t]), x2 = ld(s[(i + 2) * D + t]), x3 = ld(s[(i + 3) * D + t]);
    a += x0 * k[i] + x1 * k[i + 1] + x2 * k[i + 2] + x3 * k[i + 3];
    o += x0 * q[i] + x1 * q[i + 1] + x2 * q[i + 2] + x3 * q[i + 3];
  }
  a *= c; o *= c;
  if (KLOG) for (int i = 0; i < p; i++) { float d = LD[((size_t)u * KLOG + i) * D + t]; a += ak[i] * d; o += aq[i] * d; }
  const float d = (V[u * D + t] - a) * B[u];
  O[u * D + t] = o + kq * d;
  if (!KLOG) {
    for (int i = 0; i < D; i++) s[i * D + t] = st<T>(ld(s[i * D + t]) * c + k[i] * d);
    return;
  }
  if (p < KLOG - 1) {
    LK[((size_t)u * KLOG + p) * D + t] = k[t]; LD[((size_t)u * KLOG + p) * D + t] = d;
    if (t < p) W[u * KLOG + t] = w[t];
    if (t == p) W[u * KLOG + p] = 1.f;
    if (t == 0) C[u] = c;
  } else {                                      // fold the log
    float dl[KLOG ? KLOG : 1];
    for (int i = 0; i < p; i++) dl[i] = LD[((size_t)u * KLOG + i) * D + t] * w[i];
    for (int r = 0; r < D; r++) {
      float x = ld(s[r * D + t]) * c + k[r] * d;
      for (int i = 0; i < p; i++) x += LK[((size_t)u * KLOG + i) * D + r] * dl[i];
      s[r * D + t] = st<T>(x);
    }
    if (t == 0) C[u] = 1.f;
  }
}
template <class T> void go(int kl, int n, cudaStream_t st, void* S, float* LK, float* LD, float* W, float* C, int* ph, const float* Q, const float* K, const float* V, const float* G, const float* B, float* O) {
#define R(X) case X: step<T, X><<<n, 128, 0, st>>>((T*)S, LK, LD, W, C, ph, Q, K, V, G, B, O); break;
  switch (kl) { R(0) R(4) R(8) R(16) R(32) default: TORCH_CHECK(false, "KLOG"); }
}
void gdn_step(at::Tensor S, at::Tensor LK, at::Tensor LD, at::Tensor W, at::Tensor C, at::Tensor ph, at::Tensor Q, at::Tensor K, at::Tensor V, at::Tensor G, at::Tensor B, at::Tensor O, int64_t kl) {
  auto st = at::cuda::getCurrentCUDAStream(); int n = G.numel();
#define F(x) x.data_ptr<float>()
#define A F(LK), F(LD), F(W), F(C), ph.data_ptr<int>(), F(Q), F(K), F(V), F(G), F(B), F(O)
  if (S.scalar_type() == at::kFloat) go<float>(kl, n, st, S.data_ptr(), A);
  else if (S.scalar_type() == at::kHalf) go<__half>(kl, n, st, S.data_ptr(), A);
  else go<__nv_bfloat16>(kl, n, st, S.data_ptr(), A);
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gdn_step", &gdn_step); }
