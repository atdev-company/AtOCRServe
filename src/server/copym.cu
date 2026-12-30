// Suffix-match copy draft, stateless and fixed-shape (fits the step's CUDA graph).
// H [B, L] int32 token history of each slot (emitted tokens; the pending token is the last one), n[B] = number of known tokens.
// For every earlier end position j: l(j) = common suffix length of H[:j] and H[:n] (cap W). Takes the longest match, ties -> latest j (shortest period).
// Out: ml[B] match length, dr[B, KD] = periodically extended continuation H[j + k % (n - j)].
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
namespace {
__global__ void copym(const int* __restrict__ H, const int* __restrict__ n, int L, int KD, int W, int* __restrict__ ml, int* __restrict__ dr) {
  __shared__ int red[8]; const int b = blockIdx.x, t = threadIdx.x, bd = blockDim.x; const int* h = H + (size_t)b * L; const int N = n[b]; int best = 0;
  if (N > 1) {
    const int l0 = h[N - 1], l1 = h[N - 2];
    for (int j = 1 + t; j < N; j += bd) {
      if (h[j - 1] != l0) continue;
      int l = 1; if (j >= 2 && h[j - 2] == l1) { l = 2; while (l < W && j - 1 - l >= 0 && h[j - 1 - l] == h[N - 1 - l]) l++; }
      const int key = l * 8192 + j; if (key > best) best = key;
    }
  }
  for (int o = 16; o; o >>= 1) { const int v = __shfl_xor_sync(~0u, best, o); if (v > best) best = v; }
  if (!(t & 31)) red[t >> 5] = best; __syncthreads();
  for (int i = 0; i < bd / 32; i++) if (red[i] > best) best = red[i];
  const int l = best >> 13, j = best & 8191; if (!t) ml[b] = l;
  for (int k = t; k < KD; k += bd) dr[(size_t)b * KD + k] = l ? h[j + k % (N - j)] : -1;
}
}
void copym_(at::Tensor H, at::Tensor n, at::Tensor ml, at::Tensor dr, int64_t W) {
  copym<<<(int)H.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(H.data_ptr<int>(), n.data_ptr<int>(), H.size(1), dr.size(1), (int)W, ml.data_ptr<int>(), dr.data_ptr<int>()); }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("copym", &copym_); }
