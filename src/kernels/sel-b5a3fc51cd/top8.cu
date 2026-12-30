// Eight best draft tokens per row from the winner table of the screened head (src/zb/head/hscan.cu, scan2: best token of each of slices * 8 disjoint vocabulary subsets, ordered by a calibrated score).
// One warp per row: the NC best scores of the row -> exact logits (full bf16 vectors, fp32 sum) -> the 8 best sorted, ids and logit - Z, Z = logsumexp of the NC.
// The scores are coarse (int4 / sign codes): with NC = 12 the 4th best token is found in 71 % of the rows, so NC is a parameter (bench/zb_drafting_top8gpu.py).  Layout of OUT and the token position code: see hscan.cu, pick().
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
namespace {
typedef uint32_t u32; typedef uint16_t u16; constexpr int KO = 8;
#define DI __device__ __forceinline__
DI float bf(u32 hi16) { return __uint_as_float(hi16); }
struct Row { uint4 v[4]; };
DI Row ldrow(const u16* p, int l) { Row r;
#pragma unroll
  for (int j = 0; j < 4; j++) r.v[j] = *reinterpret_cast<const uint4*>(p + j * 256 + l * 8);
  return r; }
DI float dotl(const Row& a, const Row& b) { float s = 0;                                       // this lane's 32 products
#pragma unroll
  for (int j = 0; j < 4; j++) { const u32 x[4] = {a.v[j].x, a.v[j].y, a.v[j].z, a.v[j].w}, y[4] = {b.v[j].x, b.v[j].y, b.v[j].z, b.v[j].w};
#pragma unroll
    for (int i = 0; i < 4; i++) { s = __fmaf_rn(bf(x[i] << 16), bf(y[i] << 16), s); s = __fmaf_rn(bf(x[i] & 0xffff0000u), bf(y[i] & 0xffff0000u), s); } }
  return s; }
template <int NK, int NC> __global__ void top8(const int* __restrict__ OUT, int S, int tiles, int M, const int* __restrict__ perm, const u16* __restrict__ H, const u16* __restrict__ W, int* __restrict__ I, float* __restrict__ L, float* __restrict__ Z) {
  const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), l = threadIdx.x & 31, n = S * 2; if (r >= M) return; int k[NK * 4], id[NC]; float s[NC]; const uint4* o = reinterpret_cast<const uint4*>(OUT + (size_t)r * S * 8);
#pragma unroll
  for (int i = 0; i < NK; i++) { const int j = i * 32 + l; if (j < n) { const uint4 v = o[j]; k[i * 4] = v.x; k[i * 4 + 1] = v.y; k[i * 4 + 2] = v.z; k[i * 4 + 3] = v.w; } else k[i * 4] = k[i * 4 + 1] = k[i * 4 + 2] = k[i * 4 + 3] = INT32_MIN; }
  const Row h = ldrow(H + (size_t)r * 1024, l);
  for (int c = 0; c < NC; c++) { int mx = k[0], mi = 0;
#pragma unroll
    for (int i = 1; i < NK * 4; i++) if (k[i] > mx) { mx = k[i]; mi = i; }
    int gm = mx;
#pragma unroll
    for (int q = 16; q; q >>= 1) gm = max(gm, __shfl_xor_sync(~0u, gm, q));
    const int src = __ffs(__ballot_sync(~0u, mx == gm)) - 1; int t = 0; if (l == src) { const int j = ((mi >> 2) * 32 + l) * 4 + (mi & 3); t = perm[((int)((long long)tiles * (j >> 3) / S) * 4 + (mx & 1023)) * 8 + (j & 7)]; k[mi] = INT32_MIN; } id[c] = __shfl_sync(~0u, t, src); }
  for (int c = 0; c < NC; c += 4) { const Row a = ldrow(W + (size_t)id[c] * 1024, l), b = ldrow(W + (size_t)id[c + 1] * 1024, l), d = ldrow(W + (size_t)id[c + 2] * 1024, l), e = ldrow(W + (size_t)id[c + 3] * 1024, l); s[c] = dotl(h, a); s[c + 1] = dotl(h, b); s[c + 2] = dotl(h, d); s[c + 3] = dotl(h, e); }
#pragma unroll
  for (int c = 0; c < NC; c++)
#pragma unroll
    for (int q = 16; q; q >>= 1) s[c] += __shfl_xor_sync(~0u, s[c], q);
  float m = s[0], z = 0; for (int c = 0; c < NC; c++) m = fmaxf(m, s[c]); for (int c = 0; c < NC; c++) z += __expf(s[c] - m); if (!l) Z[r] = m + logf(z);
  for (int q = l; q < NC; q += 32) { int rk = 0; for (int c = 0; c < NC; c++) rk += s[c] > s[q] || (s[c] == s[q] && id[c] < id[q]); if (rk < KO) { I[r * KO + rk] = id[q]; L[r * KO + rk] = s[q] - m - logf(z); } }
}
}
typedef at::Tensor Te;
#define D(x, T) ((T*)(x).data_ptr())
void top8_(Te OUT, int tiles, Te perm, Te H, Te W, Te I, Te L, Te Z, int nc) { const int M = OUT.size(0), S = OUT.size(1); TORCH_CHECK(I.numel() == M * KO && L.numel() == M * KO && Z.numel() == M && H.size(0) == M && H.is_contiguous());
#define P1(k, n) if (nc == n) { top8<k, n><<<(M + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(D(OUT, int), S, tiles, M, D(perm, int), D(H, u16), D(W, u16), D(I, int), D(L, float), D(Z, float)); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
  if (S <= 112) { P1(7, 12) P1(7, 16) P1(7, 24) P1(7, 32) P1(7, 48) P1(7, 64) } else if (S <= 224) { P1(14, 24) P1(14, 32) P1(14, 48) } TORCH_CHECK(false, "slices / candidates"); }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("top8", &top8_, py::arg("OUT"), py::arg("tiles"), py::arg("perm"), py::arg("H"), py::arg("W"), py::arg("I"), py::arg("L"), py::arg("Z"), py::arg("nc") = 24); }
