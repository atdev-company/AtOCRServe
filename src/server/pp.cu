// GPU page preprocessing, bit-identical to torchvision's uint8 antialiased bicubic (int16 weights, uint8 intermediate) + normalisation table + patch order.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
namespace {
typedef unsigned char u8;
__device__ __forceinline__ u8 clip(int v) { return (u8)(v < 0 ? 0 : v > 255 ? 255 : v); }
// horizontal: in [H, W, 3] -> out [H, Wo, 3].  one block = 256 output pixels of a row strip (128 threads x 2 rows is not needed: work is tiny)
__global__ void hpass(const u8* in, u8* out, const int* lo, const short* w, int K, int p, int H, int W, int Wo) {
  const int y = blockIdx.y, xo = blockIdx.x * blockDim.x + threadIdx.x; if (xo >= Wo) return;
  const u8* r = in + ((size_t)y * W + lo[xo]) * 3; const short* c = w + (size_t)xo * K; int s0 = 1 << (p - 1), s1 = s0, s2 = s0;
  for (int k = 0; k < K; k++) { const int q = c[k]; if (!q) continue; s0 += q * r[3 * k]; s1 += q * r[3 * k + 1]; s2 += q * r[3 * k + 2]; }
  u8* o = out + ((size_t)y * Wo + xo) * 3; o[0] = clip(s0 >> p); o[1] = clip(s1 >> p); o[2] = clip(s2 >> p);
}
// vertical + LUT + patchify: patch n (merge order) of size 16x16x3; thread = pixel; writes [N, 3, 16, 16] bf16
__global__ void vpass(const u8* in, __nv_bfloat16* out, const int* lo, const short* w, int K, int p, int H, int Wo, int Ho, const __nv_bfloat16* lut, int vert) {
  const int n = blockIdx.x, t = threadIdx.x, gw2 = Wo / 32; const int mb = n >> 2, sub = n & 3, by = mb / gw2, bx = mb % gw2;
  const int y = by * 32 + (sub >> 1) * 16 + (t >> 4), x = bx * 32 + (sub & 1) * 16 + (t & 15); int s[3];
  if (vert) {
    const int l = lo[y]; const short* c = w + (size_t)y * K; s[0] = s[1] = s[2] = 1 << (p - 1);
    for (int k = 0; k < K; k++) { const int q = c[k]; if (!q) continue; const u8* r = in + ((size_t)(l + k) * Wo + x) * 3; s[0] += q * r[0]; s[1] += q * r[1]; s[2] += q * r[2]; }
    for (int i = 0; i < 3; i++) s[i] = clip(s[i] >> p);
  } else { const u8* r = in + ((size_t)y * Wo + x) * 3; for (int i = 0; i < 3; i++) s[i] = r[i]; }
  for (int i = 0; i < 3; i++) out[((size_t)n * 3 + i) * 256 + t] = lut[s[i]];
}
// same pass, HF layout: pixel_values [N, 3, 2, 16, 16] fp32 = (u8 - 127.5) / 127.5 from a table; mm [N, 3, 2] = min, max of the uint8 pixels of a patch
__global__ void vpass32(const u8* in, float* out, u8* mm, const int* lo, const short* w, int K, int p, int Wo, const float* lut, int vert) {
  __shared__ int red[8][6]; const int n = blockIdx.x, t = threadIdx.x, gw2 = Wo / 32, mb = n >> 2, sub = n & 3, by = mb / gw2, bx = mb % gw2;
  const int y = by * 32 + (sub >> 1) * 16 + (t >> 4), x = bx * 32 + (sub & 1) * 16 + (t & 15); int s[3];
  if (vert) {
    const int l = lo[y]; const short* c = w + (size_t)y * K; s[0] = s[1] = s[2] = 1 << (p - 1);
    for (int k = 0; k < K; k++) { const int q = c[k]; if (!q) continue; const u8* r = in + ((size_t)(l + k) * Wo + x) * 3; s[0] += q * r[0]; s[1] += q * r[1]; s[2] += q * r[2]; }
    for (int i = 0; i < 3; i++) s[i] = clip(s[i] >> p);
  } else { const u8* r = in + ((size_t)y * Wo + x) * 3; for (int i = 0; i < 3; i++) s[i] = r[i]; }
  for (int i = 0; i < 3; i++) { const float v = lut[s[i]]; const size_t o = ((size_t)n * 3 + i) * 512 + t; out[o] = v; out[o + 256] = v; }
  for (int i = 0; i < 3; i++) { int a = s[i], b = s[i]; for (int o = 16; o; o >>= 1) { a = min(a, __shfl_xor_sync(~0u, a, o)); b = max(b, __shfl_xor_sync(~0u, b, o)); } if (!(t & 31)) { red[t >> 5][2 * i] = a; red[t >> 5][2 * i + 1] = b; } }
  __syncthreads();
  if (t < 6) { int v = red[0][t]; for (int i = 1; i < 8; i++) v = (t & 1) ? max(v, red[i][t]) : min(v, red[i][t]); mm[(size_t)n * 6 + t] = (u8)v; }
}
#define ST at::cuda::getCurrentCUDAStream()
void pp_(at::Tensor img, at::Tensor tmp, at::Tensor out, at::Tensor lox, at::Tensor wx, int64_t px, at::Tensor loy, at::Tensor wy, int64_t py, at::Tensor lut, int64_t Ho, int64_t Wo) {
  const int H = img.size(0), W = img.size(1); const bool hz = W != Wo, vt = H != Ho;
  if (hz) hpass<<<dim3((Wo + 255) / 256, H), 256, 0, ST>>>(img.data_ptr<u8>(), tmp.data_ptr<u8>(), lox.data_ptr<int>(), wx.data_ptr<short>(), wx.size(1), px, H, W, Wo);
  vpass<<<(unsigned)(Ho * Wo / 256), 256, 0, ST>>>((hz ? tmp : img).data_ptr<u8>(), (__nv_bfloat16*)out.data_ptr(), loy.data_ptr<int>(), wy.data_ptr<short>(), wy.size(1), py, H, Wo, Ho, (const __nv_bfloat16*)lut.data_ptr(), vt);
}
void pp32_(at::Tensor img, at::Tensor tmp, at::Tensor out, at::Tensor mm, at::Tensor lox, at::Tensor wx, int64_t px, at::Tensor loy, at::Tensor wy, int64_t py, at::Tensor lut, int64_t Ho, int64_t Wo) {
  const int H = img.size(0), W = img.size(1); const bool hz = W != Wo, vt = H != Ho; const int64_t N = Ho * Wo / 256; TORCH_CHECK(out.scalar_type() == at::kFloat && out.numel() >= N * 1536 && mm.numel() >= N * 6 && tmp.numel() >= (int64_t)H * Wo * 3);
  if (hz) hpass<<<dim3((Wo + 255) / 256, H), 256, 0, ST>>>(img.data_ptr<u8>(), tmp.data_ptr<u8>(), lox.data_ptr<int>(), wx.data_ptr<short>(), wx.size(1), px, H, W, Wo);
  vpass32<<<(unsigned)N, 256, 0, ST>>>((hz ? tmp : img).data_ptr<u8>(), out.data_ptr<float>(), mm.data_ptr<u8>(), loy.data_ptr<int>(), wy.data_ptr<short>(), wy.size(1), py, Wo, lut.data_ptr<float>(), vt);
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("pp", &pp_); m.def("pp32", &pp32_); }
