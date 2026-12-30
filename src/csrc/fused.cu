// Fused glue for the one-token step. Every bf16 rounding point of the HF module is kept (rb()).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
namespace {
typedef __nv_bfloat16 bf;
__device__ __forceinline__ float f(bf x) { return __bfloat162float(x); }
__device__ __forceinline__ bf b(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float rb(float x) { return f(b(x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float wsum(float x) { for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(~0u, x, o); return x; }
template <int NW> __device__ __forceinline__ float bsum(float x, float* red) {   // block sum over NW warps
  x = wsum(x); if (!(threadIdx.x & 31)) red[threadIdx.x >> 5] = x; __syncthreads();
  float a = 0; for (int i = 0; i < NW; i++) a += red[i]; __syncthreads(); return a;
}
// h += o (optional); n = rms(h) * w
__global__ void __launch_bounds__(256) resnorm(bf* h, const bf* o, const float* w, bf* n) {
  __shared__ float red[8]; const size_t r = (size_t)blockIdx.x * 1024; const int t = threadIdx.x; float x[4], a = 0;
  for (int i = 0; i < 4; i++) { const size_t j = r + i * 256 + t; x[i] = f(h[j]); if (o) { x[i] = rb(x[i] + f(o[j])); h[j] = b(x[i]); } a += x[i] * x[i]; }
  a = rsqrtf(bsum<8>(a, red) / 1024 + 1e-6f);
  for (int i = 0; i < 4; i++) n[r + i * 256 + t] = b(x[i] * a * w[i * 256 + t]);
}
__global__ void swiglu(const bf* x, bf* y, int H) {
  const size_t r = blockIdx.x; for (int i = threadIdx.x; i < H; i += blockDim.x) y[r * H + i] = b(rb(silu(f(x[r * 2 * H + i]))) * f(x[(r * 2 + 1) * H + i]));
}
// x = [q,gate]x8 | k x2 | v x2. Writes rotated Q (f32) and the new K/V column.
__global__ void __launch_bounds__(256) attnpre(const bf* x, const float* qn, const float* kn, const bf* ct, const bf* stb, const int* len, const int* delta, int L, float* Q, bf* K, bf* V, int B) {
  __shared__ float red[8], y[64]; const int t = threadIdx.x; int u = blockIdx.x; const bool isq = u < B * 8; if (!isq) u -= B * 8;
  const int H = isq ? 8 : 2, r = u / H, h = u % H; const bf* p = x + (size_t)r * 5120 + (isq ? h * 512 : 4096 + h * 256);
  float a = f(p[t]); const float s = rsqrtf(bsum<8>(a * a, red) / 256 + 1e-6f); a = rb(a * s * (isq ? qn : kn)[t]);
  if (t < 64) y[t] = a; __syncthreads();
  const int pos = min(len[r], L - 1);
  if (t < 64) { const int j = (len[r] + delta[r]) * 32 + (t & 31); a = rb(rb(a * f(ct[j])) + rb((t < 32 ? -y[t + 32] : y[t - 32]) * f(stb[j]))); }
  if (isq) Q[(size_t)u * 256 + t] = a; else { const size_t o = ((size_t)u * L + pos) * 256 + t; K[o] = b(a); V[o] = p[512 + t]; }
}
__global__ void attnpost(const float* PO, const float* PL, const bf* x, bf* O, int NS) {
  const size_t u = blockIdx.x; const int t = threadIdx.x, r = u / 8, h = u % 8; float m = -INFINITY, l = 0, a = 0;
  for (int s = 0; s < NS; s++) m = fmaxf(m, PL[u * NS + s]);
  for (int s = 0; s < NS; s++) { float p = expf(PL[u * NS + s] - m); l += p; a += p * PO[(u * NS + s) * 256 + t]; }
  O[u * 256 + t] = b(rb(a / l) * rb(sig(f(x[(size_t)r * 5120 + h * 512 + 256 + t]))));
}
// Whole GDN mixer between in_proj and out_proj. x = qkv 6144 | z 2048 | b 16 | a 16. State = C*S + sum W_i LK_i LD_i^T (see gdn_step.cu).
__device__ __forceinline__ void cv(float& o, float x) { o = x; }
__device__ __forceinline__ void cv(__half& o, float x) { o = __float2half(x); }
__device__ __forceinline__ float ld(float x) { return x; }
__device__ __forceinline__ float ld(__half x) { return __half2float(x); }
template <class T, int KL>
__global__ void __launch_bounds__(128) gdn(const bf* x, bf* conv, const float* cw, const float* A, const float* dt, const float* gn, T* __restrict__ S, float* __restrict__ LK, float* __restrict__ LD,
    float* W, float* C, const int* phase, bf* O) {
  __shared__ float k[128], q[128], ak[KL], aq[KL], w[KL], red[4];
  const int u = blockIdx.x, t = threadIdx.x, r = u / 16, h = u % 16, p = *phase; const bf* X = x + (size_t)r * 8224; float y[3];
  for (int i = 0; i < 3; i++) {
    const int c = i * 2048 + h * 128 + t; bf* s = conv + ((size_t)r * 6144 + c) * 3; const float* cc = cw + c * 4; const bf n = X[c], s1 = s[1], s2 = s[2];
    y[i] = rb(silu(rb(f(s[0]) * cc[0] + f(s1) * cc[1] + f(s2) * cc[2] + f(n) * cc[3]))); s[0] = s1; s[1] = s2; s[2] = n;
  }
  q[t] = y[0] * rsqrtf(bsum<4>(y[0] * y[0], red) + 1e-6f) * 0.08838834764831845f; k[t] = y[1] * rsqrtf(bsum<4>(y[1] * y[1], red) + 1e-6f);
  const float al = f(X[8208 + h]) + dt[h], g = A[h] * log1pf(expf(al)), beta = rb(sig(f(X[8192 + h]))), decay = expf(g), c = C[u] * decay;
  const float kq = bsum<4>(k[t] * q[t], red);
  for (int i = t >> 5; i < p; i += 4) {
    float a = 0, e = 0; const float* lk = LK + ((size_t)u * KL + i) * 128; for (int j = t & 31; j < 128; j += 32) { a += lk[j] * k[j]; e += lk[j] * q[j]; }
    a = wsum(a); e = wsum(e); if (!(t & 31)) { const float wi = W[u * KL + i] * decay; w[i] = wi; ak[i] = wi * a; aq[i] = wi * e; }
  }
  __syncthreads();
  T* s = S + (size_t)u * 16384; float a = 0, o = 0;
#pragma unroll 8
  for (int i = 0; i < 128; i++) { const float z = ld(s[i * 128 + t]); a += z * k[i]; o += z * q[i]; }
  a *= c; o *= c;
  for (int i = 0; i < p; i++) { const float d = LD[((size_t)u * KL + i) * 128 + t]; a += ak[i] * d; o += aq[i] * d; }
  const float d = (y[2] - a) * beta; o = rb(o + kq * d);
  if (p < KL - 1) { LK[((size_t)u * KL + p) * 128 + t] = k[t]; LD[((size_t)u * KL + p) * 128 + t] = d; if (t < p) W[u * KL + t] = w[t]; if (t == p) W[u * KL + p] = 1.f; if (!t) C[u] = c; }
  else {
    float dl[KL]; for (int i = 0; i < p; i++) dl[i] = LD[((size_t)u * KL + i) * 128 + t] * w[i];
    for (int j = 0; j < 128; j++) { float z = ld(s[j * 128 + t]) * c + k[j] * d; for (int i = 0; i < p; i++) z += LK[((size_t)u * KL + i) * 128 + j] * dl[i]; cv(s[j * 128 + t], z); }
    if (!t) C[u] = 1.f;
  }
  const float nr = rsqrtf(bsum<4>(o * o, red) / 128 + 1e-6f);
  O[(size_t)u * 128 + t] = b(rb(rb(o * nr) * gn[t]) * silu(f(X[6144 + h * 128 + t])));
}
// gdn2: same math as gdn. The log holds p = phase entries (1..7; 0 only right after loading). On p == KL-1 the fold pass reads S once and writes it once:
// S' = C*decay*S + sum_i LK_i LD_i^T w_i (old entries only); a and o are taken from S' in the same pass; the current (k, d) becomes entry 0 of a fresh log.
template <class T, int KL>
__global__ void __launch_bounds__(128) gdn2(const bf* x, bf* conv, const float* cw, const float* A, const float* dt, const float* gn, T* __restrict__ S, float* __restrict__ LK, float* __restrict__ LD,
    float* W, float* C, const int* phase, bf* O) {
  __shared__ float k[128], q[128], ak[KL], aq[KL], w[KL], red[4], lk[KL][128];
  const int u = blockIdx.x, t = threadIdx.x, r = u / 16, h = u % 16, p = *phase; const bf* X = x + (size_t)r * 8224; float y[3];
  for (int i = 0; i < 3; i++) {
    const int c = i * 2048 + h * 128 + t; bf* s = conv + ((size_t)r * 6144 + c) * 3; const float* cc = cw + c * 4; const bf n = X[c], s1 = s[1], s2 = s[2];
    y[i] = rb(silu(rb(f(s[0]) * cc[0] + f(s1) * cc[1] + f(s2) * cc[2] + f(n) * cc[3]))); s[0] = s1; s[1] = s2; s[2] = n;
  }
  q[t] = y[0] * rsqrtf(bsum<4>(y[0] * y[0], red) + 1e-6f) * 0.08838834764831845f; k[t] = y[1] * rsqrtf(bsum<4>(y[1] * y[1], red) + 1e-6f);
  const float al = f(X[8208 + h]) + dt[h], g = A[h] * log1pf(expf(al)), beta = rb(sig(f(X[8192 + h]))), decay = expf(g), c = C[u] * decay;
  const float kq = bsum<4>(k[t] * q[t], red);
  T* s = S + (size_t)u * 16384; float a = 0, o = 0;
  if (p < KL - 1) {
    for (int i = t >> 5; i < p; i += 4) {
      float a = 0, e = 0; const float* l = LK + ((size_t)u * KL + i) * 128; for (int j = t & 31; j < 128; j += 32) { a += l[j] * k[j]; e += l[j] * q[j]; }
      a = wsum(a); e = wsum(e); if (!(t & 31)) { const float wi = W[u * KL + i] * decay; w[i] = wi; ak[i] = wi * a; aq[i] = wi * e; }
    }
    __syncthreads();
#pragma unroll 8
    for (int i = 0; i < 128; i++) { const float z = ld(s[i * 128 + t]); a += z * k[i]; o += z * q[i]; }
    a *= c; o *= c;
    for (int i = 0; i < p; i++) { const float d = LD[((size_t)u * KL + i) * 128 + t]; a += ak[i] * d; o += aq[i] * d; }
  } else {
    float dl[KL];
    for (int i = 0; i < p; i++) { lk[i][t] = LK[((size_t)u * KL + i) * 128 + t]; dl[i] = LD[((size_t)u * KL + i) * 128 + t] * W[u * KL + i] * decay; }
    __syncthreads();
#pragma unroll 4
    for (int j = 0; j < 128; j++) { float z = ld(s[j * 128 + t]) * c;
#pragma unroll
      for (int i = 0; i < KL - 1; i++) z += lk[i][j] * dl[i];
      a += z * k[j]; o += z * q[j]; cv(s[j * 128 + t], z); }
  }
  const float d = (y[2] - a) * beta; o = rb(o + kq * d);
  if (p < KL - 1) { LK[((size_t)u * KL + p) * 128 + t] = k[t]; LD[((size_t)u * KL + p) * 128 + t] = d; if (t < p) W[u * KL + t] = w[t]; if (t == p) W[u * KL + p] = 1.f; if (!t) C[u] = c; }
  else { LK[(size_t)u * KL * 128 + t] = k[t]; LD[(size_t)u * KL * 128 + t] = d; if (!t) { W[u * KL] = 1.f; C[u] = 1.f; } }
  const float nr = rsqrtf(bsum<4>(o * o, red) / 128 + 1e-6f);
  O[(size_t)u * 128 + t] = b(rb(rb(o * nr) * gn[t]) * silu(f(X[6144 + h * 128 + t])));
}
#define P(x, T) ((T*)(x).data_ptr())
#define ST at::cuda::getCurrentCUDAStream()
typedef at::Tensor Te;
void resnorm_(Te h, c10::optional<Te> o, Te w, Te n) { resnorm<<<h.size(0), 256, 0, ST>>>(P(h, bf), o ? P(*o, bf) : nullptr, P(w, float), P(n, bf)); }
void swiglu_(Te x, Te y) { swiglu<<<y.size(0), 512, 0, ST>>>(P(x, bf), P(y, bf), y.size(1)); }
void attnpre_(Te x, Te qn, Te kn, Te ct, Te stb, Te len, Te delta, Te Q, Te K, Te V) { int B = x.size(0); attnpre<<<B * 10, 256, 0, ST>>>(P(x, bf), P(qn, float), P(kn, float), P(ct, bf), P(stb, bf), P(len, int), P(delta, int), K.size(2), P(Q, float), P(K, bf), P(V, bf), B); }
void attnpost_(Te PO, Te PL, Te x, Te O, int64_t NS) { attnpost<<<x.size(0) * 8, 256, 0, ST>>>(P(PO, float), P(PL, float), P(x, bf), P(O, bf), NS); }
void gdn_(Te x, Te conv, Te cw, Te A, Te dt, Te gn, Te S, Te LK, Te LD, Te W, Te C, Te ph, Te O) {
  int n = x.size(0) * 16; TORCH_CHECK(LK.size(1) == 8);
#define GO(T) gdn<T, 8><<<n, 128, 0, ST>>>(P(x, bf), P(conv, bf), P(cw, float), P(A, float), P(dt, float), P(gn, float), P(S, T), P(LK, float), P(LD, float), P(W, float), P(C, float), P(ph, int), P(O, bf))
  if (S.scalar_type() == at::kFloat) GO(float); else GO(__half);
}
void gdn2_(Te x, Te conv, Te cw, Te A, Te dt, Te gn, Te S, Te LK, Te LD, Te W, Te C, Te ph, Te O) {
  int n = x.size(0) * 16; TORCH_CHECK(LK.size(1) == 8);
#define GO2(T) gdn2<T, 8><<<n, 128, 0, ST>>>(P(x, bf), P(conv, bf), P(cw, float), P(A, float), P(dt, float), P(gn, float), P(S, T), P(LK, float), P(LD, float), P(W, float), P(C, float), P(ph, int), P(O, bf))
  if (S.scalar_type() == at::kFloat) GO2(float); else GO2(__half);
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("resnorm", &resnorm_); m.def("swiglu", &swiglu_); m.def("attnpre", &attnpre_); m.def("attnpost", &attnpost_); m.def("gdn", &gdn_); m.def("gdn2", &gdn2_); }
