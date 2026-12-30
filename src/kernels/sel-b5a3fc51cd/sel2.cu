// Candidate selector for the block drafter: one kernel per step, one block of 160 threads per slot, walks left to right through the K-1 draft positions.
// Candidates of a position: the drafter's 8 best tokens, and up to 2 tokens this page already produced after the same last 3 / 2 / 1 tokens (their drafter logit is computed here from the block state and the head row).
// score = linear part + 16-wide network over 18 features: 7 of the drafter's lists, 3 that depend on the tokens chosen so far, 7 n-gram counts over the page, 1 flag for page candidates.
// Reference implementation: src/zb/drafting/selector2.py (Net2, ORDER 3 / 2 / 1); test: bench/zb_drafting_selgpu.py.
// sel2 (19:58, from sel.cu): independent of the order in which warps arrive. The drafter logit of the two page candidates is summed from per-warp parts in a fixed order (was: float atomicAdd),
// and a token that stands more than NO = 2,048 times on the page is counted over the whole history (was: the first 2,048 places that arrived). Same choices otherwise.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
namespace {
constexpr int HS = 4224, KC = 8, KX = 2, KT = KC + KX, NF = 18, HU = 16, NT = KT * HU, JM = 15, NO = 2048; constexpr float FL = -9.f, LOG20 = 2.9957322735539909f; typedef uint16_t u16; typedef uint32_t u32;
struct Tab { const float *lu, *la; const long* hk; const float* hv; unsigned mask; const float *lin, *mu, *isd, *W0, *b0, *W1, *b1, *W2; float b2; };
__device__ __forceinline__ float pmi(const Tab& T, long V, int p, int v) {                    // log(c / p(v) + 20) - log(c(p) + 20); pairs that are not in the table count as c = 0
  const long k = (long)p * V + v; unsigned long long h = (unsigned long long)k * 0x9E3779B97F4A7C15ull; unsigned i = (unsigned)(h >> 32) & T.mask;
  for (;;) { const long q = T.hk[i]; if (q == k) return T.hv[i] - T.la[p]; if (q < 0) return LOG20 - T.la[p]; i = (i + 1) & T.mask; } }
__device__ __forceinline__ float gelu(float x) { return .5f * x * (1.f + erff(x * .70710678118654752f)); }
__device__ __forceinline__ float psum(const float* a) { float s = 0; for (int i = 0; i < NT / 32; i++) s += a[i]; return s; }      // fixed order
__device__ __forceinline__ float cl(float x) { return fminf(fmaxf(x, -5.f), 5.f); }
__device__ __forceinline__ float dot8(const u16* a, const u16* b) { const uint4 x = *reinterpret_cast<const uint4*>(a), y = *reinterpret_cast<const uint4*>(b); const u32 p[4] = {x.x, x.y, x.z, x.w}, q[4] = {y.x, y.y, y.z, y.w}; float s = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) s += __uint_as_float(p[i] << 16) * __uint_as_float(q[i] << 16) + __uint_as_float(p[i] & 0xffff0000u) * __uint_as_float(q[i] & 0xffff0000u);
  return s; }
__global__ void __launch_bounds__(NT) sel(const int* __restrict__ I, const float* __restrict__ L, const float* __restrict__ Z, const u16* __restrict__ H, const u16* __restrict__ W, int K1, long V, const int* __restrict__ hist, const int* __restrict__ n_, int Hm, const bool* __restrict__ act,
    Tab T, long* __restrict__ out, float* __restrict__ conf) {
  __shared__ int v[JM][KC], uni[JM][KC], cv[KT], c2[KT], c3[KT], c4[KT], m[3], rr[3]; __shared__ float l[JM][KC], xs[JM][KC][7], x[KT][NF], h1[KT][HU], lead[NF], sc[KT], lin[KT], dp[KX][NT / 32]; __shared__ u32 bits[64]; __shared__ int occ[NO], no; __shared__ float w0[HU][2 * NF], w1[HU][HU];
  __shared__ int h[HS]; const int b = blockIdx.x, t = threadIdx.x; if (act && !act[b]) return; const int n0 = n_[b], NC = K1 * KC, n = min(n0, HS); const int* hg = hist + (size_t)b * Hm + (n0 - n);
  for (int i = t; i < HU * 2 * NF; i += NT) w0[i / (2 * NF)][i % (2 * NF)] = T.W0[i / (2 * NF) * (2 * NF + K1) + i % (2 * NF)]; for (int i = t; i < HU * HU; i += NT) w1[i / HU][i % HU] = T.W1[i];
  for (int i = t; i < n; i += NT) h[i] = hg[i];                                                   // the page so far (its last 4,224 tokens) stays in shared memory
  if (t < 64) bits[t] = 0;
  if (t < NC) { const int j = t / KC, c = t % KC; v[j][c] = I[((size_t)b * K1 + j) * KC + c]; l[j][c] = L[((size_t)b * K1 + j) * KC + c]; uni[j][c] = 0; } __syncthreads();
  auto lists = [&](int j, int w, float lw, bool top, float* q) {                                 // the 7 features that come from the lists alone
    float a = FL, d = FL, e = 0, g = 0;
    if (j + 1 < K1) { for (int i = KC - 1; i >= 0; i--) if (v[j + 1][i] == w) a = l[j + 1][i]; const float P = __expf(l[j + 1][0]); if (w == v[j + 1][0]) g = P; else e = pmi(T, V, w, v[j + 1][0]) * P; }
    if (j) for (int i = KC - 1; i >= 0; i--) if (v[j - 1][i] == w) d = l[j - 1][i];
    q[0] = fmaxf(lw, FL); q[1] = a; q[2] = d; q[3] = T.lu[w]; q[4] = e; q[5] = g; q[6] = top; };
  if (t < NC) { const int j = t / KC, c = t % KC; lists(j, v[j][c], l[j][c], c == 0, xs[j][c]); }
  __syncthreads(); if (t < NC) atomicOr(&bits[(v[t / KC][t % KC] >> 5) & 63], 1u << (v[t / KC][t % KC] & 31)); __syncthreads();      // 2,048-bit filter: most history tokens match no candidate
  for (int i = t; i < n; i += NT) { const int w = h[i]; if (bits[(w >> 5) & 63] >> (w & 31) & 1) for (int k = 0; k < NC; k++) if (v[k / KC][k % KC] == w) uni[k / KC][k % KC] = 1; }
  int p = h[n - 1], pp = n > 1 ? h[n - 2] : 0, p3 = n > 2 ? h[n - 3] : 0; int used[JM + 1], nu = 0; __syncthreads();
  for (int j = 0; j < K1; j++) {
    // places of the previous token on this page; the latest one behind which the same 3 / 2 / 1 tokens stand gives the page candidates
    if (t < 3) rr[t] = -1; if (!t) no = 0; __syncthreads(); int r1 = -1, r2 = -1, r3 = -1;
    for (int i = t; i < n; i += NT) if (h[i] == p) { const int k = atomicAdd(&no, 1); if (k < NO) occ[k] = i; if (i < n - 1) { r1 = i; if (i > 0 && h[i - 1] == pp) { r2 = i; if (i > 1 && h[i - 2] == p3) r3 = i; } } }
    if (r3 >= 0) atomicMax(&rr[0], r3); if (r2 >= 0) atomicMax(&rr[1], r2); if (r1 >= 0) atomicMax(&rr[2], r1); __syncthreads();
    if (!t) { for (int c = 0; c < KC; c++) cv[c] = v[j][c]; int k = KC; for (int e = 0; e < 3; e++) if (rr[e] >= 0 && k < KT) { const int w = h[rr[e] + 1]; bool old = false; for (int c = 0; c < k; c++) old |= cv[c] == w; if (!old) cv[k++] = w; } for (; k < KT; k++) cv[k] = -1; }
    if (t < KT) c2[t] = c3[t] = c4[t] = 0; if (t < 3) m[t] = 0; __syncthreads();
    const int r = b * K1 + j; float d0 = 0, d1 = 0; if (t < 128) { const u16* q = H + (size_t)r * 1024 + t * 8; if (cv[KC] >= 0) d0 = dot8(q, W + (size_t)cv[KC] * 1024 + t * 8); if (cv[KC + 1] >= 0) d1 = dot8(q, W + (size_t)cv[KC + 1] * 1024 + t * 8); }
    for (int o = 16; o; o >>= 1) { d0 += __shfl_xor_sync(~0u, d0, o); d1 += __shfl_xor_sync(~0u, d1, o); } if (!(t & 31)) { dp[0][t >> 5] = d0; dp[1][t >> 5] = d1; }          // one place per warp, added in a fixed order where it is used
    int m1 = 0, m2 = 0, m3 = 0; const bool all = no > NO; const int nq = all ? n : no;          // more places than the list holds: count over the whole history
    for (int q = t; q < nq; q += NT) { const int i = all ? q : occ[q]; if (all && h[i] != p) continue; const bool e2 = i > 0 && h[i - 1] == pp, e3 = e2 && i > 1 && h[i - 2] == p3; m1++; m2 += e2; m3 += e3;
      if (i < n - 1) { const int w = h[i + 1]; for (int c = 0; c < KT; c++) if (cv[c] == w) { atomicAdd(&c2[c], 1); if (e2) { atomicAdd(&c3[c], 1); if (e3) atomicAdd(&c4[c], 1); } } } }
    if (m1) atomicAdd(&m[0], m1); if (m2) atomicAdd(&m[1], m2); if (m3) atomicAdd(&m[2], m3); __syncthreads();
    if (t < KT) { const int w = max(cv[t], 0); float* q = x[t]; if (t < KC) { for (int i = 0; i < 7; i++) q[i] = xs[j][t][i]; q[16] = uni[j][t]; q[17] = 0; } else { lists(j, w, cv[t] < 0 ? -20.f : psum(dp[t - KC]) - Z[r], false, q); q[16] = 1; q[17] = 1; }
      q[7] = pmi(T, V, p, w); q[8] = w == p; int u = 0; for (int i = 0; i < nu; i++) u |= used[i] == w; q[9] = u;
      const int c[3] = {c2[t], c3[t], c4[t]}; for (int i = 0; i < 3; i++) { q[10 + 2 * i] = m[i] > 0 ? logf((c[i] + .05f) / (m[i] + 1.f)) : 0.f; q[11 + 2 * i] = c[i] > 0; }
      float s = 0; for (int i = 0; i < NF; i++) { s += T.lin[j * NF + i] * q[i]; q[i] = cl((q[i] - T.mu[i]) * T.isd[i]); } lin[t] = s; } __syncthreads();                            // from here on x holds the scaled features
    if (!t) { int k = 0; for (int c = 1; c < KC; c++) if (lin[c] > lin[k]) k = c; for (int i = 0; i < NF; i++) lead[i] = x[k][i]; } __syncthreads();
    const int c = t / HU, u = t % HU; float s = T.b0[u] + T.W0[u * (2 * NF + K1) + 2 * NF + j]; for (int i = 0; i < NF; i++) s += w0[u][i] * x[c][i] + w0[u][NF + i] * lead[i];
    h1[c][u] = gelu(s); __syncthreads(); s = T.b1[u]; for (int i = 0; i < HU; i++) s += w1[u][i] * h1[c][i]; s = T.W2[u] * gelu(s);
    for (int o = HU / 2; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o); if (!u) sc[c] = cv[c] < 0 ? -1e9f : lin[c] + s + T.b2; __syncthreads();
    int k = 0; for (int i = 1; i < KT; i++) if (sc[i] > sc[k]) k = i; float z = 0; for (int i = 0; i < KT; i++) z += __expf(fmaxf(sc[i] - sc[k], -60.f)); const int w = cv[k]; if (!t) { out[r] = w; conf[r] = 1.f / z; }
    used[nu++] = p; p3 = pp; pp = p; p = w; __syncthreads();
  }
}
}
#define D(x, T) ((T*)(x).data_ptr())
typedef at::Tensor Te;
void sel_(Te I, Te L, Te Z, Te H, Te W, Te hist, Te n, at::optional<Te> act, std::vector<Te> tab, double b2, Te out, Te conf) {
  const int K1 = out.size(1); const long R = out.size(0) * K1; TORCH_CHECK(I.numel() == R * KC && L.numel() == R * KC && Z.numel() == R && H.size(0) >= R && H.size(1) == 1024 && K1 <= JM && tab.size() == 12 && I.is_contiguous() && L.is_contiguous() && H.is_contiguous());
  TORCH_CHECK(tab[4].size(0) == K1 && tab[4].size(1) == NF && tab[7].size(0) == HU && tab[7].size(1) == 2 * NF + K1);
  Tab T{D(tab[0], float), D(tab[1], float), D(tab[2], long), D(tab[3], float), (unsigned)(tab[2].size(0) - 1), D(tab[4], float), D(tab[5], float), D(tab[6], float), D(tab[7], float), D(tab[8], float), D(tab[9], float), D(tab[10], float), D(tab[11], float), (float)b2};
  sel<<<(int)out.size(0), NT, 0, at::cuda::getCurrentCUDAStream()>>>(D(I, int), D(L, float), D(Z, float), D(H, u16), D(W, u16), K1, tab[0].size(0), D(hist, int), D(n, int), hist.stride(0), act ? D(*act, bool) : nullptr, T, D(out, long), D(conf, float));
  C10_CUDA_KERNEL_LAUNCH_CHECK(); }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("sel", &sel_); }
