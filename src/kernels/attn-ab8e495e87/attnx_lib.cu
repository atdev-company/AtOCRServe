// Plain C entry point (ctypes) of the image cross-attention, as attnz2_lib.cu
#include "attnx_core.cuh"
extern "C" int attnx_step(void** p, float knmax, int L, int CH, int NC, int ns, int K, void* st) {
  using namespace attnz; XArgs a; a.x = (const bf*)p[0]; a.qn = (const float*)p[1]; a.K8 = (const uint8_t*)p[2]; a.V8 = (const uint8_t*)p[3]; a.SC = (const float*)p[4]; a.len = (const int*)p[5]; a.PA = (float*)p[6]; a.DN = (float*)p[7]; a.CT = (int*)p[8]; a.O = (bf*)p[9]; a.act = (const uint8_t*)p[10];
  a.knmax = knmax; a.L = L; a.CH = CH; a.NC = NC; a.ns = ns; a.K = K; return gox(a, 0, (cudaStream_t)st);
}
