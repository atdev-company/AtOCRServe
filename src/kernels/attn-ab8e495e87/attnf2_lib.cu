// Plain C entry point (ctypes), as attnz2_lib.cu
#include "attnf2_core.cuh"
extern "C" int attnf_step(void** p, float knmax, float eps, int L, int CH, int NC, int ns, int T, int minb, void* st) {
  using namespace attnz; FArgs a; int i = 0; a.x = (const bf*)p[i++]; a.qn = (const float*)p[i++]; a.kn = (const float*)p[i++]; a.ct = (const bf*)p[i++]; a.st = (const bf*)p[i++]; a.KH = (uint8_t*)p[i++]; a.KL = (uint8_t*)p[i++]; a.V8 = (uint8_t*)p[i++];
  a.SK = (float*)p[i++]; a.SV = (float*)p[i++]; a.VM = (uint8_t*)p[i++]; a.SM = (float*)p[i++]; a.NM = (uint64_t*)p[i++]; a.len = (const int*)p[i++]; a.delta = (const int*)p[i++]; a.PA = (float*)p[i++]; a.DN = (float*)p[i++]; a.CT = (int*)p[i++]; a.O = (bf*)p[i++]; a.act = (const uint8_t*)p[i++];
  a.knmax = knmax; a.eps = eps; a.L = L; a.CH = CH; a.NC = NC; a.ns = ns; a.T = T; return gof(a, minb, (cudaStream_t)st);
}
