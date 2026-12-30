// Plain C entry point (ctypes), as gdnz2_lib.cu
#include "attnz4_core.cuh"
extern "C" int attnz_step(void** p, float knmax, int L, int CH, int NC, int ns, int T, int minb, void* st) {
  using namespace attnz; Args a; a.x = (const bf*)p[0]; a.qn = (const float*)p[1]; a.kn = (const float*)p[2]; a.ct = (const bf*)p[3]; a.st = (const bf*)p[4]; a.K8 = (uint8_t*)p[5]; a.V8 = (uint8_t*)p[6]; a.SC = (float*)p[7];
  a.len = (const int*)p[8]; a.delta = (const int*)p[9]; a.KN = (bf*)p[10]; a.VN = (bf*)p[11]; a.Q = (bf*)p[12]; a.CQ = (float*)p[13]; a.PA = (float*)p[14]; a.DN = (float*)p[15]; a.O = (bf*)p[16]; a.act = (const uint8_t*)p[17];
  a.knmax = knmax; a.L = L; a.CH = CH; a.NC = NC; a.ns = ns; a.T = T; return go(a, minb, (cudaStream_t)st);
}
