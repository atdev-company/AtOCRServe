// Plain C entry points (ctypes), no torch headers: builds in seconds.
#include "gdnz5_core.cuh"
extern "C" int gdnz_verify(void** p, int ns, int T, int KL, int CR, int rb, int minb, void* st) {
  using namespace gdnz; Args a;
  a.x = (const bf*)p[0]; a.cw = (const float*)p[1]; a.A = (const float*)p[2]; a.dt = (const float*)p[3]; a.gn = (const float*)p[4]; a.SH = (uint8_t*)p[5]; a.SL = (uint8_t*)p[6]; a.LK = (hf*)p[7]; a.LD = (hf*)p[8];
  a.LW = (float*)p[9]; a.CV = (bf*)p[10]; a.HB = (int*)p[11]; a.pos = (const int*)p[12]; a.O = (bf*)p[13]; a.act = (const uint8_t*)p[14]; a.n = (const int*)p[15]; a.off = (const int*)p[16]; a.RC = (float*)p[17];
  return launch(a, ns, T, KL, CR, rb, minb, (cudaStream_t)st);
}
