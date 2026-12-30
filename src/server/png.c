// Fast PNG -> RGB8 for the serving host path: libdeflate inflate + SSE row unfilter, written straight into the caller's (pinned) buffer.
// Returns 0 ok, <0: not handled here (interlaced, palette, 16 bit, ...) -> caller falls back to a general decoder.
// gcc -O3 -march=haswell -shared -fPIC png.c -o png.so -l:libdeflate.so.0
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
struct libdeflate_decompressor; struct libdeflate_decompressor* libdeflate_alloc_decompressor(void); void libdeflate_free_decompressor(struct libdeflate_decompressor*);
int libdeflate_zlib_decompress(struct libdeflate_decompressor*, const void*, size_t, void*, size_t, size_t*);
static uint32_t be(const uint8_t* p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }
// 4-byte loads / stores (rows are written left to right, top to bottom; the buffers have slack): a 3-byte memcpy costs a store-forwarding stall per pixel
static inline __m128i ld(const uint8_t* p, int n) { int t; memcpy(&t, p, 4); return _mm_cvtsi32_si128(n == 4 ? t : t & ((1 << (8 * n)) - 1)); }
static inline void st(uint8_t* p, __m128i v, int n) { int t = _mm_cvtsi128_si32(v); if (n == 1) *p = (uint8_t)t; else memcpy(p, &t, 4); }
#define ROW(N) \
static void sub##N(uint8_t* o, const uint8_t* r, long s) { __m128i a = _mm_setzero_si128(); for (long i = 0; i < s; i += N) { a = _mm_add_epi8(a, ld(r + i, N)); st(o + i, a, N); } } \
static void avg##N(uint8_t* o, const uint8_t* r, const uint8_t* u, long s) { __m128i a = _mm_setzero_si128(), one = _mm_set1_epi8(1); for (long i = 0; i < s; i += N) { __m128i b = ld(u + i, N), m = _mm_avg_epu8(a, b); \
  m = _mm_sub_epi8(m, _mm_and_si128(_mm_xor_si128(a, b), one)); a = _mm_add_epi8(m, ld(r + i, N)); st(o + i, a, N); } } \
static void pae##N(uint8_t* o, const uint8_t* r, const uint8_t* u, long s) { const __m128i z = _mm_setzero_si128(); __m128i a = z, c = z; for (long i = 0; i < s; i += N) { \
  __m128i b = _mm_unpacklo_epi8(ld(u + i, N), z), pa = _mm_sub_epi16(b, c), pb = _mm_sub_epi16(a, c), pc = _mm_add_epi16(pa, pb); pa = _mm_abs_epi16(pa); pb = _mm_abs_epi16(pb); pc = _mm_abs_epi16(pc); \
  __m128i mn = _mm_min_epi16(pc, _mm_min_epi16(pa, pb)), n = _mm_blendv_epi8(_mm_blendv_epi8(c, b, _mm_cmpeq_epi16(mn, pb)), a, _mm_cmpeq_epi16(mn, pa)); \
  a = _mm_and_si128(_mm_add_epi16(n, _mm_unpacklo_epi8(ld(r + i, N), z)), _mm_set1_epi16(255)); c = b; st(o + i, _mm_packus_epi16(a, a), N); } }
ROW(1) ROW(3) ROW(4)
int png_size(const uint8_t* p, size_t n, int* w, int* h) { if (n < 33 || be(p + 12) != 0x49484452) return -1; *w = be(p + 16); *h = be(p + 20); return p[24] == 8 && !p[28] && (p[25] == 0 || p[25] == 2 || p[25] == 6) ? 0 : -2; }
int png_rgb(const uint8_t* p, size_t n, uint8_t* out, size_t cap, uint8_t* tmp, size_t tcap) {   // tmp: scratch >= file size + h * (w * bpp + 1) + 64 + (w*bpp if not RGB) * h
  int w, h; int e = png_size(p, n, &w, &h); if (e) return e; const int bpp = p[25] == 2 ? 3 : p[25] == 6 ? 4 : 1; const long s = (long)w * bpp; const size_t raw = (size_t)h * (s + 1); if ((size_t)w * h * 3 + 4 > cap || n + raw + 64 + (bpp == 3 ? 0 : (size_t)s * h) > tcap) return -3;
  uint8_t* z = tmp; size_t zn = 0; for (size_t q = 8; q + 12 <= n;) { uint32_t l = be(p + q), t = be(p + q + 4); if (q + 12 + l > n) return -4; if (t == 0x49444154) { memcpy(z + zn, p + q + 8, l); zn += l; } else if (t == 0x74524e53) return -5; else if (t == 0x49454e44) break; q += 12 + l; }
  uint8_t* r = tmp + n + 32; static __thread struct libdeflate_decompressor* D; if (!D) D = libdeflate_alloc_decompressor(); if (libdeflate_zlib_decompress(D, z, zn, r, raw, 0)) return -6;
  uint8_t* img = bpp == 3 ? out : r + raw + 16; uint8_t* zero = calloc(s + 16, 1); const uint8_t* u = zero;
  for (int y = 0; y < h; y++) { const uint8_t f = r[0], *x = r + 1; uint8_t* o = img + (size_t)y * s;
    if (f == 0) memcpy(o, x, s); else if (f == 2) for (long i = 0; i < s; i++) o[i] = x[i] + u[i];
    else if (f == 1) { if (bpp == 3) sub3(o, x, s); else if (bpp == 4) sub4(o, x, s); else sub1(o, x, s); }
    else if (f == 3) { if (bpp == 3) avg3(o, x, u, s); else if (bpp == 4) avg4(o, x, u, s); else avg1(o, x, u, s); }
    else if (f == 4) { if (bpp == 3) pae3(o, x, u, s); else if (bpp == 4) pae4(o, x, u, s); else pae1(o, x, u, s); } else { free(zero); return -7; }
    u = o; r += s + 1; }
  free(zero); if (bpp == 4) for (size_t i = 0; i < (size_t)w * h; i++) { out[3 * i] = img[4 * i]; out[3 * i + 1] = img[4 * i + 1]; out[3 * i + 2] = img[4 * i + 2]; } else if (bpp == 1) for (size_t i = 0; i < (size_t)w * h; i++) out[3 * i] = out[3 * i + 1] = out[3 * i + 2] = img[i];
  return 0; }
