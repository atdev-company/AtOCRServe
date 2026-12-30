// Content box of a page image: the smallest rectangle of 16x16 cells that contains every cell with contrast (range > thr in one of the three channels).  Same result as box() of bench/zb_trim.py.
// gcc -O3 -march=haswell -shared -fPIC pagebox.c -o pagebox.so
#include <stdint.h>
#include <string.h>
#define C 16
int page_box(const uint8_t* a, int H, int W, int thr, int* out, uint8_t* tmp) {      // tmp: 6 * W + 64 bytes.  out: y0 y1 x0 x1 in pixels; returns 0 for a page without contrast
    int r0 = -1, r1 = -1, c0 = 1 << 30, c1 = -1, n = 3 * W; uint8_t *lo = tmp, *hi = tmp + n;
    for (int y = 0; y < H; y += C) {
        int e = y + C < H ? y + C : H, ink = 0; memcpy(lo, a + (size_t)y * n, n); memcpy(hi, lo, n);
        for (int k = y + 1; k < e; k++) { const uint8_t* p = a + (size_t)k * n; for (int i = 0; i < n; i++) { lo[i] = p[i] < lo[i] ? p[i] : lo[i]; hi[i] = p[i] > hi[i] ? p[i] : hi[i]; } }
        for (int x = 0, c = 0; x < W; x += C, c++) {
            int f = x + C < W ? x + C : W, l0 = 255, l1 = 255, l2 = 255, h0 = 0, h1 = 0, h2 = 0;
            for (int i = x; i < f; i++) { const uint8_t *l = lo + 3 * i, *h = hi + 3 * i; if (l[0] < l0) l0 = l[0]; if (l[1] < l1) l1 = l[1]; if (l[2] < l2) l2 = l[2]; if (h[0] > h0) h0 = h[0]; if (h[1] > h1) h1 = h[1]; if (h[2] > h2) h2 = h[2]; }
            if (h0 - l0 > thr || h1 - l1 > thr || h2 - l2 > thr) { ink = 1; if (c < c0) c0 = c; if (c > c1) c1 = c; }
        }
        if (ink) { if (r0 < 0) r0 = y / C; r1 = y / C; }
    }
    if (r0 < 0) return 0;
    out[0] = r0 * C; out[1] = (r1 + 1) * C < H ? (r1 + 1) * C : H; out[2] = c0 * C; out[3] = (c1 + 1) * C < W ? (c1 + 1) * C : W; return 1;
}
