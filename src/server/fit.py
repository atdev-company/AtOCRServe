"""Pages at the size their text needs (server option --fit border:height, off by default because it changes the input): blank paper outside the content is cut off up to `border` pixels, and a page whose letters are
taller than `height` pixels is reduced until they have this height.  One resampling from the original image with the tables of pp.py, on the GPU (pages.Prep).  Host work per page: this file, in the decoder threads.
Letters: connected components at the size the model would see.  Their height is the lowest peak of the height histogram that reaches 80 % of the highest one (Latin: x-height, Korean: height of the syllables), so a page with two
letter sizes is reduced for the smaller one.  Images with fewer than 200 letters (handwritten lines, photos) are never reduced.  Pages that would lose less than 3 % of their tokens stay as they are, bit for bit.
Measured limits (docs/zero/system.md): Korean at 14 pixels keeps the score, at 12 it loses 1.8 points; Latin x-heights of 11 cost page tags, 10 and 9 cost formulas."""
import ctypes, math, numpy as np, cv2
from pathlib import Path
from pp import smart_size
R = Path(__file__).resolve().parents[2]; LIB = ctypes.CDLL(str(R/'src/server/pagebox.so')); LIB.page_box.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]; MIN = 448


def box(a, thr=10):      # a: [H, W, 3] uint8 -> (y0, y1, x0, x1) or None for an empty page
    H, W, _ = a.shape; o, t = np.zeros(4, np.int32), np.empty(6 * W + 64, np.uint8); return tuple(int(x) for x in o) if LIB.page_box(a.ctypes.data, H, W, thr, o.ctypes.data, t.ctypes.data) else None


def shapes(k, p):      # description of the letters for the script test: shares by height, width, darkness and form, all relative to the height p of the letters, so that it does not depend on the size of the page
    y, x, A = k[:, 0] / p, k[:, 1] / k[:, 0], k[:, 2] / (k[:, 0] * k[:, 1]); n = len(k); H = lambda v, e: np.histogram(np.clip(v, e[0], e[-1] - 1e-6), e)[0] / n
    j = np.histogram2d(np.clip(y, 0, 2.99), np.clip(x, 0, 2.99), ([0, .5, .8, 1.15, 1.35, 1.6, 2, 3], [0, .3, .6, .85, 1.15, 1.6, 3]))[0].ravel() / n
    return np.concatenate([H(y, [0, .3, .45, .6, .75, .9, 1.1, 1.25, 1.4, 1.55, 1.75, 2, 2.5, 4]), H(x, [0, .15, .3, .5, .7, .9, 1.1, 1.4, 2, 3, 4.1]), H(A, [0, .25, .35, .45, .55, .65, .8, 1.01]), j]).astype(np.float32)


TREES = R/'src/server/latin.npz'; TREES = dict(np.load(TREES)) if TREES.exists() else None


def latin(v):          # score of the script test for the shapes v, above 0: written in Latin letters.  200 small trees (bench/zb_script.py: made from training pages, never from test pages)
    t = TREES; i = t['root']
    while True:
        j = np.where(v[t['feat'][i]] <= t['cut'][i], t['left'][i], t['right'][i])
        if (j == i).all(): return float(t['value'][i].sum() + t['base'] - t['th'])
        i = j


def letters(a, h, w, form=False):      # (height of the letters at the size h x w, number of letters[, their shapes])
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY); H, W = g.shape
    if abs(h / H - 1) > .04: g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA if h < H else cv2.INTER_CUBIC)
    best, form_ = np.zeros(0, np.int32), None
    for inv in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):          # dark letters; light ones on dark paper only if there are few dark ones
        b = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, inv, 31, 15); st = cv2.connectedComponentsWithStats(b, connectivity=8)[2][1:]; y, x, A = st[:, 3], st[:, 2], st[:, 4]
        q = (y >= 5) & (y <= 80) & (x >= 2) & (x <= 80) & (x <= 4 * y) & (A >= .12 * y * x) & (y <= 8 * x); k = y[q]
        if len(k) > len(best): best = k; form_ = np.stack([k, x[q], A[q]], 1)
        if len(best) >= 300: break
    if len(best) < 30: return (0, len(best), None) if form else (0, len(best))
    s = np.convolve(np.bincount(best, minlength=82).astype(float), [.5, 1, .5], 'same'); p = np.flatnonzero((s[5:-1] >= .8 * s.max()) & (s[5:-1] >= s[4:-2]) & (s[5:-1] >= s[6:])); m = int(p[0]) + 5; return (m, len(best), shapes(form_, m)) if form else (m, len(best))


def axis(lo, hi, S, f, pad):      # content lo..hi of a side with S pixels, scale f -> first pixel, last pixel + 1, size for the model (multiple of 32, at least MIN if the page has it)
    lo, hi = max(0., lo - pad / f), min(float(S), hi + pad / f); n = max(MIN, math.ceil((hi - lo) * f / 32 - 1e-6) * 32); k = round(n / f)
    if k >= S: return 0, S, max(32, round(S * f / 32) * 32)
    y = min(max(0, round(lo - (k - (hi - lo)) / 2)), S - k); return y, y + k, n


def plan(a, border, height, other=None):      # height: of the letters on pages in Latin script; other: on all other pages, 0: never reduce them, None: no script test -> ((y0, y1, x0, x1), Ho, Wo) or None: leave the page alone
    H, W, _ = a.shape; h, w = smart_size(H, W); b = box(a); s = 1.
    if b is None: return None
    if height:
        m, n, z = letters(a, h, w, True)
        if m > min(height, other or height) and n >= 200:
            t = height if other is None or latin(z) > 0 else other
            if t and m > t: s = max(t / m, min(.5, 1152 / max(h, w)))
        if s > .97: s = 1.
    (y0, y1, ho), (x0, x1, wo) = (axis(b[0], b[1], H, h / H * s, border), axis(b[2], b[3], W, w / W * s, border)) if border >= 0 else ((0, H, max(32, round(h * s / 32) * 32)), (0, W, max(32, round(w * s / 32) * 32)))
    return ((y0, y1, x0, x1), ho, wo) if MIN * MIN <= ho * wo <= .97 * h * w else None
