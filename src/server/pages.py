"""From an HTTP body to a page that can be prefilled.  Host: JSON, base64, PNG -> pinned uint8.  GPU (side stream, ahead of time): upload, resize, normalise,
patch order, ink map.  Host again: keep set of the token-dropping policy.  Everything is bit-identical to the HF processor (docs/zero/system.md 3)."""
import ctypes, queue, sys, threading, numpy as np, torch, cv2, msgspec, pybase64
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R/'src/server')]
from pp import table, smart_size
import fit as fitting
from prebuilt import prebuilt
MAXPIX = 4000 * 3000 * 3; cv2.setNumThreads(1)


class Page: pass


class Decoder:
    """Thread-safe: body (bytes) -> Page with .pin (pinned uint8 RGB), .H .W .Ho .Wo .text .maxtok"""
    def __init__(s, n_pins, maxtok, maxpix=MAXPIX // 3, fit='', keep=False):      # maxpix: pixels of the largest image file; every pinned buffer has 3 bytes for each of them (A4 at 600 dpi: 34.8 million)
        s.fit = tuple(map(int, fit.split(':'))) if fit else None; assert s.fit is None or len(s.fit) in (2, 3), 'fit: border:height[:height for other scripts than Latin], e.g. 64:14:24'
        s.keep = keep; s.pins = queue.Queue(); s.maxtok = maxtok; s.maxb = 3 * maxpix; s.tls = threading.local(); s.png = ctypes.CDLL(str(R/'src/server/png.so'))
        s.png.png_size.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]; s.png.png_rgb.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        for _ in range(n_pins): s.pins.put(torch.empty(s.maxb + 64, dtype=torch.uint8, pin_memory=torch.cuda.is_available()))

    def __call__(s, body):
        j = msgspec.json.decode(body); m = j['messages'][-1]['content']; url = next(c for c in m if c['type'] == 'image_url')['image_url']['url']; p = Page()
        p.text = next((c['text'] for c in m if c['type'] == 'text'), ''); p.maxtok = min(int(j.get('max_tokens') or s.maxtok), s.maxtok); b = pybase64.b64decode(url[url.index(',') + 1:])
        if s.keep: p.img = b          # the image file, for another reading (one.py --reread)
        try: s.image(p, b)
        except BaseException:
            if hasattr(p, 'pin'): s.pins.put(p.pin)          # a broken image must not cost a buffer
            raise
        return p

    def again(s, r, nth):
        """another reading of the same page: scaled to one row and one column of image tokens less (small pages: more) each time, so that every patch gets a different content"""
        p = Page(); p.text, p.maxtok, p.img, p.nth = r.text, r.maxtok, r.img, nth
        try: s.image(p, p.img); d = 32 * p.nth * (-1 if min(p.Ho, p.Wo) >= 512 else 1); p.Ho += d; p.Wo += d; table(p.box[1] - p.box[0], p.Ho); table(p.box[3] - p.box[2], p.Wo); return p
        except BaseException:
            if hasattr(p, 'pin'): s.pins.put(p.pin)
            raise

    def image(s, p, b):
        p.pin = s.pins.get(); w, h = ctypes.c_int(), ctypes.c_int()
        if not hasattr(s.tls, 'tmp'): s.tls.tmp = np.empty(max(96_000_000, s.maxb // 3 * 4 + 200_000), np.uint8)      # raw lines of a PNG with 4 channels; touched only as far as needed
        t = s.tls.tmp
        if s.png.png_size(b, len(b), ctypes.byref(w), ctypes.byref(h)) == 0 and s.png.png_rgb(b, len(b), p.pin.data_ptr(), s.maxb, t.ctypes.data, t.size) == 0: p.H, p.W = h.value, w.value        # straight into pinned memory
        else:                                                   # JPEG, palette PNG, ...: as PIL's convert('RGB')
            import io; from PIL import Image
            z = Image.open(io.BytesIO(b))
            if z.width * z.height * 3 > s.maxb: raise ValueError(f'image file too large: {z.width} x {z.height} pixels, limit {s.maxb / 3e6:.0f} million (server option --maxpix)')      # before it is decoded
            a = np.asarray(z.convert('RGB')); p.H, p.W = a.shape[:2]; p.pin[:a.size].copy_(torch.from_numpy(a.reshape(-1).copy()))
        p.Ho, p.Wo = smart_size(p.H, p.W); p.box = (0, p.H, 0, p.W)          # box: part of the image that is resampled to Ho x Wo
        if s.fit:
            q = fitting.plan(p.pin[:p.H * p.W * 3].numpy().reshape(p.H, p.W, 3), *s.fit)
            if q: p.box, p.Ho, p.Wo = q
        table(p.box[1] - p.box[0], p.Ho); table(p.box[3] - p.box[2], p.Wo)          # made here, not on the engine's thread


class Prompt:
    """Fixed prompt: tokenised once per distinct text; the image placeholder run is inserted by count."""
    def __init__(s, processor, img_id): s.pr, s.img, s.c = processor, img_id, {}
    def ids(s, text, n):
        if text not in s.c:
            x = s.pr.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            t = s.pr.tokenizer(x, add_special_tokens=False)['input_ids']; assert t.count(s.img) == 1; i = t.index(s.img); s.c[text] = (t[:i], t[i + 1:])
        a, b = s.c[text]; return a + [s.img] * n + b


class Pixels:
    """Pool of pixel buffers on the GPU (57 MB for an average page).  Taking them from PyTorch's allocator for every page costs the launching thread 37 ms per page when the process is at its memory limit (server tests in 2 units), 0.13 ms with
    room to spare (ZBFULL_i8): a safeguard, not the reason for the 18 ms per page of the timed runs, that were the tables below.  All buffers have (nearly) the same size: with one size per page the resize had to wait for the
    reader of the only buffer that was large enough about 50 times per run although others were free (2026-12-23).  A buffer comes back with an event of the stream that read it and is given out again when that event has passed."""
    def __init__(s, most=40): s.free, s.made, s.most = [], 0, most
    def get(s, n, stream):      # -> [capacity in patches, tensor, event]
        ok = [i for i, x in enumerate(s.free) if x[0] >= n]; done = [i for i in ok if x_done(s.free[i][2])]
        if done: return s.free.pop(min(done, key=lambda i: s.free[i][0]))
        if ok and s.made >= s.most: x = s.free.pop(ok[0]); stream.wait_event(x[2]); return x      # oldest one: the resize waits for its reader on the GPU, not here
        s.made += 1; c = -(-n // 12288) * 12288; return [c, torch.empty(c, 1536, device='cuda'), None]
    def put(s, xs):      # after the launch that reads them, on the reading stream
        e = torch.cuda.Event(); e.record()
        for x in xs: x[2] = e; s.free.append(x)
def x_done(e): return e is None or e.query()


class Prep:
    """GPU part, launched ahead of time on its own stream.  start(p): launch.  finish(p, stream): p.pv [N, 1536] fp32 is usable on `stream`, p.keep = kept 32x32 tokens (None: all)."""
    def __init__(s, policy=''):
        s.k = prebuilt('pp2_sys', R/'src/server/build_pp2/pp2_sys.so', [R/'src/server/pp.cu']); s.st = torch.cuda.Stream(); s.px, s.scr = Pixels(), {}; s.lut = ((torch.arange(256).float() - 127.5) / 127.5).cuda(); s.tab = {}; s.policy = policy
        if policy:
            sys.path.append(str(R/'src')); import zb_prefill; thr, v, l = zb_prefill.parse(policy); assert v == l and thr >= 0 and float(thr).is_integer(), 'only policies with one keep set and an integer threshold'; s.thr, s.v, s.keep_set = int(thr), v, zb_prefill.keep_set

    def tables(s, H, W, Ho, Wo):
        """resize tables of an original page size (224 different ones on the 1,403 olmOCR pages).  Copied through pinned memory on the side stream: .cuda() of ordinary memory waited until everything queued on the card was done, 174 ms for
        every new size and 39 s per run (27 ms per page, timers of ZBFULL_i8, 2026-12-22); after that the card had nothing to do until the host had launched the next step"""
        if len(s.tab) > 4000: s.tab.clear()          # memory of the side stream, reused in its order
        for k in ((W, Wo), (H, Ho)):          # per side: fitted pages have many different sizes, their sides repeat
            if k not in s.tab:
                a, b, c = table(*k)
                with torch.cuda.stream(s.st): g = lambda x: torch.from_numpy(np.ascontiguousarray(x)).pin_memory().cuda(non_blocking=True); s.tab[k] = (g(a), g(b), c)
        return s.tab[W, Wo] + s.tab[H, Ho]

    def scratch(s, k, n):      # upload and intermediate results: every page runs on the side stream, one after the other, so one buffer of each kind is enough
        t = s.scr.get(k)
        if t is None or t.numel() < n: t = s.scr[k] = torch.empty(-(-n // 2**20) * 2**20, device='cuda', dtype=torch.uint8)
        return t[:n]

    def release(s, ps): s.px.put([p.buf for p in ps if getattr(p, 'buf', None) is not None]); [setattr(p, 'buf', None) for p in ps]      # by the server, after the prefill of these pages has been launched

    def start(s, p):
        ck = getattr(s, 'ck', None) or (lambda k: None); (y0, y1, x0, x1), q = p.box, 3 * p.W; h, w = y1 - y0, x1 - x0; n = h * q; N = p.Ho * p.Wo // 256; t = s.tables(h, w, p.Ho, p.Wo); ck('ahead: tables')      # ck: host timers of the engine thread (one.py)
        with torch.cuda.stream(s.st):
            p.buf = s.px.get(N, s.st); p.pv = p.buf[1][:N]; img = s.scratch('img', n); mm = s.scratch('mm', N * 6).view(N, 3, 2); tmp = s.scratch('tmp', h * p.Wo * 3); ck('ahead: buffers'); img.copy_(p.pin[y0 * q:y1 * q], non_blocking=True); img = img.view(h, p.W, 3); ck('ahead: upload')
            if w != p.W: c = s.scratch('cut', h * w * 3).view(h, w, 3); c.copy_(img[:, x0:x1]); img = c
            s.k.pp32(img, tmp, p.pv, mm, *t, s.lut, p.Ho, p.Wo)
            if s.policy: m = mm.view(N // 4, 4, 3, 2).short(); p.rg = (m[..., 1].amax(1) - m[..., 0].amin(1)).amax(1).to('cpu', non_blocking=True)       # pixel range of every 32x32 token, largest channel
            ck('ahead: launch'); p.ev = torch.cuda.Event(); p.ev.record(); ck('ahead: event')

    def finish(s, p, stream, pins=None):
        p.ev.synchronize(); stream.wait_event(p.ev); p.pv.record_stream(stream); p.keep = None
        if pins is not None: pins.put(p.pin); p.pin = None
        if s.policy: ink = (p.rg > s.thr).view(p.Ho // 32, p.Wo // 32); k = s.keep_set(ink, *s.v); p.keep = k.view(-1).nonzero()[:, 0]
        return p
