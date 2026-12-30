"""One-process OCR server (docs/zero/system.md): no MPS, no worker processes, no IPC, one GPU time line.
  host  : HTTP thread -> pool (JSON, base64, PNG -> pinned uint8)                               pages.py
  GPU   : [resize ... ahead of time on a side stream]  [prefill -> slot]*  [decode graph of the current rung]  [loop burst every 4th step]
  state : one Parent (B slots) + a ladder of CUDA graphs over it                                 ladder.py
  order : slots, rungs, late completion flags, compaction                                        slotsched.py (tested on the CPU: bench/zb_system_schedtest.py)
Same HTTP API as src/server.py.   python one.py --port 8300 --B 256 --prefill native --drop 10:1:f --loops 1
--prefill hf --B 256 (or --B 128 --rungs 128:4:1, same kernels) reproduces the tokens of src/server.py --B 256 --T 4."""
import sys, os, json, time, argparse, threading, queue, asyncio
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R/'src'), str(R/'src/server')]; os.environ.setdefault('KV8', '1')
ap = argparse.ArgumentParser(); A = ap.add_argument
A('--port', type=int, default=8300); A('--drafter', default='DR_onp4'); A('--B', type=int, default=256); A('--maxtok', type=int, default=4096); A('--pcap', type=int, default=4352); A('--icap', type=int, default=4096)
A('--maxpix', type=int, default=36, help='largest image file in million pixels; 36 takes A4 at 600 dpi.  Costs 114 MB of pinned host memory per million (38 buffers)'); A('--workers', type=int, default=6, help='host threads for JSON / base64 / PNG'); A('--cap', type=int, default=12, help='pages admitted per decode step at most'); A('--group', type=int, default=6, help='admit when this many slots are free'); A('--ahead', type=int, default=12, help='waiting pages preprocessed on the GPU ahead of time')
A('--rungs', default='', help='slots:T:streams,...  default: the ladder of ladder.py up to B'); A('--prefill', default='hf', choices=('hf', 'native', 'student')); A('--pf8', default='', help='int8 products in the exact prefill, e.g. 1,7 (text mode, vision mode; needs the prefill release int8-1): a line of its own'); A('--fixed', type=int, default=1, help='products of page loading in fixed shapes, so that a slot does not depend on its page group; 0: products over exactly the rows of the group, as up to new8; 2: without the minimum of 4,096 rows, as in i1 (both for tests only)'); A('--fch', type=int, default=4096, help='attnf: rows per chunk on rungs of 32 slots and fewer'); A('--ckpt', default='start', help='student: ema_bf16.pt of the trainer, or start'); A('--exit', type=int, default=8, help='student: text layer at which the image rows leave'); A('--sint8', default='', help='student: file with the int8 steps; empty: bf16 products'); A('--pages', type=int, default=6, help='native: pages per prefill pass')
A('--fit', default='', help='border:height, e.g. 64:14: cut off blank paper beyond 64 pixels around the content and reduce pages whose letters are taller than 14 pixels (fit.py); changes the input, therefore off by default'); A('--reread', type=int, default=0, help='with --loops 2: a page that was ended because its text repeats without end is read again up to this many times, each time at a slightly different scale; the first reading that ends by itself is the answer, if none does the first text'); A('--drop', default='', help='token-dropping policy of src/zb_prefill.py, e.g. 10:1:f; empty: exact full page'); A('--burst_first', type=int, default=512, help='bursts: tokens of the first copied segment, doubled up to --burst_most while everything is accepted'); A('--burst_most', type=int, default=2048); A('--fastload', type=int, default=1, help='1: load a page group with one product over all feature rows and one launch for the slot entries (hooks accept, attnx, attnz or attnf)'); A('--eps', type=float, default=.003, help='hook attnf: rounds of 16 rows below this share of the attention weight are read as one mean row'); A('--step_first', type=int, default=1, help='1: launch the step of the running pages before the next prefill, 0: after it'); A('--trace', type=int, default=0, help='1: GPU time line per kind of work into --stats'); A('--threads', type=int, default=2, help='CPU threads of torch: with the default (24 here) every tiny tensor operation of the prefill preparation pays for waking them, about 10 ms of host time per page'); A('--mpatch', type=int, default=60000, help='native prefill buffers: patches and padded tokens per forward; six large pages need 72000 and 21500'); A('--mtok', type=int, default=19000); A('--nowait', type=int, default=1); A('--slotio', type=int, default=1, help='1: load page groups and move burst states with the kernels of slotio.cu (needs --hooks gdnz)'); A('--ctx', type=int, default=0, help='1: last prompt rows at their true positions in the drafter context'); A('--loops', type=int, default=0, help='1: loop bursts (native only), every token as without them.  2 (10x line): a page that only repeats itself (512 tokens, 4 periods) is stopped, stop_reason loop'); A('--detect', type=int, default=128, help='bursts: matching tokens that count as a loop'); A('--burst_every', type=int, default=16, help='bursts: decode steps between two passes'); A('--hooks', default='', help='replacements inside the decode step (hooks.py): split,gdnz,head'); A('--stats', default=''); a = ap.parse_args()
assert not a.loops or a.prefill == 'native' or (a.prefill == 'student' and a.loops == 2), '--loops 1 needs --prefill native, --loops 2 native or student'
import torch, numpy as np
from concurrent.futures import ThreadPoolExecutor
from aiohttp import web
from spec_engine import bf
from engine import MODEL
from drafter import Drafter, FEAT
import fast_prefill
from ladder import Parent, Ladder
from slotsched import Scheduler
from pages import Decoder, Prompt, Prep
from pfill import HFBackend, NativeBackend
from prebuilt import prebuilt
from loops import loop_end, count_end
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
from safetensors.torch import load_file
torch.set_grad_enabled(False); pc = time.perf_counter; sys.setswitchinterval(2e-4)      # a precaution without a measured effect: next to the real front end work at 60 pages/s the launching thread waits 0.15 ms per tick for the interpreter lock with either interval (bench/zb_system_giltest.py)
torch.set_num_threads(a.threads); torch._dynamo.config.recompile_limit = 256; torch._dynamo.config.accumulated_recompile_limit = 4096       # default 8 variants per function: with eight rungs the later ones silently ran the drafter uncompiled
pr = AutoProcessor.from_pretrained(MODEL); tok = pr.tokenizer; cfg = AutoConfig.from_pretrained(MODEL); eos = json.load(open(MODEL + '/generation_config.json'))['eos_token_id']; eos = eos if isinstance(eos, list) else [eos]; EOS = set(eos); IMG = cfg.image_token_id; types = cfg.text_config.layer_types
sd = {k: v.cuda() for k, v in load_file(MODEL + '/model.safetensors').items()}; hf = None
if 'lm_head.weight' not in sd: assert cfg.tie_word_embeddings, 'no lm_head.weight in the model file'; sd['lm_head.weight'] = sd['model.language_model.embed_tokens.weight']      # tied weights are stored once
if a.prefill == 'hf': hf = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=bf, attn_implementation='sdpa').cuda().eval(); fast_prefill.patch(); assert (hf.generation_config.eos_token_id if isinstance(hf.generation_config.eos_token_id, list) else [hf.generation_config.eos_token_id]) == eos
emb, head = (hf.get_input_embeddings().weight, hf.lm_head.weight) if hf else (sd['model.language_model.embed_tokens.weight'], sd['lm_head.weight'])      # the native prefill needs no HF model
ck = dict(json.load(open(R/'models/drafter/config.json')), state={k: v for f in sorted((R/'models/drafter').glob('*.safetensors')) for k, v in load_file(f).items()}); da = ck['args']; D = Drafter(emb, head, torch.tensor(ck['vocab']), K=da['K'], L=da['L'], img=da.get('img', False), rope=da.get('rope', False)).cuda().eval()
D.load_state_dict(ck['state'], strict=False); KM = [int(k) for k in da.get('kmix', '').split(',') if k]; kbs = lambda T: min([k for k in KM if k >= T], default=None)
RG = [tuple(map(int, x.split(':'))) for x in a.rungs.split(',') if x] or [r for r in Ladder.RUNGS if r[0] <= a.B]; TM = max(r[1] for r in RG)
L = -(-(a.pcap + a.maxtok + 4 * TM + 64) // 256) * 256; ready = threading.Event(); pend = queue.Queue(); stats = dict(done=0, gen=0, steps=0, pages=0, error='')


def answer(r, h):           # pool thread: cut at EOS / length, detokenise, hand over to the HTTP loop
    ids = h[:min(r.maxtok, getattr(r, 'cut', 1 << 30))].tolist(); e = next((i for i, t in enumerate(ids) if t in EOS), None); why = 'length' if e is None and not hasattr(r, 'cut') else 'stop'; ids = ids if e is None else ids[:e + 1]
    text = tok.decode([t for t in ids if t not in EOS], skip_special_tokens=True); n = getattr(r, 'nth', 0); stats['gen'] += len(ids)
    o = dict(id='x', object='chat.completion', model='m', choices=[dict(index=0, message=dict(role='assistant', content=text), finish_reason=why, token_ids=ids, **(dict(stop_reason='loop') if hasattr(r, 'cut') else {}))], usage=dict(prompt_tokens=r.P, completion_tokens=len(ids), total_tokens=r.P + len(ids)))
    if n and e is not None: o['choices'][0]['readings'] = n + 1
    if hasattr(r, 'race'): race(r, n, o if e is not None else None); return
    if e is None and hasattr(r, 'cut') and n < a.reread:
        r.first = getattr(r, 'first', None) or o; ks = [n + 1]
        if n == 0 and a.reread > 1 and stats.get('live', a.B) <= a.B // 4: ks = list(range(1, a.reread + 1)); r.race = dict(got={k: 0 for k in ks}, over=False)          # few pages left: room for all further readings at the same time (one after the other they were half of the extra time of a batch)
        stats['reread'] = stats.get('reread', 0) + len(ks); [rpool.submit(reread, r, k) for k in ks]; return
    if n and e is None: o = r.first          # no reading ended by itself: the first text
    elif n: stats['rescued'] = stats.get('rescued', 0) + 1
    finish(r, o)
def race(r, n, o):          # further readings at the same time: the answer is the one that would have won one after the other, so it does not depend on which of them is faster
    with rows_l:
        z = r.race; z['got'][n] = o          # 0: still running, None: did not end by itself
        if z['over']: return
        k = next((k for k, x in sorted(z['got'].items()) if x is not None), None)
        if k is not None and z['got'][k] == 0: return          # an earlier reading may still win
        z['over'] = True
    if k is not None: stats['rescued'] = stats.get('rescued', 0) + 1
    finish(r, z['got'][k] if k is not None else r.first)
def finish(r, o): stats['done'] += 1; r.loop.call_soon_threadsafe(r.fut.set_result, o)
def reread(r, k):           # thread of its own: it may have to wait for an image buffer
    try:
        if hasattr(r, 'race') and r.race['over']: return
        p = dec.again(r, k); p.loop, p.fut, p.first = r.loop, r.fut, r.first
        if hasattr(r, 'race'): p.race = r.race
        pend.put(p)
    except BaseException:
        import traceback; traceback.print_exc(); sys.stderr.flush()
        if hasattr(r, 'race'): race(r, k, None)
        else: finish(r, r.first)          # the first text is still an answer

def deliver(r, h):          # an error in answer() must reach the client: the pool would swallow it and the request would wait for ever (2026-12-23)
    try: answer(r, h)
    except BaseException as e: import traceback; traceback.print_exc(); sys.stderr.flush(); r.loop.call_soon_threadsafe(r.fut.set_exception, RuntimeError(f'{type(e).__name__}: {e}'))


class Trace:                # --trace 1: time line of the main stream from timed events: how long each kind of work lasts on the GPU, and how long the stream was empty (or did small work) before it
    def __init__(s): s.ev = []
    def mark(s, k): e = torch.cuda.Event(enable_timing=True); e.record(); s.ev.append((k, e))
    def wrap(s, o, name, kind):
        f = getattr(o, name)
        def g(*a, **k): s.mark('<' + kind); r = f(*a, **k); s.mark('>' + kind); return r
        setattr(o, name, g)
    def report(s):
        torch.cuda.synchronize(); t, n = {}, {}
        for (k0, e0), (k1, e1) in zip(s.ev, s.ev[1:]): k = k1[1:] if k1[0] == '>' else f'before {k1[1:]}'; t[k] = t.get(k, 0.) + e0.elapsed_time(e1) / 1e3; n[k] = n.get(k, 0) + 1
        return {k: (round(v, 3), n[k]) for k, v in t.items()}
    def events(s): z = s.ev[0][1] if s.ev else None; return [[k0[1:], round(z.elapsed_time(e0), 2), round(e0.elapsed_time(e1), 3)] for (k0, e0), (k1, e1) in zip(s.ev, s.ev[1:]) if k0[0] == '<' and k1 == '>' + k0[1:]]      # every single piece of work: [kind, start ms, length ms]; 'prefills' in the same file names the size of each prefill


class Clock:                # host seconds per activity; 'wait' and 'prefill' include waiting for the GPU, the others are pure host work
    def __init__(s): s.t, s.n, s.last = {}, {}, pc()
    def __call__(s, k): n = pc(); s.t[k] = s.t.get(k, 0.) + n - s.last; s.n[k] = s.n.get(k, 0) + 1; s.last = n


class GPU:                  # backend of slotsched.Scheduler
    def __init__(s, P, LD, pb, prep, pins, loops):
        s.P, s.LD, s.pb, s.prep, s.pins, s.loops = P, LD, pb, prep, pins, loops; s.side = torch.cuda.Stream(); pin = lambda t: [torch.zeros(P.B, dtype=t).pin_memory() for _ in range(6)]; s.act, s.mlh = pin(torch.bool), pin(torch.int32); s.k = 0; s.ml = None; s.ck_ = Clock(); s.nb = [torch.zeros(1, dtype=torch.int32).pin_memory() for _ in range(6)] if hasattr(pb, 'nbad') else None
        s.S = None; s.stops = dict(checked=0, stopped=0, counted=0); s.pfs = []; s.hnh = pin(P.hn.dtype); s.hn = None; s.seen = {}      # pages and image patches of every prefill call
        if a.loops: s.ck = prebuilt('zbcopy_sys', R/'src/server/build_copym/zbcopy_sys.so', [R/'src/server/copym.cu']); s.mg = torch.zeros(P.B, device='cuda', dtype=torch.int32); s.dr = torch.zeros(P.B, 1, device='cuda', dtype=torch.int32)
    def prefill(s, adm):
        cs = torch.cuda.current_stream(); i = 0; s.ck_('loop'); st = a.prefill == 'student'
        if st:              # the size of a page is known only with its keep set
            for r, _ in adm: hasattr(r, 'ev') or s.prep.start(r); s.prep.finish(r, cs, s.pins)
        while i < len(adm):
            g = [adm[i]]; i += 1
            while i < len(adm) and len(g) < s.pb.max_pages and s.pb.fits([r for r, _ in g] + [adm[i][0]]): g.append(adm[i]); i += 1
            for r, _ in [] if st else g:
                if not hasattr(r, 'ev'): s.prep.start(r)
                s.prep.finish(r, cs, s.pins)
            s.ck_('prep'); s.pfs.append((len(g), sum(r.Ho * r.Wo // 256 for r, _ in g))); out = s.pb.run([r for r, _ in g]); s.prep.release([r for r, _ in g]); s.ck_('prefill')
            for (r, b), res in zip(g, out):
                rows, ni = (res['rows'], 0) if st else (res[3], len(res[5])); assert rows + r.maxtok + 8 * TM < L and ni <= a.icap, ('prompt too long', rows, ni)
                r.P = s.pb.usage(r) if st else rows; r.pv = None; stats['pages'] += 1
                if s.loops: s.loops.forget(b)
                s.seen.pop(b, None)
            s.P.load_group([(b, res, r.maxtok) for (r, b), res in zip(g, out)], feats=(s.pb.pf.D, s.pb.pf.cut) if a.fastload and hasattr(s.pb, 'pf') and not st else None); s.ck_('load')
    def step(s, size): s.ck_('loop'); s.LD.run(s.LD.index(size)); stats['steps'] += 1; s.ck_('step')
    def flags(s, want=True):      # want: the next burst reads the match lengths of this step (the search over all slots costs about 0.5 ms)
        k = s.k % 6; s.k += 1; s.act[k].copy_(s.P.act, non_blocking=True)
        if a.loops and want: s.ck.copym(s.P.hist, s.P.hn, s.mg, s.dr, min(256, 2 * a.detect)); s.mlh[k].copy_(s.mg, non_blocking=True); s.hnh[k].copy_(s.P.hn, non_blocking=True)
        if s.nb is not None: s.nb[k].copy_(s.pb.nbad, non_blocking=True)
        ev = torch.cuda.Event(); ev.record(); s.ck_('flags'); return ev, k, want
    def wait(s, h):
        s.ck_('loop'); h[0].synchronize(); s.ml, s.hn = (s.mlh[h[1]].numpy().copy(), s.hnh[h[1]].numpy().copy()) if a.loops and h[2] else (None, None); r = s.act[h[1]].numpy().copy(); n = int(s.nb[h[1]]) if s.nb is not None else 0
        if n > s.pb.overflows: s.pb.overflows = n; print('native prefill: attention score overflow', file=sys.stderr, flush=True)
        s.ck_('wait'); return r
    def move(s, src, dst):
        s.P.move(torch.tensor(src, device='cuda'), torch.tensor(dst, device='cuda'))
        if s.loops: [s.loops.forget(b) for b in src + dst]
        [s.seen.pop(b, None) for b in src + dst]
        if a.loops == 2: s.ml = None          # flags from before the move belong to the old places: no check in this tick
    def fetch(s, bs):       # side stream: does not wait for graphs already queued; idle slots never touch their history below hn
        with torch.cuda.stream(s.side): b = torch.tensor(bs, device='cuda'); n = s.P.hn[b].tolist(); H = s.P.hist[b].cpu().numpy()       # count first: a running slot only appends, so everything below n is final
        s.ck_('fetch'); return [h[:k] for h, k in zip(H, n)]
    def burst(s, slots):
        if s.ml is None: return
        if a.loops == 2: slots = [b for b in slots if s.S.slots[b][1] < s.S.step_no - s.S.lag]      # fetch() does not wait for queued work: a page admitted after the step whose flags are used may not be loaded yet, its slot would still show the text of the page before it
        for b in slots if a.reread > 1 else ():          # a reading whose page has its answer already gives its slot back
            r = s.S.slots[b] and s.S.slots[b][0]
            if r and hasattr(r, 'race') and r.race['over'] and not hasattr(r, 'cut'): r.cut = 1; s.P.act[b:b + 1] = False
        s.ck_('loop'); c = [b for b in slots if s.ml[b] >= (a.detect if a.loops == 1 else 256)]
        if c and a.loops == 1: s.loops.run(c)
        elif c:             # 10x line: end the page where the repetition rule first held (loops.loop_end); the slot is freed through the usual flags
            for b, h in zip(c, s.fetch(c)):
                r = s.S.slots[b] and s.S.slots[b][0]; z = loop_end(h.astype(np.int64)) if r is not None and not hasattr(r, 'cut') else None; s.stops['checked'] += 1      # slots: (request, step of admission)
                if z: r.cut = z[0]; s.P.act[b:b + 1] = False; s.stops['stopped'] += 1
        if a.loops == 2:    # counting without end: long texts are looked at every 256 tokens, on the host
            c = [b for b in slots if s.hn[b] >= 1024 and s.hn[b] - s.seen.get(b, 0) >= 256 and s.S.slots[b] and not hasattr(s.S.slots[b][0], 'cut')][:48]
            for b, h in zip(c, s.fetch(c) if c else []):
                s.seen[b] = len(h); z = count_end(h.astype(np.int64))
                if z: s.S.slots[b][0].cut = z; s.P.act[b:b + 1] = False; s.stops['counted'] += 1
        s.ck_('burst')


def engine():
    torch.set_grad_enabled(False); t0 = pc(); say = lambda x: print('%s: %.0f s, %.1f GB' % (x, pc() - t0, torch.cuda.memory_allocated() / 2**30), flush=True)
    hk = [h for h in a.hooks.split(',') if h]
    if hk and a.fixed == 0: import hooks; hooks.HParent.QI = hooks.HParent.QC = 0
    if hk and a.fixed == 2: import hooks; hooks.HParent.QM = 0
    if hk: import hooks; P = hooks.HParent(sd, types, a.B, L, D, eos=eos, icap=a.icap, T=TM, hooks=hk, eps=a.eps, fch=a.fch); LD = Ladder(P, kbs, RG, view=hooks.HView); say('hooks %s %s' % (hk, hooks.versions))
    else: P = Parent(sd, types, a.B, L, D, eos=eos, icap=a.icap, T=TM); LD = Ladder(P, kbs, RG)
    P.ctxpos = bool(a.ctx)
    if a.slotio and getattr(P, 'gz', None) is not None: from slotio import SlotIO; P.io = SlotIO()
    assert P.io is not None or not {'gdnz5', 'gdnz6', 'gdnz7', 'attnf', 'attnf2'} & set(hk), 'gdnz5 and attnf need --slotio 1: the PyTorch burst reader does not know their layouts'
    if P.io and a.fastload and a.ctx and {'accept', 'attnx'} <= set(hk): P.tables()
    say('ladder %s, slotio %s, ctx %s' % (RG, P.io is not None, P.ctxpos)); pt = Prompt(pr, IMG)
    if a.prefill == 'student':
        from stu import StudentBackend; from atocr.infer import AIO_PROMPT_V4STD12 as TXT; assert {'accept', 'attnx'} <= set(hk) and {'attnz', 'attnz4', 'attnz8', 'attnf', 'attnf2'} & set(hk) and P.io, 'the student needs the hooks accept, attnx and one of attnz / attnz4 / attnz8 / attnf / attnf2'
        pb = StudentBackend(MODEL, a.ckpt, a.exit, pt, TXT, a.pages, a.mpatch, a.mtok, int8=a.sint8 or None)
    else: pb = HFBackend(hf, FEAT, D.C, pt, a.drop, compile=os.environ.get('PFCOMPILE', '1') == '1') if a.prefill == 'hf' else NativeBackend(MODEL, FEAT, D.C, pt, a.pages, a.mpatch, a.mtok, wait=not a.nowait, int8=a.pf8)
    prep = Prep(pb.policy if a.prefill == 'student' else a.drop); prep.px.most = a.ahead + 3 * a.pages; warm = getattr(pb, 'warm', None); lp = None      # pixel buffers of 57 MB: pages prepared ahead and two groups; when none is free the resize waits for the reader of the oldest one on the GPU
    if a.loops == 1: from loops import Loops; lp = Loops(P, pb.pf, det=a.detect, first=a.burst_first, most=a.burst_most)
    g = GPU(P, LD, pb, prep, dec.pins, lp); prep.ck = g.ck_; S = Scheduler(a.B, [r[0] for r in LD.r], g, lag=1, cap=a.cap, group=a.group if a.prefill != 'hf' else 1, burst_every=a.burst_every if a.loops else 0, step_first=bool(a.step_first)); g.S = S; tr = Trace() if a.trace else None
    if tr: tr.wrap(LD, 'run', 'step'); tr.wrap(pb.pf, 'launch' if a.prefill == 'student' else 'forward', 'prefill'); tr.wrap(P, 'load_group', 'load'); tr.wrap(P, 'move', 'move'); lp and tr.wrap(lp, 'launch', 'burst pass')
    if tr and a.trace > 1: tr.wrap(g, 'flags', 'flags'); hasattr(pb.pf, 'prepare_pages') and tr.wrap(pb.pf, 'prepare_pages', 'pf tables')      # --trace 2: what lies between a step and the prefill behind it: flags | (waiting for the resize) | tables, gathers, rotations | stacking of the pixels = before prefill
    S.test_moves = {int(x) for x in os.environ.get('TEST_MOVES', '').split(',') if x}; torch.cuda.synchronize(); say('ready, %d CPU threads' % torch.get_num_threads()); ready.set(); wait = []
    while True:
        if not S.live and not S.inflight and not wait:
            if a.stats and S.log: open(a.stats, 'w').write(json.dumps(dict(steps=S.log, moves=S.moves, compactions=S.compactions, loops=lp.stat if lp else dict(g.stops, reread=stats.get('reread', 0), rescued=stats.get('rescued', 0)) if a.loops else None, host_s={k: round(v, 3) for k, v in g.ck_.t.items()}, host_n=g.ck_.n, gpu=tr.report() if tr else None, prefills=g.pfs, events=tr.events() if tr else None)))
            wait.append(pend.get()); g.ck_.last = pc()       # idle: block for work
        while True:
            try: x = pend.get_nowait(); wait.insert(0, x) if hasattr(x, 'nth') else wait.append(x)          # another reading goes first: its client waits already
            except queue.Empty: break
        g.ck_('loop')
        for r in wait[:a.ahead]:
            if not hasattr(r, 'ev'): prep.start(r); warm and warm(r); g.ck_('ahead: warm')
        g.ck_('ahead')
        for r, h in S.tick(wait): dpool.submit(deliver, r, h)
        stats['live'] = S.live
        if a.loops: stats['loops'] = lp.stat if lp else g.stops


def guard():
    try: engine()
    except BaseException as e: import traceback; stats['error'] = repr(e); traceback.print_exc(); sys.stderr.flush(); os._exit(1)


assert not a.reread or a.loops == 2, '--reread needs --loops 2'
dec = Decoder(a.ahead + a.workers + a.cap + 10, a.maxtok, a.maxpix * 10**6, a.fit, keep=bool(a.reread)); pool = ThreadPoolExecutor(a.workers); dpool = ThreadPoolExecutor(2); rpool = ThreadPoolExecutor(1)
rows_c, rows_l, ptok = {}, threading.Lock(), Prompt(AutoProcessor.from_pretrained(MODEL), IMG)      # a tokenizer of its own: that of the engine thread is not shared
def take(body):      # pool thread: decode and check in ONE job.  Two jobs per request stop the server under load: all workers wait in the decoder for image buffers whose owners wait for a worker (found by the server test with 128 requests, 2026-12-23)
    r = dec(body)
    try:
        with rows_l:      # prompt tokens besides the image, counted once per text
            if r.text not in rows_c: len(rows_c) > 4096 and rows_c.clear(); rows_c[r.text] = len(ptok.ids(r.text, 0))
            t = rows_c[r.text]
        n = r.Ho * r.Wo // 1024
        if n > a.icap or n + t + r.maxtok + 8 * TM >= L: raise ValueError(f'page too large: {n} image tokens (limit {a.icap}, about {a.icap * 1024 / 1e6:.1f} million pixels); {n + t} prompt tokens and max_tokens {r.maxtok} together must stay below {L - 8 * TM}; scale the image down or start the server with larger --icap and --pcap')
    except BaseException: dec.pins.put(r.pin); raise
    return r
async def chat(q):      # until new11 / i5 a wrong request was answered with 500 and a page above the limit ended the whole server
    loop = asyncio.get_running_loop(); body = await q.read()
    try: r = await loop.run_in_executor(pool, take, body)
    except Exception as e: return web.json_response(dict(error=dict(message=(str(e) if str(e).startswith(('page too large', 'image file too large')) else f'the last message needs one image as a base64 data address and a text; {type(e).__name__}: {e}')[:400], type='invalid_request_error', code=400)), status=400)
    r.loop = loop; r.fut = loop.create_future(); pend.put(r)
    try: return web.json_response(await r.fut)
    except RuntimeError as e: return web.json_response(dict(error=dict(message=str(e)[:400], type='server_error', code=500)), status=500)
async def health(q): return web.Response(status=200 if ready.is_set() else 503, text='ok')
async def metrics(q): return web.json_response(stats)
if __name__ == '__main__':
    threading.Thread(target=guard, daemon=True).start(); app = web.Application(client_max_size=64 * 2**20); app.add_routes([web.post('/v1/chat/completions', chat), web.get('/health', health), web.get('/metrics', metrics)]); web.run_app(app, host='127.0.0.1', port=a.port, print=None)
