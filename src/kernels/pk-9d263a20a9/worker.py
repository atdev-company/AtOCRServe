"""Prefill worker on the hand-built kernels: same signature, queues and result tuples as src/pf_worker.py, so the server can switch by importing `worker` from here.
Differences: no HF model, up to ZB_PAGES pages per forward (default 4, whatever is waiting is taken), no torch.compile warm-up. x['keep'] (dropped blank tokens) is honoured if the preprocessing sets it."""
import os, sys, io, base64, queue, threading


def worker(wid, inq, outq, ackq, hold, model, kw, feat, C, img_id):
    import torch
    from PIL import Image
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from transformers import AutoProcessor
    from prefill import NativePrefill, IMG
    from zbk import pad16
    torch.set_grad_enabled(False); assert img_id == IMG; torch.set_num_threads(int(os.environ.get('ZB_THREADS', 1)))   # on a busy machine every parallel CPU region waits for the slowest of 24 threads
    NP, MT, MX = int(os.environ.get('ZB_PAGES', 4)), int(os.environ.get('ZB_MAX_TOKENS', 14000)), int(os.environ.get('ZB_MAX_PATCHES', 44000))
    pr = AutoProcessor.from_pretrained(model); pf = NativePrefill(model, MX, MT, NP, feat=tuple(feat), C=C); held = {}; prepq = queue.Queue(maxsize=2 * NP)

    def prep():   # CPU preprocessing on side threads, overlapped with the GPU
        torch.set_grad_enabled(False)
        while True:
            rid, url, txt, pre = inq.get()
            im = Image.open(io.BytesIO(base64.b64decode(url.split(',', 1)[1]))); im.load(); im = im.convert('RGB')
            prompt = pr.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': txt}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            x = pr(text=[prompt], images=[im], return_tensors='pt', **kw); x = {k: x[k] for k in ('input_ids', 'pixel_values', 'image_grid_thw')}
            if pre: x['input_ids'] = torch.cat([x['input_ids'], torch.tensor([pre], dtype=x['input_ids'].dtype)], 1)   # prompt + tokens generated so far
            prepq.put((rid, x))

    for _ in range(2): threading.Thread(target=prep, daemon=True).start()
    def launch(batch):   # queues the forward and copies of its results on the stream; own storage per page, because the kernel buffers are reused by the next batch
        h = pf.start([x for _, x in batch]); cl = [([(ty, a.contiguous().clone(), b.contiguous().clone()) for ty, a, b in o[0]], o[4].clone(), o[5].clone()) for o in h['out']]; return batch, h, cl, torch.cuda.current_stream().record_event()

    def deliver(q):
        batch, h, cl, ev = q; out = pf.finish(h); ev.synchronize()
        if h['bad']: pf.v.bad.zero_(); pf.m.bad.zero_(); print(f'prefill worker {wid}: attention score overflow in or before batch {[r for r, _ in batch]}', file=sys.stderr, flush=True)
        for (rid, _), o, (lys, Hl, Hi) in zip(batch, out, cl): r = (lys, o[1], o[2], o[3], Hl, Hi); held[rid] = r; outq.put((rid, wid, r))

    outq.put(('ready', wid)); nxt = pend = None   # pend: the batch the GPU is working on. The next batch is prepared and launched before pend is waited for, so the GPU does not idle in between
    while True:
        if nxt is None:
            try: nxt = prepq.get(block=pend is None)
            except queue.Empty: deliver(pend); pend = None; continue   # nothing waiting: hand over the results at once
        batch = [nxt]; nxt = None; t, p = pad16(batch[0][1]['input_ids'].shape[1]), pad16(batch[0][1]['pixel_values'].shape[0])
        while len(batch) < NP:   # take what is already waiting, never wait for more
            try: r = prepq.get_nowait()
            except queue.Empty: break
            t += pad16(r[1]['input_ids'].shape[1]); p += pad16(r[1]['pixel_values'].shape[0])
            if t > MT or p > MX: nxt = r; break
            batch.append(r)
        while True:   # free results the decode process has copied
            try: held.pop(ackq.get_nowait(), None)
            except queue.Empty: break
        if pend and len(held) + len(pend[0]) + len(batch) > hold: deliver(pend); pend = None   # never wait for acknowledgements with an undelivered batch
        while len(held) and len(held) + len(batch) > hold: held.pop(ackq.get(), None)
        q = launch(batch)
        if pend: deliver(pend)
        pend = q
