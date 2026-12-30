"""Prefill backends.  run([page, ..]) -> one result tuple per page, the tuple src/pf_worker.py sends: (layers, first token, rope delta, P, last C feature rows, image feature rows).
HFBackend     : the model code of src/pf_worker.py, call by call (reference: tokens identical to src/server.py); with a policy it is zb_prefill.prefill, as in the accuracy runs.
NativeBackend : src/zb/prefill-kernels NativePrefill, several pages per pass."""
import contextlib, os, sys, torch
from pathlib import Path
R = Path(__file__).resolve().parents[2]; bf = torch.bfloat16


class HFBackend:
    max_pages = 1
    def __init__(s, hf, feat, C, prompt, policy='', compile=True):
        s.hf, s.feat, s.C, s.pt, s.policy, s.img = hf, feat, C, prompt, policy, hf.config.image_token_id
        if policy: sys.path.append(str(R/'src')); import zb_prefill; s.zb = zb_prefill
        if compile:                         # as in pf_worker: the fused kernels round differently from the eager ones, so this is part of the reference
            import torch._dynamo; torch._dynamo.config.cache_size_limit = max(256, torch._dynamo.config.cache_size_limit); lm, vis = hf.model.language_model, hf.model.visual
            for i, l in enumerate(lm.layers): lm.layers[i] = torch.compile(l, dynamic=True)
            for i, b in enumerate(vis.blocks): vis.blocks[i] = torch.compile(b, dynamic=True)

    def inputs(s, p):
        n = p.Ho * p.Wo // 1024; ids = torch.tensor([s.pt.ids(p.text, n)]); x = dict(input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=(ids == s.img).to(ids.dtype), image_grid_thw=torch.tensor([[1, p.Ho // 16, p.Wo // 16]]))
        x = {k: v.cuda() for k, v in x.items()}; x['pixel_values'] = p.pv; return x

    def run(s, ps):
        out = []
        for p in ps:
            x = s.inputs(p)
            if s.policy:
                o = s.zb.prefill(s.hf, x, s.policy); H = torch.cat([o['hs'][i][0] for i in s.feat], -1); assert p.keep is None or o['kept'] == len(p.keep), ('keep set differs from zb_prefill', o['kept'], len(p.keep))
                out.append((pack(o['cache']), int(o['logits'][0, -1].argmax()), o['delta'], o['P'], H[-s.C:].clone(), H[o['img']].clone())); continue
            o = s.hf(**x, use_cache=True, logits_to_keep=1, output_hidden_states=True); H = torch.cat([o.hidden_states[i][0] for i in s.feat], -1); ids = x['input_ids'][0]
            out.append((pack(o.past_key_values), int(o.logits[0, -1].argmax()), int(s.hf.model.rope_deltas.flatten()[0]), ids.shape[0], H[-s.C:].clone(), H[ids == s.img].clone()))
        return out


def pack(cache):            # src/pf_worker.py
    if isinstance(cache, list): return [(c[0], c[1].contiguous(), c[2].contiguous()) for c in cache]
    return [('g', l.conv_states[0].contiguous(), l.recurrent_states[0].contiguous()) if getattr(l, 'recurrent_states', None) and l.recurrent_states[0] is not None else ('a', l.keys.contiguous(), l.values.contiguous()) for l in cache.layers]


@contextlib.contextmanager
def nowait():
    """Inside, tensor.cuda() and torch.tensor(.., device='cuda') go through pinned memory and return at once.  The normal calls block until everything launched on the stream before them has finished, which leaves the
    GPU idle while the host prepares what comes next.  Order on the stream is unchanged, so the results are the same bits."""
    tc, tt = torch.Tensor.cuda, torch.tensor
    def cuda(t, *a, **k): return t if t.is_cuda else tc(t.contiguous().pin_memory(), non_blocking=True)
    def tensor(x, *a, device=None, **k): t = tt(x, *a, **k); return t if device is None or 'cuda' not in str(device) else cuda(t)
    torch.Tensor.cuda, torch.tensor = cuda, tensor
    try: yield
    finally: torch.Tensor.cuda, torch.tensor = tc, tt


class OnGPU:                # stands in for the logits: NativePrefill calls .argmax(-1).tolist(), which would wait for the whole forward; hand out GPU scalars instead
    def __init__(s, t): s.t = t
    def argmax(s, d): return OnGPU(s.t.argmax(d))
    def tolist(s): return list(s.t.unbind(0))


class NativeBackend:
    OLD, SAFE = ('pk-933d33266c', 'pk-e857eb5b15'), 13900            # padded tokens per forward in these versions: they read past the buffer `raw` when a forward fills nearly all of max_tokens (the author names 13,968); the four longest olmOCR pages together have 14,128
    def __init__(s, model, feat, C, prompt, max_pages=6, max_patches=60000, max_tokens=19000, wait=True, int8=''):
        assert int8 in ('', '1,7', '1,23'), ('int8 products (text, vision): 1,7 is form A, 1,23 form B2 of docs/zero/int8.md; the kernels would also accept others, e.g. 7,7, but with weights nobody has measured', int8)
        import os, vendor; d = vendor.path('pk'); s.version = vendor.check(d); assert not os.environ.get('ZB_PF_INT8'), 'int8 products are switched on by the option --pf8 only, so that every run records them'; kw = dict(int8=tuple(map(int, int8.split(',')))) if int8 else {}; print('prefill products:', f'int8 {int8}' if int8 else 'bf16', flush=True); sys.path.insert(0, str(d)); from prefill import NativePrefill; print('native prefill kernels:', s.version, flush=True)      # frozen copy, never the author's working directory
        s.pf = NativePrefill(model, max_patches, max_tokens, max_pages, feat=tuple(feat), C=C, **kw); s.pt, s.max_pages, s.MP, s.MT = prompt, max_pages, max_patches, min(max_tokens, s.SAFE) if s.version in s.OLD else max_tokens; s.overflows = 0; s.wait = wait; s.nbad = torch.zeros(1, dtype=torch.int32, device='cuda'); lg = s.pf.m.logits
        if not wait: s.pf.m.logits = lambda: OnGPU(lg())
    def fits(s, ps): pad = lambda n: -(-n // 16) * 16; return sum(pad(p.Ho * p.Wo // 256) for p in ps) <= s.MP and sum(pad(s.tensor(p.text, p.Ho * p.Wo // 1024).shape[1]) for p in ps) <= s.MT
    def tensor(s, text, n):      # the prompt with n image tokens, made once per image size (24 in the test set) and only read afterwards
        c = s.__dict__.setdefault('tcache', {}); k = (text, n)
        if k not in c:
            if len(c) > 512: c.clear()
            c[k] = torch.tensor([s.pt.ids(text, n)])
        return c[k]
    def warm(s, p):      # tables that depend on the page size only, made while the card is busy: with fitted pages nearly every page has a size of its own, and 2 to 3 ms per page were spent between the last step and the prefill (2026-12-23)
        s.tensor(p.text, p.Ho * p.Wo // 1024); s.pf.v.grid(p.Ho // 16, p.Wo // 16)
    def run(s, ps):
        assert s.fits(ps), ('page group too large for the prefill kernels', len(ps)); xs = []
        for p in ps:
            x = dict(input_ids=s.tensor(p.text, p.Ho * p.Wo // 1024), image_grid_thw=torch.tensor([[1, p.Ho // 16, p.Wo // 16]]), pixel_values=p.pv)
            if p.keep is not None: x['keep'] = p.keep
            xs.append(x)
        if not s.wait:
            with nowait(): r = s.pf(xs)
            s.nbad.add_(s.pf.v.bad.view(-1)[:1]).add_(s.pf.m.bad.view(-1)[:1]); s.pf.v.bad.zero_(); s.pf.m.bad.zero_(); return r      # read one step later, together with the completion flags
        r = s.pf(xs)
        if s.pf.v.bad.item() or s.pf.m.bad.item(): s.pf.v.bad.zero_(); s.pf.m.bad.zero_(); s.overflows += 1; print('native prefill: attention score overflow', file=sys.stderr, flush=True)
        return r
