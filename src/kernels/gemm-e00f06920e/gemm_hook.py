"""Hook-up of dropin.py for the views of src/zb/system (ladder.View / hooks.HView), works with the hooks gdnz, gdnz5, head, attnz, attnf, attnf2, attnx, accept or without them.
    import gemm_hook; gemm_hook.attach(view)                 after the view has been built, before its warm-up steps and graph capture
    gemm_hook.attach(view, drafter=True)                     also merges the drafter's q/k/v products and fuses its MLP;  body=False: the drafter only
Only instance attributes are set (_verify, _draft_rope, _ctxkv); classes and other views stay untouched. The bodies are hooks.HView._verify, SpecDecoder._ctxkv and SpecDecoder._draft_rope with the products replaced."""
import types, torch, torch.nn.functional as F
from spec_engine import SP, FEAT, bf
import dropin, zg2 as Z


def verify(s):
    B, T, Q = s.B, s.T, s.bp; Rw = B * T; ids = torch.cat([s.tok[:, None], s.drafts[:, :T - 1]], 1); h = s.emb[ids].view(Rw, 1024).contiguous(); ob = torch.zeros(Rw, 2048, device='cuda', dtype=bf); feats = []; o = None      # zeros: gdnz skips idle slots
    for i, (y, ty) in enumerate(zip(s.ly, s.types)):
        x = Q.norm_in(h, o, y)
        if i in FEAT[:-1]: feats.append(h.clone().view(B, T, 1024))               # h is now the output of layer i - 1
        if ty == 'linear_attention':
            if getattr(s, 'gz', None) is not None: s.gz.verify(y['z'], x, ob)
            else: SP.gdnv(x, T, y['conv'], y['cw'], y['A'], y['dt'], y['gn'], y['S'], y['LK'], y['LD'], y['W'], y['C'], s.plen, y['TG'], ob, s.Pp, s.RS, s.stage); y['_x'] = x
        elif getattr(s, 'az', None) is not None: s.az.step(y['a'], x, ob)          # hooks attnz / attnf: reads the prefix, appends the T new rows, skips idle slots
        else:
            SP.attnpreT8(x, y['qn'], y['kn'], s.ct, s.st, s.len, s.delta, T, s.Qb, y['K'], y['V'], y['K8'], y['V8'], y['KS'], y['VS'])
            a, lse = s.PA(s.Qb.view(Rw * 4, 2, 256), y['K8'], y['V8'], s.len, KS=y['KS'], VS=y['VS']); SP.attnmix(a, lse, s.Qb, y['K'], y['V'], s.len, T, x, ob, 1)
        o = Q.mlp(ob, h, y)
    n = Q.final_norm(h, o, s.norm); feats.append(n.view(B, T, 1024)); yt = s.fhead(n).view(B, T) if s.fhead is not None else F.linear(n, s.head).argmax(-1).view(B, T); return ids, yt, torch.cat(feats, -1)


def ctxkv(s, fz, pos):
    D = s.D; cs = (s.rc[pos][:, None], s.rs[pos][:, None]); r = []
    for i, l in enumerate(D.layers): k, v = s.DP.ctxkv(i, s._rms(fz, s.dw['ly'][i][1])); r.append((s._rope(l.kn(k.reshape(-1, l.h, l.hd)), cs), v.reshape(-1, l.h, l.hd)))
    return r


def draft(s):
    D, B, C, K = s.D, s.B, s.D.C, s.Kb; x = D.mask.expand(B, K, -1).clone(); x[:, 0] = D.emb[s.tok]; x = x + D.pos[:K]
    bp = (s.len[:, None] + torch.arange(K, device='cuda')).view(-1); cs = (s.rc[bp][:, None], s.rs[bp][:, None]); bi = torch.arange(B, device='cuda')[:, None]; brow = (s.len[:, None] + torch.arange(K, device='cuda')) % s.RL
    s.stamp[bi, brow] = (s.len[:, None] + torch.arange(K, device='cuda')).int(); mask = ((s.stamp >= (s.len - C)[:, None]) & (s.stamp < (s.len + K)[:, None]))[:, None, None]
    for i, l in enumerate(D.layers):
        w1, wc, w2 = s.dw['ly'][i]; a = s._rms(x, w1).view(B * K, -1); q, k, v = s.DP.qkv(i, a); q = s._rope(l.qn(q.reshape(-1, l.h, l.hd)), cs).view(B, K, l.h, l.hd).transpose(1, 2)
        s.dk[i][bi, brow] = s._rope(l.kn(k.reshape(-1, l.h, l.hd)), cs).view(B, K, l.h, l.hd); s.dv[i][bi, brow] = v.reshape(B, K, l.h, l.hd)
        o = F.scaled_dot_product_attention(q, s.dk[i].transpose(1, 2), s.dv[i].transpose(1, 2), attn_mask=mask); x = x + l.o(o.transpose(1, 2).reshape(B, K, -1))
        xa = D.xa[i]; qq = xa.qn(xa.q(s._rms(x, s.dw['xa'][i])).view(B * K, xa.kvh, xa.h // xa.kvh, xa.hd)).transpose(1, 2).reshape(-1, xa.kvh, xa.hd); k8, ks, v8, vs = s.img8[i]; oo = s.XA(qq, k8, v8, ks, vs, s.cuk, s.culn)
        x = x + xa.o(oo.view(B * K, xa.h // xa.kvh, xa.kvh, xa.hd).transpose(1, 2).reshape(B, K, xa.h * xa.hd)); x = x + s.DP.mlp(i, s._rms(x, w2).view(B * K, -1)).view(B, K, -1)
    hid = s._rms(x[:, 1:s.T], s.dw['norm']); dh = getattr(s, 'dhd', None)
    s.drafts[:, :s.T - 1].copy_(dh(hid.reshape(-1, 1024)).view(B, s.T - 1) if dh is not None else s.dvid[(hid @ s.dhead.t()).argmax(-1)])


def attach(v, drafter=False, choice=None, body=True):
    if body: v.bp = dropin.BodyProducts(v.B * v.T, v.ly, choice=choice); v._verify = types.MethodType(verify, v)
    if drafter:
        assert v.D.rope and v.D.img and v.Kb == v.T and v.xa8, 'drafter variant: rope drafter with image attention in int8, block length = T (its K/V rows go straight into the ring)'
        v.DP = dropin.DraftProducts(v.D, v.B * v.Kb, v.B * v.T); v._draft_rope = types.MethodType(draft, v); v._ctxkv = types.MethodType(ctxkv, v)
    return v


def forced(M):   # tests: zg5 for every product of the body, whatever the choice table says
    best = {('in', 1024): (4, 27, 1, 1, 4), ('in', 512): (2, 54, 1, 1, 4), ('in', 256): (1, 108, 1, 1, 4)}; c = {}
    for u, (K, N, e) in dropin.BodyProducts.UNITS.items():
        ps = [p[1:] for p in Z.plans(M, K, N, e) if len(p) == 6]; sl = [p for p in ps if p[2] > 1 and p[4] == 4]
        c[u] = dict(impl='slices', plan=sl[0], nostag=0, norm='resn') if u.endswith('+norm') and sl else dict(impl='zg', plan=best.get((u, M), ps[0]), nostag=0, norm='resn')
    return {str(M): c}


def attach8(v, recipe=None, cal=True):   # int8 line (another output!): int8 body products (dropin8.py), everything else of the step unchanged. cal: calibrated weights (recipe of the line), False = plain rounding of the bf16 weights
    import dropin8 as D8; X = globals().setdefault('_X8', {})
    if not X: X['C'] = torch.load(D8.data('i8_constants.pt'), map_location='cpu')
    if cal and 'cal' not in X: X['cal'] = D8.calibrated(D8.data('i8_gptq.pt'))
    v.bp = D8.Body8(v.B * v.T, v.ly, X['C'], recipe, cal=X['cal'] if cal else None); v._verify = types.MethodType(verify, v); return v
