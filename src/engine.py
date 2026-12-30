"""Fixed-slot decode engine (v0): every state lives on the GPU, one decode step is one CUDA graph."""
import os as _os; _os.environ["TORCH_CUDA_ARCH_LIST"] = _os.environ.get("OCR_ARCH", "8.0")   # A100 only (a multi-arch build takes 10+ min)
import os, torch, torch.nn.functional as F
from pathlib import Path
from torch.utils.cpp_extension import load
R = Path(__file__).resolve().parents[1]
MODEL = os.environ.get('MODEL_DIR') or str(R/'models/ocr')      # folder with the OCR model's weights
def ext(n): return load(n, [str(R/f'src/csrc/{n}.cu')], build_directory=str((R/'build'/n).mkdir(parents=True, exist_ok=True) or R/'build'/n), extra_cuda_cflags=['-O3', '--use_fast_math', '-std=c++20'] + _os.environ.get('OCR_NVCC', '').split(), extra_cflags=['-O3', '-std=c++20'])
GDN, ATT = ext('gdn_step'), ext('attn_step')
bf, f32 = torch.bfloat16, torch.float32
def rms(x, w): x = x.float(); return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w).to(bf)
def l2(x): x = x.float(); return x * torch.rsqrt((x*x).sum(-1, keepdim=True) + 1e-6)

class Decoder:
    def __init__(s, sd, types, slots, maxlen, klog=8, sdtype=f32, cut=float('inf'), nsplit=8, eos=(), count=False):
        d = 'cuda'; s.B, s.L, s.kl, s.cut, s.ns, s.types, s.eos = slots, maxlen, klog, cut, nsplit, types, eos
        g = lambda k: sd['model.language_model.' + k].to(d)
        s.emb = g('embed_tokens.weight'); s.head = sd['lm_head.weight'].to(d); s.norm = 1 + g('norm.weight').float()
        s.ly = []; B = slots; z = lambda *a, t=f32: torch.zeros(*a, device=d, dtype=t)
        for i, ty in enumerate(types):
            p = f'layers.{i}.'; y = dict(n1=1 + g(p+'input_layernorm.weight').float(), n2=1 + g(p+'post_attention_layernorm.weight').float(),
                gu=torch.cat([g(p+'mlp.gate_proj.weight'), g(p+'mlp.up_proj.weight')]), dn=g(p+'mlp.down_proj.weight'))
            if ty == 'linear_attention':
                q = p + 'linear_attn.'
                y.update(w=torch.cat([g(q+f'in_proj_{x}.weight') for x in ('qkv', 'z', 'b', 'a')]), o=g(q+'out_proj.weight'), cw=g(q+'conv1d.weight')[:, 0].float(),
                    A=-g(q+'A_log').float().exp(), dt=g(q+'dt_bias').float(), gn=g(q+'norm.weight').float(),
                    conv=z(B, 6144, 3, t=bf), S=z(B*16, 128, 128, t=sdtype), LK=z(B*16, max(klog, 1), 128), LD=z(B*16, max(klog, 1), 128), W=z(B*16, max(klog, 1)), C=torch.ones(B*16, device=d))
            else:
                q = p + 'self_attn.'
                y.update(w=torch.cat([g(q+f'{x}_proj.weight') for x in 'qkv']), o=g(q+'o_proj.weight'), qn=1 + g(q+'q_norm.weight').float(), kn=1 + g(q+'k_norm.weight').float(),
                    K=z(B, 2, maxlen, 256, t=bf), V=z(B, 2, maxlen, 256, t=bf))
            s.ly.append(y)
        s.tok = z(B, t=torch.long); s.len = z(B, t=torch.int32); s.delta = z(B, t=torch.int32); s.act = z(B, t=torch.bool); s.phase = z(1, t=torch.int32)
        s.PO = z(B*8*nsplit, 256); s.PL = z(B*8*nsplit); s.inv = 1 / (1e7 ** (torch.arange(0, 64, 2, device=d).float() / 64))
        s.cnt = z(1, t=torch.int32) if count else None; s.graph = None; s.ix = torch.arange(B, device=d)
        s.eos_t = torch.tensor(list(eos), device=d)

    def load_slot(s, b, cache, tok, delta):
        """cache: HF cache after prefill of one sequence"""
        for y, c, ty in zip(s.ly, cache.layers, s.types):
            if ty == 'linear_attention':
                y['conv'][b] = c.conv_states[0][0, :, -3:]; S = y['S'].view(s.B, 16, 128, 128); S[b] = c.recurrent_states[0][0].to(S.dtype)
                y['W'].view(s.B, -1)[b] = 0; y['C'].view(s.B, 16)[b] = 1
            else: n = c.keys.shape[2]; y['K'][b, :, :n] = c.keys[0]; y['V'][b, :, :n] = c.values[0]
        s.tok[b] = tok; s.len[b] = n; s.delta[b] = delta; s.act[b] = True

    def step(s):
        B = s.B; h = s.emb[s.tok]; pos = s.len.long().clamp(max=s.L - 1); n1 = (pos + 1).int()
        a = (s.len + s.delta).float()[:, None] * s.inv; a = torch.cat([a, a], -1); cos, sin = a.cos().to(bf)[:, None], a.sin().to(bf)[:, None]
        def rope(x):
            r, p = x[..., :64], x[..., 64:]; return torch.cat([r*cos + torch.cat([-r[..., 32:], r[..., :32]], -1)*sin, p], -1)
        for y, ty in zip(s.ly, s.types):
            x = F.linear(rms(h, y['n1']), y['w'])
            if ty == 'linear_attention':
                m, zg, b, a_ = x.split([6144, 2048, 16, 16], -1)
                c = torch.cat([y['conv'], m[..., None]], -1); y['conv'].copy_(c[..., 1:])
                m = F.silu((c.float() * y['cw']).sum(-1).to(bf)); q, k, v = m.view(B, 3, 16, 128).unbind(1)
                g = y['A'] * F.softplus(a_.float() + y['dt']); out = torch.empty(B*16, 128, device='cuda')
                GDN.gdn_step(y['S'], y['LK'], y['LD'], y['W'], y['C'], s.phase, (l2(q) * 128**-.5).contiguous(), l2(k).contiguous(), v.float().contiguous(), g.contiguous(), b.sigmoid().float().contiguous(), out, s.kl)
                o = out.to(bf).float(); o = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6)).to(bf).float() * y['gn']
                o = (o * F.silu(zg.reshape(-1, 128).float())).to(bf).view(B, 2048)
            else:
                qg, k, v = x.split([4096, 512, 512], -1); q, gate = qg.reshape(B, 8, 512).chunk(2, -1)
                q = rope(rms(q, y['qn'])); k = rope(rms(k.reshape(B, 2, 256), y['kn']))
                y['K'][s.ix, :, pos] = k; y['V'][s.ix, :, pos] = v.reshape(B, 2, 256)
                o = torch.empty(B, 8, 256, device='cuda'); ATT.attn_step(q.float().contiguous(), y['K'], y['V'], n1, s.PO, s.PL, o, s.ns, 1/16, s.cut, s.cnt)
                o = (o.to(bf) * torch.sigmoid(gate)).reshape(B, 2048)
            h = h + F.linear(o, y['o'])
            u, w = F.linear(rms(h, y['n2']), y['gu']).chunk(2, -1); h = h + F.linear(F.silu(u) * w, y['dn'])
        t = F.linear(rms(h, s.norm), s.head).argmax(-1)
        s.tok.copy_(torch.where(s.act, t, s.tok)); s.len.add_(s.act.int()); s.phase.copy_((s.phase + 1) % max(s.kl, 1))
        s.act.logical_and_(~torch.isin(s.tok, s.eos_t) & (s.len < s.L - 1))

    def mut(s):
        r = [s.tok, s.len, s.act, s.phase]
        for y in s.ly: r += [y[k] for k in ('conv', 'S', 'LK', 'LD', 'W', 'C') if k in y]
        return r
    def capture(s):
        sv = [x.clone() for x in s.mut()]; back = lambda: [x.copy_(v) for x, v in zip(s.mut(), sv)]
        for _ in range(3): s.step()
        back(); s.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(s.graph): s.step()
        back()
    def run(s): s.graph.replay() if s.graph else s.step()

FU = ext('fused')
class FusedDecoder(Decoder):
    """v1: same math and bf16 rounding points, about 9 kernels per layer instead of about 70."""
    def __init__(s, *a, **k):
        super().__init__(*a, **k); B = s.B; z = lambda *a, t=bf: torch.empty(*a, device='cuda', dtype=t)
        s.h, s.n, s.o, s.sw, s.Q, s.none = z(B, 1024), z(B, 1024), z(B, 2048), z(B, 3584), z(B, 8, 256, t=f32), z(0, t=f32)
        an = torch.arange(s.L + 64, device='cuda').float()[:, None] * s.inv; s.ct, s.st = an.cos().to(bf), an.sin().to(bf)
    def step(s):
        s.h.copy_(s.emb[s.tok]); n1 = (s.len.clamp(max=s.L - 1) + 1).int(); o = None
        for y, ty in zip(s.ly, s.types):
            FU.resnorm(s.h, o, y['n1'], s.n); x = F.linear(s.n, y['w'])
            if ty == 'linear_attention': FU.gdn(x, y['conv'], y['cw'], y['A'], y['dt'], y['gn'], y['S'], y['LK'], y['LD'], y['W'], y['C'], s.phase, s.o)
            else:
                FU.attnpre(x, y['qn'], y['kn'], s.ct, s.st, s.len, s.delta, s.Q, y['K'], y['V'])
                ATT.attn_step(s.Q, y['K'], y['V'], n1, s.PO, s.PL, s.none, s.ns, 1/16, s.cut, s.cnt); FU.attnpost(s.PO, s.PL, x, s.o, s.ns)
            FU.resnorm(s.h, F.linear(s.o, y['o']), y['n2'], s.n); FU.swiglu(F.linear(s.n, y['gu']), s.sw); o = F.linear(s.sw, y['dn'])
        FU.resnorm(s.h, o, s.norm, s.n); t = F.linear(s.n, s.head).argmax(-1)
        s.tok.copy_(torch.where(s.act, t, s.tok)); s.len.add_(s.act.int()); s.phase.copy_((s.phase + 1) % 8)
        s.act.logical_and_(~torch.isin(s.tok, s.eos_t) & (s.len < s.L - 1))

A2 = ext('attn2')
class DecoderV2(FusedDecoder):
    """v2: attention kernel with K/V read-ahead (attn2.cu); optional int8 KV with one scale per row."""
    def __init__(s, *a, kv8=False, nw=4, **k):
        k.setdefault('nsplit', 16 if a[2] <= 32 else 8); super().__init__(*a, **k); s.kv8, s.nw = kv8, nw; s.gdnf = FU.gdn; s.nextph = lambda p: (p + 1) % 8
        if kv8:
            s.ck, s.cv = (torch.empty(s.B, 2, 1, 256, device='cuda', dtype=bf) for _ in 'kv')
            for y in s.ly:
                if 'K' in y:
                    for n in 'KV': y[n] = None; y[n] = torch.zeros(s.B, 2, s.L, 256, device='cuda', dtype=torch.int8); y[n + 'S'] = torch.ones(s.B, 2, s.L, device='cuda')
    def load_slot(s, b, cache, tok, delta):
        if not s.kv8: return super().load_slot(b, cache, tok, delta)
        sv = [(y, y['K'], y['V']) for y in s.ly if 'K' in y]
        for y, c in zip(s.ly, cache.layers):
            if 'K' not in y: continue
            for nm, x in (('K', c.keys[0]), ('V', c.values[0])):
                x = x.float(); m = x.abs().amax(-1, keepdim=True) / 127; m = torch.where(m > 0, m, 1.); n = x.shape[1]
                y[nm][b, :, :n] = (x / m).round().to(torch.int8); y[nm + 'S'][b, :, :n] = m[..., 0]
            y['K'], y['V'] = torch.empty(s.B, 2, n, 256, device='cuda', dtype=bf), torch.empty(s.B, 2, n, 256, device='cuda', dtype=bf)
        super().load_slot(b, cache, tok, delta)
        for y, K, V in sv: y['K'], y['V'] = K, V
    def step(s):
        s.h.copy_(s.emb[s.tok]); pos = s.len.clamp(max=s.L - 1); n1 = (pos + 1).int(); o = None
        for y, ty in zip(s.ly, s.types):
            FU.resnorm(s.h, o, y['n1'], s.n); x = F.linear(s.n, y['w'])
            if ty == 'linear_attention': s.gdnf(x, y['conv'], y['cw'], y['A'], y['dt'], y['gn'], y['S'], y['LK'], y['LD'], y['W'], y['C'], s.phase, s.o)
            else:
                FU.attnpre(x, y['qn'], y['kn'], s.ct, s.st, s.len, s.delta, s.Q, *((s.ck, s.cv) if s.kv8 else (y['K'], y['V'])))
                if s.kv8: A2.qcol(s.ck, s.cv, pos, y['K'], y['V'], y['KS'], y['VS'])
                A2.attn2(s.Q, y['K'], y['V'], y.get('KS', s.none), y.get('VS', s.none), n1, s.PO, s.PL, s.ns, 1/16, s.nw); FU.attnpost(s.PO, s.PL, x, s.o, s.ns)
            FU.resnorm(s.h, F.linear(s.o, y['o']), y['n2'], s.n); FU.swiglu(F.linear(s.n, y['gu']), s.sw); o = F.linear(s.sw, y['dn'])
        FU.resnorm(s.h, o, s.norm, s.n); t = F.linear(s.n, s.head).argmax(-1)
        s.tok.copy_(torch.where(s.act, t, s.tok)); s.len.add_(s.act.int()); s.phase.copy_(s.nextph(s.phase))
        s.act.logical_and_(~torch.isin(s.tok, s.eos_t) & (s.len < s.L - 1))

class DecoderV3(DecoderV2):
    """v3: GDN fold step reads and writes the state once (fused.cu gdn2). Log size cycles 1..7."""
    def __init__(s, *a, **k): super().__init__(*a, **k); s.gdnf = FU.gdn2; s.nextph = lambda p: p % 7 + 1
