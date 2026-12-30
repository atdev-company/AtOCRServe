"""Loop bursts: a request whose last tokens repeat an earlier passage gets a long copied segment checked in ONE pass of the text-prefill kernels
(NativeLM of src/zb/prefill-kernels) that starts from the slot's own state.  Every token is still the model's own greedy choice.  docs/zero/system.md 2.4"""
import numpy as np, torch
from pfill import nowait
bf = torch.bfloat16


def match(h, W=256):
    """h: known tokens.  Longest common suffix (<= W) of h with an earlier prefix h[:j]; latest j on ties -> (length, j).  Same rule as src/zb/drafting/copym.cu"""
    n = len(h); c = np.flatnonzero(h[:n - 1] == h[n - 1]) + 1; best = (0, 0)
    for k in range(1, W + 1):                      # c: end positions whose last k tokens match
        if len(c): best = (k, int(c[-1]))
        c = c[c > k]; c = c[h[c - 1 - k] == h[n - 1 - k]] if k < n else c[:0]
        if not len(c): break
    return best


def full_match(h, W):
    """match() for the case the server needs: the last W tokens occur earlier -> latest j with h[j - W:j] equal to the end of h, else None.  40 x faster (the GPU waits meanwhile); equal on 4,125 real texts"""
    n = len(h)
    if n <= W: return None
    t = h[n - W:]; c = np.flatnonzero(h[W - 1:n - 1] == h[n - 1])[::-1]
    if len(c) > 8: c = c[h[c] == t[0]]; c = c[h[c + W // 2] == t[W // 2]]
    for e in c:
        if np.array_equal(h[e:e + W], t): return int(e) + W
    return None


def copies(h, j, k):
    """next k tokens if the passage that followed h[:j] goes on (periodic continuation)"""
    p = len(h) - j; return h[j + np.arange(k) % p]


def loop_end(h, X=512, K=4, W=256):
    """10x line: h = tokens so far.  If the text ends in a repetition of at least X tokens and K periods, return (number of tokens to keep, period): the text is cut where the rule first held, not where it was noticed.
    Only periods that the end of the text shows are tried (distances to earlier copies of its last W tokens), so a check costs microseconds; bench/zb_system_loopstop.py is the slow search over all periods that was scored."""
    n = len(h)
    if n < X + 1: return None
    w = min(W, n // 2); t = h[n - w:]; c = np.flatnonzero(h[w - 1:n - 1] == h[n - 1])[::-1][:4096]; best = None          # c + w - 1: earlier positions of the last token, nearest first
    for e in c:
        p = n - 1 - (e + w - 1)
        if p * K > n or (best is not None and p >= best[1] * 8): break
        if not np.array_equal(h[e:e + w], t): continue
        eq = h[p:] == h[:-p]; z = np.flatnonzero(~eq); s = int(z[-1]) + 1 if len(z) else 0; need = max(X, K * p)
        if len(eq) - s >= need: j = s + need + p; best = min(best, (j, p)) if best else (j, p)
        if best is not None and p >= X // K: break
    return best


def count_end(h, d0=15, dot=13, most=48):
    """Counting without end ("v804 v805 v806 ...", table rows that differ only in a running number): h = tokens so far, digits are the tokens d0..d0+9, dot = '.'.  If the text ends in at least 128 (short items: 256) equal items of at most
    `most` tokens and 1,024 tokens in all, in which every number stays the same or grows by the same step from item to item and at least one grows, return the number of tokens to keep: up to the item in which the rule first held.  No page has that many."""
    n = len(h)
    if n < 1024: return None
    d = (h >= d0) & (h <= d0 + 9); j = d.copy(); j[1:-1] |= (h[1:-1] == dot) & d[:-2] & d[2:]          # a decimal point between digits belongs to the number
    if j[-1]: e = np.flatnonzero(~j); h, d, j = h[:e[-1] + 1], d[:e[-1] + 1], j[:e[-1] + 1]          # the last number may be unfinished
    first = j & ~np.r_[False, j[:-1]]; keep = ~j | first; q = np.where(j, -1, h)[keep]; pos = np.flatnonzero(keep); m = len(q)          # every number is one item now
    for p in range(1, most + 1):
        K = 256 if p < 8 else 128
        if K * p > m: return None
        if q[m - 1] != q[m - 1 - p] or not np.array_equal(q[m - (K - 1) * p:], q[m - K * p:m - p]): continue
        bad = np.flatnonzero(q[p:] != q[:-p]); s = int(bad[-1]) + 1 if len(bad) else 0; R = (m - s) // p; s = m - R * p          # whole items from s on
        c = np.flatnonzero(q[s:s + p] == -1)
        if not len(c): continue          # no number: plain repetition, loop_end() has a rule for it
        V = np.array([[value(h, d, j, pos[s + r * p + k]) for k in c] for r in range(R)]); g = np.diff(V, axis=0); ok = np.abs(g - g[-1]).max(1) < 1e-6
        if not ok[-(K - 1):].all() or not np.abs(g[-1]).max() > 1e-9: continue
        b = np.flatnonzero(~ok); s += (int(b[-1]) + 1 if len(b) else 0) * p; R = (m - s) // p; need = next((r for r in range(K, R + 1) if (pos[s + r * p] if s + r * p < m else len(h)) - pos[s] >= 1024), None)
        if need is not None: return int(pos[s + need * p]) if s + need * p < m else len(h)
    return None


def value(h, d, j, i):
    e = i
    while e < len(j) and j[e]: e += 1
    return float(''.join(str(int(x) - 15) if y else '.' for x, y in zip(h[i:e], d[i:e])))


class Loops:
    def __init__(s, P, pf, det=128, first=512, grow=2, most=2048, max_slots=4, cool=8):      # a pass costs 9 ms + 8 us per row: few long ones (bench/zb_system_sim4.py)
        s.dev = P.tok.device; s.P, s.pf, s.det, s.first, s.grow, s.most, s.ms, s.cool = P, pf, det, first, grow, most, max_slots, cool; s.seg, s.off, s.n = {}, {}, 0; s.al = [y for y, ty in zip(P.ly, P.types) if ty != 'linear_attention']
        pf.m.argmax_rows() if hasattr(pf.m, 'head') else None      # builds the tiled lm_head once: 1 GB of scratch at start-up, not in the middle of serving
        s.stat = dict(passes=0, second=0, rows=0, tokens=0, tried=0, full=0); pf.m.want_int8(True); a = pf.m.a; s.ptr = {k: getattr(a, k) for k in ('K8', 'V8', 'KS', 'VS')}; s.int8(False)

    def int8(s, on):
        for k, v in s.ptr.items(): setattr(s.pf.m.a, k, v if on else None)          # int8 K/V rows are written only in burst passes

    def put(s, t): return t.pin_memory().to(s.dev, non_blocking=True) if s.dev.type == 'cuda' else t.to(s.dev)       # does not wait for the queue

    def forget(s, b): s.seg.pop(b, None); s.off.pop(b, None)       # slot b got a new request

    def run(s, slots):
        """slots: candidates (GPU match length >= det some steps ago).  Blocks until the launched steps are done."""
        P, m = s.P, s.pf.m; s.n += 1; slots = [b for b in slots if s.off.get(b, 0) <= s.n][:s.ms]
        if not slots: return
        idx = s.put(torch.tensor(slots)); M = torch.cat([torch.stack([getattr(P, k)[idx].int() for k in ('act', 'len', 'delta', 'hn', 'lim')], 1), P.hist[idx].int()], 1).cpu().numpy(); act, n0, dl, hn, lim = (M[:, i].tolist() for i in range(5)); H = M[:, 5:]; job = []      # one transfer: every wait for the GPU costs a round trip
        for i, b in enumerate(slots):
            if not act[i]: continue
            h = H[i, :hn[i]].astype(np.int64); j = full_match(h, s.det); L = min(s.seg.get(b, s.first), s.most, lim[i] - n0[i])
            if j is not None and L >= 16: job.append((b, i, h, np.concatenate([h[-1:], copies(h, j, L - 1)])))       # rows: the pending token, then L - 1 guesses
        if not job: return
        st = P.read_state([x[0] for x in job], [n0[x[1]] for x in job])
        kp = P.kv_prefix([(x[0], n0[x[1]]) for x in job]) if hasattr(P, 'kv_prefix') else [[(y['K8'][x[0]], y['V8'][x[0]], y['KS'][x[0]], y['VS'][x[0]]) for y in s.al] for x in job]
        pre = [dict(n0=n0[i], delta=dl[i], S=S, conv=c, kv=kv, ST=512, SU=256) for (b, i, _, _), (S, c), kv in zip(job, st, kp)]
        s.int8(True); tk = [torch.from_numpy(x[3]) for x in job]; y1 = s.go(tk, pre, True); a = []; y1 = torch.cat([y.long() for y in y1]).cpu().split([len(y) for y in y1])
        for t, y in zip(tk, y1): a.append((int((y[:-1] == t[1:]).long().cumprod(0).sum()), y))
        s.stat['passes'] += 1; s.stat['tried'] += len(job); s.stat['rows'] += sum(map(len, tk))
        if any(k + 1 < len(t) for (k, _), t in zip(a, tk)): s.go([t[:k + 1] for (k, _), t in zip(a, tk)], pre, False); s.stat['second'] += 1; s.stat['rows'] += sum(k + 1 for k, _ in a)       # rows after a miss would pollute the state
        s.int8(False); np_ = len(job); D = s.D; q = 0; io = getattr(P, 'io', None) if getattr(P, 'gz', None) is not None else None; gj, cj, pj, mj = [], [], [], []
        for p, ((b, i, h, t), (k, y)) in enumerate(zip(job, a)):
            n, e = k + 1, n0[i]; nx = int(y[k])
            if io is not None: gj += [io.gdn(P.gl[l]['z'], b, m.S[l * np_ + p], m.C[l * np_ + p], e + n, P.gz) for l in range(18)]; pj += [io.plain(x['a'], b, e, *(v[:n] for v in kv)) for x, kv in zip(s.al, m.kv8(p)) if 'a' in x]; mj += [io.meanjob(x['a'], b, max(0, (e >> 4) - 2), (e + n) >> 4) for x in s.al if 'NM' in x.get('a', ())]; cj += [io.words(v[:n], x[name][b, e:e + n]) for x, kv in zip(s.al, m.kv8(p)) if 'a' not in x for name, v in zip(('K8', 'V8', 'KS', 'VS'), kv)]
            else:
                for l in range(18): P.write_state(b, l, m.S[l * np_ + p], m.C[l * np_ + p], e + n)
                for x, kv in zip(s.al, m.kv8(p)):
                    for name, v in zip(('K8', 'V8', 'KS', 'VS'), kv): x[name][b, e:e + n] = v[:n]
            f = min(P.D.C, n); fz = P._fuse(D[q:q + f]); q += f; pos = torch.arange(e + n - f, e + n, device=s.dev); r = pos % P.RL
            for i_, (kk, vv) in enumerate(P._ctxkv(fz, pos)): P.dk[i_][b, r] = kk; P.dv[i_][b, r] = vv
            P.stamp[b] = torch.where((P.stamp[b] >= e - P.D.C) & (P.stamp[b] < e), P.stamp[b], torch.full_like(P.stamp[b], -10**6)); P.stamp[b, r] = pos.int()       # drop the block rows of the last draft
            new = s.put(torch.tensor(np.append(t[1:n], nx), dtype=torch.int32)); o = slice(b, b + 1); P.hist[b, hn[i]:hn[i] + n] = new; P.hn[o] = hn[i] + n; P.tok[o] = nx; P.len[o] = e + n; P.drafts[b] = 0; P.act[o] = nx not in P.eos and e + n < lim[i]      # slices: no blocking copies
            full = n == len(t); s.stat['tokens'] += n; s.stat['full'] += full; s.seg[b] = min(len(t) * s.grow, s.most) if full else s.first
            if not full: s.off[b] = s.n + s.cool
        if io is not None: io.load(gj); io.copy(cj); io.putz(pj); io.means(mj)          # GDN states and K/V rows of all slots of this pass: two launches

    def go(s, tk, pre, argmax):
        m = s.pf.m
        with nowait(): m.prepare(tk, prefix=pre)
        rows = torch.cat([torch.arange(max(0, len(t) - s.P.D.C), len(t)) + m.start[p] * 16 for p, t in enumerate(tk)]).int(); rows = s.put(rows); s.rows = rows; s.D = torch.empty(len(rows), len(s.pf.feat) * 1024, dtype=bf, device=s.dev)
        a = m.a; a.rows, a.nrows, a.D = rows.data_ptr(), len(rows), s.D.data_ptr()       # features of the last C rows, for the drafter's context ring
        if argmax: m.argmax_rows()
        s.launch(); return m.argmax() if argmax else None

    def launch(s): s.pf.m.run(None)
