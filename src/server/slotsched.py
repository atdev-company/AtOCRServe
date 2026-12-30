"""Host side of the one-process server, without any GPU code: slots, rungs, completion flags that arrive late, compaction, loop bursts.

The backend launches GPU work in order on one time line and must not block, except in wait() and fetch():
  prefill([(req, b), ..]) pages -> slots; the slots are live for every later step
  step(size)             one decode step over slots [0, size)
  flags() -> handle      copy of the live flags as they are after everything launched so far
  wait(handle) -> [B]    host waits for that copy
  move(src, dst)         copy whole slots (src stop being live)
  fetch(slots) -> list   results of finished slots; must not wait for steps launched later
  burst(slots)           optional: check long copied segments for looping slots (the backend decides which of them qualify)
Rules that keep it correct: a slot is reused only after a flag copy taken at or after its first step says it is not live; slots are moved only when no step is in flight."""
import heapq, time


class Scheduler:
    def __init__(s, B, sizes, backend, lag=1, cap=12, burst_every=0, group=1, step_first=True):
        """cap: pages admitted per tick at most;  group: wait until this many slots are free (fewer if fewer pages wait): the prefill of 6 pages in one pass costs little more
        than that of 4 alone, and a slot that idles for a few steps costs 1 % of the decode part (bench/zb_system_sim4.py)"""
        assert max(sizes) == B; s.B, s.sizes, s.be, s.lag, s.cap, s.be_every, s.group = B, sorted(sizes), backend, lag, cap, burst_every, group; s.step_first = step_first
        s.slots = [None] * B; s.free = list(range(B)); s.step_no = 0; s.inflight = []; s.live = 0; s.moves = s.compactions = 0; s.log = []; s.test_moves = set()      # test_moves: step numbers at which every live slot is moved to a free one (test of be.move; kernels stay the same)

    def size_for(s, hi): return next(z for z in s.sizes if z >= hi)

    def due(s, k, pend): return bool(s.be_every) and (k % s.be_every == 0 or (not pend and s.live <= 16 and k % 8 == 0))       # is there a burst before step k?

    def collect(s):
        """Take the oldest flag copy; returns [(req, result)] of requests that ended by then."""
        k, h = s.inflight.pop(0); act = s.be.wait(h); done = [(b, x) for b, x in enumerate(s.slots) if x is not None and x[1] <= k and not act[b]]
        if not done: return []
        res = s.be.fetch([b for b, _ in done])
        for b, _ in done: s.slots[b] = None; heapq.heappush(s.free, b); s.live -= 1
        return [(x[0], r) for (_, x), r in zip(done, res)]

    def drain(s):
        out = []
        while s.inflight: out += s.collect()
        return out

    def tick(s, pend):
        """pend: list of waiting requests (consumed from the front).  Launches prefills + one step; returns finished [(req, result)]."""
        out = []; adm = []; n_adm = 0
        go = len(s.free) >= min(s.group, len(pend))
        n = min(len(s.free), len(pend), s.cap); n -= n % s.group if n > s.group and len(pend) >= s.group else 0      # whole groups: with 7 free slots, 6 pages and then a single one cost 13 ms and an empty card more than waiting for the next group (46 times per run, 2026-12-22)
        while go and len(adm) < n: b = heapq.heappop(s.free); adm.append((pend.pop(0), b))
        def admit():
            for r, b in adm: s.slots[b] = (r, s.step_no); s.live += 1         # flags of steps before this one say nothing about the new request
            s.be.prefill(adm)
        if adm and not (s.live and s.step_first): n_adm = len(adm); admit(); adm = []
        # step_first: launch the step of the running slots before the prefill, so that the card is busy while the host prepares the page group (it took 16 ms of empty card per group before)
        if not s.live: return s.drain()
        if s.step_no in s.test_moves:
            out += s.drain(); src = [b for b, x in enumerate(s.slots) if x is not None][:len(s.free)]; dst = [heapq.heappop(s.free) for _ in src]; s.test_moves.discard(s.step_no)
            if src:
                s.be.move(src, dst); s.moves += len(src)
                for x, y in zip(src, dst): s.slots[y] = s.slots[x]; s.slots[x] = None; heapq.heappush(s.free, x)
            if not s.live:
                if adm: admit()          # the group has already left the queue
                return out
        hi = max(b for b, x in enumerate(s.slots) if x is not None) + 1; size = s.size_for(hi)
        if not pend and not adm and s.size_for(s.live) < size:             # the live requests fit a smaller rung: move the stragglers down, with nothing in flight
            out += s.drain()
            if not s.live: return out
            size = s.size_for(s.live); src = [b for b in range(size, s.B) if s.slots[b] is not None]
            if src:
                dst = [heapq.heappop(s.free) for _ in src]; s.be.move(src, dst); s.moves += len(src); s.compactions += 1
                for x, y in zip(src, dst): s.slots[y] = s.slots[x]; s.slots[x] = None; heapq.heappush(s.free, x)
            size = s.size_for(max(b for b, x in enumerate(s.slots) if x is not None) + 1)
        if s.due(s.step_no, pend): s.be.burst([b for b, x in enumerate(s.slots) if x is not None])
        s.be.step(size); s.inflight.append((s.step_no, s.be.flags(s.due(s.step_no + s.lag + 1, pend)))); s.step_no += 1; s.log.append((round(time.time(), 4), s.live, size, len(adm) or n_adm))      # match lengths only where the next burst will read them
        if adm: admit()
        while len(s.inflight) > s.lag: out += s.collect()
        return out
