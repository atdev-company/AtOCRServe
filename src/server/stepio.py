"""Accept phase of a decode step: python side of stepio.cu (one instance per engine)"""
import ctypes, torch
from pathlib import Path
R = Path(__file__).resolve().parents[2]; SO = R/'src/server/build_stepio/libstepio.so'; P, I = ctypes.c_void_p, ctypes.c_int; bf = torch.bfloat16
class Acc(ctypes.Structure): _fields_ = [(n, P) for n in 'ids yt tok out len act nout hist hn lim stamp eos'.split()] + [(n, I) for n in 'B T L RL HC ne os'.split()]
class Ctx(ctypes.Structure): _fields_ = [(n, P) for n in 'k v w c s len dk dv'.split()] + [(n, I) for n in 'B T RL'.split()] + [('J', P), ('C', I)]
class Slots(ctypes.Structure): _fields_ = [(n, P) for n in 'tok len delta plen culn lim hist hn stamp act eos'.split()] + [(n, I) for n in 'ne HC RL C'.split()]
class StepIO:
    def __init__(s):
        assert SO.stat().st_mtime >= (R/'src/server/stepio.cu').stat().st_mtime, 'stepio.cu is newer than its library'; s.l = ctypes.CDLL(str(SO)); assert s.l.sio_sizes() == ctypes.sizeof(Acc) * 1000000 + ctypes.sizeof(Ctx) * 1000 + ctypes.sizeof(Slots)
    def go(s, f, a): rc = f(ctypes.byref(a), P(torch.cuda.current_stream().cuda_stream)); assert rc == 0, rc
    def accept(s, e, ids, yt):
        """e: engine view.  ids, yt [B, T] int64; updates tok, len, act, out, nout, hist, hn, stamp"""
        i64, i32 = torch.int64, torch.int32; B, T = e.B, e.T; assert ids.shape == yt.shape == (B, T) and ids.is_contiguous() and yt.is_contiguous() and all(t.dtype == i64 for t in (ids, yt, e.tok, e.out, e.eos_t)) and all(t.dtype == i32 for t in (e.len, e.nout, e.hist, e.hn, e.lim, e.stamp)) and e.act.dtype == torch.bool
        s.go(s.l.sio_accept, Acc(*[t.data_ptr() for t in (ids, yt, e.tok, e.out, e.len, e.act, e.nout, e.hist, e.hn, e.lim, e.stamp, e.eos_t)], B, T, e.L, e.RL, e.hist.stride(0), e.eos_t.numel(), e.out.stride(0)))
    def admit(s, e, jobs, np_):
        """jobs [pages, 7] int64 on the GPU: address of the first token, slot, prompt length, delta, image rows, length limit, more than one token wanted"""
        s.go(lambda a, st: s.l.sio_admit(P(jobs.data_ptr()), np_, a, st), Slots(*[t.data_ptr() for t in (e.tok, e.len, e.delta, e.plen, e.culn, e.lim, e.hist, e.hn, e.stamp, e.act, e.eos_t)], e.eos_t.numel(), e.hist.stride(0), e.RL, e.D.C))
    def ctxp(s, e, k, v, w, dk, dv, jobs, np_):
        """as ctx(), rows = the last C prompt rows of every page of the group"""
        assert k.shape == v.shape == (np_ * e.D.C, 1024) and k.is_contiguous() and v.is_contiguous() and k.dtype == v.dtype == bf; s.go(s.l.sio_ctx, Ctx(*[t.data_ptr() for t in (k, v, w, e.rc, e.rs, e.len, dk, dv)], np_, 1, e.RL, jobs.data_ptr(), e.D.C))
    def ctx(s, e, k, v, w, dk, dv):
        """k, v [B T, 1024] bf16 = outputs of the drafter's k / v projection, w [128] fp32 weight of the k norm; before accept(): uses the old len"""
        assert k.shape == v.shape == (e.B * e.T, 1024) and k.is_contiguous() and v.is_contiguous() and k.dtype == v.dtype == dk.dtype == dv.dtype == bf and w.dtype == e.rc.dtype == e.rs.dtype == torch.float32 and e.rc.shape[1] == 128 and dk.shape == dv.shape == (e.B, e.RL, 8, 128) and dk.is_contiguous()
        s.go(s.l.sio_ctx, Ctx(*[t.data_ptr() for t in (k, v, w, e.rc, e.rs, e.len, dk, dv)], e.B, e.T, e.RL, None, 0))
