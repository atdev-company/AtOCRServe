"""One launch for the state of a whole group of slots: job tables for slotio.cu.  The host never waits: the table goes through pinned memory, and tensors freed afterwards are only reused behind the launch (same stream)."""
import ctypes, torch
from pathlib import Path
R = Path(__file__).resolve().parents[2]; SO = R/'src/server/build_slotio/libslotio.so'; bf = torch.bfloat16
class SlotIO:
    def __init__(s):
        cu = R/'src/server/slotio.cu'; assert SO.stat().st_mtime >= cu.stat().st_mtime, 'slotio.cu is newer than its library'; s.l = ctypes.CDLL(str(SO))
    def go(s, name, rows, *extra):
        if not len(rows): return
        t = (torch.from_numpy(rows) if hasattr(rows, 'flags') else torch.tensor(rows, dtype=torch.int64)).pin_memory().cuda(non_blocking=True); rc = getattr(s.l, name)(ctypes.c_void_p(t.data_ptr()), len(rows), *(ctypes.c_int(int(x)) for x in extra), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert rc == 0, (name, rc)
    # one job each
    def gdn(s, z, b, S, C, n, gz):
        """slot b of one layer (z: buffers of GdnzState.layer), S [16, 128, 128] fp32, C [6144, 3] bf16, n committed tokens"""
        assert S.dtype == torch.float32 and S.shape == (16, 128, 128) and S.is_contiguous() and C.dtype == bf and C.shape == (6144, 3) and C.is_contiguous() and 3 <= n and gz.KL <= 32
        p = lambda k: 0 if z[k] is None else z[k][b * (1 if k == 'CV' else 16):].data_ptr()
        if 'RC' in z: return [p('SH'), p('SL'), p('RC'), p('LK'), p('LD'), p('LW'), p('CV'), p('HB'), S.data_ptr(), C.data_ptr(), n, gz.CR, gz.KL]      # gdnz5: 12-bit codes and scales
        return [p('SH'), p('SL'), p('LK'), p('LD'), p('LW'), p('CV'), p('HB'), S.data_ptr(), C.data_ptr(), n, gz.CR, gz.KL]
    def rows8(s, x, q, sc):
        """x [2, n, w] bf16 (any strides in the first two dimensions) -> q [n.., 2, w] int8, sc [n.., 2] fp32"""
        assert x.dtype == bf and x.stride(2) == 1 and x.shape[2] in (128, 256) and q.dtype == torch.int8 and q.shape[1:] == (2, x.shape[2]) and q.is_contiguous() and sc.is_contiguous() and len(q) >= x.shape[1] and len(sc) >= x.shape[1]; return [x.data_ptr(), q.data_ptr(), sc.data_ptr(), x.shape[1], x.stride(0), x.stride(1), x.shape[2]]
    def words(s, src, dst):
        n = src.numel() * src.element_size(); assert src.shape == dst.shape and src.dtype == dst.dtype and src.is_contiguous() and dst.is_contiguous() and n % 4 == 0 and src.data_ptr() % 4 == 0 and dst.data_ptr() % 4 == 0; return [src.data_ptr(), dst.data_ptr(), n // 4]
    # K/V rows of attnz2 (a: K8, V8, SC of one layer, first dimension = slots)
    def rowsz(s, x, a, b, v):
        """x [2, n, 256] bf16 -> rows 0 .. n of slot b, v = 0: K, 1: V"""
        L, w = a['K8'].shape[2:]; assert x.dtype == bf and x.stride(2) == 1 and x.shape[2] == w in (128, 256) and x.shape[1] <= L and a['K8'].shape[1:] == (2, L, w) and a['V8'].shape[1:] == (2, L // 16, w // 32, 32, 16) and a['SC'].shape[1:] == (2, L, 2)
        return [x.data_ptr(), a['V8' if v else 'K8'][b].data_ptr(), a['SC'][b].data_ptr(), x.shape[1], x.stride(0), x.stride(1), L, v, w]
    def plain(s, a, b, e, k, v, ks, vs):
        """rows e .. e + n of slot b as plain rows k, v [n, 2, 256] int8, ks, vs [n, 2] (either direction: getz, putz)"""
        n, L = k.shape[0], a['V8'].shape[2] * 16; assert e + n <= L and k.shape == v.shape == (n, 2, 256) and ks.shape == vs.shape == (n, 2) and all(t.is_contiguous() for t in (k, v, ks, vs)) and k.dtype == v.dtype == torch.int8 and ks.dtype == vs.dtype == torch.float32
        if 'NM' in a: return [*(a[x][b].data_ptr() for x in ('KH', 'KL', 'V8', 'SK', 'SV')), k.data_ptr(), v.data_ptr(), ks.data_ptr(), vs.data_ptr(), n, L, e]      # attnf
        return [a['K8'][b].data_ptr(), a['V8'][b].data_ptr(), a['SC'][b].data_ptr(), k.data_ptr(), v.data_ptr(), ks.data_ptr(), vs.data_ptr(), n, L, e]
    # launches
    def quantz(s, jobs): s.go('sio_quantz', jobs, max((j[3] for j in jobs), default=0))
    def getz(s, jobs): f = len(jobs) > 0 and len(jobs[0]) == 12; s.go('sio_getf' if f else 'sio_getz', jobs, max((j[9 if f else 7] for j in jobs), default=0))
    def putz(s, jobs): f = len(jobs) > 0 and len(jobs[0]) == 12; s.go('sio_putf' if f else 'sio_putz', jobs, max((j[9 if f else 7] for j in jobs), default=0))
    def rowsf(s, x, a, b, v):
        """attnf: x [2, n, 256] bf16 -> rows 0 .. n of slot b, v = 0: K (nibble planes), 1: V (tiles)"""
        L = a['V8'].shape[2] * 16; assert x.dtype == bf and x.stride(2) == 1 and x.shape[2] == 256 and x.shape[1] <= L; return [x.data_ptr(), a['V8' if v else 'KH'][b].data_ptr(), 0 if v else a['KL'][b].data_ptr(), a['SV' if v else 'SK'][b].data_ptr(), x.shape[1], x.stride(0), x.stride(1), L, v]
    def meanjob(s, a, b, r0, r1): return [*(a[x][b].data_ptr() for x in ('V8', 'SV', 'VM', 'SM', 'NM')), r0, r1, a['V8'].shape[2] * 16]      # attnf: mean rows of the rounds r0 .. r1 of slot b, counter = r1
    # the job's length tells the layout (12 / 13: gdnz2 / gdnz5; 10 / 12: attnz2 / attnf)
    def load(s, jobs): s.go('sio_load5' if len(jobs) and len(jobs[0]) == 13 else 'sio_load', jobs)
    def read(s, jobs): s.go('sio_read5' if len(jobs) and len(jobs[0]) == 13 else 'sio_read', jobs)
    def quantf(s, jobs): s.go('sio_quantf', jobs, max((j[4] for j in jobs), default=0))
    def means(s, jobs): jobs = [j for j in jobs if j[6] > j[5]]; s.go('sio_means', [[*map(int, j)] for j in jobs], int(max((-(-j[6] // 16) * 16 - j[5] for j in jobs), default=0)))      # up to the end of the last tile of mean rows
    def quant(s, jobs): s.go('sio_quant', jobs, max((j[3] for j in jobs), default=0))
    def copy(s, jobs): s.go('sio_copy', jobs, max((j[2] for j in jobs), default=0))
