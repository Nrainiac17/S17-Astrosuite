"""
multistack.py - AutoStakkert-style stacking of planetary / lunar / solar recordings.

  method "global"  every frame is aligned as a whole (planet centre of gravity, or phase correlation of the
                   surface), the best `keep_pct` % are averaged.
  method "map"     Multiple Alignment Points: a grid of small alignment points (APs) is laid over a reference image.
                   For every frame and every AP the local shift (batched FFT phase correlation) and the local
                   quality are measured. Each AP keeps its own best `keep_pct` % frames, and the result is rebuilt
                   by warping every frame with a smooth displacement field and blending with per-AP windows, so
                   seeing distortions across a wide field (Moon, Sun, even Jupiter) are corrected locally.

Performance: frames are decoded by one reader thread with bounded read-ahead and analysed by a thread pool
(OpenCV and numpy FFTs release the GIL); decoded frames are kept in a RAM cache (`buffer_mb`) so later passes do
not re-read the recording. Conventions: "shift" s of a frame = displacement of its content relative to the
reference, so the aligned frame is frame(x + s) (cv2.remap with map = x + s).

No GUI code. Depends on numpy, OpenCV and frame_io.
"""
from __future__ import annotations

import math
import os
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import cv2
import numpy as np

from frame_io import Source, luma

try:
    from numpy.lib.stride_tricks import sliding_window_view
except ImportError:  # pragma: no cover
    sliding_window_view = None


class StackCancelled(Exception):
    pass


class _NullCtx:
    def log(self, msg): pass
    def progress(self, frac): pass
    def check(self): pass


@dataclass
class StackConfig:
    method: str = "map"            # "global" | "map"
    align: str = "planet"          # "planet" (centre of gravity) | "surface" (phase correlation)
    keep_pct: float = 25.0         # % of the best frames kept (per AP for MAP)
    prefilter_pct: float = 80.0    # % of the frames that enter the analysis (worst ones are dropped first)
    ap_size: int = 64              # alignment point size in px
    ap_overlap: float = 0.5        # fraction by which neighbouring APs overlap
    min_bright: float = 0.10       # an AP needs a reference brighter than this fraction of the maximum
    ref_frames: int = 10           # best frames averaged into the reference
    search: int = 12               # largest local shift (px) accepted per AP
    min_conf: float = 3.0          # phase-correlation z-score below which an AP shift is ignored (shift 0)
    quality: str = "laplace"       # "laplace" | "gradient"
    refine: bool = True            # surface alignment: re-align against the refined reference once
    normalize: bool = True         # equalise the brightness of the frames
    workers: int = 0               # 0 = all cores
    buffer_mb: int = 1024          # RAM frame cache

    def validate(self) -> "StackConfig":
        self.method = self.method if self.method in ("global", "map") else "map"
        self.align = self.align if self.align in ("planet", "surface") else "planet"
        self.quality = self.quality if self.quality in ("laplace", "gradient") else "laplace"
        self.keep_pct = float(min(100.0, max(1.0, self.keep_pct)))
        self.prefilter_pct = float(min(100.0, max(5.0, self.prefilter_pct)))
        self.ap_size = int(min(256, max(16, self.ap_size)))
        self.ap_size += self.ap_size % 2
        self.ap_overlap = float(min(0.9, max(0.0, self.ap_overlap)))
        self.min_bright = float(min(1.0, max(0.0, self.min_bright)))
        self.ref_frames = int(max(1, self.ref_frames))
        self.search = int(max(1, min(self.search, self.ap_size // 2 - 1)))
        self.workers = int(self.workers) if self.workers and self.workers > 0 else (os.cpu_count() or 1)
        self.buffer_mb = int(max(0, self.buffer_mb))
        return self


# --------------------------------------------------------------------------------------------------
# infrastructure: frame cache, bounded parallel map
# --------------------------------------------------------------------------------------------------

class FrameCache:
    """RAM cache of decoded frames, quantised to uint16 (a quarter of the memory of float32)."""

    def __init__(self, budget_bytes: int):
        self.budget, self.used, self.d = int(budget_bytes), 0, {}
        self.hits = self.misses = 0

    def put(self, i, arr):
        q = np.clip(arr * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        if i not in self.d and self.used + q.nbytes <= self.budget:
            self.d[i] = q
            self.used += q.nbytes

    def get(self, i):
        q = self.d.get(i)
        if q is None:
            self.misses += 1
            return None
        self.hits += 1
        return q.astype(np.float32) * (1.0 / 65535.0)


def iter_frames(src: Source, cache: FrameCache, indices):
    """Frames in the given order, from the RAM cache when present, otherwise decoded (and cached)."""
    for i in indices:
        a = cache.get(i)
        if a is None:
            a = src.read(i)
            cache.put(i, a)
        yield i, a


def stream_map(items, fn, workers: int, ctx, progress=None, total=None):
    """Run fn(key, payload) for every (key, payload) of `items` on a thread pool with bounded read-ahead.
    The iterator is consumed by the calling thread (decoding happens here). Returns {key: result}."""
    out, pending, done_n = {}, {}, 0
    max_pending = max(2, workers * 2)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        def drain(block):
            nonlocal done_n
            if not pending:
                return
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED if block else FIRST_COMPLETED, timeout=None if block else 0)
            for f in done:
                k = pending.pop(f)
                out[k] = f.result()                     # re-raises worker exceptions here
                done_n += 1
                if progress and total:
                    progress(done_n / total)
        try:
            for key, payload in items:
                ctx.check()
                pending[ex.submit(fn, key, payload)] = key
                while len(pending) >= max_pending:
                    drain(True)
                drain(False)
            while pending:
                ctx.check()
                drain(True)
        except BaseException:
            for f in pending:
                f.cancel()
            raise
    return out


# --------------------------------------------------------------------------------------------------
# image measures
# --------------------------------------------------------------------------------------------------

def _blur(a, sigma=1.0):
    return cv2.GaussianBlur(a, (0, 0), sigma)


def quality_map(lum: np.ndarray, kind: str = "laplace") -> np.ndarray:
    b = _blur(lum, 1.0)
    if kind == "gradient":
        gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
        return gx * gx + gy * gy
    lap = cv2.Laplacian(b, cv2.CV_32F, ksize=3)
    return lap * lap


def object_mask(lum: np.ndarray, frac=0.12):
    b = _blur(lum, 2.0)
    mx = float(b.max())
    return b > frac * mx if mx > 0 else np.ones_like(b, bool)


def frame_stats(lum: np.ndarray, kind: str):
    """(quality, level, cog_x, cog_y) of one frame. Quality = mean Laplacian energy over the object."""
    q = quality_map(lum, kind)
    m = object_mask(lum)
    area = int(m.sum())
    score = float(q[m].mean()) if area > 16 else float(q.mean())
    level = float(lum[lum > 0.5 * float(lum.max())].mean()) if lum.max() > 0 else 0.0
    b = _blur(lum, 2.0)
    bg = float(np.percentile(b, 10))
    w = np.clip(b - (bg + 0.3 * (float(b.max()) - bg)), 0, None)
    s = float(w.sum())
    if s > 0:
        yy, xx = np.mgrid[0:lum.shape[0], 0:lum.shape[1]]
        cx, cy = float((w * xx).sum() / s), float((w * yy).sum() / s)
    else:
        cx, cy = lum.shape[1] / 2.0, lum.shape[0] / 2.0
    return score, level, cx, cy


def shift_image(img: np.ndarray, sx: float, sy: float, interp=cv2.INTER_CUBIC) -> np.ndarray:
    """aligned(x) = img(x + s)."""
    h, w = img.shape[:2]
    return cv2.warpAffine(img, np.float32([[1, 0, sx], [0, 1, sy]]), (w, h), flags=interp | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


class PhaseCorr:
    """Batched sub-pixel phase correlation of (M,h,w) patches against fixed reference patches.
    shifts(patches) -> (s (M,2) as (sx, sy), conf (M,)) with patch(x) = ref(x - s)."""

    def __init__(self, ref: np.ndarray, search: int, alpha: float = 0.6):
        """alpha: spectral whitening exponent. 1.0 is classic phase correlation, which amplifies noise at the
        frequencies the seeing has blurred away; 0.6 cut the worst-case error on noisy, blurred patches from
        8.7 px to under 1 px in the tests."""
        self.alpha = float(alpha)
        ref = np.asarray(ref, np.float32)
        self.M, self.h, self.w = ref.shape
        self.win = (np.hanning(self.h + 2)[1:-1, None] * np.hanning(self.w + 2)[1:-1][None, :]).astype(np.float32)
        r = (ref - ref.mean(axis=(1, 2), keepdims=True)) * self.win
        self.conj = np.conj(np.fft.rfft2(r))
        dy = np.minimum(np.arange(self.h), self.h - np.arange(self.h))
        dx = np.minimum(np.arange(self.w), self.w - np.arange(self.w))
        self.mask = (dy[:, None] <= search) & (dx[None, :] <= search)

    def shifts(self, patches: np.ndarray):
        p = (patches - patches.mean(axis=(1, 2), keepdims=True)) * self.win
        cross = np.fft.rfft2(p) * self.conj
        cross /= (np.abs(cross) + 1e-7) ** self.alpha
        corr = np.fft.irfft2(cross, s=(self.h, self.w)).astype(np.float32)
        M = corr.shape[0]
        flat = np.where(self.mask[None], corr, -np.inf).reshape(M, -1)
        idx = flat.argmax(axis=1)
        iy, ix = np.divmod(idx, self.w)
        m = np.arange(M)
        c0 = corr[m, iy, ix]

        def at(dy, dx):
            return corr[m, (iy + dy) % self.h, (ix + dx) % self.w]
        cl, cr, cu, cd = at(0, -1), at(0, 1), at(-1, 0), at(1, 0)
        with np.errstate(all="ignore"):
            fx = np.where(np.abs(cl - 2 * c0 + cr) > 1e-9, 0.5 * (cl - cr) / (cl - 2 * c0 + cr), 0.0)
            fy = np.where(np.abs(cu - 2 * c0 + cd) > 1e-9, 0.5 * (cu - cd) / (cu - 2 * c0 + cd), 0.0)
        fx, fy = np.clip(fx, -0.5, 0.5), np.clip(fy, -0.5, 0.5)
        sx = np.where(ix > self.w // 2, ix - self.w, ix) + fx
        sy = np.where(iy > self.h // 2, iy - self.h, iy) + fy
        conf = (c0 - corr.reshape(M, -1).mean(axis=1)) / (corr.reshape(M, -1).std(axis=1) + 1e-9)
        return np.stack([sx, sy], axis=1), conf


# --------------------------------------------------------------------------------------------------
# alignment point grid
# --------------------------------------------------------------------------------------------------

@dataclass
class APGrid:
    size: int
    x0: np.ndarray           # (gx,) left edges (uniformly spaced)
    y0: np.ndarray           # (gy,) top edges
    step_x: float
    step_y: float
    active: np.ndarray       # (gy, gx) bool
    iy: np.ndarray           # (M,) grid row of every active AP
    ix: np.ndarray           # (M,) grid column of every active AP

    @property
    def count(self) -> int:
        return int(self.iy.size)


def make_ap_grid(ref: np.ndarray, size: int, overlap: float, min_bright: float) -> APGrid:
    h, w = ref.shape
    size = min(size, h, w)
    step = max(4, int(round(size * (1.0 - overlap))))
    gx = max(1, int(math.ceil((w - size) / step)) + 1)
    gy = max(1, int(math.ceil((h - size) / step)) + 1)
    x0 = np.round(np.linspace(0, w - size, gx)).astype(int)
    y0 = np.round(np.linspace(0, h - size, gy)).astype(int)
    sm = _blur(ref, 2.0)
    thr = min_bright * float(sm.max())
    ii = cv2.integral(sm)
    ys, xs = np.meshgrid(y0, x0, indexing="ij")
    mean = (ii[ys + size, xs + size] - ii[ys, xs + size] - ii[ys + size, xs] + ii[ys, xs]) / float(size * size)
    sd = np.array([[float(ref[y:y + size, x:x + size].std()) for x in x0] for y in y0])
    active = (mean > thr) & (sd > 1e-4)
    iy, ix = np.nonzero(active)
    return APGrid(size, x0, y0, (w - size) / max(gx - 1, 1) if gx > 1 else 1.0,
                  (h - size) / max(gy - 1, 1) if gy > 1 else 1.0, active, iy, ix)


def _fill_grid(vals: np.ndarray, valid: np.ndarray, iters: int = 12) -> np.ndarray:
    """Fill invalid grid cells with the mean of their valid neighbours (diffusing outward)."""
    v = np.where(valid, vals, 0.0).astype(np.float32)
    m = valid.astype(np.float32)
    for _ in range(iters):
        if m.min() >= 1.0:
            break
        vs = cv2.blur(v, (3, 3), borderType=cv2.BORDER_REPLICATE) * 9.0
        ms = cv2.blur(m, (3, 3), borderType=cv2.BORDER_REPLICATE) * 9.0
        newv = np.where(ms > 0, vs / np.maximum(ms, 1e-6), 0.0)
        upd = (m < 0.5) & (ms > 0)
        v = np.where(upd, newv, v)
        m = np.where(upd, 1.0, m)
    return v


# --------------------------------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------------------------------

def stack_recording(src: Source, cfg: StackConfig = None, ctx=None) -> dict:
    """Stack a recording. Returns {image (H,W,3) float32 in [0,1], mono, n_total, n_kept, ap_count, scores, ...}."""
    cfg = (cfg or StackConfig()).validate()
    ctx = ctx or _NullCtx()
    n = src.n
    if n < 1:
        raise ValueError("the recording has no frames")
    W_ = cfg.workers
    cache = FrameCache(cfg.buffer_mb * 1024 * 1024)
    lum_of = (lambda a: a) if src.mono else luma

    # ---- pass A: quality, brightness, centre of gravity of every frame ----
    ctx.log(f"Pass 1/3: measuring {n} frames on {W_} worker(s) ({src.info.kind}, {'mono' if src.mono else 'colour'}"
            f"{', raw Bayer ' + src.pattern if src.decode == 'bayer' else ''}, {src.info.width}x{src.info.height})")

    def task_a(i, arr):
        return frame_stats(lum_of(arr), cfg.quality)

    def gen_a():
        for i in range(n):
            a = src.read(i)
            cache.put(i, a)
            yield i, a
    stats = stream_map(gen_a(), task_a, W_, ctx, lambda f: ctx.progress(0.30 * f), n)
    n = src.n
    scores = np.array([stats[i][0] for i in range(n)], np.float64)
    levels = np.array([stats[i][1] for i in range(n)], np.float64)
    cog = np.array([[stats[i][2], stats[i][3]] for i in range(n)], np.float64)
    order = np.argsort(-scores)
    n_pre = max(1, int(round(n * cfg.prefilter_pct / 100.0)))
    pre = np.sort(order[:n_pre])
    refset = order[:min(cfg.ref_frames, n_pre)]
    n_keep = max(1, int(round(n_pre * cfg.keep_pct / 100.0)))
    top = np.sort(order[:min(n_keep, n_pre)])
    ref_level = float(np.median(levels[refset])) if cfg.normalize else 1.0

    def gain(i):
        if not cfg.normalize or levels[i] <= 0:
            return 1.0
        return float(np.clip(ref_level / levels[i], 0.5, 2.0))

    # ---- global shifts ----
    shifts = np.zeros((n, 2), np.float64)
    if cfg.align == "planet":
        c_ref = cog[refset].mean(axis=0)
        shifts = cog - c_ref
    else:   # surface: phase correlation of every frame against the best frame, then against the refined reference
        h, w = src.info.height, src.info.width
        best = int(order[0])
        ref_l = lum_of(cache.get(best) if cache.get(best) is not None else src.read(best)).astype(np.float32)
        for it in range(2 if cfg.refine else 1):
            pc = PhaseCorr(ref_l[None], max(4, int(min(h, w) * 0.2)))

            def task_s(i, arr, pc=pc):
                s, c = pc.shifts(lum_of(arr).astype(np.float32)[None])
                return s[0]
            got = stream_map(iter_frames(src, cache, [int(i) for i in pre]), task_s, W_, ctx)
            for i, s in got.items():
                shifts[i] = s
            if it == 0 and cfg.refine:
                acc = np.zeros_like(ref_l)
                for i in refset:
                    a = cache.get(int(i)) if cache.get(int(i)) is not None else src.read(int(i))
                    acc += shift_image(lum_of(a).astype(np.float32), *shifts[int(i)])
                ref_l = acc / len(refset)
    # ---- reference image ----
    ref_acc = None
    for i in refset:
        a = cache.get(int(i))
        a = a if a is not None else src.read(int(i))
        sh = shift_image(lum_of(a).astype(np.float32), *shifts[int(i)])
        ref_acc = sh if ref_acc is None else ref_acc + sh
    ref = ref_acc / len(refset)
    H, Wd = ref.shape
    ctx.progress(0.40)

    use_map = cfg.method == "map" and n_pre >= 3
    grid = make_ap_grid(ref, cfg.ap_size, cfg.ap_overlap, cfg.min_bright) if use_map else None
    if use_map and grid.count == 0:
        ctx.log("No alignment point is bright enough: falling back to global stacking")
        use_map = False
    channels = 1 if src.mono else 3

    def to_rgb(a):
        return a[..., None] if a.ndim == 2 else a

    # ---- global stack (also the fallback of MAP) ----
    gnum = np.zeros((H, Wd, channels), np.float64)
    glock = threading.Lock()
    ctx.log(f"Pass 2/3: {'building the global stack' if not use_map else 'global stack + ' + str(grid.count) + ' alignment points'}")

    def task_g(i, arr):
        warped = to_rgb(shift_image(arr, *shifts[i])) * gain(i)
        with glock:
            gnum[:] += warped.reshape(H, Wd, channels)
        return True
    stream_map(iter_frames(src, cache, [int(i) for i in top]), task_g, W_, ctx,
               lambda f: ctx.progress(0.40 + (0.15 if use_map else 0.5) * f), len(top))
    global_img = (gnum / max(len(top), 1)).astype(np.float32)

    if not use_map:
        out = np.clip(global_img, 0, 1)
        return _result(out, src, cfg, n, len(top), 0, scores, shifts, cache)

    # ---- MAP pass 1: local quality and shift of every AP in every prefiltered frame ----
    size = grid.size
    ys = grid.y0[grid.iy]
    xs = grid.x0[grid.ix]
    ref_patches = sliding_window_view(ref, (size, size))[ys, xs]
    pc = PhaseCorr(ref_patches, cfg.search)
    pre_list = [int(i) for i in pre]
    pos = {i: k for k, i in enumerate(pre_list)}
    M = grid.count
    ctx.log(f"Pass 3/3: {M} alignment points x {len(pre_list)} frames (size {size}px, keep {cfg.keep_pct:g}% per point)")

    def task_m(i, arr):
        al = shift_image(lum_of(arr).astype(np.float32), *shifts[i])
        patches = sliding_window_view(al, (size, size))[ys, xs]
        s, conf = pc.shifts(patches)
        qm = quality_map(al, cfg.quality)
        ii = cv2.integral(qm)
        q = (ii[ys + size, xs + size] - ii[ys, xs + size] - ii[ys + size, xs] + ii[ys, xs]) / float(size * size)
        return s.astype(np.float32), conf.astype(np.float32), q.astype(np.float64)
    res = stream_map(iter_frames(src, cache, pre_list), task_m, W_, ctx,
                     lambda f: ctx.progress(0.55 + 0.20 * f), len(pre_list))
    S = np.stack([res[i][0] for i in pre_list])            # (F, M, 2)
    C = np.stack([res[i][1] for i in pre_list])            # (F, M)
    Q = np.stack([res[i][2] for i in pre_list])            # (F, M)
    S = np.where((C >= cfg.min_conf)[..., None], S, 0.0)   # untrusted local shifts: keep the global alignment
    k_ap = max(2, int(round(len(pre_list) * cfg.keep_pct / 100.0)))
    k_ap = min(k_ap, len(pre_list))
    rank = np.argsort(-Q, axis=0)[:k_ap]                   # (k_ap, M) frame positions per AP
    sel = np.zeros_like(Q, dtype=bool)
    sel[rank, np.arange(M)[None, :]] = True
    # ---- MAP pass 2: accumulate every frame with its displacement field and AP windows ----
    half = size / 2.0
    X, Y = np.meshgrid(np.arange(Wd, dtype=np.float32), np.arange(H, dtype=np.float32))
    gx, gy = grid.x0.size, grid.y0.size
    mapu = np.clip((X - half - grid.x0[0]) / (grid.step_x if gx > 1 else 1.0), 0, gx - 1).astype(np.float32)
    mapv = np.clip((Y - half - grid.y0[0]) / (grid.step_y if gy > 1 else 1.0), 0, gy - 1).astype(np.float32)
    kernel = (np.hanning(size + 2)[1:-1, None] * np.hanning(size + 2)[1:-1][None, :]).astype(np.float32)
    cx = np.clip(np.round(xs + half).astype(int), 0, Wd - 1)
    cy = np.clip(np.round(ys + half).astype(int), 0, H - 1)
    local = threading.local()
    accs, alock = [], threading.Lock()

    def acc_get():
        ns = getattr(local, "ns", None)
        if ns is None:
            ns = SimpleNamespace(num=np.zeros((H, Wd, channels), np.float32), den=np.zeros((H, Wd), np.float32))
            local.ns = ns
            with alock:
                accs.append(ns)
        return ns

    def task_a2(i, arr):
        k = pos[i]
        m = sel[k]
        if not m.any():
            return False
        gdx = np.zeros((gy, gx), np.float32); gdy = np.zeros((gy, gx), np.float32); valid = np.zeros((gy, gx), bool)
        gdx[grid.iy, grid.ix] = S[k, :, 0]; gdy[grid.iy, grid.ix] = S[k, :, 1]; valid[grid.iy, grid.ix] = m
        fdx, fdy = _fill_grid(gdx, valid), _fill_grid(gdy, valid)
        dx = cv2.remap(fdx, mapu, mapv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dy = cv2.remap(fdy, mapu, mapv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mx, my = X + dx + np.float32(shifts[i, 0]), Y + dy + np.float32(shifts[i, 1])
        warped = to_rgb(cv2.remap(arr, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)) * np.float32(gain(i))
        imp = np.zeros((H, Wd), np.float32)
        imp[cy[m], cx[m]] = 1.0
        wgt = cv2.filter2D(imp, -1, kernel, anchor=(size // 2, size // 2), borderType=cv2.BORDER_CONSTANT)
        a_ = acc_get()
        a_.num += wgt[..., None] * warped.reshape(H, Wd, channels)
        a_.den += wgt
        return True
    used = [i for i in pre_list if sel[pos[i]].any()]
    stream_map(iter_frames(src, cache, used), task_a2, W_, ctx,
               lambda f: ctx.progress(0.75 + 0.23 * f), len(used))
    num = sum(a.num for a in accs)
    den = sum(a.den for a in accs)
    dmax = float(den.max()) if den.size else 0.0
    if dmax <= 0:
        out = np.clip(global_img, 0, 1)
    else:
        wmap = np.clip(den / (0.05 * dmax), 0, 1)[..., None]
        out = np.where(den[..., None] > 1e-6, num / np.maximum(den[..., None], 1e-6), global_img)
        out = np.clip(wmap * out + (1 - wmap) * global_img, 0, 1)
    ctx.progress(1.0)
    r = _result(out.astype(np.float32), src, cfg, n, k_ap, M, scores, shifts, cache)
    r["ap_shift_rms"] = float(np.sqrt((S[sel] ** 2).sum(axis=-1).mean())) if sel.any() else 0.0
    return r


def _result(out, src, cfg, n, kept, ap_count, scores, shifts, cache) -> dict:
    img = out[..., 0] if out.ndim == 3 and out.shape[2] == 1 else out
    img3 = np.repeat(img[..., None], 3, axis=2) if img.ndim == 2 else img
    return {"image": np.ascontiguousarray(img3, np.float32), "mono": bool(src.mono), "n_total": int(n),
            "n_kept": int(kept), "ap_count": int(ap_count), "scores": scores, "shifts": shifts,
            "method": cfg.method, "cfg": asdict(cfg), "cache_hits": cache.hits, "cache_misses": cache.misses,
            "source": src.name}
