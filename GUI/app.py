#!/usr/bin/env python3
"""
ß17-Astrosuite - Liquid Mirror Telescope computational astrophotography: stacking, restoration, simulator.

  Stage 1  Burst Stacker        (sharpness scoring, outlier rejection, sub-pixel align, stack)
  Stage 2  Ghost Calibrator     (master peak + 2.8 % top-surface ghost peak -> dx, dy, ratio)
  Stage 3  DeepRFTAstro         (tiled FFT-residual deconvolution, before/after export)
  Tab 4    Liquid Mirror Simulator (rotating-dish parabola, 2.8 % oil ghost vs 85 % vinyl master image;
                                    optics in lmt_core.py, Tk front end in liquid_mirror_tk.py)

GUI (Tkinter, 4 tabs) when started with no mode flag; CLI when --stack / --measure-ghost /
--infer / --sim-report / --selftest is given (--sim opens the GUI on the simulator tab).  Heavy imports (torch, astropy, tkinter) are lazy so `--help`
is instant.

Runtime path rules (important inside an AppImage, whose mount is read-only):
  * bundled code + weights are resolved from $APPDIR/usr/share/cosmothon, or from this file's
    folder (dev mode; checkpoints also looked up in the parent folder),
  * outputs go to --out (default ~/Cosmothon_Results) and are never written under $APPDIR.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import queue
import re
import sys
import threading
import traceback
from pathlib import Path

import cv2
import numpy as np

__version__ = "2.0.0"
APP_NAME = "ß17-Astrosuite"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".fit", ".fits"}
FITS_EXTS = {".fit", ".fits"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}

WEIGHT_FILES = {"base": "deeprft_best.pth", "empirical": "deeprft_empirical_best.pth"}


# ============================================================================
# Paths / resources
# ============================================================================
def resource_root() -> Path:
    appdir = os.environ.get("APPDIR")
    if appdir:
        p = Path(appdir) / "usr" / "share" / "cosmothon"
        if p.is_dir():
            return p
    return Path(__file__).resolve().parent


def bundled_weights() -> dict:
    root = resource_root()
    found = {}
    for d in (root / "checkpoints", root.parent / "checkpoints"):
        for key, fn in WEIGHT_FILES.items():
            p = d / fn
            if p.is_file() and key not in found:
                found[key] = p
    return found


def resolve_weights(spec=None) -> Path:
    """spec: None/'base' -> bundled base, 'empirical' -> bundled fine-tuned, else a file path."""
    spec = spec or "base"
    if spec in WEIGHT_FILES:
        found = bundled_weights()
        if spec not in found:
            raise FileNotFoundError(
                f"Bundled '{spec}' weights ({WEIGHT_FILES[spec]}) not found. "
                "Use --weights /path/to/file.pth")
        return found[spec]
    p = Path(spec).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Weights file not found: {p}")
    return p


def default_output_dir() -> Path:
    return Path.home() / "Cosmothon_Results"


def safe_output_dir(p) -> Path:
    """Resolve + create an output folder; refuse anything inside the read-only AppDir/mount."""
    p = Path(p).expanduser().resolve()
    bad = []
    appdir = os.environ.get("APPDIR")
    if appdir:
        bad.append(Path(appdir).resolve())
    for b in bad:
        if p == b or b in p.parents:
            p = default_output_dir()
    if "/.mount_" in str(p):
        p = default_output_dir()
    p.mkdir(parents=True, exist_ok=True)
    return p


def import_model():
    root = resource_root()
    for d in (root, root.parent):
        if (d / "model_deeprft.py").is_file():
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
            break
    from model_deeprft import DeepRFTAstro  # noqa: E402
    return DeepRFTAstro


# ============================================================================
# Progress / cancellation context (shared by GUI worker threads and the CLI)
# ============================================================================
class Cancelled(Exception):
    pass


class Ctx:
    def __init__(self):
        self.cancel_event = threading.Event()

    def log(self, msg: str):
        print(msg, flush=True)

    def progress(self, frac: float, msg: str = ""):
        pass

    def check(self):
        if self.cancel_event.is_set():
            raise Cancelled()


class ConsoleCtx(Ctx):
    def __init__(self):
        super().__init__()
        self._last = -1

    def progress(self, frac, msg=""):
        pct = int(max(0.0, min(1.0, frac)) * 100)
        if pct != self._last:
            self._last = pct
            sys.stderr.write(f"\r[{pct:3d}%] {msg[:60]:<60}")
            if pct >= 100:
                sys.stderr.write("\n")
            sys.stderr.flush()


class QueueCtx(Ctx):
    def __init__(self, q):
        super().__init__()
        self.q = q

    def log(self, msg):
        self.q.put(("log", msg))

    def progress(self, frac, msg=""):
        self.q.put(("progress", frac, msg))


# ============================================================================
# Image IO
# ============================================================================
def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _fits_layout(data: np.ndarray) -> np.ndarray:
    """Normalise a FITS array to (H, W, 3) float32 (same rules as train.py, plus cubes)."""
    while data.ndim > 3:
        data = data[0]
    if data.ndim == 2:
        return np.stack([data] * 3, axis=-1)
    if data.shape[0] in (1, 3) and data.shape[0] < data.shape[1] and data.shape[0] < data.shape[2]:
        data = np.transpose(data, (1, 2, 0))
    elif data.shape[2] > 4:          # (N, H, W) frame cube -> first plane
        data = np.stack([data[0]] * 3, axis=-1)
    if data.shape[2] == 1:
        data = np.repeat(data, 3, axis=-1)
    elif data.shape[2] > 3:
        data = data[:, :, :3]
    return np.ascontiguousarray(data)


def read_raw(path: str):
    """Return (float32 RGB HxWx3 in native units, nominal_max or None)."""
    ext = Path(path).suffix.lower()
    if ext in FITS_EXTS:
        from astropy.io import fits  # lazy
        data = None
        with fits.open(path, memmap=False) as hdul:
            for hdu in hdul:
                if hdu.data is not None and hdu.data.ndim >= 2:
                    data = np.asarray(hdu.data, dtype=np.float32)
                    break
        if data is None:
            raise ValueError(f"No valid image HDU found in {path}")
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        return _fits_layout(data), None

    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(f"Could not open image: {path}")
    nominal = {np.dtype(np.uint8): 255.0, np.dtype(np.uint16): 65535.0}.get(arr.dtype)
    if arr.dtype not in (np.uint8, np.uint16, np.float32):
        arr = arr.astype(np.float32)
    if arr.ndim == 2:
        rgb = np.stack([arr] * 3, axis=-1)
    elif arr.shape[2] == 1:
        rgb = np.repeat(arr, 3, axis=-1)
    else:
        rgb = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32), nominal


def unit_scale(first: np.ndarray, nominal) -> float:
    if nominal:
        return float(nominal)
    m = float(np.max(first))
    return 65535.0 if m > 255.0 else (255.0 if m > 1.0 else 1.0)


def load_for_inference(path: str, apply_astro_stretch: bool = True) -> np.ndarray:
    """Float32 RGB in [0,1]. The stretch is IDENTICAL to train.py/infer.py:
    percentile black point (0.5, 99.9) -> clip -> arcsinh(10*x)/arcsinh(10)."""
    data, nominal = read_raw(path)
    if apply_astro_stretch:
        p_low, p_high = np.percentile(data, [0.5, 99.9])
        denom = max(float(p_high - p_low), 1e-6)
        norm = np.clip((data - p_low) / denom, 0.0, 1.0)
        return (np.arcsinh(10.0 * norm) / np.arcsinh(10.0)).astype(np.float32)
    return np.clip(data / unit_scale(data, nominal), 0.0, 1.0).astype(np.float32)


def auto_stretch_u8(img: np.ndarray) -> np.ndarray:
    """Display-only arcsinh stretch -> uint8 RGB (so faint ghosts are visible)."""
    a = np.nan_to_num(np.asarray(img, dtype=np.float32))
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    sample = a[::2, ::2] if a.shape[0] > 1500 else a
    lo, hi = np.percentile(sample, [0.5, 99.9])
    norm = np.clip((a - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    return (np.arcsinh(10.0 * norm) / np.arcsinh(10.0) * 255.0 + 0.5).astype(np.uint8)


# ============================================================================
# Stage 1 - Burst stacker
# ============================================================================
class FrameSource:
    """A folder of frames (.png/.jpg/.tif/.fits) or a video. Streams frames (never all in RAM)."""

    def __init__(self, path):
        p = Path(path).expanduser()
        self.path = str(p)
        self._scale = None
        if p.is_dir():
            self.kind = "folder"
            self.files = sorted((str(f) for f in p.iterdir()
                                 if f.is_file() and f.suffix.lower() in IMAGE_EXTS), key=natural_key)
            if not self.files:
                raise FileNotFoundError(f"No image frames found in {p}")
            self.n = len(self.files)
            self.name = p.name or "burst"
        elif p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            self.kind = "video"
            cap = cv2.VideoCapture(self.path)
            if not cap.isOpened():
                raise ValueError(f"Could not open video: {p}")
            self.n = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
            cap.release()
            self.name = p.stem
        else:
            raise FileNotFoundError(f"Expected a folder of frames or a video file: {p}")

    def frames(self, only=None, on_error=None):
        """Yield (index, float32 RGB scaled to ~[0,1]). `only` = set of indices to decode."""
        if self.kind == "folder":
            for i, f in enumerate(self.files):
                if only is not None and i not in only:
                    continue
                try:
                    raw, nominal = read_raw(f)
                except Exception as e:  # keep going on a corrupt frame
                    if on_error:
                        on_error(f"skip {Path(f).name}: {e}")
                    continue
                if self._scale is None:
                    self._scale = unit_scale(raw, nominal)
                yield i, raw / self._scale
        else:
            cap = cv2.VideoCapture(self.path)
            last = max(only) if only else None
            i = 0
            while True:
                if only is not None and (i not in only):
                    if i > last or not cap.grab():
                        break
                    i += 1
                    continue
                ok, bgr = cap.read()
                if not ok:
                    break
                yield i, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                i += 1
            cap.release()


def sharpness_score(gray: np.ndarray) -> float:
    """Laplacian variance of a lightly smoothed frame (smoothing stops sensor noise from
    dominating the score: raw Laplacian variance barely separates sharp from blurry bursts)."""
    sm = cv2.GaussianBlur(gray, (0, 0), 1.0)
    return float(cv2.Laplacian(sm, cv2.CV_32F, ksize=3).var())


def refine_centroid(gray: np.ndarray, px: int, py: int, radius: int, bg: float):
    h, w = gray.shape
    x0, x1 = max(px - radius, 0), min(px + radius + 1, w)
    y0, y1 = max(py - radius, 0), min(py + radius + 1, h)
    sub = gray[y0:y1, x0:x1].astype(np.float64) - bg
    peak = float(sub.max())
    if peak <= 0:
        return float(px), float(py)
    sub = np.clip(sub - 0.1 * peak, 0.0, None)
    s = float(sub.sum())
    if s <= 0:
        return float(px), float(py)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    return float((xs * sub).sum() / s), float((ys * sub).sum() / s)


def star_centroid(gray: np.ndarray, radius: int = 12):
    sm = cv2.GaussianBlur(gray, (5, 5), 1.0)
    bg = float(np.median(sm[::4, ::4]))
    _, _, _, (px, py) = cv2.minMaxLoc(sm)
    return refine_centroid(sm, px, py, radius, bg)


class _FrameIOSource:
    """Adapter: lets the classic star stacker read SER recordings and raw-Bayer / mono frames (via frame_io)."""

    def __init__(self, path, color="auto", bayer=None):
        import frame_io
        self.s = frame_io.open_source(path, color, bayer)
        self.kind = self.s.info.kind
        self.name = self.s.name
        self.n = self.s.n

    def frames(self, only=None, on_error=None):
        idx = None if only is None else sorted(only)
        try:
            for i, fr in self.s.frames(idx):
                yield i, (np.repeat(fr[..., None], 3, axis=2) if fr.ndim == 2 else fr)
        except Exception as e:                       # a damaged frame ends the stream with a message
            if on_error:
                on_error(f"[Stack] stopped reading at a bad frame: {e}")
            else:
                raise


ENGINES = ("classic", "global", "map")
ENGINE_LABELS = {"classic": "Classic (star / pinhole target)", "global": "Global alignment (best frames)",
                 "map": "Multi-point alignment (MAP)"}
ENGINE_KEYS = {v: k for k, v in ENGINE_LABELS.items()}
COLOR_LABELS = {"auto": "Auto (from the file)", "mono": "Mono (grayscale)", "rgb": "RGB colour",
                "bayer:RGGB": "Raw Bayer RGGB", "bayer:BGGR": "Raw Bayer BGGR",
                "bayer:GRBG": "Raw Bayer GRBG", "bayer:GBRG": "Raw Bayer GBRG"}
COLOR_KEYS = {v: (k.split(":")[0], k.split(":")[1] if ":" in k else None) for k, v in COLOR_LABELS.items()}
TARGET_LABELS = {"planet": "Planet (centre of gravity)", "surface": "Surface: Moon / Sun (correlation)"}
TARGET_KEYS = {v: k for k, v in TARGET_LABELS.items()}


def save_stack_outputs(stacked, stem, out_dir, n_stacked, ctx):
    """16-bit PNG + float32 FITS, exactly like the classic stacker. Returns (png, fits or None)."""
    png_path = out_dir / f"{stem}_16bit.png"
    rgb16 = (np.clip(stacked, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    cv2.imwrite(str(png_path), cv2.cvtColor(rgb16, cv2.COLOR_RGB2BGR))
    fits_path = None
    try:
        from astropy.io import fits
        fits_path = out_dir / f"{stem}.fits"
        hdu = fits.PrimaryHDU(np.transpose(stacked, (2, 0, 1)).astype(np.float32))
        hdu.header["CREATOR"] = APP_NAME
        hdu.header["NSTACK"] = (n_stacked, "frames stacked")
        hdu.writeto(str(fits_path), overwrite=True)
    except Exception as e:
        ctx.log(f"[Stack] FITS export skipped: {e}")
        fits_path = None
    return png_path, fits_path


def stack_recording_job(path, out_dir, engine="map", color="auto", bayer=None, opts=None, ctx: Ctx = None) -> dict:
    """AutoStakkert-style stacking (global or multi-point) of a SER / video / image-sequence recording."""
    import frame_io
    import multistack
    ctx = ctx or Ctx()
    out_dir = safe_output_dir(out_dir)
    src = frame_io.open_source(path, color, bayer)
    cfg = multistack.StackConfig(method=engine, **(opts or {}))
    ctx.log(f"[Stack] {src.info.kind}: {src.name}  {src.n} frames, {src.info.width}x{src.info.height}, "
            f"{src.info.bit_depth}-bit {src.info.native}"
            + (f" {src.info.bayer}" if src.info.bayer else "") + f"; engine={engine}")
    if src.info.note:
        ctx.log(f"[Stack] note: {src.info.note}")
    try:
        res = multistack.stack_recording(src, cfg, ctx)
    finally:
        src.close()
    stem = f"{src.name}_stacked"
    png, fits = save_stack_outputs(res["image"], stem, out_dir, res["n_kept"], ctx)
    ctx.progress(1.0, "Stack complete")
    ctx.log(f"[Done] {engine} stack: {res['n_kept']} of {res['n_total']} frames"
            + (f", {res['ap_count']} alignment points" if res["ap_count"] else "") + f" -> {png}")
    return dict(image=res["image"], n_total=res["n_total"], n_kept=res["n_kept"], kept_idx=[], scores=res["scores"],
                positions=res["shifts"], png=str(png), fits=str(fits) if fits else None,
                ap_count=res["ap_count"], mono=res["mono"])


def stack_frames(path, out_dir, keep_sigma: float = 1.5, align: str = "centroid",
                 max_shift: float = 0.0, centroid_radius: int = 12, ctx: Ctx = None,
                 engine: str = "classic", color: str = "auto", bayer=None, stack_opts=None) -> dict:
    ctx = ctx or Ctx()
    if engine in ("global", "map"):
        return stack_recording_job(path, out_dir, engine, color, bayer, stack_opts, ctx)
    out_dir = safe_output_dir(out_dir)
    if str(path).lower().endswith(".ser") or color != "auto":
        src = _FrameIOSource(path, color, bayer)
    else:
        src = FrameSource(path)
    ctx.log(f"[Stack] {src.kind}: {src.name}  (~{src.n} frames), align={align}")

    # ---- pass 1: score + locate every frame (streamed) ----
    records, shape, ref_gray, hann = [], None, None, None
    for i, frame in src.frames(on_error=ctx.log):
        ctx.check()
        if shape is None:
            shape = frame.shape
        elif frame.shape != shape:
            ctx.log(f"[Stack] frame {i}: size mismatch, skipped")
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        score = sharpness_score(gray)
        if align == "phase":
            if ref_gray is None:
                ref_gray = gray
                hann = cv2.createHanningWindow((gray.shape[1], gray.shape[0]), cv2.CV_32F)
                pos = (0.0, 0.0)
            else:
                (dx, dy), _ = cv2.phaseCorrelate(ref_gray, gray, hann)
                pos = (float(dx), float(dy))
        else:
            pos = star_centroid(gray, centroid_radius)
        records.append((i, score, pos))
        ctx.progress(0.5 * min(1.0, (i + 1) / src.n), f"Scoring frame {i + 1}/{src.n}")
    if len(records) < 2:
        raise ValueError("Need at least 2 readable frames to stack")

    idx = np.array([r[0] for r in records])
    scores = np.array([r[1] for r in records], dtype=np.float64)
    pos = np.array([r[2] for r in records], dtype=np.float64)

    # ---- reject blurry outliers (robust median/MAD with a floor) ----
    med = float(np.median(scores))
    sig = max(1.4826 * float(np.median(np.abs(scores - med))), 0.05 * abs(med), 1e-12)
    keep = scores >= med - keep_sigma * sig
    ref = np.median(pos[keep], axis=0)
    if max_shift > 0:                      # also reject wobble outliers
        keep &= np.hypot(*(pos - ref).T) <= max_shift
        if keep.any():
            ref = np.median(pos[keep], axis=0)
    if keep.sum() < min(3, len(keep)):     # never end up with nothing
        keep[:] = False
        keep[np.argsort(-scores)[: min(3, len(keep))]] = True
        ref = np.median(pos[keep], axis=0)
    kept_idx = [int(i) for i, k in zip(idx, keep) if k]
    ctx.log(f"[Stack] sharpness median={med:.3e}; kept {len(kept_idx)}/{len(idx)} frames; "
            f"reference position=({ref[0]:.2f}, {ref[1]:.2f})")

    # ---- pass 2: sub-pixel align + accumulate with a coverage map ----
    pos_by_i = {int(i): p for i, p in zip(idx, pos)}
    keep_set = set(kept_idx)
    h, w = shape[:2]
    acc = np.zeros(shape, np.float32)
    wacc = np.zeros((h, w), np.float32)
    ones = np.ones((h, w), np.float32)
    done = 0
    for i, frame in src.frames(only=keep_set, on_error=ctx.log):
        ctx.check()
        if frame.shape != shape:
            continue
        t = ref - pos_by_i[i]
        M = np.float32([[1, 0, t[0]], [0, 1, t[1]]])
        acc += cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        wacc += cv2.warpAffine(ones, M, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        done += 1
        ctx.progress(0.5 + 0.45 * done / max(len(keep_set), 1), f"Aligning/stacking {done}/{len(keep_set)}")
    if done == 0:
        raise RuntimeError("No frames could be stacked")
    stacked = acc / np.maximum(wacc, 1e-3)[..., None]

    # ---- save: 16-bit PNG + float32 FITS ----
    stem = f"{src.name}_stacked"
    png_path = out_dir / f"{stem}_16bit.png"
    rgb16 = (np.clip(stacked, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    cv2.imwrite(str(png_path), cv2.cvtColor(rgb16, cv2.COLOR_RGB2BGR))
    fits_path = None
    try:
        from astropy.io import fits
        fits_path = out_dir / f"{stem}.fits"
        hdu = fits.PrimaryHDU(np.transpose(stacked, (2, 0, 1)).astype(np.float32))
        hdu.header["CREATOR"] = APP_NAME
        hdu.header["NSTACK"] = (done, "frames stacked")
        hdu.writeto(str(fits_path), overwrite=True)
    except Exception as e:
        ctx.log(f"[Stack] FITS export skipped: {e}")
        fits_path = None
    ctx.progress(1.0, "Stack complete")
    ctx.log(f"[Done] Stacked {done}/{len(idx)} frames -> {png_path}")
    return dict(image=stacked, n_total=int(len(idx)), n_kept=done, kept_idx=kept_idx,
                scores=scores, positions=pos, png=str(png_path),
                fits=str(fits_path) if fits_path else None)


# ============================================================================
# Stage 2 - Empirical ghost calibrator
# ============================================================================
def _local_peak(smooth: np.ndarray, xy, r: int):
    h, w = smooth.shape
    x, y = int(round(xy[0])), int(round(xy[1]))
    x0, x1 = max(x - r, 0), min(x + r + 1, w)
    y0, y1 = max(y - r, 0), min(y + r + 1, h)
    _, v, _, (px, py) = cv2.minMaxLoc(smooth[y0:y1, x0:x1])
    return x0 + px, y0 + py, float(v)


def measure_ghost(gray: np.ndarray, exclusion: int = 8, master_xy=None, ghost_xy=None,
                  refine_radius: int = 6) -> dict:
    """Auto mode mirrors measure_ghost.py (brightest peak = master, brightest peak outside an
    exclusion disc = ghost) and therefore assumes a SINGLE bright star / pinhole target: with a
    star field the 2nd-brightest star wins, so use manual (click) mode there. Manual mode snaps user clicks to the local maximum. Ratio is
    background-subtracted; sub-pixel centroids are reported alongside the integer offsets."""
    smooth = cv2.GaussianBlur(np.ascontiguousarray(gray, dtype=np.float32), (5, 5), 1.0)
    bg = float(np.median(smooth[::4, ::4]))
    if master_xy is None:
        _, mval, _, (mx, my) = cv2.minMaxLoc(smooth)
        mval = float(mval)
    else:
        mx, my, mval = _local_peak(smooth, master_xy, refine_radius)
    if ghost_xy is None:
        masked = smooth.copy()
        cv2.circle(masked, (int(mx), int(my)), int(exclusion), float(smooth.min()), -1)
        _, gval, _, (gx, gy) = cv2.minMaxLoc(masked)
        gval = float(gval)
    else:
        # snap to the local max but never onto the master star's wings
        masked = smooth.copy()
        cv2.circle(masked, (int(mx), int(my)), int(exclusion), float(smooth.min()), -1)
        gx, gy, gval = _local_peak(masked, ghost_xy, refine_radius)
    mxs, mys = refine_centroid(smooth, mx, my, 4, bg)
    gxs, gys = refine_centroid(smooth, gx, gy, 6, bg)
    ratio = (gval - bg) / max(mval - bg, 1e-9) * 100.0
    return dict(master=(int(mx), int(my)), ghost=(int(gx), int(gy)),
                dx=int(gx - mx), dy=int(gy - my),
                dx_subpixel=gxs - mxs, dy_subpixel=gys - mys,
                master_value=mval, ghost_value=gval, background=bg, ratio_percent=float(ratio))


def render_ghost_overlay(display_rgb_u8: np.ndarray, res: dict) -> np.ndarray:
    """Annotated BGR overlay (green = master, orange = ghost, cyan arrow) like measure_ghost.py."""
    vis = cv2.cvtColor(display_rgb_u8, cv2.COLOR_RGB2BGR).copy()
    s = max(1.0, max(vis.shape[:2]) / 1000.0)
    th, rad = max(2, int(round(2 * s))), int(round(12 * s))
    m, g = res["master"], res["ghost"]
    cv2.circle(vis, m, rad, (0, 255, 0), th)
    cv2.circle(vis, g, rad, (0, 165, 255), th)
    cv2.arrowedLine(vis, m, g, (255, 255, 0), th)
    fs = 0.6 * s
    cv2.putText(vis, f"Master peak ({m[0]},{m[1]})", (int(15 * s), int(30 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), th)
    cv2.putText(vis, f"Ghost ~{res['ratio_percent']:.2f}%  dx={res['dx']} dy={res['dy']}",
                (int(15 * s), int(60 * s)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 165, 255), th)
    return vis


def export_ghost(res: dict, display_rgb_u8: np.ndarray, stem: str, out_dir) -> dict:
    out_dir = safe_output_dir(out_dir)
    png = out_dir / f"{stem}_ghost_overlay.png"
    js = out_dir / f"{stem}_ghost.json"
    cv2.imwrite(str(png), render_ghost_overlay(display_rgb_u8, res))
    payload = {k: (list(v) if isinstance(v, tuple) else v) for k, v in res.items()}
    payload["finetune_lines"] = f"GHOST_DX = {res['dx']}\nGHOST_DY = {res['dy']}"
    js.write_text(json.dumps(payload, indent=2))
    return dict(overlay=str(png), json=str(js))


def run_measure_ghost(path, out_dir, exclusion=8, master_xy=None, ghost_xy=None, ctx: Ctx = None) -> dict:
    ctx = ctx or Ctx()
    raw, _ = read_raw(str(path))
    gray = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY)
    res = measure_ghost(gray, exclusion, master_xy, ghost_xy)
    disp = auto_stretch_u8(raw)
    paths = export_ghost(res, disp, Path(path).stem, out_dir)
    ctx.log(f"Master peak : {res['master']} | value {res['master_value']:.4g}")
    ctx.log(f"Ghost peak  : {res['ghost']} | value {res['ghost_value']:.4g} (~{res['ratio_percent']:.2f}% of master)")
    ctx.log(f"Sub-pixel   : dx={res['dx_subpixel']:.2f}, dy={res['dy_subpixel']:.2f}")
    ctx.log(f">>> LOCK THIS INTO finetune.py:  GHOST_DX = {res['dx']}, GHOST_DY = {res['dy']} <<<")
    ctx.log(f"[Done] Overlay: {paths['overlay']}\n[Done] JSON   : {paths['json']}")
    res.update(paths)
    return res


# ============================================================================
# Stage 3 - DeepRFTAstro tiled inference
# ============================================================================
_MODEL_CACHE = {}


def pick_device(pref: str = "auto") -> str:
    import torch
    if pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available in this build (CPU-only PyTorch).")
    if pref in ("cpu", "cuda"):
        return pref
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(weights_path, device: str):
    import torch
    key = (str(weights_path), device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    DeepRFTAstro = import_model()
    model = DeepRFTAstro(in_ch=3, width=32, num_blocks=4)
    state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for k in ("state_dict", "model", "model_state_dict"):
            if k in state and isinstance(state[k], dict):
                state = state[k]
                break
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        raise RuntimeError(f"{weights_path} does not match DeepRFTAstro(in_ch=3,width=32,num_blocks=4): {e}")
    model.to(device).eval()
    _MODEL_CACHE.clear()
    _MODEL_CACHE[key] = model
    return model


def restore_tiled(model, img: np.ndarray, device: str, tile: int, overlap: int, ctx: Ctx) -> np.ndarray:
    """Same overlapping-tile scheme as infer.py (uniform averaging of overlaps), with two fixes:
    patches are padded to a multiple of 4 (the U-Net has two stride-2 stages, so odd-sized edge
    patches would crash), and accumulation stays on the CPU."""
    import torch
    import torch.nn.functional as F
    if tile < 16 or not (0 <= overlap < tile):
        raise ValueError("need tile >= 16 and 0 <= overlap < tile")
    H, W, _ = img.shape
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).contiguous()
    out = torch.zeros_like(tensor)
    weight = torch.zeros_like(tensor)
    stride = tile - overlap
    ys, xs = list(range(0, H, stride)), list(range(0, W, stride))
    total, n = len(ys) * len(xs), 0
    with torch.inference_mode():
        for y in ys:
            for x in xs:
                ctx.check()
                y1, x1 = min(y + tile, H), min(x + tile, W)
                y0, x0 = max(0, y1 - tile), max(0, x1 - tile)
                patch = tensor[:, :, y0:y1, x0:x1]
                ph, pw = patch.shape[-2:]
                pad_h, pad_w = (-ph) % 4, (-pw) % 4
                if pad_h or pad_w:
                    mode = "reflect" if (pad_h < ph and pad_w < pw) else "replicate"
                    patch = F.pad(patch, (0, pad_w, 0, pad_h), mode=mode)
                patch = patch.to(device)
                if device == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        res = model(patch).float()
                else:
                    res = model(patch).float()
                out[:, :, y0:y1, x0:x1] += res[:, :, :ph, :pw].cpu()
                weight[:, :, y0:y1, x0:x1] += 1.0
                n += 1
                ctx.progress(0.1 + 0.8 * n / total, f"Tile {n}/{total}")
    return (out / weight).squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).numpy()


def run_inference(input_path, weights_path, out_dir, apply_astro_stretch=True, tile=512,
                  overlap=64, device="auto", save16=False, ctx: Ctx = None) -> dict:
    ctx = ctx or Ctx()
    out_dir = safe_output_dir(out_dir)
    ctx.progress(0.0, "Loading model")
    dev = pick_device(device)
    ctx.log(f"[Infer] device={dev} weights={Path(weights_path).name} tile={tile} overlap={overlap}")
    model = load_model(weights_path, dev)
    ctx.check()
    ctx.progress(0.05, "Reading + stretching image")
    img = load_for_inference(str(input_path), apply_astro_stretch)
    ctx.log(f"[Infer] image {img.shape[1]}x{img.shape[0]}, stretch={'on' if apply_astro_stretch else 'off'}")
    restored = restore_tiled(model, img, dev, tile, overlap, ctx)

    stem = Path(input_path).stem
    restored_path = out_dir / f"{stem}_restored.png"
    compare_path = out_dir / f"{stem}_before_after.png"
    in_u8 = cv2.cvtColor((img * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
    out_u8 = cv2.cvtColor((restored * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(restored_path), out_u8)
    if save16:
        cv2.imwrite(str(out_dir / f"{stem}_restored_16bit.png"),
                    cv2.cvtColor((restored * 65535.0 + 0.5).astype(np.uint16), cv2.COLOR_RGB2BGR))
    fs = max(1.0, img.shape[1] / 1400.0)
    th = max(2, int(2 * fs))
    a, b = in_u8.copy(), out_u8.copy()
    cv2.putText(a, "Input (Raw/Stacked)", (20, int(40 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 200, 255), th)
    cv2.putText(b, "DeepRFT Restored", (20, int(40 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 120), th)
    side = np.hstack([a, b])
    cv2.imwrite(str(compare_path), side)
    ctx.progress(1.0, "Done")
    ctx.log(f"[Done] Restored image saved to : {restored_path}")
    ctx.log(f"[Done] Before/After figure     : {compare_path}")
    return dict(restored=str(restored_path), compare=str(compare_path), restored_array=restored,
                compare_rgb=cv2.cvtColor(side, cv2.COLOR_BGR2RGB))


# ============================================================================
# Self-test (synthetic burst -> stack -> ghost -> inference)
# ============================================================================
def run_selftest() -> int:
    import tempfile
    ctx = ConsoleCtx()
    print("[selftest] multi-point stacker (synthetic SER, raw Bayer)")
    import frame_io
    import multistack
    with tempfile.TemporaryDirectory() as _td:
        _rng = np.random.default_rng(0)
        _yy, _xx = np.mgrid[0:72, 0:96].astype(np.float32)
        _disk = np.clip(1.0 - np.hypot(_xx - 48, _yy - 36) / 24.0, 0, 1) ** 0.5 * (0.6 + 0.3 * np.sin(_yy / 3))
        _fr = []
        for _ in range(24):
            _sx, _sy = _rng.uniform(-3, 3, 2)
            _w = cv2.warpAffine(_disk, np.float32([[1, 0, _sx], [0, 1, _sy]]), (96, 72))
            _fr.append((np.clip(cv2.GaussianBlur(_w, (0, 0), _rng.uniform(0.5, 2.0)) + _rng.normal(0, 0.01, _w.shape), 0, 1)
                        * 65535).astype(np.uint16))
        frame_io.write_ser(Path(_td) / "t.ser", np.stack(_fr), "RGGB", 16)
        _res = stack_recording_job(str(Path(_td) / "t.ser"), _td, "map", "auto", None, dict(ap_size=32, workers=2), ctx)
        assert _res["image"].shape == (72, 96, 3) and _res["n_kept"] >= 2 and Path(_res["png"]).exists(), "stacker self-test failed"
    print("[selftest] liquid-mirror optics core")
    import lmt_core
    assert lmt_core.selftest(verbose=False), "liquid-mirror optics self-test failed"
    rng = np.random.default_rng(7)
    tmp = Path(tempfile.mkdtemp(prefix="cosmothon_selftest_"))
    burst = tmp / "burst"
    burst.mkdir()
    H = W = 256
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def gauss(cx, cy, s, a):
        return a * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))

    blurry = {3, 9, 15, 21}
    for i in range(24):
        cx, cy = 120 + 0.15 * i + rng.normal(0, 1.2), 130 - 0.1 * i + rng.normal(0, 1.2)
        s = 4.5 if i in blurry else 1.6
        # single pinhole star + 5 % ghost at (+12, -8), like the real calibration target
        im = gauss(cx, cy, s, 0.9) + gauss(cx + 12, cy - 8, 2.5, 0.05) + 0.02 + rng.normal(0, 0.003, (H, W))
        cv2.imwrite(str(burst / f"frame_{i:03d}.png"), (np.clip(im, 0, 1) * 65535).astype(np.uint16))

    print("[selftest] 1/3 burst stacker")
    st = stack_frames(burst, tmp / "out", ctx=ctx)
    rejected = len(blurry - set(st["kept_idx"]))
    assert st["n_kept"] >= 14, f"too many frames rejected ({st['n_kept']}/24)"
    assert rejected >= 3, f"blurry frames not rejected ({rejected}/4)"

    print("[selftest] 2/3 ghost calibrator")
    gh = run_measure_ghost(st["png"], tmp / "out", ctx=ctx)
    assert abs(gh["dx"] - 12) <= 2 and abs(gh["dy"] + 8) <= 2, f"ghost offset off: {gh['dx']},{gh['dy']}"

    print("[selftest] 3/3 DeepRFT inference (tile=128, overlap=32 -> exercises tiling + FFT)")
    if st["fits"]:
        a = load_for_inference(st["fits"])
        assert a.shape == (H, W, 3), "FITS round-trip shape mismatch"
    inf = run_inference(st["png"], resolve_weights(None), tmp / "out", tile=128, overlap=32,
                        device="cpu", ctx=ctx)
    r = inf["restored_array"]
    assert r.shape == (H, W, 3) and np.isfinite(r).all() and 0.0 <= r.min() and r.max() <= 1.0
    assert Path(inf["restored"]).is_file() and Path(inf["compare"]).is_file()
    print(f"SELFTEST PASSED  (kept {st['n_kept']}/24 frames, ghost dx={gh['dx']} dy={gh['dy']})")
    return 0


# ============================================================================
# Liquid mirror simulator: headless report
# ============================================================================
def sim_params_from_args(args):
    import lmt_core
    p = lmt_core.Params(rpm=args.rpm, diameter=args.dish_diameter, oil_depth=args.oil_depth_mm / 1000.0, liquid=args.liquid)
    if args.vinyl == "floating":
        p.vinyl_mode = "floating"
    elif args.vinyl == "flat":
        p.vinyl_shape = "flat"
    else:
        p.vinyl_shape, p.vinyl_curvature = "concave", args.kappa
    return p.validate()


def run_sim_report(args) -> int:
    import lmt_core
    p = sim_params_from_args(args)
    print(lmt_core.report_text(p))
    return 0


# ============================================================================
# GUI (Tkinter)
# ============================================================================
def launch_gui(start_tab: int = 0, theme: str = "glass", splash: bool = True, tint: str = "blue",
               opacity: float = 1.0, mode=None) -> int:
    import time as _time
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    try:
        root = tk.Tk()
    except tk.TclError as e:
        print(f"Cannot open a display: {e}\n"
              "Tkinter needs an X11 display (on Wayland compositors, XWayland must be running).\n"
              "Headless use: run with --stack / --measure-ghost / --infer (see --help).",
              file=sys.stderr)
        return 2
    root.title(f"{APP_NAME} {__version__}")
    root.geometry("1180x820")

    # Look: glass_theme.py (modern glass, default), retro_theme.py (late-90s/2000s classic) or plain clam.
    # Fallback chain if a module cannot be imported: glass -> retro -> clam.
    R = None
    for _name in ([] if theme == "clam" else (["glass_theme", "retro_theme"] if theme == "glass" else ["retro_theme"])):
        try:
            R = __import__(_name)
            break
        except Exception as e:  # noqa
            print(f"note: {_name} unavailable ({e})", file=sys.stderr)
            R = None
    splash_win, splash_t0 = None, _time.time()
    if R is not None and splash:
        try:
            root.withdraw()
            splash_win = R.Splash(root, tk, __version__, title=APP_NAME)
            splash_win.step(f"Applying the {getattr(R, 'NAME', 'classic')} theme...", 0.25)
        except Exception:  # noqa
            splash_win = None
            root.deiconify()
    if R is not None:
        if getattr(R, "NAME", "") == "glass":
            R.apply(root, tk, ttk, tint=tint, opacity=opacity, mode=mode)
        else:
            R.apply(root, tk, ttk)
    else:
        try:
            ttk.Style().theme_use("clam")
        except tk.TclError:
            pass
    try:   # simulator read-out colours exist for every theme (the glass theme re-colours them per mode)
        import liquid_mirror_tk as _lmt
        _lmt.ensure_label_styles(ttk.Style(), "light")
    except Exception:  # noqa
        pass
    if splash_win is not None:
        splash_win.step("Building the interface...", 0.55)

    IMG_TYPES = [("Images", "*.png *.jpg *.jpeg *.tif *.tiff *.fit *.fits"), ("All files", "*.*")]

    # ------------------------------------------------------------------ viewer
    class ImageViewer(tk.Canvas):
        """Zoom (wheel) / pan (drag) / click-to-pick image viewer; renders only the visible region."""

        def __init__(self, master, on_click=None):
            super().__init__(master, background="#101010", highlightthickness=0, height=300)
            self.img = None
            self.zoom, self.ox, self.oy = 1.0, 0.0, 0.0
            self.on_click = on_click
            self.markers = []
            self._photo = None
            self._ckey = self._cache = None
            self._press = None
            self.bind("<Configure>", lambda e: (self.fit() if self._press is None and self._auto_fit else None, self.render()))
            self._auto_fit = True
            self.bind("<ButtonPress-1>", self._on_press)
            self.bind("<B1-Motion>", self._on_drag)
            self.bind("<ButtonRelease-1>", self._on_release)
            self.bind("<MouseWheel>", lambda e: self._zoom_at(e.x, e.y, 1.25 if e.delta > 0 else 0.8))
            self.bind("<Button-4>", lambda e: self._zoom_at(e.x, e.y, 1.25))
            self.bind("<Button-5>", lambda e: self._zoom_at(e.x, e.y, 0.8))

        def set_image(self, rgb_u8):
            self.img = np.ascontiguousarray(rgb_u8)
            self._ckey = self._cache = None
            self._auto_fit = True
            self.fit()
            self.render()

        def set_markers(self, markers):
            self.markers = markers
            self.render()

        def fit(self):
            if self.img is None:
                return
            cw, ch = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
            h, w = self.img.shape[:2]
            self.zoom = min(cw / w, ch / h)
            self.ox = -(cw / self.zoom - w) / 2
            self.oy = -(ch / self.zoom - h) / 2

        def _zoom_at(self, sx, sy, f):
            if self.img is None:
                return
            self._auto_fit = False
            ix, iy = sx / self.zoom + self.ox, sy / self.zoom + self.oy
            self.zoom = min(max(self.zoom * f, 0.02), 64.0)
            self.ox, self.oy = ix - sx / self.zoom, iy - sy / self.zoom
            self.render()

        def _on_press(self, e):
            self._press = (e.x, e.y, self.ox, self.oy, False)

        def _on_drag(self, e):
            if self._press is None or self.img is None:
                return
            x0, y0, ox0, oy0, moved = self._press
            if moved or abs(e.x - x0) + abs(e.y - y0) > 4:
                self._auto_fit = False
                self.ox, self.oy = ox0 - (e.x - x0) / self.zoom, oy0 - (e.y - y0) / self.zoom
                self._press = (x0, y0, ox0, oy0, True)
                self.render()

        def _on_release(self, e):
            p, self._press = self._press, None
            if p and not p[4] and self.img is not None and self.on_click:
                ix, iy = int(math.floor(e.x / self.zoom + self.ox)), int(math.floor(e.y / self.zoom + self.oy))
                h, w = self.img.shape[:2]
                if 0 <= ix < w and 0 <= iy < h:
                    self.on_click(ix, iy)

        def render(self):
            self.delete("all")
            self._photo = None
            if self.img is None:
                return
            cw, ch = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
            H, W = self.img.shape[:2]
            z = self.zoom
            x0, y0 = max(0, math.floor(self.ox)), max(0, math.floor(self.oy))
            x1, y1 = min(W, math.ceil(self.ox + cw / z)), min(H, math.ceil(self.oy + ch / z))
            if x1 <= x0 or y1 <= y0:
                return
            if z < 1.0:
                key = round(z, 4)
                if self._ckey != key:
                    self._cache = cv2.resize(self.img, (max(1, int(W * z)), max(1, int(H * z))),
                                             interpolation=cv2.INTER_AREA)
                    self._ckey = key
                sx0, sy0 = int(x0 * z), int(y0 * z)
                sx1, sy1 = min(self._cache.shape[1], int(math.ceil(x1 * z))), min(self._cache.shape[0], int(math.ceil(y1 * z)))
                tilearr = self._cache[sy0:sy1, sx0:sx1]
                px, py = sx0 - self.ox * z, sy0 - self.oy * z
            else:
                crop = self.img[y0:y1, x0:x1]
                tilearr = cv2.resize(crop, (max(1, int(round((x1 - x0) * z))), max(1, int(round((y1 - y0) * z)))),
                                     interpolation=cv2.INTER_NEAREST)
                px, py = (x0 - self.ox) * z, (y0 - self.oy) * z
            ok, buf = cv2.imencode(".png", cv2.cvtColor(tilearr, cv2.COLOR_RGB2BGR))
            if not ok:
                return
            self._photo = tk.PhotoImage(data=base64.b64encode(buf.tobytes()).decode("ascii"))
            self.create_image(px, py, image=self._photo, anchor="nw")
            pts = []
            for m in self.markers:
                sx, sy = (m["x"] + 0.5 - self.ox) * z, (m["y"] + 0.5 - self.oy) * z
                pts.append((sx, sy))
                self.create_oval(sx - 12, sy - 12, sx + 12, sy + 12, outline=m["color"], width=2)
                self.create_text(sx + 16, sy - 14, text=m["label"], fill=m["color"], anchor="w")
            if len(pts) == 2:
                self.create_line(*pts[0], *pts[1], fill="#ffff00", width=2, arrow="last")

    # ------------------------------------------------------------------ task tab base
    class TaskTab(ttk.Frame):
        def __init__(self, master, app):
            super().__init__(master, padding=8)
            self.app = app
            self._thread = self._q = self._ctx = self._on_success = None

        def build_bottom(self, run_text, run_cmd):
            bottom = ttk.Frame(self)
            bottom.pack(side="bottom", fill="x")
            row = ttk.Frame(bottom)
            row.pack(fill="x", pady=(6, 2))
            self.run_btn = ttk.Button(row, text=run_text, command=run_cmd)
            self.run_btn.pack(side="left")
            self.cancel_btn = ttk.Button(row, text="Cancel", command=self.cancel)
            self.cancel_btn.pack(side="left", padx=6)
            self.cancel_btn.state(["disabled"])
            self.bar = ttk.Progressbar(row, maximum=100, length=320)
            self.bar.pack(side="left", padx=8)
            self.status = tk.StringVar(value="Idle")
            ttk.Label(row, textvariable=self.status).pack(side="left")
            lf = ttk.Frame(bottom)
            lf.pack(fill="x")
            self.log_box = tk.Text(lf, height=7, wrap="word", state="disabled", background="#181818",
                                   foreground="#d8d8d8", relief="flat")
            sb = ttk.Scrollbar(lf, command=self.log_box.yview)
            self.log_box.configure(yscrollcommand=sb.set)
            self.log_box.pack(side="left", fill="x", expand=True)
            sb.pack(side="right", fill="y")

        def append_log(self, msg):
            self.log_box.configure(state="normal")
            self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")

        def busy(self):
            return self._thread is not None and self._thread.is_alive()

        def start_job(self, fn, on_success):
            if self.busy():
                return
            self._q = queue.Queue()
            self._ctx = QueueCtx(self._q)
            self._on_success = on_success
            self.bar["value"] = 0
            self.run_btn.state(["disabled"])
            self.cancel_btn.state(["!disabled"])

            def target():
                try:
                    self._q.put(("done", fn(self._ctx)))
                except Cancelled:
                    self._q.put(("cancelled", None))
                except BaseException:
                    self._q.put(("error", traceback.format_exc()))

            self._thread = threading.Thread(target=target, daemon=True)
            self._thread.start()
            self.after(80, self._poll)

        def cancel(self):
            if self._ctx:
                self._ctx.cancel_event.set()
                self.status.set("Cancelling...")

        def _finish(self):
            self.run_btn.state(["!disabled"])
            self.cancel_btn.state(["disabled"])

        def _poll(self):
            try:
                while True:
                    item = self._q.get_nowait()
                    kind = item[0]
                    if kind == "log":
                        self.append_log(item[1])
                    elif kind == "progress":
                        self.bar["value"] = max(0.0, min(1.0, item[1])) * 100
                        self.status.set(item[2])
                    elif kind == "done":
                        self._finish()
                        self.status.set("Done")
                        self._on_success(item[1])
                        return
                    elif kind == "cancelled":
                        self._finish()
                        self.status.set("Cancelled")
                        self.append_log("Cancelled.")
                        return
                    elif kind == "error":
                        self._finish()
                        self.status.set("Error")
                        self.append_log(item[1])
                        messagebox.showerror(APP_NAME, item[1].strip().splitlines()[-1])
                        return
            except queue.Empty:
                pass
            self.after(80, self._poll)

    def path_row(parent, label, var, buttons):
        f = ttk.Frame(parent)
        f.pack(fill="x", pady=2)
        ttk.Label(f, text=label, width=14).pack(side="left")
        ttk.Entry(f, textvariable=var).pack(side="left", fill="x", expand=True, padx=4)
        for text, cmd in buttons:
            ttk.Button(f, text=text, command=cmd).pack(side="left", padx=2)
        return f

    def spin(parent, label, var, lo, hi, inc=1, width=7):
        ttk.Label(parent, text=label).pack(side="left", padx=(10, 2))
        ttk.Spinbox(parent, textvariable=var, from_=lo, to=hi, increment=inc, width=width).pack(side="left")

    # ------------------------------------------------------------------ tab 1
    class StackTab(TaskTab):
        def __init__(self, master, app):
            super().__init__(master, app)
            self.path = tk.StringVar()
            self.sigma = tk.StringVar(value="1.5")
            self.align = tk.StringVar(value="centroid")
            self.maxshift = tk.StringVar(value="0")
            self.engine = tk.StringVar(value=ENGINE_LABELS["classic"])
            self.color = tk.StringVar(value=COLOR_LABELS["auto"])
            self.target = tk.StringVar(value=TARGET_LABELS["planet"])
            self.keep_pct = tk.StringVar(value="25")
            self.ap_size = tk.StringVar(value="64")
            self.min_bright = tk.StringVar(value="10")
            self.workers = tk.StringVar(value="0")
            self.buffer_mb = tk.StringVar(value="1024")
            self.build_bottom("Run Stack", self.run)
            path_row(self, "Frames / video", self.path,
                     [("Folder...", self.pick_folder), ("Video/File...", self.pick_video)])
            opt = ttk.Frame(self)
            opt.pack(fill="x", pady=2)
            spin(opt, "Reject below median - k*sigma, k=", self.sigma, 0, 10, 0.5)
            ttk.Label(opt, text="Align").pack(side="left", padx=(14, 2))
            ttk.Combobox(opt, textvariable=self.align, values=["centroid", "phase"], width=9,
                         state="readonly").pack(side="left")
            spin(opt, "Max wobble px (0=off)", self.maxshift, 0, 500, 1)
            ttk.Label(self, text="centroid = lock on the brightest star (pinhole/test star); "
                                 "phase = whole-frame phase correlation (star fields).",
                      style="Hint.TLabel").pack(anchor="w")
            eng = ttk.LabelFrame(self, text="Planetary / lunar / solar stacking (AutoStakkert-style)", padding=4)
            eng.pack(fill="x", pady=4)
            r1 = ttk.Frame(eng)
            r1.pack(fill="x")
            ttk.Label(r1, text="Engine").pack(side="left")
            self.cb_engine = ttk.Combobox(r1, textvariable=self.engine, values=list(ENGINE_LABELS.values()),
                                          width=30, state="readonly")
            self.cb_engine.pack(side="left", padx=4)
            ttk.Label(r1, text="Colour").pack(side="left", padx=(12, 2))
            ttk.Combobox(r1, textvariable=self.color, values=list(COLOR_LABELS.values()), width=22,
                         state="readonly").pack(side="left")
            ttk.Label(r1, text="Target").pack(side="left", padx=(12, 2))
            self.cb_target = ttk.Combobox(r1, textvariable=self.target, values=list(TARGET_LABELS.values()),
                                          width=24, state="readonly")
            self.cb_target.pack(side="left")
            r2 = ttk.Frame(eng)
            r2.pack(fill="x", pady=(4, 0))
            self.sp = []
            for label, var, lo, hi, inc in (("Keep % (per point)", self.keep_pct, 1, 100, 5),
                                            ("AP size px", self.ap_size, 16, 256, 8),
                                            ("Min brightness %", self.min_bright, 0, 100, 5),
                                            ("Workers (0=auto)", self.workers, 0, 64, 1),
                                            ("Buffer MB", self.buffer_mb, 0, 65536, 256)):
                ttk.Label(r2, text=label).pack(side="left", padx=(10, 2))
                w = ttk.Spinbox(r2, textvariable=var, from_=lo, to=hi, increment=inc, width=7)
                w.pack(side="left")
                self.sp.append(w)
            ttk.Label(eng, style="Hint.TLabel", wraplength=900, text=(
                "Classic = the star/pinhole stacker above. Global = whole-frame alignment, best frames averaged. "
                "Multi-point (MAP) = many small alignment points, each stacking its own best frames: corrects "
                "seeing distortions across the field (Moon, Sun, planets). Reads SER, AVI, image folders; mono, "
                "RGB and raw Bayer; 8/16 bit.")).pack(anchor="w", pady=(4, 0))
            self.engine.trace_add("write", self._sync_engine)
            self._sync_engine()
            self.view = ImageViewer(self)
            self.view.pack(fill="both", expand=True, pady=6)

        def _sync_engine(self, *_):
            eng = ENGINE_KEYS.get(self.engine.get(), "classic")
            state = "disabled" if eng == "classic" else "normal"
            for w in self.sp:
                w.configure(state=state)
            self.cb_target.configure(state="disabled" if eng == "classic" else "readonly")

        def pick_folder(self):
            d = filedialog.askdirectory(title="Folder of burst frames")
            if d:
                self.path.set(d)

        def pick_video(self):
            f = filedialog.askopenfilename(title="Video file", filetypes=[("Recordings", "*.ser *.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
            if f:
                self.path.set(f)

        def run(self):
            try:
                src, sig, ms = self.path.get().strip(), float(self.sigma.get()), float(self.maxshift.get())
            except ValueError:
                return messagebox.showerror(APP_NAME, "Check the numeric options.")
            if not src:
                return messagebox.showwarning(APP_NAME, "Choose a frames folder or video first.")
            out, align = self.app.out_var.get(), self.align.get()
            eng = ENGINE_KEYS.get(self.engine.get(), "classic")
            color, bayer = COLOR_KEYS.get(self.color.get(), ("auto", None))
            try:
                opts = dict(align=TARGET_KEYS.get(self.target.get(), "planet"), keep_pct=float(self.keep_pct.get()),
                            ap_size=int(float(self.ap_size.get())), min_bright=float(self.min_bright.get()) / 100.0,
                            workers=int(float(self.workers.get())), buffer_mb=int(float(self.buffer_mb.get())))
            except ValueError:
                return messagebox.showerror(APP_NAME, "Check the numeric options.")
            self.start_job(lambda ctx: stack_frames(src, out, sig, align, ms, ctx=ctx, engine=eng, color=color,
                                                    bayer=bayer, stack_opts=opts), self.done)

        def done(self, res):
            self.view.set_image(auto_stretch_u8(res["image"]))
            self.append_log(f"Kept {res['n_kept']}/{res['n_total']} frames."
                            + (f" {res['ap_count']} alignment points." if res.get("ap_count") else ""))
            self.app.on_stack_done(res["png"])

    # ------------------------------------------------------------------ tab 2
    class GhostTab(ttk.Frame):
        def __init__(self, master, app):
            super().__init__(master, padding=8)
            self.app = app
            self.path = tk.StringVar()
            self.excl = tk.StringVar(value="8")
            self.mode = tk.StringVar(value="auto")
            self.info = tk.StringVar(value="Load an image, then Measure (auto) or pick Manual and click master, then ghost.")
            self.gray = self.disp = self.res = None
            self.clicks = []
            path_row(self, "Stacked image", self.path,
                     [("Browse...", self.pick), ("Use Stage 1 result", self.use_stack)])
            opt = ttk.Frame(self)
            opt.pack(fill="x", pady=2)
            ttk.Radiobutton(opt, text="Auto-detect", variable=self.mode, value="auto", command=self.reset).pack(side="left")
            ttk.Radiobutton(opt, text="Manual (click)", variable=self.mode, value="manual", command=self.reset).pack(side="left", padx=8)
            spin(opt, "Exclusion radius px", self.excl, 1, 200)
            ttk.Button(opt, text="Measure", command=self.measure).pack(side="left", padx=12)
            ttk.Button(opt, text="Export overlay + JSON", command=self.export).pack(side="left")
            ttk.Label(self, textvariable=self.info, wraplength=1100, justify="left").pack(fill="x", pady=4)
            self.view = ImageViewer(self, on_click=self.click)
            self.view.pack(fill="both", expand=True)

        def pick(self):
            f = filedialog.askopenfilename(filetypes=IMG_TYPES)
            if f:
                self.path.set(f)
                self.load()

        def use_stack(self):
            if self.app.last_stack:
                self.path.set(self.app.last_stack)
                self.load()
            else:
                messagebox.showinfo(APP_NAME, "Run Stage 1 first (or browse for an image).")

        def load(self):
            try:
                raw, _ = read_raw(self.path.get().strip())
            except Exception as e:
                return messagebox.showerror(APP_NAME, str(e))
            self.gray = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY)
            self.disp = auto_stretch_u8(raw)
            self.view.set_image(self.disp)
            self.reset()

        def reset(self):
            self.clicks, self.res = [], None
            self.view.set_markers([])
            self.info.set("Manual: click the MASTER star." if self.mode.get() == "manual"
                          else "Press Measure to auto-detect (single pinhole star only; for star fields use Manual).")

        def click(self, x, y):
            if self.gray is None or self.mode.get() != "manual":
                return
            if len(self.clicks) >= 2:
                self.clicks = []
            self.clicks.append((x, y))
            if len(self.clicks) == 1:
                self.view.set_markers([dict(x=x, y=y, color="#00ff00", label="master?")])
                self.info.set("Now click the GHOST peak.")
            else:
                self.measure()

        def measure(self):
            if self.gray is None:
                if not self.path.get().strip():
                    return messagebox.showwarning(APP_NAME, "Choose an image first.")
                self.load()
                if self.gray is None:
                    return
            try:
                exc = int(float(self.excl.get()))
                if self.mode.get() == "manual":
                    if len(self.clicks) < 2:
                        return self.info.set("Manual: click the master star, then the ghost.")
                    r = measure_ghost(self.gray, exc, self.clicks[0], self.clicks[1])
                else:
                    r = measure_ghost(self.gray, exc)
            except Exception as e:
                return messagebox.showerror(APP_NAME, str(e))
            self.res = r
            self.view.set_markers([dict(x=r["master"][0], y=r["master"][1], color="#00ff00", label="master"),
                                   dict(x=r["ghost"][0], y=r["ghost"][1], color="#ffa500",
                                        label=f"ghost ~{r['ratio_percent']:.2f}%")])
            self.info.set(f"Master {r['master']}  |  Ghost {r['ghost']}  |  dx={r['dx']}, dy={r['dy']}  "
                          f"(sub-pixel {r['dx_subpixel']:.2f}, {r['dy_subpixel']:.2f})  |  "
                          f"ratio {r['ratio_percent']:.2f}%      ->  GHOST_DX = {r['dx']}, GHOST_DY = {r['dy']}")

        def export(self):
            if self.res is None:
                return messagebox.showinfo(APP_NAME, "Measure first.")
            try:
                p = export_ghost(self.res, self.disp, Path(self.path.get()).stem, self.app.out_var.get())
            except Exception as e:
                return messagebox.showerror(APP_NAME, str(e))
            messagebox.showinfo(APP_NAME, f"Saved:\n{p['overlay']}\n{p['json']}")

    # ------------------------------------------------------------------ tab 3
    class InferTab(TaskTab):
        def __init__(self, master, app):
            super().__init__(master, app)
            self.path = tk.StringVar()
            self.tile, self.overlap = tk.StringVar(value="512"), tk.StringVar(value="64")
            self.stretch, self.save16 = tk.BooleanVar(value=True), tk.BooleanVar(value=False)
            self.custom = None
            self.labels = {}
            bw = bundled_weights()
            if "base" in bw:
                self.labels["Base: deeprft_best.pth"] = bw["base"]
            if "empirical" in bw:
                self.labels["Empirical: deeprft_empirical_best.pth"] = bw["empirical"]
            self.CUSTOM = "Custom .pth file..."
            self.wvar = tk.StringVar(value=next(iter(self.labels), self.CUSTOM))
            self.build_bottom("Run Deconvolution", self.run)
            path_row(self, "Input image", self.path,
                     [("Browse...", self.pick), ("Use Stage 1 result", self.use_stack)])
            w = ttk.Frame(self)
            w.pack(fill="x", pady=2)
            ttk.Label(w, text="Weights", width=14).pack(side="left")
            cb = ttk.Combobox(w, textvariable=self.wvar, values=list(self.labels) + [self.CUSTOM],
                              state="readonly", width=42)
            cb.pack(side="left", padx=4)
            cb.bind("<<ComboboxSelected>>", self.on_weights)
            self.wlabel = ttk.Label(w, text="", style="Hint.TLabel")
            self.wlabel.pack(side="left", padx=6)
            o = ttk.Frame(self)
            o.pack(fill="x", pady=2)
            spin(o, "Tile", self.tile, 64, 4096, 64)
            spin(o, "Overlap", self.overlap, 0, 1024, 8)
            ttk.Checkbutton(o, text="Astro stretch (match training)", variable=self.stretch).pack(side="left", padx=14)
            ttk.Checkbutton(o, text="Also save 16-bit", variable=self.save16).pack(side="left")
            ttk.Label(o, text="CPU inference can take minutes on large frames.", style="Hint.TLabel").pack(side="left", padx=14)
            self.view = ImageViewer(self)
            self.view.pack(fill="both", expand=True, pady=6)
            if not self.labels:
                self.append_log("No bundled weights found - pick a custom .pth file.")

        def pick(self):
            f = filedialog.askopenfilename(filetypes=IMG_TYPES)
            if f:
                self.path.set(f)

        def use_stack(self):
            if self.app.last_stack:
                self.path.set(self.app.last_stack)
            else:
                messagebox.showinfo(APP_NAME, "Run Stage 1 first (or browse for an image).")

        def on_weights(self, _=None):
            if self.wvar.get() == self.CUSTOM:
                f = filedialog.askopenfilename(title="DeepRFTAstro weights", filetypes=[("PyTorch", "*.pth *.pt"), ("All", "*.*")])
                if f:
                    self.custom = Path(f)
                    self.wlabel.configure(text=self.custom.name)
                else:
                    self.wvar.set(next(iter(self.labels), self.CUSTOM))
            else:
                self.wlabel.configure(text="")

        def weights(self):
            if self.wvar.get() == self.CUSTOM:
                return self.custom
            return self.labels.get(self.wvar.get())

        def run(self):
            src, wp = self.path.get().strip(), self.weights()
            if not src or not Path(src).is_file():
                return messagebox.showwarning(APP_NAME, "Choose an input image.")
            if wp is None:
                return messagebox.showwarning(APP_NAME, "Choose a weights file.")
            try:
                tile, ov = int(self.tile.get()), int(self.overlap.get())
            except ValueError:
                return messagebox.showerror(APP_NAME, "Tile/overlap must be integers.")
            out, st, s16 = self.app.out_var.get(), self.stretch.get(), self.save16.get()
            self.start_job(lambda ctx: run_inference(src, wp, out, st, tile, ov, "auto", s16, ctx), self.done)

        def done(self, res):
            self.view.set_image(res["compare_rgb"])

    # ------------------------------------------------------------------ app shell
    class App:
        def __init__(self):
            self.last_stack = None
            self.out_var = tk.StringVar(value=str(default_output_dir()))
            self.statusbar = None
            if R is not None:   # classic chrome: gradient banner on top, sunken status bar at the bottom
                self.banner = R.Banner(root, tk, APP_NAME, "Burst stacking  |  Ghost calibration  |  "
                                       "DeepRFT deconvolution  |  Liquid mirror simulator", __version__)
                self.banner.canvas.pack(fill="x")
                self.statusbar = R.StatusBar(root, tk, ttk)
                self.statusbar.frame.pack(side="bottom", fill="x", padx=2, pady=(0, 2))
            top = ttk.Frame(root, padding=(8, 8, 8, 0))
            top.pack(fill="x")
            path_row(top, "Output folder", self.out_var, [("Browse...", self.pick_out)])
            nb = ttk.Notebook(root)
            nb.pack(fill="both", expand=True, padx=4, pady=4)
            self.t1, self.t2, self.t3 = StackTab(nb, self), GhostTab(nb, self), InferTab(nb, self)
            nb.add(self.t1, text="1. Burst Stacker")
            nb.add(self.t2, text="2. Ghost Calibrator")
            nb.add(self.t3, text="3. DeepRFT Deconvolver")
            self.t4 = None
            try:   # the simulator tab is optional: the pipeline keeps working if its modules are missing
                from liquid_mirror_tk import SimTab
                self.t4 = SimTab(nb, APP_NAME, out_var=self.out_var)
                nb.add(self.t4, text="4. Liquid Mirror Simulator")
                if start_tab == 3:
                    nb.select(self.t4)
            except Exception as e:  # noqa
                print(f"note: liquid-mirror simulator tab unavailable ({e})", file=sys.stderr)
            self.nb = nb
            if R is not None:
                try:
                    self._classic_chrome(nb)
                except Exception as e:  # noqa
                    print(f"note: classic menu/status bar unavailable ({e})", file=sys.stderr)

        def _classic_chrome(self, nb):
            names = ["1. Burst Stacker", "2. Ghost Calibrator", "3. DeepRFT Deconvolver"]
            if self.t4 is not None:
                names.append("4. Liquid Mirror Simulator")
            hints = ["Burst Stacker - stack a folder of frames or a video into one image",
                     "Ghost Calibrator - click the star and its ghost to measure offset and ratio",
                     "DeepRFT Deconvolver - restore the stacked image (tiled, CPU)",
                     "Liquid Mirror Simulator - wheel: zoom   drag: pan   double-click: fit view"]
            sb = self.statusbar

            def on_tab(_e=None):
                try:
                    sb.set(0, hints[nb.index("current")])
                except Exception:
                    pass

            def out_changed(*_):
                d = self.out_var.get()
                sb.set(1, "Output: " + (d if len(d) <= 40 else "..." + d[-37:]))

            nb.bind("<<NotebookTabChanged>>", on_tab)
            self.out_var.trace_add("write", out_changed)
            out_changed()
            sb.set(2, f"CPU    v{__version__}")
            on_tab()
            cmds = dict(
                choose_out=self.pick_out, open_results=self.open_results, quit=root.destroy,
                goto=lambda i: nb.select(i) if i < len(names) else None,
                quickstart=lambda: messagebox.showinfo("Quick start", R.QUICKSTART),
                about=lambda: R.show_about(root, tk, ttk, APP_NAME, __version__))
            appearance = None
            if getattr(R, "NAME", "") == "glass":
                def set_mode(m):
                    info = R.switch(root, tk, ttk, mode=m)
                    sb.set(0, f"Appearance: {info['mode']}" + (" (auto)" if info["requested"] == "auto" else ""))

                appearance = dict(get=lambda: R.STATE["requested"], set=set_mode,
                                  toggle=lambda: set_mode("light" if R.STATE["mode"] == "dark" else "dark"))
            R.install_menu(root, tk, cmds, names, appearance=appearance)

        def open_results(self):
            if not R.open_folder(self.out_var.get()):
                messagebox.showwarning(APP_NAME, "Could not open the results folder.")

        def pick_out(self):
            d = filedialog.askdirectory(title="Output folder")
            if d:
                self.out_var.set(d)

        def on_stack_done(self, png):
            self.last_stack = png
            self.t2.path.set(png)
            self.t3.path.set(png)

    App()
    if splash_win is not None:
        splash_win.step("Ready.", 1.0)

        def _finish():
            splash_win.close()
            root.deiconify()
            root.lift()
        root.after(max(150, 1000 - int((_time.time() - splash_t0) * 1000)), _finish)
    root.mainloop()
    return 0


# ============================================================================
# CLI
# ============================================================================
def _xy(s):
    try:
        a, b = s.split(",")
        return float(a), float(b)
    except Exception:
        raise argparse.ArgumentTypeError("expected X,Y (e.g. 812,640)")


def build_parser():
    p = argparse.ArgumentParser(
        prog="ss17-Astrosuite",
        description=f"{APP_NAME} {__version__}: burst stacker -> ghost calibrator -> DeepRFTAstro deconvolver. "
                    "With no mode flag the 4-tab GUI opens (the 4th tab is the liquid-mirror simulator).",
        epilog="Example (headless pipeline):\n"
               "  ss17-Astrosuite --stack ./burst --out ./res\n"
               "  ss17-Astrosuite --measure-ghost ./res/burst_stacked_16bit.png --out ./res\n"
               "  ss17-Astrosuite --infer ./res/burst_stacked_16bit.png --weights empirical --out ./res",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    m = p.add_argument_group("modes (several may be given; they run in order stack, ghost, infer)")
    m.add_argument("--stack", metavar="FOLDER|VIDEO", help="Stage 1: stack a folder of frames or an .mp4/.avi")
    m.add_argument("--measure-ghost", metavar="IMAGE", help="Stage 2: measure ghost (dx, dy, ratio) + overlay")
    m.add_argument("--infer", metavar="IMAGE", help="Stage 3: DeepRFTAstro tiled restoration")
    m.add_argument("--gui", action="store_true", help="Force the GUI")
    m.add_argument("--selftest", action="store_true", help="Run a synthetic end-to-end self test")
    m.add_argument("--sim", action="store_true", help="Open the GUI on the liquid-mirror simulator tab")
    m.add_argument("--sim-report", action="store_true",
                   help="Print a liquid-mirror report (ghost / master focus, image quality) and exit")
    p.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    p.add_argument("--out", default=str(default_output_dir()), metavar="DIR",
                   help="Output folder (default: ~/Cosmothon_Results; never inside the AppImage)")
    s = p.add_argument_group("stacker options")
    s.add_argument("--keep-sigma", type=float, default=1.5, help="Reject frames below median - K*sigma sharpness (default 1.5)")
    s.add_argument("--align", choices=["centroid", "phase"], default="centroid", help="Alignment method (default centroid)")
    s.add_argument("--max-shift", type=float, default=0.0, help="Also reject frames wobbling > N px from median (0=off)")
    s.add_argument("--engine", choices=list(ENGINES), default="classic",
                   help="classic = star/pinhole stacker; global / map = AutoStakkert-style (map = multi-point)")
    s.add_argument("--color", choices=["auto", "mono", "rgb", "bayer"], default="auto",
                   help="Recording colour mode (default: from the file)")
    s.add_argument("--bayer", choices=["RGGB", "BGGR", "GRBG", "GBRG"], default=None,
                   help="Bayer pattern for raw mosaics (default: from the SER header)")
    s.add_argument("--target", choices=["planet", "surface"], default="planet",
                   help="global/map alignment: planet = centre of gravity, surface = correlation (Moon/Sun)")
    s.add_argument("--keep-pct", type=float, default=25.0, help="global/map: percent of best frames kept (default 25)")
    s.add_argument("--ap-size", type=int, default=64, help="map: alignment point size in px (default 64)")
    s.add_argument("--ap-overlap", type=float, default=0.5, help="map: overlap of neighbouring points (default 0.5)")
    s.add_argument("--min-bright", type=float, default=10.0, help="map: percent of max brightness an AP needs (default 10)")
    s.add_argument("--prefilter-pct", type=float, default=80.0, help="global/map: percent of frames analysed (default 80)")
    s.add_argument("--workers", type=int, default=0, help="global/map: worker threads (0 = all cores)")
    s.add_argument("--buffer-mb", type=int, default=1024, help="global/map: RAM frame cache in MB (default 1024)")
    s.add_argument("--stack-quality", choices=["laplace", "gradient"], default="laplace", help="global/map: sharpness metric")
    ap = p.add_argument_group("appearance (GUI)")
    ap.add_argument("--theme", choices=["glass", "retro", "clam"], default=os.environ.get("COSMOTHON_THEME", "glass"),
                    help="glass = modern glossy look (default), retro = late-90s/2000s 3D look, clam = plain ttk look")
    ap.add_argument("--mode", choices=["auto", "light", "dark"], default=None,
                    help="glass theme appearance: light, dark, or auto (follow the desktop). Default: the saved choice, else auto")
    ap.add_argument("--tint", choices=["blue", "teal", "graphite"], default=os.environ.get("COSMOTHON_TINT", "blue"),
                    help="accent colour of the glass theme (default blue)")
    ap.add_argument("--opacity", type=float, default=float(os.environ.get("COSMOTHON_OPACITY", "1.0")),
                    help="window opacity 0.55-1.0 for a see-through glass effect on a compositing desktop (default 1.0)")
    ap.add_argument("--no-splash", action="store_true", help="Skip the start-up splash screen")
    q = p.add_argument_group("simulator options (with --sim-report)")
    q.add_argument("--rpm", type=float, default=30.0, help="Dish rotation speed, rounds per minute (default 30)")
    q.add_argument("--dish-diameter", type=float, default=1.0, metavar="M", help="Dish diameter in meters (default 1)")
    q.add_argument("--vinyl", choices=["flat", "concave", "floating"], default="concave",
                   help="Vinyl sheet: flat / concave (under the oil) / floating on the oil (default concave)")
    q.add_argument("--kappa", type=float, default=4 / 7, help="Concave vinyl curvature, 0 flat .. 1 = oil (default 4/7)")
    q.add_argument("--oil-depth-mm", type=float, default=3.0, help="Oil depth at the dish center, mm (default 3)")
    q.add_argument("--liquid", choices=list(__import__("lmt_core").LIQUIDS), default="siliconeOil5k",
                   help="Liquid: siliconeOil5k (default), silicone100, silicone10k, silicone50k, water, glycerin, cookingOil")
    g = p.add_argument_group("ghost options")
    g.add_argument("--exclusion", type=int, default=8, help="Exclusion radius around master peak, px (default 8)")
    g.add_argument("--master", type=_xy, metavar="X,Y", help="Manual master star position (snaps to local max)")
    g.add_argument("--ghost", type=_xy, metavar="X,Y", help="Manual ghost position (snaps to local max)")
    i = p.add_argument_group("inference options")
    i.add_argument("--weights", default=None, metavar="base|empirical|FILE.pth", help="Weights (default: bundled base)")
    i.add_argument("--tile", type=int, default=512)
    i.add_argument("--overlap", type=int, default=64)
    i.add_argument("--no-stretch", action="store_true", help="Skip the arcsinh stretch (input already stretched)")
    i.add_argument("--save16", action="store_true", help="Also write a 16-bit restored PNG")
    i.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return p


def _safe_streams():
    """A terminal / locale that cannot print the 'ß' must not crash the program: replace instead of raising."""
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(errors="replace")
        except Exception:
            pass


def main(argv=None) -> int:
    _safe_streams()
    args = build_parser().parse_args(argv)
    if args.selftest:
        return run_selftest()
    if args.sim_report:
        return run_sim_report(args)
    if args.sim or not (args.stack or args.measure_ghost or args.infer) or args.gui:
        return launch_gui(start_tab=3 if args.sim else 0, theme=args.theme,
                          splash=not (args.no_splash or os.environ.get("COSMOTHON_NO_SPLASH")),
                          tint=args.tint, opacity=args.opacity, mode=args.mode)
    ctx = ConsoleCtx()
    try:
        if args.stack:
            stack_frames(args.stack, args.out, args.keep_sigma, args.align, args.max_shift, ctx=ctx,
                         engine=args.engine, color=args.color, bayer=args.bayer,
                         stack_opts=dict(align=args.target, keep_pct=args.keep_pct, ap_size=args.ap_size,
                                         ap_overlap=args.ap_overlap, min_bright=args.min_bright / 100.0,
                                         prefilter_pct=args.prefilter_pct, workers=args.workers,
                                         buffer_mb=args.buffer_mb, quality=args.stack_quality))
        if args.measure_ghost:
            run_measure_ghost(args.measure_ghost, args.out, args.exclusion, args.master, args.ghost, ctx=ctx)
        if args.infer:
            run_inference(args.infer, resolve_weights(args.weights), args.out, not args.no_stretch,
                          args.tile, args.overlap, args.device, args.save16, ctx=ctx)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
