"""
frame_io.py - read planetary / lunar / solar recordings: mono, colour (RGB) and raw Bayer, 8 or 16 bit.

Sources: .ser (all SER colour ids, either byte order, memory-mapped), video files (cv2.VideoCapture), and folders of
images (.png .tif .tiff .jpg .bmp .fits). Every frame is returned as float32 in [0, 1]:
    mono   -> (H, W)
    colour -> (H, W, 3) in RGB order
No GUI and no dependency besides numpy and OpenCV (astropy only for FITS, imported lazily).

    src = open_source("jupiter.ser")                 # colour mode from the SER header (auto)
    src = open_source("moon.avi", color="bayer", bayer="RGGB")   # a raw mosaic stored in an AVI
    for i, frame in src.frames(): ...
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

BAYER_PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")
COLOR_CHOICES = ("auto", "mono", "rgb", "bayer")
IMAGE_EXTS = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".fits", ".fit", ".fts"}
VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv", ".wmv"}

# OpenCV names the Bayer codes after the *second* row/column; these are the (old, version independent) names that
# decode each real sensor layout. Verified against a synthetic mosaic in the tests.
_BAYER_CV = {"RGGB": "COLOR_BayerBG2RGB", "BGGR": "COLOR_BayerRG2RGB",
             "GRBG": "COLOR_BayerGB2RGB", "GBRG": "COLOR_BayerGR2RGB"}
_SER_COLOR_ID = {0: ("mono", None), 8: ("bayer", "RGGB"), 9: ("bayer", "GRBG"), 10: ("bayer", "GBRG"),
                 11: ("bayer", "BGGR"), 100: ("rgb", None), 101: ("bgr", None)}
_SER_ID_OF = {"mono": 0, "RGGB": 8, "GRBG": 9, "GBRG": 10, "BGGR": 11, "rgb": 100, "bgr": 101}
SER_HEADER = 178


class FrameError(Exception):
    pass


@dataclass
class SourceInfo:
    kind: str                 # "ser" | "video" | "images"
    n_frames: int
    width: int
    height: int
    bit_depth: int
    native: str               # "mono" | "bayer" | "rgb"
    bayer: Optional[str]      # pattern when native == "bayer"
    path: str = ""
    note: str = ""


def debayer(raw: np.ndarray, pattern: str) -> np.ndarray:
    """Raw mosaic (uint8 / uint16 / float in [0,1]) -> float32 RGB in [0,1] (edge-aware demosaicing)."""
    if pattern not in _BAYER_CV:
        raise FrameError(f"unknown Bayer pattern {pattern!r} (use one of {', '.join(BAYER_PATTERNS)})")
    if raw.ndim != 2:
        raise FrameError("a Bayer mosaic must be a single-channel image")
    if raw.dtype == np.uint8:
        src, scale = raw, 255.0
    elif raw.dtype == np.uint16:
        src, scale = raw, 65535.0
    else:
        src, scale = (np.clip(raw, 0, 1) * 65535.0 + 0.5).astype(np.uint16), 65535.0
    code = getattr(cv2, _BAYER_CV[pattern])
    ea = getattr(cv2, _BAYER_CV[pattern] + "_EA", None)
    try:
        out = cv2.cvtColor(src, ea if ea is not None else code)
    except cv2.error:
        out = cv2.cvtColor(src, code)
    return (out.astype(np.float32) / scale)


def luma(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


class Source:
    """Base class. Subclasses implement `_raw(i)` (the stored frame) and set `info`."""

    def __init__(self, info: SourceInfo, color: str = "auto", bayer: Optional[str] = None):
        self.info = info
        color = (color or "auto").lower()
        if color not in COLOR_CHOICES:
            raise FrameError(f"colour mode must be one of {COLOR_CHOICES}")
        self.requested = color
        self.pattern = (bayer or info.bayer or "RGGB").upper() if color in ("bayer", "auto") or info.native == "bayer" else None
        if bayer and bayer.upper() not in BAYER_PATTERNS:
            raise FrameError(f"unknown Bayer pattern {bayer!r}")
        if info.native == "bayer" and color == "auto":
            self.mode = "rgb"                       # SER Bayer recordings are demosaiced
        elif color == "auto":
            self.mode = "mono" if info.native == "mono" else "rgb"
        elif color == "bayer":
            self.mode = "rgb"                       # a mosaic stored as a (mono) image
        elif color == "rgb":
            self.mode = "mono" if info.native == "mono" else "rgb"
        else:
            self.mode = "mono"
        self.decode = ("bayer" if (info.native == "bayer" or color == "bayer") else info.native)
        if color == "mono" and info.native in ("bayer", "rgb"):
            self.decode = info.native               # decoded, then reduced to luminance
        if self.decode == "bayer" and self.pattern is None:
            self.pattern = "RGGB"

    @property
    def n(self) -> int:
        return self.info.n_frames

    @property
    def name(self) -> str:
        return Path(self.info.path).stem or "recording"

    @property
    def mono(self) -> bool:
        return self.mode == "mono"

    def _raw(self, i: int) -> np.ndarray:           # pragma: no cover - abstract
        raise NotImplementedError

    def _scale(self, a: np.ndarray) -> np.ndarray:
        if a.dtype == np.uint8:
            return a.astype(np.float32) / 255.0
        if a.dtype == np.uint16:
            return a.astype(np.float32) / float(self._max16())
        return a.astype(np.float32)

    def _max16(self) -> float:
        b = self.info.bit_depth
        return float(65535 if (b >= 16 or b <= 8) else (2 ** b - 1))

    def _decode(self, raw: np.ndarray) -> np.ndarray:
        """raw stored frame -> float32 mono (H,W) or RGB (H,W,3) according to the mode."""
        if self.decode == "bayer":
            if raw.ndim == 3:
                raw = raw[..., 0]
            if raw.dtype == np.uint16 and self._max16() != 65535.0:
                raw = np.clip(raw.astype(np.float32) * (65535.0 / self._max16()), 0, 65535).astype(np.uint16)
            rgb = debayer(raw, self.pattern)
        elif raw.ndim == 3:
            rgb = self._scale(raw)
            if rgb.shape[2] == 4:
                rgb = rgb[..., :3]
        else:
            rgb = self._scale(raw)
        if rgb.ndim == 2:
            return rgb if self.mono else np.repeat(rgb[..., None], 3, axis=2)
        return luma(rgb) if self.mono else rgb

    def read(self, i: int) -> np.ndarray:
        return self._decode(self._raw(i))

    def frames(self, indices=None) -> Iterator[tuple]:
        idx = range(self.n) if indices is None else indices
        for i in idx:
            yield i, self.read(i)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


# --------------------------------------------------------------------------------------------------
# SER
# --------------------------------------------------------------------------------------------------

def read_ser_header(path) -> dict:
    with open(path, "rb") as f:
        h = f.read(SER_HEADER)
    if len(h) < SER_HEADER or not h.startswith(b"LUCAM-RECORDER"):
        raise FrameError(f"{path}: not a SER file (missing LUCAM-RECORDER header)")
    luid, color_id, little, w, hh, depth, count = struct.unpack("<7i", h[14:42])
    return dict(color_id=color_id, little_flag=little, width=w, height=hh, depth=depth, count=count,
                observer=h[42:82].split(b"\0")[0].decode("latin-1", "replace").strip(),
                instrument=h[82:122].split(b"\0")[0].decode("latin-1", "replace").strip(),
                telescope=h[122:162].split(b"\0")[0].decode("latin-1", "replace").strip())


class SerSource(Source):
    def __init__(self, path, color="auto", bayer=None):
        h = read_ser_header(path)
        if h["color_id"] not in _SER_COLOR_ID:
            raise FrameError(f"{path}: unsupported SER colour id {h['color_id']} (CMYK-type sensors are not supported)")
        native, pat = _SER_COLOR_ID[h["color_id"]]
        self._bgr = native == "bgr"
        native = "rgb" if native == "bgr" else native
        self.header = h
        self.planes = 3 if native == "rgb" else 1
        self.bytes = 1 if h["depth"] <= 8 else 2
        self.frame_bytes = h["width"] * h["height"] * self.planes * self.bytes
        size = Path(path).stat().st_size
        avail = max(0, (size - SER_HEADER) // max(self.frame_bytes, 1))
        n = min(h["count"], avail) if h["count"] > 0 else avail
        note = "" if n == h["count"] else f"header says {h['count']} frames but the file holds {n}"
        info = SourceInfo("ser", n, h["width"], h["height"], h["depth"], native, pat, str(path), note)
        self._mm = np.memmap(path, dtype=np.uint8, mode="r", offset=SER_HEADER,
                             shape=(n * self.frame_bytes,)) if n > 0 else np.zeros(0, np.uint8)
        self._little = True
        super().__init__(info, color, bayer)
        if self.bytes == 2 and n > 0:
            self._little = self._detect_endian(h["little_flag"])

    def _view(self, i, little=None):
        little = self._little if little is None else little
        buf = self._mm[i * self.frame_bytes:(i + 1) * self.frame_bytes]
        h, w = self.info.height, self.info.width
        shape = (h, w, 3) if self.planes == 3 else (h, w)
        if self.bytes == 1:
            a = np.frombuffer(buf, np.uint8).reshape(shape)
        else:
            a = np.frombuffer(buf, "<u2" if little else ">u2").reshape(shape).astype(np.uint16)
        return a

    def _detect_endian(self, flag) -> bool:
        """The header flag is unreliable in the wild: pick the byte order that gives the smoother image.
        Pixels two apart are compared (same colour on a Bayer mosaic) along both axes; a wrong byte order turns the
        low byte into the high byte and the image into noise."""
        def rough(a):
            a = a.astype(np.float64)
            if a.ndim == 3:
                a = a[..., 0]
            return np.abs(a[:, 2:] - a[:, :-2]).mean() + np.abs(a[2:] - a[:-2]).mean()
        d_le, d_be = rough(self._view(0, True)), rough(self._view(0, False))
        if d_le == d_be:
            return bool(flag)
        return d_le < d_be

    def _raw(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        a = self._view(i)
        if self._bgr and a.ndim == 3:
            a = a[..., ::-1]
        return np.ascontiguousarray(a)

    def close(self):
        self._mm = None


def write_ser(path, frames, color="mono", depth=8, little_endian=True, header_flag=None, observer="ss17"):
    """Write a SER file (used by the tests and handy for exporting). `frames`: (n,H,W) or (n,H,W,3) uint8/uint16.
    color: 'mono', 'RGGB'/'GRBG'/'GBRG'/'BGGR' (raw mosaic) or 'rgb' / 'bgr'."""
    frames = np.asarray(frames)
    n, h, w = frames.shape[:3]
    cid = _SER_ID_OF[color if color in _SER_ID_OF else color.upper()]
    flag = (1 if little_endian else 0) if header_flag is None else header_flag
    hdr = bytearray(SER_HEADER)
    hdr[0:14] = b"LUCAM-RECORDER"
    hdr[14:42] = struct.pack("<7i", 0, cid, flag, w, h, depth, n)
    hdr[42:42 + min(40, len(observer))] = observer.encode("latin-1", "replace")[:40]
    dt = np.uint8 if depth <= 8 else ("<u2" if little_endian else ">u2")
    with open(path, "wb") as f:
        f.write(bytes(hdr))
        for fr in frames:
            f.write(np.ascontiguousarray(fr.astype(dt)).tobytes())


# --------------------------------------------------------------------------------------------------
# video
# --------------------------------------------------------------------------------------------------

class VideoSource(Source):
    def __init__(self, path, color="auto", bayer=None):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise FrameError(f"cannot open video {path}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, first = cap.read()
        if not ok:
            raise FrameError(f"{path}: the video has no readable frames")
        native = "mono" if _is_gray(first) else "rgb"
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._cap, self._pos, self._first = cap, 0, first
        info = SourceInfo("video", n if n > 0 else 1, w or first.shape[1], h or first.shape[0], 8, native, None, str(path))
        super().__init__(info, color, bayer)

    def _raw(self, i):
        if i == 0 and self._pos == 0 and self._first is not None:
            frame = self._first
            self._pos = 1
        else:
            if i != self._pos:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                self._pos = i
            ok, frame = self._cap.read()
            if not ok:
                raise FrameError(f"video frame {i} could not be read")
            self._pos = i + 1
        if self.decode == "mono" or self.decode == "bayer":
            frame = frame[..., 0] if frame.ndim == 3 else frame
            return np.ascontiguousarray(frame)
        return np.ascontiguousarray(frame[..., ::-1])          # BGR -> RGB

    def frames(self, indices=None):
        if indices is None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._pos, self._first = 0, None
            i = 0
            while True:
                ok, frame = self._cap.read()
                if not ok:
                    break
                self._pos = i + 1
                yield i, self._decode(self._bgr_to_raw(frame))
                i += 1
            self.info.n_frames = i
        else:
            for i in indices:
                yield i, self.read(i)

    def _bgr_to_raw(self, frame):
        if self.decode in ("mono", "bayer"):
            return np.ascontiguousarray(frame[..., 0] if frame.ndim == 3 else frame)
        return np.ascontiguousarray(frame[..., ::-1])

    def close(self):
        self._cap.release()


def _is_gray(a: np.ndarray, tol=2) -> bool:
    if a.ndim == 2 or a.shape[2] == 1:
        return True
    d = np.abs(a[..., 0].astype(np.int32) - a[..., 1].astype(np.int32)).max()
    e = np.abs(a[..., 1].astype(np.int32) - a[..., 2].astype(np.int32)).max()
    scale = 257 if a.dtype == np.uint16 else 1
    return max(d, e) <= tol * scale


# --------------------------------------------------------------------------------------------------
# image sequences
# --------------------------------------------------------------------------------------------------

class ImageSource(Source):
    def __init__(self, path, color="auto", bayer=None):
        p = Path(path)
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS) if p.is_dir() else [p]
        if not files:
            raise FrameError(f"{path}: no image files found")
        self.files = files
        first = self._load(files[0])
        native = "mono" if _is_gray(first) else "rgb"
        depth = 16 if first.dtype == np.uint16 else (32 if first.dtype.kind == "f" else 8)
        info = SourceInfo("images", len(files), first.shape[1], first.shape[0], depth, native, None, str(path))
        super().__init__(info, color, bayer)

    @staticmethod
    def _load(f: Path) -> np.ndarray:
        if f.suffix.lower() in (".fits", ".fit", ".fts"):
            try:
                from astropy.io import fits
            except ImportError as e:
                raise FrameError("astropy is needed to read FITS files") from e
            d = np.squeeze(np.asarray(fits.getdata(str(f))))
            if d.ndim == 3 and d.shape[0] in (3, 4):
                d = np.transpose(d[:3], (1, 2, 0))
            if d.dtype.kind == "f":
                lo, hi = float(np.nanmin(d)), float(np.nanmax(d))
                d = np.clip((np.nan_to_num(d) - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)
            elif d.dtype != np.uint8 and d.dtype != np.uint16:
                d = np.clip(d, 0, 65535).astype(np.uint16)
            return np.ascontiguousarray(d)
        a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if a is None:
            raise FrameError(f"cannot read {f}")
        if a.ndim == 3:
            a = a[..., :3][..., ::-1]                    # BGR(A) -> RGB
        return np.ascontiguousarray(a)

    def _raw(self, i):
        a = self._load(self.files[i])
        if self.decode in ("mono", "bayer") and a.ndim == 3:
            a = a[..., 0]
        return a


def open_source(path, color: str = "auto", bayer: Optional[str] = None) -> Source:
    """Open a recording. color: auto | mono | rgb | bayer (with bayer=RGGB|BGGR|GRBG|GBRG for raw mosaics)."""
    p = Path(path).expanduser()
    if not p.exists():
        raise FrameError(f"{path}: no such file or folder")
    suf = p.suffix.lower()
    if p.is_dir() or suf in IMAGE_EXTS:
        return ImageSource(p, color, bayer)
    if suf == ".ser":
        return SerSource(p, color, bayer)
    if suf in VIDEO_EXTS or p.is_file():
        return VideoSource(p, color, bayer)
    raise FrameError(f"{path}: unsupported input")
