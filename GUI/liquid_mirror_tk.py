"""
liquid_mirror_tk.py - Tkinter front end of the Liquid Mirror simulator (tab 4 of the ß17-Astrosuite).

* All optics are in lmt_core.py (numpy only, no GUI).
* This file turns the optics into drawing primitives (`diagram_primitives`, `energy_primitives`) that are
  backend independent, paints them on a Tk canvas (`paint_canvas`) or on an OpenCV image (`render_cv2`, used
  for the PNG export), and builds the controls (`SimTab`).

The module imports without Tk (the primitives and the cv2 renderer are usable headless); `SimTab` needs Tk.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np

import lmt_core as C
from lmt_core import Params

try:  # Tk is only needed for SimTab
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except Exception:  # pragma: no cover - headless / no Tk
    tk = ttk = filedialog = messagebox = None

BG = "#101418"
INF = "\u221E"
FONT_FAMILY = "Helvetica"      # set by retro_theme.apply() to the chosen UI font

# colours (r, g, b)
COL_INCIDENT = (150, 170, 205)
COL_GHOST = (255, 176, 32)
COL_MASTER = (90, 225, 255)
COL_INSIDE = (120, 205, 235)
COL_OIL = (235, 172, 40)
COL_VINYL = (205, 210, 222)
COL_WALL = (135, 135, 148)
COL_MAGENTA = (255, 0, 255)

# label colours that stay readable on a light (classic grey) window
LBL_GHOST = "#9a5b00"
LBL_MASTER = "#00607f"
LBL_HINT = "#555555"
LBL_STATUS = "#004d4d"
LBL_GM = "#202020"

# read-out colours per appearance mode (used through ttk styles so a live light/dark switch recolours them)
LABEL_COLORS = {
    "light": dict(ghost="#8f5200", master="#00607f", hint="#555555", status="#004d4d", gm="#202020"),
    "dark": dict(ghost="#ffb84d", master="#5ae1ff", hint="#9fadc4", status="#7fd6cc", gm="#d8deea"),
}
_LABEL_MODE = None


def configure_label_styles(style, mode="light"):
    """(Re)configure Ghost/Master/Hint/Status/Readout label styles for the mode."""
    global _LABEL_MODE
    cols = LABEL_COLORS.get(mode, LABEL_COLORS["light"])
    for name, key in (("Ghost.TLabel", "ghost"), ("Master.TLabel", "master"), ("Hint.TLabel", "hint"),
                      ("Status.TLabel", "status"), ("Readout.TLabel", "gm")):
        style.configure(name, foreground=cols[key])
    _LABEL_MODE = mode


def ensure_label_styles(style, mode="light"):
    """Configure the label styles unless a theme already did."""
    if _LABEL_MODE is None:
        configure_label_styles(style, mode)


def hex_rgb(h: str):
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgb_hex(c) -> str:
    return "#%02x%02x%02x" % tuple(int(max(0, min(255, round(v)))) for v in c)


def blend(fg, alpha, bg=BG) -> str:
    """Tk canvases have no alpha: pre-blend the colour against the (uniform) background."""
    b = hex_rgb(bg)
    a = max(0.0, min(1.0, float(alpha)))
    return rgb_hex([b[i] + (fg[i] - b[i]) * a for i in range(3)])


def fmt_len(v) -> str:
    if v is None or not math.isfinite(v):
        return INF
    a = abs(v)
    if a == 0:
        return "0"
    if a < 1e-3:
        return f"{v * 1e6:.1f} \u00B5m"
    if a < 1:
        return f"{v * 1e3:.2f} mm"
    return f"{v:.3f} m"


# --------------------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------------------

def clip_segment(x0, y0, x1, y1, xmin, ymin, xmax, ymax):
    """Liang-Barsky. Returns the clipped (x0, y0, x1, y1) or None."""
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if p == 0:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return None
                t0 = max(t0, r)
            else:
                if r < t0:
                    return None
                t1 = min(t1, r)
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


@dataclass
class View:
    cx: float = 0.0
    cy: float = 0.0
    scale: float = 100.0      # pixels per meter


def fit_view(d: "C.Diagram", w: int, h: int) -> View:
    xmin, xmax, ymin, ymax = d.bbox
    scale = 0.9 * min(w / (xmax - xmin), h / (ymax - ymin))
    return View(0.5 * (xmin + xmax), 0.5 * (ymin + ymax), scale)


# --------------------------------------------------------------------------------------------------
# Drawing primitives
#   ("line", x0, y0, x1, y1, color, width, dash)
#   ("polyline", [(x, y), ...], color, width)
#   ("poly", [(x, y), ...], fill)
#   ("rect", x0, y0, x1, y1, outline, fill_or_None, width)
#   ("text", x, y, string, color, anchor, size)
# --------------------------------------------------------------------------------------------------

def _py(v):
    """numpy scalars -> plain Python numbers (Tk must never see np.float64), recursively through tuples/lists."""
    if isinstance(v, (tuple, list)):
        return type(v)(_py(x) for x in v)
    if isinstance(v, np.generic):
        return v.item()
    return v


DEFAULT_FLAGS = dict(incident=True, ghost=True, master=True, inside=True, virtual=True, markers=True)


def diagram_primitives(d, view: View, w: int, h: int, flags=None, gamma: float = 0.45) -> list:
    f = dict(DEFAULT_FLAGS)
    f.update(flags or {})
    sc = view.scale
    M = 60.0
    out = []

    def S(x, y):
        return (w / 2 + (x - view.cx) * sc, h / 2 - (y - view.cy) * sc)

    def line(a, b, color, width=1, dash=False):
        (x0, y0), (x1, y1) = S(*a), S(*b)
        c = clip_segment(x0, y0, x1, y1, -M, -M, w + M, h + M)
        if c:
            out.append(("line", c[0], c[1], c[2], c[3], color, width, dash))

    def polyline(arr, color, width):
        pts = [S(x, y) for x, y in arr]
        if all(-M <= x <= w + M and -M <= y <= h + M for x, y in pts):
            out.append(("polyline", pts, color, width))
        else:
            for a, b in zip(pts[:-1], pts[1:]):
                c = clip_segment(a[0], a[1], b[0], b[1], -M, -M, w + M, h + M)
                if c:
                    out.append(("line", c[0], c[1], c[2], c[3], color, width, False))

    def alpha(b):
        return min(1.0, max(0.0, float(b)) ** gamma)

    # optical axis
    ax = w / 2 - view.cx * sc
    out.append(("line", ax, 0, ax, h, "#5a647d", 1, True))

    # oil body
    pts = [S(x, y) for x, y in d.oil_fill]
    pts = [(max(-3e4, min(3e4, x)), max(-3e4, min(3e4, y))) for x, y in pts]
    out.append(("poly", pts, blend(COL_OIL, 0.18)))

    if f["incident"]:
        col = blend(COL_INCIDENT, 0.31)
        for s in d.incident:
            line(s[0], s[1], col)
    if f["master"]:
        if f["inside"]:
            for poly, b in zip(d.master_in, d.master_alpha):
                col = blend(COL_INSIDE, max(0.12, alpha(b) / 2))
                line(poly[0], poly[1], col)
                line(poly[1], poly[2], col)
        for s, b in zip(d.master_out, d.master_alpha):
            line(s[0], s[1], blend(COL_MASTER, alpha(b)))
        if f["virtual"]:
            col = blend(COL_MASTER, 0.35)
            for s in d.master_virtual:
                line(s[0], s[1], col, 1, True)
    if f["ghost"]:
        for s, b in zip(d.ghost, d.ghost_alpha):
            line(s[0], s[1], blend(COL_GHOST, alpha(b)))

    # dish
    for wl in d.walls:
        line(wl[0], wl[1], rgb_hex(COL_WALL), 2)
    polyline(d.vinyl, rgb_hex(COL_VINYL), 2)
    polyline(d.oil_surface, rgb_hex(COL_OIL), 2)

    # focus markers (magenta, like the Parabolic mirror in Ray Optics)
    if f["markers"]:
        mag = rgb_hex(COL_MAGENTA)
        lab = "#ffbeff"
        if d.ghost_focus is not None:
            x, y = S(*d.ghost_focus)
            out.append(("rect", x - 4, y - 4, x + 4, y + 4, mag, mag, 1))
            out.append(("text", x + 10, y, f"ghost focus  f = {fmt_len(d.ghost_focus[1])}", lab, "w", 9))
        if d.master_focus is not None:
            x, y = S(*d.master_focus)
            out.append(("rect", x - 5, y - 5, x + 5, y + 5, mag, None, 2))
            kind = "real" if d.master_focus[1] > 0 else "virtual"
            out.append(("text", x + 11, y, f"master focus ({kind})  f = {fmt_len(d.master_focus[1])}", lab, "w", 9))
        vx, vy = S(0, 0)
        out.append(("rect", vx - 2, vy - 2, vx + 2, vy + 2, mag, None, 1))

    # scale bar
    target = 140.0 / sc
    mag10 = 10 ** math.floor(math.log10(target))
    length = min((m * mag10 for m in (1, 2, 5, 10)), key=lambda L: abs(L - target))
    x0, y0 = 18, h - 22
    out.append(("line", x0, y0, x0 + length * sc, y0, "#c8cdd7", 2, False))
    out.append(("text", x0, y0 - 9, fmt_len(length), "#c8cdd7", "w", 9))

    # hints / legend
    out.append(("text", 18, 14, "wheel: zoom   drag: pan   double-click: fit view", "#96a0b4", "w", 9))
    lx = w - 190
    for i, (txt, col) in enumerate((("incident", COL_INCIDENT), ("ghost (oil surface)", COL_GHOST),
                                    ("master (vinyl)", COL_MASTER))):
        y = 14 + 16 * i
        out.append(("line", lx, y, lx + 22, y, rgb_hex(col), 2, False))
        out.append(("text", lx + 30, y, txt, "#c8cdd7", "w", 9))
    if d.lost:
        out.append(("text", 18, 32, f"{d.lost} of {d.n_rays} master rays lost (dish wall / total internal reflection)",
                    "#ff8c78", "w", 9))
    return [_py(p) for p in out]


def energy_primitives(analysis, message: str, w: int, h: int) -> list:
    out = []
    items = []
    if analysis:
        items = [(analysis.get("ghost"), COL_GHOST), (analysis.get("master"), COL_MASTER)]
        items = [(s, c) for s, c in items if s is not None]
    if not items:
        out.append(("text", w / 2, h / 2, message or "No data", "#c8cdd7", "c", 11))
        return [_py(p) for p in out]
    rmax = max(float(np.interp(0.995, s.ee, s.r_ee)) for s, _ in items)
    rmax = max(rmax * 1.15, 1e-6)
    L, T, Rr, B = 70, 30, 20, 60
    pw, ph = w - L - Rr, h - T - B
    unit, mult = ("\u00B5m", 1e6) if rmax < 1e-3 else ("mm", 1e3)

    def X(r): return L + (r / rmax) * pw
    def Y(fr): return T + (1 - fr) * ph

    for i in range(11):
        fr = i / 10
        out.append(("line", L, Y(fr), L + pw, Y(fr), "#3c4455", 1, False))
        out.append(("line", X(fr * rmax), T, X(fr * rmax), T + ph, "#3c4455", 1, False))
    for i in range(6):
        fr = i / 5
        out.append(("text", 8, Y(fr), f"{int(fr * 100)} %", "#c8cdd7", "w", 9))
        out.append(("text", X(fr * rmax), T + ph + 14, f"{fr * rmax * mult:.3g}", "#c8cdd7", "c", 9))
    out.append(("text", L + pw / 2, h - 14, f"radius from image center ({unit})", "#c8cdd7", "c", 9))
    out.append(("text", L, 14, "Encircled energy at each image's best-focus plane (on-axis)", "#c8cdd7", "w", 9))

    for s, col in items:
        k = max(1, len(s.r_ee) // 400)
        pts = [(L, Y(0))] + [(X(r), Y(e)) for r, e in zip(s.r_ee[::k], s.ee[::k])] + [(L + pw, Y(1.0))]
        out.append(("polyline", pts, rgb_hex(col), 2))
        out.append(("line", X(s.r80), Y(0.8), X(s.r80), T + ph, rgb_hex(col), 1, True))

    y = T + ph * 0.50
    x = L + pw * 0.58
    for s, col in items:
        out.append(("text", x, y, s.name, rgb_hex(col), "w", 10))
        where = "virtual image" if s.virtual else "real image"
        lines = [f"{where} plane at y = {s.plane_y:.4f} m",
                 f"RMS radius {fmt_len(s.rms)}   r80 {fmt_len(s.r80)}",
                 f"light in this image: {s.throughput * 100:.2f} % of incident"]
        if s.r80_arcsec is not None:
            lines.append(f'angular blur: RMS {s.rms_arcsec:.1f}"   r80 {s.r80_arcsec:.1f}"')
        for ln in lines:
            y += 15
            out.append(("text", x + 10, y, ln, "#d2d7e1", "w", 9))
        y += 22
    return [_py(p) for p in out]


# --------------------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------------------

def paint_canvas(canvas, prims, bg=BG, clear=True):
    """Draw primitives on a Tk canvas (clear=False keeps what is already on it, e.g. a background image)."""
    if clear:
        canvas.delete("all")
        canvas.configure(background=bg)
    for p in prims:
        k = p[0]
        if k == "line":
            kw = {"dash": (5, 4)} if p[7] else {}
            canvas.create_line(p[1], p[2], p[3], p[4], fill=p[5], width=p[6], **kw)
        elif k == "polyline":
            canvas.create_line(*[v for pt in p[1] for v in pt], fill=p[2], width=p[3])
        elif k == "poly":
            canvas.create_polygon(*[v for pt in p[1] for v in pt], fill=p[2], outline="")
        elif k == "rect":
            canvas.create_rectangle(p[1], p[2], p[3], p[4], outline=p[5], fill=p[6] or "", width=p[7])
        elif k == "text":
            font = (FONT_FAMILY, p[6], "bold") if (len(p) > 7 and p[7]) else (FONT_FAMILY, p[6])
            canvas.create_text(p[1], p[2], text=p[3], fill=p[4], anchor=p[5], font=font)


_ASCII = {"\u00DF": "ss", "\u03C9": "w", "\u00B5": "u", "\u00D7": "x", "\u2248": "~", "\u221E": "inf", "\u00B0": "deg",
          "\u2026": "...", "\u00B7": ".", "\u2212": "-"}


def _ascii(t: str) -> str:
    for k, v in _ASCII.items():
        t = t.replace(k, v)
    return t.encode("ascii", "replace").decode("ascii")


def render_cv2(prims, w: int, h: int, bg=BG, base=None):
    """Rasterise primitives with OpenCV (PNG export). `base` is an optional BGR background image.
    Returns a BGR uint8 image."""
    import cv2
    if base is not None:
        img = np.ascontiguousarray(base[:h, :w, :3]).copy()
    else:
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = hex_rgb(bg)[::-1]
    SH = 4
    K = 1 << SH

    def P(x, y):
        return (int(round(max(-3e4, min(3e4, x)) * K)), int(round(max(-3e4, min(3e4, y)) * K)))

    def bgr(hx):
        return hex_rgb(hx)[::-1]

    for p in prims:
        k = p[0]
        if k == "line":
            _, x0, y0, x1, y1, col, wd, dash = p
            if dash:
                L = math.hypot(x1 - x0, y1 - y0)
                n = max(1, int(L / 9))
                for i in range(n):
                    a, b = i / n, (i + 0.55) / n
                    cv2.line(img, P(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), P(x0 + (x1 - x0) * b, y0 + (y1 - y0) * b),
                             bgr(col), int(wd), cv2.LINE_AA, SH)
            else:
                cv2.line(img, P(x0, y0), P(x1, y1), bgr(col), int(wd), cv2.LINE_AA, SH)
        elif k == "polyline":
            pts = np.array([P(x, y) for x, y in p[1]], np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, bgr(p[2]), int(p[3]), cv2.LINE_AA, SH)
        elif k == "poly":
            pts = np.array([P(x, y) for x, y in p[1]], np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(img, [pts], bgr(p[2]), cv2.LINE_AA, SH)
        elif k == "rect":
            _, x0, y0, x1, y1, outl, fill, wd = p
            if fill:
                cv2.rectangle(img, P(x0, y0), P(x1, y1), bgr(fill), -1, cv2.LINE_AA, SH)
            cv2.rectangle(img, P(x0, y0), P(x1, y1), bgr(outl), int(wd), cv2.LINE_AA, SH)
        elif k == "text":
            x, y, txt, col, anchor, size = p[1:7]
            bold = len(p) > 7 and p[7]
            txt = _ascii(txt)
            scale = size / 20.0
            (tw, th), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 2 if bold else 1)
            ox = x if "w" in anchor and anchor != "c" else (x - tw if "e" in anchor else x - tw / 2)
            cv2.putText(img, txt, (int(round(ox)), int(round(y + th / 2))), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        bgr(col), 2 if bold else 1, cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------------------------------
# Tk widgets
# --------------------------------------------------------------------------------------------------

MODE_LABELS = {"under_oil": "Under the oil (light refracts)", "floating": "Floating on the oil"}
SHAPE_LABELS = {"flat": "Flat (plano-concave oil lens)", "concave": "Concave (concavo-concave oil lens)"}
SOURCE_LABELS = {"collimated": "Collimated (distant star)", "point": "Point source"}


def key_of(labels: dict, text: str, default: str) -> str:
    for k, v in labels.items():
        if v == text:
            return k
    return default


_Frame = ttk.Frame if ttk is not None else object


class ScaleSpin(_Frame):
    """A ttk.Scale plus a ttk.Spinbox kept in sync. `command(value)` fires on user changes only."""

    def __init__(self, master, lo, hi, value, step, decimals, command=None, width=7):
        super().__init__(master)
        self.lo, self.hi, self.step, self.dec, self.command = float(lo), float(hi), step, decimals, command
        self._busy = False
        self._v = float(value)
        self.var = tk.DoubleVar(value=value)
        self.txt = tk.StringVar(value=self._fmt(value))
        self.scale = ttk.Scale(self, from_=lo, to=hi, orient="horizontal", variable=self.var, command=self._on_scale)
        self.spin = ttk.Spinbox(self, from_=lo, to=hi, increment=step, textvariable=self.txt, width=width,
                                command=self._on_spin)
        self.scale.pack(side="left", fill="x", expand=True)
        self.spin.pack(side="left", padx=(4, 0))
        self.spin.bind("<Return>", self._on_spin)
        self.spin.bind("<FocusOut>", self._on_spin)

    def _fmt(self, v):
        return f"{v:.{self.dec}f}"

    def _on_scale(self, v):
        if self._busy:
            return
        self._commit(float(v), from_scale=True)

    def _on_spin(self, event=None):
        if self._busy:
            return
        try:
            v = float(self.txt.get())
        except ValueError:
            self.txt.set(self._fmt(self._v))
            return
        self._commit(v, from_scale=False)

    def _commit(self, v, from_scale):
        v = round(min(self.hi, max(self.lo, v)), self.dec)
        changed = abs(v - self._v) > 1e-12
        self._v = v
        self._busy = True
        try:
            self.txt.set(self._fmt(v))
            if not from_scale:
                self.var.set(v)
        finally:
            self._busy = False
        if changed and self.command:
            self.command(v)

    def value(self) -> float:
        return self._v

    def set_value(self, v):
        """Set without calling the command."""
        v = round(min(self.hi, max(self.lo, float(v))), self.dec)
        self._v = v
        self._busy = True
        try:
            self.var.set(v)
            self.txt.set(self._fmt(v))
        finally:
            self._busy = False

    def set_enabled(self, on: bool):
        self.scale.state(["!disabled"] if on else ["disabled"])
        self.spin.state(["!disabled"] if on else ["disabled"])


class ScrollFrame(_Frame):
    """A vertically scrollable frame; put children in `.inner`."""

    def __init__(self, master, width=340):
        super().__init__(master)
        try:
            bg = ttk.Style().lookup("TFrame", "background") or "#d9d9d9"
        except Exception:
            bg = "#d9d9d9"
        self.canvas = tk.Canvas(self, width=width, highlightthickness=0, background=bg)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas, padding=(2, 2, 8, 2))
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        for w in (self.canvas, self.inner):
            w.bind("<Enter>", self._bind_wheel)
            w.bind("<Leave>", self._unbind_wheel)

    def _bind_wheel(self, _e=None):
        self.canvas.bind_all("<MouseWheel>", self._wheel)
        self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-2, "units"))
        self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(2, "units"))

    def _unbind_wheel(self, _e=None):
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.unbind_all(seq)

    def _wheel(self, e):
        self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units")


class SimTab(_Frame):
    """Tab 4: the liquid mirror simulator."""

    def __init__(self, master, app_name="ß17-Astrosuite", out_var=None):
        super().__init__(master, padding=4)
        self.app_name = app_name
        try:
            ensure_label_styles(ttk.Style(), "light")
        except Exception:
            pass
        self.out_var = out_var
        self.params = Params()
        self.diagram = None
        self.analysis = None
        self.view = View()
        self.user_view = False
        self._drag = None
        self._job = None
        self._loading = False
        self._wc = None
        self.flags = dict(DEFAULT_FLAGS)

        left = ScrollFrame(self, width=330)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=(6, 0))
        self._build_controls(left.inner)
        self._build_right(right)
        self._sync_enabled()
        self.after(50, self.recompute)

    # ------------------------------------------------------------------ controls
    def _build_controls(self, parent):
        def group(title):
            g = ttk.LabelFrame(parent, text=title, padding=6)
            g.pack(fill="x", pady=(0, 6))
            g.columnconfigure(1, weight=1)
            return g

        def add(g, r, label, widget):
            ttk.Label(g, text=label).grid(row=r, column=0, sticky="w", padx=(0, 6), pady=2)
            widget.grid(row=r, column=1, sticky="ew", pady=2)

        def spin(g, var, lo, hi, inc, width=10):
            return ttk.Spinbox(g, textvariable=var, from_=lo, to=hi, increment=inc, width=width)

        # Dish and liquid
        g1 = group("Dish and liquid")
        self.rpm = ScaleSpin(g1, 0, 120, 30, 0.1, 1, command=self.schedule)
        add(g1, 0, "Rounds per minute", self.rpm)
        self.v_diam = tk.StringVar(value="1.000")
        add(g1, 1, "Dish diameter (m)", spin(g1, self.v_diam, 0.05, 20, 0.05))
        self.v_grav = tk.StringVar(value="9.81")
        add(g1, 2, "Gravity (m/s\u00B2)", spin(g1, self.v_grav, 0.1, 30, 0.01))
        self.v_liquid = tk.StringVar(value=C.LIQUIDS[C.DEFAULT_LIQUID]["name"])
        self.cb_liquid = ttk.Combobox(g1, textvariable=self.v_liquid, state="readonly",
                                      values=[v["name"] for v in C.LIQUIDS.values()])
        add(g1, 3, "Liquid", self.cb_liquid)
        self.liq_info = ttk.Label(g1, text="", style="Hint.TLabel")
        self.liq_info.grid(row=4, column=1, sticky="w")
        self.v_depth = tk.StringVar(value="3.00")
        add(g1, 5, "Oil depth at center (mm)", spin(g1, self.v_depth, 0.1, 200, 0.5))

        # Vinyl
        g2 = group("Reflective vinyl (mylar) sheet")
        self.v_mode = tk.StringVar(value=MODE_LABELS["under_oil"])
        self.cb_mode = ttk.Combobox(g2, textvariable=self.v_mode, state="readonly", values=list(MODE_LABELS.values()))
        add(g2, 0, "Position", self.cb_mode)
        self.v_shape = tk.StringVar(value=SHAPE_LABELS["concave"])
        self.cb_shape = ttk.Combobox(g2, textvariable=self.v_shape, state="readonly", values=list(SHAPE_LABELS.values()))
        add(g2, 1, "Shape", self.cb_shape)
        self.kappa = ScaleSpin(g2, 0, 1, 4 / 7, 0.005, 4, command=self.schedule)
        add(g2, 2, "Curvature (0 flat \u2026 1 = oil)", self.kappa)
        rr = ttk.Frame(g2)
        self.v_ratio = tk.StringVar(value="2.50")
        spin(rr, self.v_ratio, 1, 20, 0.1, 6).pack(side="left")
        self.btn_solve = ttk.Button(rr, text="Set curvature", command=self.solve_kappa)
        self.btn_solve.pack(side="left", padx=6)
        add(g2, 3, "Master focus = ghost \u00D7", rr)
        self.vrefl = ScaleSpin(g2, 0, 100, 85, 0.5, 1, command=self.schedule)
        add(g2, 4, "Reflectivity (%)", self.vrefl)
        self.v_behind = tk.BooleanVar(value=False)
        self.chk_behind = ttk.Checkbutton(g2, text="Vinyl only sees light not reflected by the oil",
                                          variable=self.v_behind)
        self.chk_behind.grid(row=5, column=0, columnspan=2, sticky="w")

        # Light
        g3 = group("Light source")
        self.v_source = tk.StringVar(value=SOURCE_LABELS["collimated"])
        self.cb_source = ttk.Combobox(g3, textvariable=self.v_source, state="readonly", values=list(SOURCE_LABELS.values()))
        add(g3, 0, "Type", self.cb_source)
        self.v_field = tk.StringVar(value="0.00")
        add(g3, 1, "Field angle (deg)", spin(g3, self.v_field, -5, 5, 0.05))
        self.v_fill = tk.StringVar(value="95")
        add(g3, 2, "Beam covers (%)", spin(g3, self.v_fill, 5, 100, 1))
        self.v_sdist = tk.StringVar(value="20.0")
        self.sp_sdist = spin(g3, self.v_sdist, 0.3, 5000, 1)
        add(g3, 3, "Source height (m)", self.sp_sdist)
        self.v_nrays = tk.StringVar(value="61")
        add(g3, 4, "Rays in the diagram", spin(g3, self.v_nrays, 5, 301, 2))

        # Files
        g4 = group("Settings and export")
        for i, (text, cmd) in enumerate((("Reset", self.reset), ("Save settings\u2026", self.save_settings),
                                         ("Load settings\u2026", self.load_settings),
                                         ("Export diagram PNG\u2026", self.export_png),
                                         ("Export Ray Optics scene\u2026", self.export_scene))):
            ttk.Button(g4, text=text, command=cmd).grid(row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
        g4.columnconfigure(0, weight=1)
        g4.columnconfigure(1, weight=1)

        self.status = tk.StringVar(value="")
        ttk.Label(parent, textvariable=self.status, wraplength=300, style="Status.TLabel").pack(anchor="w", pady=4)

        for v in (self.v_diam, self.v_grav, self.v_liquid, self.v_depth, self.v_mode, self.v_shape, self.v_ratio,
                  self.v_behind, self.v_source, self.v_field, self.v_fill, self.v_sdist, self.v_nrays):
            v.trace_add("write", self._on_var)

    def _build_right(self, parent):
        bar = ttk.Frame(parent)
        bar.pack(fill="x")
        self.disp_vars = {}
        for key, label in (("incident", "Incident"), ("ghost", "Ghost"), ("master", "Master"), ("inside", "Inside oil"),
                           ("virtual", "Virtual ext."), ("markers", "Focus markers")):
            v = tk.BooleanVar(value=True)
            self.disp_vars[key] = v
            ttk.Checkbutton(bar, text=label, variable=v, command=self._on_display).pack(side="left", padx=3)
        ttk.Button(bar, text="Fit view", command=self.fit).pack(side="right")
        self.gamma = ScaleSpin(bar, 0.15, 1.0, 0.45, 0.05, 2, command=lambda v: self._on_display(), width=5)
        self.gamma.pack(side="right", padx=6)
        ttk.Label(bar, text="Ray visibility").pack(side="right")

        self.sub = ttk.Notebook(parent)
        self.sub.pack(fill="both", expand=True, pady=4)
        t1, t2, t3 = ttk.Frame(self.sub), ttk.Frame(self.sub), ttk.Frame(self.sub)
        self.sub.add(t1, text="Ray diagram")
        self.sub.add(t2, text="Image quality")
        self.sub.add(t3, text="Design tables")
        self.sub.bind("<<NotebookTabChanged>>", lambda e: self.fill_tables())

        # ray diagram
        self.canvas = tk.Canvas(t1, background=BG, highlightthickness=0, height=360)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<MouseWheel>", lambda e: self._zoom(e.x, e.y, 1.15 if e.delta > 0 else 1 / 1.15))
        self.canvas.bind("<Button-4>", lambda e: self._zoom(e.x, e.y, 1.15))
        self.canvas.bind("<Button-5>", lambda e: self._zoom(e.x, e.y, 1 / 1.15))
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._motion)
        self.canvas.bind("<ButtonRelease-1>", lambda e: setattr(self, "_drag", None))
        self.canvas.bind("<Double-Button-1>", lambda e: self.fit())

        # image quality
        self.ecanvas = tk.Canvas(t2, background=BG, highlightthickness=0, height=360)
        self.ecanvas.pack(fill="both", expand=True)
        self.ecanvas.bind("<Configure>", lambda e: self.paint_energy())
        ttk.Label(t2, wraplength=760, style="Hint.TLabel", text=(
            "On-axis analysis of 1200 rays weighted by ring area (the dish is rotationally symmetric). A parabolic "
            "surface is a perfect on-axis point focus, so the ghost image is perfectly sharp; the master image blurs "
            "because its light crosses the oil twice.")).pack(anchor="w", pady=2)

        # design tables
        cal = ttk.LabelFrame(t3, text="Calculators (pure mirror: the ghost, or a floating sheet)", padding=4)
        cal.pack(fill="x")
        self.v_tf = tk.StringVar(value="2.000")
        self.v_tfn = tk.StringVar(value="2.00")
        ttk.Label(cal, text="Focal length (m)").pack(side="left")
        ttk.Spinbox(cal, textvariable=self.v_tf, from_=0.05, to=1000, increment=0.1, width=8).pack(side="left", padx=4)
        ttk.Button(cal, text="Set RPM", command=lambda: self.set_rpm_for_f(self._fl(self.v_tf, 2.0))).pack(side="left")
        ttk.Label(cal, text="    or f/#").pack(side="left")
        ttk.Spinbox(cal, textvariable=self.v_tfn, from_=0.2, to=100, increment=0.1, width=6).pack(side="left", padx=4)
        ttk.Button(cal, text="Set RPM", command=lambda: self.set_rpm_for_f(
            self._fl(self.v_tfn, 2.0) * self.read_params().diameter)).pack(side="left")
        ttk.Label(t3, text="Rotation speed table - double-click a row to apply its RPM").pack(anchor="w", pady=(6, 0))
        self.tbl_rpm = self._tree(t3, ("rpm", "omega", "fg", "fn", "sag", "fm", "kind"),
                                  ("RPM", "\u03C9 (rad/s)", "Ghost f (m)", "Ghost f/#", "Bowl depth (mm)",
                                   "Master f (m)", "Master"))
        self.tbl_rpm.bind("<Double-1>", lambda e: self._dbl(self.tbl_rpm, e, self._apply_rpm_row))
        ttk.Label(t3, text="Vinyl curvature sweep (current RPM) - double-click a row to apply its curvature").pack(
            anchor="w", pady=(6, 0))
        self.tbl_k = self._tree(t3, ("k", "fm", "ratio", "kind", "r80", "arc"),
                                ("Curvature", "Master f (m)", "Master / ghost", "Master", "r80 (mm)", "r80 (arcsec)"))
        self.tbl_k.bind("<Double-1>", lambda e: self._dbl(self.tbl_k, e, self._apply_k_row))

        # readout
        self.lbl_geom = ttk.Label(parent, wraplength=820)
        self.lbl_ghost = ttk.Label(parent, wraplength=820, style="Ghost.TLabel")
        self.lbl_master = ttk.Label(parent, wraplength=820, style="Master.TLabel")
        self.lbl_gm = ttk.Label(parent, wraplength=820, style="Readout.TLabel")
        for lb in (self.lbl_geom, self.lbl_ghost, self.lbl_master, self.lbl_gm):
            lb.pack(anchor="w")

    @staticmethod
    def _tree(parent, cols, heads):
        t = ttk.Treeview(parent, columns=cols, show="headings", height=7)
        for c, hd in zip(cols, heads):
            t.heading(c, text=hd)
            t.column(c, width=90, anchor="center")
        t.pack(fill="both", expand=True)
        return t

    # ------------------------------------------------------------------ state
    @staticmethod
    def _fl(var, default):
        try:
            return float(var.get())
        except (ValueError, tk.TclError):
            return default

    def read_params(self) -> Params:
        fl = self._fl
        d = self.params
        return Params(
            rpm=self.rpm.value(), diameter=fl(self.v_diam, d.diameter), gravity=fl(self.v_grav, d.gravity),
            liquid=next((k for k, v in C.LIQUIDS.items() if v["name"] == self.v_liquid.get()), C.DEFAULT_LIQUID),
            oil_depth=fl(self.v_depth, d.oil_depth * 1000) / 1000.0,
            vinyl_mode=key_of(MODE_LABELS, self.v_mode.get(), "under_oil"),
            vinyl_shape=key_of(SHAPE_LABELS, self.v_shape.get(), "concave"),
            vinyl_curvature=self.kappa.value(), vinyl_reflectivity=self.vrefl.value() / 100.0,
            vinyl_behind_oil=bool(self.v_behind.get()),
            source=key_of(SOURCE_LABELS, self.v_source.get(), "collimated"),
            field_angle_deg=fl(self.v_field, 0.0), fill=fl(self.v_fill, 95.0) / 100.0,
            source_distance=fl(self.v_sdist, 20.0), n_rays=int(fl(self.v_nrays, 61)),
        ).validate()

    def apply_params(self, p: Params):
        self._loading = True
        try:
            self.rpm.set_value(p.rpm)
            self.v_diam.set(f"{p.diameter:.3f}")
            self.v_grav.set(f"{p.gravity:.2f}")
            self.v_liquid.set(C.LIQUIDS.get(p.liquid, C.LIQUIDS[C.DEFAULT_LIQUID])["name"])
            self.v_depth.set(f"{p.oil_depth * 1000:.2f}")
            self.v_mode.set(MODE_LABELS[p.vinyl_mode])
            self.v_shape.set(SHAPE_LABELS[p.vinyl_shape])
            self.kappa.set_value(p.vinyl_curvature)
            self.vrefl.set_value(p.vinyl_reflectivity * 100.0)
            self.v_behind.set(bool(p.vinyl_behind_oil))
            self.v_source.set(SOURCE_LABELS[p.source])
            self.v_field.set(f"{p.field_angle_deg:.2f}")
            self.v_fill.set(f"{p.fill * 100:.0f}")
            self.v_sdist.set(f"{p.source_distance:.1f}")
            self.v_nrays.set(str(p.n_rays))
        finally:
            self._loading = False
        self._sync_enabled()
        self.user_view = False
        self.schedule()

    def reset(self):
        self.apply_params(Params())

    def _on_var(self, *_):
        if self._loading:
            return
        self._sync_enabled()
        self.schedule()

    def _sync_enabled(self):
        floating = key_of(MODE_LABELS, self.v_mode.get(), "under_oil") == "floating"
        flat = key_of(SHAPE_LABELS, self.v_shape.get(), "concave") == "flat"
        self.cb_shape.configure(state="disabled" if floating else "readonly")
        self.kappa.set_enabled(not floating and not flat)
        self.btn_solve.state(["disabled"] if floating else ["!disabled"])
        self.sp_sdist.configure(state="normal" if key_of(SOURCE_LABELS, self.v_source.get(), "collimated") == "point"
                                else "disabled")
        d = next((v for v in C.LIQUIDS.values() if v["name"] == self.v_liquid.get()), None)
        if d:
            self.liq_info.configure(text=f"n = {d['n']:.3f}, surface reflectivity {d['reflectivity'] * 100:.2f} %, "
                                         f"{d['viscosity_cst']:g} cSt")

    def schedule(self, *_):
        if self._loading:
            return
        if self._job is not None:
            try:
                self.after_cancel(self._job)
            except Exception:
                pass
        self._job = self.after(30, self.recompute)

    # ------------------------------------------------------------------ computation + painting
    def _size(self, widget, default):
        try:
            w, h = int(widget.winfo_width()), int(widget.winfo_height())
        except Exception:
            return default
        return (w, h) if w > 40 and h > 40 else default

    def recompute(self):
        self._job = None
        try:
            p = self.read_params()
            self.params = p
            self.diagram = C.build_diagram(p)
            self.analysis = C.analyze(p)
            if not self.user_view:
                self.fit(paint=False)
            self.paint_diagram()
            self.paint_energy()
            self.update_readout(p)
            if self._tables_visible():
                self.fill_tables()
        except Exception as ex:  # noqa
            import traceback
            traceback.print_exc()
            self.status.set(f"Error: {ex}")

    def update_readout(self, p: Params):
        s = C.summary(p)
        mf = s["f_master"]
        if p.a <= 0:
            mtxt = "no focus (dish not rotating)"
        elif mf is None:
            mtxt = "parallel exit rays (focus at infinity)"
        else:
            mtxt = f"{fmt_len(mf)} " + ("(real, above the dish)" if mf > 0 else "(virtual, below the dish)")
        thin = s["f_master_thin"]
        self.lbl_geom.configure(text=f"\u03C9 = {s['omega']:.3f} rad/s    bowl depth = {s['sag'] * 1e3:.2f} mm "
                                     f"(oil at the rim: {s['rim_oil_depth'] * 1e3:.2f} mm)    "
                                     f"settling time scale about {C.fmt_duration(s['settle'])} (order of magnitude)")
        self.lbl_ghost.configure(text=f"Ghost ({s['ghost_pct']:.1f} %): f = {fmt_len(s['f_ghost'])} (f/{s['fnum_ghost']:.2f})")
        self.lbl_master.configure(text=f"Master ({s['master_pct']:.1f} %): f = {mtxt}"
                                       + (f"     thin-oil formula: {fmt_len(thin)}" if thin is not None else ""))
        gm = C.ghost_at_master_plane(p)
        if gm is not None:
            arc = f" ({gm.r80_arcsec:.0f} arcsec)" if gm.r80_arcsec is not None else ""
            self.lbl_gm.configure(text=(
                f"Seen at the master focal plane, the ghost is defocused to a disk of r80 = {fmt_len(gm.r80)}{arc} and "
                f"carries {gm.energy_ratio_pct:.2f} % of the master's light (defocus {fmt_len(gm.defocus)})."))
        else:
            self.lbl_gm.configure(text="")

    def paint_diagram(self):
        if self.diagram is None:
            return
        w, h = self._size(self.canvas, (760, 420))
        prims = diagram_primitives(self.diagram, self.view, w, h, self.flags, self.gamma.value())
        paint_canvas(self.canvas, prims)

    def paint_energy(self):
        w, h = self._size(self.ecanvas, (760, 420))
        if self.analysis is None:
            msg = ("The dish is not rotating." if self.params.a <= 0 else
                   "The image-quality analysis is on-axis only. Set the field angle to 0.")
        else:
            msg = ""
        paint_canvas(self.ecanvas, energy_primitives(self.analysis, msg, w, h))

    def _on_display(self, *_):
        self.flags = {k: bool(v.get()) for k, v in self.disp_vars.items()}
        self.paint_diagram()

    # ------------------------------------------------------------------ view interaction
    def fit(self, paint=True):
        if self.diagram is None:
            return
        w, h = self._size(self.canvas, (760, 420))
        self.view = fit_view(self.diagram, w, h)
        self.user_view = False
        if paint:
            self.paint_diagram()

    def _on_resize(self, _e=None):
        if not self.user_view:
            self.fit(paint=False)
        self.paint_diagram()

    def _zoom(self, x, y, f):
        if self.diagram is None:
            return
        w, h = self._size(self.canvas, (760, 420))
        v = self.view
        wx, wy = (x - w / 2) / v.scale + v.cx, -(y - h / 2) / v.scale + v.cy
        v.scale = min(max(v.scale * f, 1e-2), 2e5)
        v.cx = wx - (x - w / 2) / v.scale
        v.cy = wy + (y - h / 2) / v.scale
        self.user_view = True
        self.paint_diagram()

    def _press(self, e):
        self._drag = (e.x, e.y, self.view.cx, self.view.cy)

    def _motion(self, e):
        if self._drag is None:
            return
        x0, y0, cx0, cy0 = self._drag
        self.view.cx = cx0 - (e.x - x0) / self.view.scale
        self.view.cy = cy0 + (e.y - y0) / self.view.scale
        self.user_view = True
        self.paint_diagram()

    # ------------------------------------------------------------------ tables / tools
    def _tables_visible(self):
        try:
            return self.sub.index("current") == 2
        except Exception:
            return False

    def fill_tables(self):
        if not self._tables_visible():
            return
        p = self.params
        for tbl in (self.tbl_rpm, self.tbl_k):
            tbl.delete(*tbl.get_children())
        for r in C.design_table(p, [float(x) for x in range(5, 125, 5)]):
            mf = r["f_master"]
            self.tbl_rpm.insert("", "end", values=(
                f"{r['rpm']:.0f}", f"{r['omega']:.3f}", f"{r['f_ghost']:.4f}", f"{r['fnum_ghost']:.2f}",
                f"{r['sag'] * 1e3:.2f}", INF if mf is None else f"{mf:.4f}", r["master_kind"]))
        for i in range(21):
            k = round(0.05 * i, 2)
            q = Params.from_dict(p.to_dict())
            q.vinyl_mode, q.vinyl_shape, q.vinyl_curvature = "under_oil", ("flat" if k == 0 else "concave"), k
            mf = C.master_focus(q)
            a = C.analyze(Params.from_dict({**q.to_dict(), "field_angle_deg": 0.0, "source": "collimated"}))
            st = a["master"] if a else None
            kind = "n/a" if p.a <= 0 else ("parallel" if mf is None else ("real" if mf > 0 else "virtual"))
            self.tbl_k.insert("", "end", values=(
                f"{k:.2f}", INF if mf is None else f"{mf:.4f}",
                "" if (mf is None or p.a <= 0) else f"{mf / q.f_ghost:.2f}", kind,
                "" if st is None else f"{st.r80 * 1e3:.3f}",
                "" if (st is None or st.r80_arcsec is None) else f"{st.r80_arcsec:.1f}"))

    @staticmethod
    def _dbl(tree, event, fn):
        row = tree.identify_row(event.y)
        if row:
            fn(tree.item(row, "values"))

    def _apply_rpm_row(self, vals):
        self.rpm.set_value(float(vals[0]))
        self.schedule()

    def _apply_k_row(self, vals):
        k = float(vals[0])
        self._loading = True
        try:
            self.v_mode.set(MODE_LABELS["under_oil"])
            self.v_shape.set(SHAPE_LABELS["flat" if k == 0 else "concave"])
            if k > 0:
                self.kappa.set_value(k)
        finally:
            self._loading = False
        self._sync_enabled()
        self.schedule()

    def set_rpm_for_f(self, f):
        g = self._fl(self.v_grav, 9.81)
        rpm = C.rpm_for_focal_length(f, g)
        if rpm > 120:
            self.status.set(f"That needs {rpm:.1f} RPM, above this slider's 120 RPM maximum.")
            return
        self.rpm.set_value(rpm)
        self.schedule()

    def solve_kappa(self):
        p = self.read_params()
        ratio = self._fl(self.v_ratio, 2.5)
        k, reach = C.solve_kappa(p, ratio)
        self._loading = True
        try:
            self.v_mode.set(MODE_LABELS["under_oil"])
            self.v_shape.set(SHAPE_LABELS["concave"])
            self.kappa.set_value(k)
        finally:
            self._loading = False
        self._sync_enabled()
        self.schedule()
        if reach:
            self.status.set(f"Curvature set to {k:.4f}: real master focus at {ratio:.2f} \u00D7 the ghost focal length.")
        else:
            self.status.set(f"A ratio of {ratio:.2f} cannot be reached with a curvature between 0 and 1; "
                            f"set {k:.3f} (nearest).")

    # ------------------------------------------------------------------ files
    def _initdir(self):
        d = self.out_var.get() if self.out_var is not None else ""
        return d if d and os.path.isdir(d) else os.path.expanduser("~")

    def save_settings(self):
        path = filedialog.asksaveasfilename(title="Save simulator settings", initialdir=self._initdir(),
                                            initialfile="liquid_mirror_settings.json", defaultextension=".json",
                                            filetypes=[("JSON", "*.json")])
        if path:
            C.save_json(path, self.read_params().to_dict())
            self.status.set(f"Saved {path}")

    def load_settings(self):
        path = filedialog.askopenfilename(title="Load simulator settings", initialdir=self._initdir(),
                                          filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if path:
            try:
                with open(path, encoding="utf-8") as f:
                    self.apply_params(Params.from_dict(json.load(f)))
            except Exception as ex:  # noqa
                messagebox.showerror(self.app_name, f"Could not read the settings file:\n{ex}")

    def export_png(self):
        if self.diagram is None:
            return
        path = filedialog.asksaveasfilename(title="Export diagram", initialdir=self._initdir(),
                                            initialfile="liquid_mirror_diagram.png", defaultextension=".png",
                                            filetypes=[("PNG", "*.png")])
        if not path:
            return
        import cv2
        W, H = 1400, 900
        prims = diagram_primitives(self.diagram, fit_view(self.diagram, W, H), W, H, self.flags, self.gamma.value())
        if cv2.imwrite(path, render_cv2(prims, W, H)):
            self.status.set(f"Saved {path}")
        else:
            messagebox.showerror(self.app_name, f"Could not write {path}")

    def export_scene(self):
        path = filedialog.asksaveasfilename(title="Export scene for the Ray Optics simulator", initialdir=self._initdir(),
                                            initialfile="liquid_mirror_scene.json", defaultextension=".json",
                                            filetypes=[("JSON", "*.json")])
        if path:
            C.save_json(path, C.export_rayoptics_scene(self.read_params()))
            self.status.set(f"Saved {path} (import it in the Ray Optics simulator; needs the Liquid mirror patch)")
