"""
glass_theme.py - a modern "glass" look for the ß17-Astrosuite (Tkinter + numpy + OpenCV, nothing else).

Tk has no blur and no translucent widgets, so the glass is built the way Vista/Win7-era skins did it: small
images generated with numpy (rounded glossy buttons with a specular highlight, a banner with a sheen) are fed to
ttk as image elements. The images are plain arrays (`glass_button`, `glass_banner`, `glass_splash`,
`progress_bar`), so they can be tested and previewed without Tk.

Same interface as retro_theme.py: apply, Banner, StatusBar, Splash, install_menu, show_about, QUICKSTART,
open_folder. Everything is wrapped so that a styling problem never stops the application.
"""
from __future__ import annotations

import base64
import json
import os
import platform
import subprocess

import numpy as np

from retro_theme import QUICKSTART, _safe, icon_primitives, install_menu, lerp_color, open_folder  # noqa: F401

NAME = "glass"

# accent colours per tint (the same in both modes) ...
TINTS = {
    "blue": dict(accent="#2b7de9", accent_dark="#0f3b7c", accent_light="#9cc7ff"),
    "teal": dict(accent="#0d8a82", accent_dark="#0a4642", accent_light="#8fe0d8"),
    "graphite": dict(accent="#566170", accent_dark="#1d2430", accent_light="#b3bdcb"),
}
# ... and neutrals per (mode, tint)
NEUTRALS = {
    ("light", "blue"): dict(face="#e6edf7", panel="#f3f6fb", text="#17263c", subtext="#5a6a82", border="#9fb3cf",
                            field="#ffffff", trough="#d3dded", status="#dbe5f3"),
    ("light", "teal"): dict(face="#e4f0ef", panel="#f2f8f7", text="#14302f", subtext="#566f6e", border="#9bbab7",
                            field="#ffffff", trough="#d0e2e0", status="#d8e8e6"),
    ("light", "graphite"): dict(face="#e8e9ec", panel="#f5f5f7", text="#1f242b", subtext="#626a76", border="#aeb4be",
                                field="#ffffff", trough="#d6d9df", status="#dcdfe5"),
    ("dark", "blue"): dict(face="#1a2030", panel="#232b3d", text="#e8edf7", subtext="#9fadc4", border="#3b465e",
                           field="#131825", trough="#2a3348", status="#1f2738"),
    ("dark", "teal"): dict(face="#152322", panel="#1d2e2d", text="#e6f2f0", subtext="#98b3b0", border="#36524f",
                           field="#0f1a19", trough="#243938", status="#1a2928"),
    ("dark", "graphite"): dict(face="#1b1d21", panel="#25282e", text="#eceef1", subtext="#a2a9b4", border="#40454e",
                               field="#131518", trough="#2d3138", status="#202328"),
}
MODES = ("light", "dark")


def make_palette(tint="blue", mode="light") -> dict:
    tint = tint if tint in TINTS else "blue"
    mode = mode if mode in MODES else "light"
    p = dict(TINTS[tint])
    p.update(NEUTRALS[(mode, tint)])
    p["select"] = p["accent"]
    p["select_fg"] = "#ffffff"
    p["heading"] = p["accent_dark"] if mode == "light" else p["accent_light"]
    p["mode"], p["tint"] = mode, tint
    return p


PAL = make_palette("blue", "light")
STATE = {"mode": "light", "requested": "auto", "tint": "blue"}
_LISTENERS = []     # callables run after a live switch (banners redraw themselves)
_ELEMENTS = set()   # ttk image elements already created

FONT_CHOICES = ("Inter", "Segoe UI", "SF Pro Text", "Noto Sans", "Cantarell", "Open Sans", "Roboto", "Ubuntu",
                "Source Sans 3", "Source Sans Pro", "DejaVu Sans", "Liberation Sans", "Helvetica")
FONT_FAMILY = "Helvetica"
FONT_SIZE = 10
_KEEP = []          # PhotoImage references (Tk drops images that are garbage collected)


def set_palette(tint=None, mode=None) -> dict:
    """Select tint and/or mode; PAL is updated in place so every drawing routine sees the change."""
    tint = tint or STATE["tint"]
    mode = mode or STATE["mode"]
    new = make_palette(tint, mode)
    PAL.clear()
    PAL.update(new)
    STATE["tint"], STATE["mode"] = new["tint"], new["mode"]
    return PAL


def set_tint(name: str) -> dict:
    """Select the accent tint: blue (default), teal or graphite (keeps the current mode)."""
    return set_palette(tint=name if name in TINTS else "blue")


# --------------------------------------------------------------------------------------------------
# mode: preferences, system detection
# --------------------------------------------------------------------------------------------------

def prefs_path(env=None) -> str:
    env = os.environ if env is None else env
    base = env.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "cosmothon", "ui.json")


def load_prefs(env=None) -> dict:
    try:
        with open(prefs_path(env), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_prefs(env=None, **kw) -> bool:
    """Merge kw (mode=..., tint=...) into the preferences file. Never raises."""
    try:
        path = prefs_path(env)
        d = load_prefs(env)
        d.update({k: v for k, v in kw.items() if v is not None})
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)
        return True
    except Exception:
        return False


def detect_system_mode(env=None, runner=None, home=None) -> str:
    """Best-effort 'dark' / 'light' from the desktop settings (GTK theme env, GNOME, KDE, GTK settings.ini)."""
    env = os.environ if env is None else env
    home = home or os.path.expanduser("~")
    runner = runner or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=1.5).stdout)
    gtk = (env.get("GTK_THEME") or "").lower()
    if "dark" in gtk:
        return "dark"
    for cmd, key in ((["gsettings", "get", "org.gnome.desktop.interface", "color-scheme"], "dark"),
                     (["gsettings", "get", "org.gnome.desktop.interface", "gtk-theme"], "dark")):
        try:
            out = (runner(cmd) or "").lower()
        except Exception:
            continue
        if key in out:
            return "dark"
    try:  # KDE Plasma
        with open(os.path.join(home, ".config", "kdeglobals"), encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.strip().lower().startswith("colorscheme=") and "dark" in line.lower():
                    return "dark"
    except Exception:
        pass
    for ver in ("gtk-4.0", "gtk-3.0"):   # GTK settings (nwg-look, lxappearance, ...)
        try:
            with open(os.path.join(home, ".config", ver, "settings.ini"), encoding="utf-8", errors="ignore") as f:
                for line in f:
                    low = line.strip().lower().replace(" ", "")
                    if low.startswith("gtk-application-prefer-dark-theme=") and low.split("=", 1)[1] in ("1", "true"):
                        return "dark"
                    if low.startswith("gtk-theme-name=") and "dark" in low:
                        return "dark"
        except Exception:
            pass
    return "light"


def resolve_mode(requested=None, env=None, runner=None, home=None) -> str:
    """requested (CLI) > COSMOTHON_MODE > saved preference > auto. 'auto' follows the desktop."""
    env_ = os.environ if env is None else env
    r = requested or env_.get("COSMOTHON_MODE") or load_prefs(env).get("mode") or "auto"
    if r == "auto":
        return detect_system_mode(env, runner, home)
    return r if r in MODES else "light"


def requested_mode(requested=None, env=None) -> str:
    """The user's setting as stored: light / dark / auto."""
    env_ = os.environ if env is None else env
    r = requested or env_.get("COSMOTHON_MODE") or load_prefs(env).get("mode") or "auto"
    return r if r in ("light", "dark", "auto") else "auto"


# --------------------------------------------------------------------------------------------------
# image generation (numpy); every generator is mode aware (light / dark) through the palette
# --------------------------------------------------------------------------------------------------

def _rgb(h):
    if not isinstance(h, str):
        return np.asarray(h, dtype=np.float64)
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float64)


def _mix(a, b, t):
    return _rgb(a) * (1 - t) + _rgb(b) * t


WHITE = np.array([255.0, 255.0, 255.0])
BLACK = np.zeros(3)


def _sdf_rrect(w, h, r):
    """Signed distance to a rounded rectangle filling the array (negative inside)."""
    yy, xx = np.mgrid[0:h, 0:w]
    xx, yy = xx + 0.5, yy + 0.5
    qx = np.abs(xx - w / 2) - (w / 2 - r)
    qy = np.abs(yy - h / 2) - (h / 2 - r)
    outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    inside = np.minimum(np.maximum(qx, qy), 0)
    return outside + inside - r


def button_colors(state, pal):
    """(top, bottom, border, gloss) of a glass button state for the palette's mode."""
    acc, accl, accd = _rgb(pal["accent"]), _rgb(pal["accent_light"]), _rgb(pal["accent_dark"])
    if pal.get("mode") == "dark":
        base = _rgb(pal["status"])
        if state == "disabled":
            return _mix(base, WHITE, 0.03), _mix(base, BLACK, 0.06), _mix(base, WHITE, 0.10), 0.0
        if state == "pressed":
            return _mix(accd, BLACK, 0.25), _mix(accd, acc, 0.35), _mix(accl, BLACK, 0.25), 0.03
        if state == "active":
            return _mix(accd, acc, 0.50), _mix(accd, BLACK, 0.10), accl, 0.08
        return _mix(base, WHITE, 0.15), _mix(base, BLACK, 0.12), _mix(_rgb(pal["border"]), WHITE, 0.14), 0.09
    if state == "disabled":
        return _rgb("#eef1f5"), _rgb("#e3e7ee"), _rgb("#c3cad6"), 0.0
    if state == "pressed":
        return _mix(accl, acc, 0.55), _mix(accl, WHITE, 0.35), accd, 0.10
    if state == "active":
        return _mix(WHITE, accl, 0.55), _mix(accl, acc, 0.30), _mix(acc, accd, 0.4), 0.50
    return _mix(WHITE, accl, 0.12), _mix(WHITE, accl, 0.50), _rgb(pal["border"]), 0.50


def button_text_color(state, pal):
    if pal.get("mode") == "dark":
        return "#667189" if state == "disabled" else pal["text"]
    return "#9aa3b2" if state == "disabled" else pal["text"]


def glass_button(w=44, h=30, r=8, state="normal", pal=None, bg=None) -> np.ndarray:
    """A glossy rounded button, BGRA uint8. States: normal, active (hover), pressed, disabled."""
    pal = pal or PAL
    dark = pal.get("mode") == "dark"
    top, bot, border, gloss = button_colors(state, pal)
    y = (np.arange(h) + 0.5)[:, None] / h
    rgb = top[None, None, :] * (1 - y[..., None]) + bot[None, None, :] * y[..., None]
    rgb = np.broadcast_to(rgb, (h, w, 3)).copy()
    if state == "pressed":                                   # inset: darker at the top
        rgb *= (1.0 - 0.12 * (1 - y[..., None]))
    a = np.where(y < 0.5, gloss * (1.0 - 0.55 * (y / 0.5)), 0.0)[..., None]   # specular band, crisp horizon
    rgb = rgb * (1 - a) + 255.0 * a
    d = _sdf_rrect(w, h, r)
    fill = np.clip(0.5 - d, 0, 1)
    ring = np.clip(d + 1.5, 0, 1)
    rgb = rgb * (1 - ring[..., None]) + border[None, None, :] * ring[..., None]
    if state in ("normal", "active"):
        yy = np.arange(h)[:, None]
        hl = np.clip(1.0 - np.abs(yy - 2.2), 0, 1) * (0.28 if dark else 0.55) * np.clip(0.5 - (d + 2), 0, 1)
        rgb = rgb * (1 - hl[..., None]) + 255.0 * hl[..., None]
    out = np.dstack([rgb[..., ::-1], fill * 255.0])
    return np.clip(out, 0, 255).astype(np.uint8)


def glass_banner(w, h, pal=None) -> np.ndarray:
    """Glossy gradient banner with a sheen, BGR uint8 (opaque). Darker, calmer glass in dark mode."""
    pal = pal or PAL
    dark = pal.get("mode") == "dark"
    x = np.linspace(0, 1, w)[None, :]
    y = np.linspace(0, 1, h)[:, None]
    acc, accl, accd = _rgb(pal["accent"]), _rgb(pal["accent_light"]), _rgb(pal["accent_dark"])
    if dark:
        c0, c1 = _mix(accd, BLACK, 0.30), _mix(acc, accd, 0.55)
        c2 = _mix(c1, accl, 0.10)
        gloss_k, sheen_k, shade_k = 0.10, 0.06, 0.30
    else:
        c0, c1 = accd, acc
        c2 = _mix(c1, accl, 0.22)          # keep the light end deep enough for white text
        gloss_k, sheen_k, shade_k = 0.20, 0.09, 0.22
    t = np.clip(x * 1.15, 0, 1)[..., None]
    rgb = np.where(t < 0.55, c0 * (1 - t / 0.55) + c1 * (t / 0.55), c1 * (1 - (t - 0.55) / 0.45) + c2 * ((t - 0.55) / 0.45))
    rgb = np.broadcast_to(rgb, (h, w, 3)).copy()
    rgb *= (1.0 - shade_k * y[..., None] ** 1.5)
    gloss = np.where(y < 0.52, gloss_k * (1.0 - 0.7 * y / 0.52), 0.0)
    rgb = rgb * (1 - gloss[..., None]) + 255.0 * gloss[..., None]
    xs = np.arange(w)[None, :]
    ys = np.arange(h)[:, None]
    sheen = np.exp(-(((xs - (ys * 0.9 + w * 0.34)) / max(w * 0.07, 8.0)) ** 2)) * sheen_k
    rgb = rgb * (1 - sheen[..., None]) + 255.0 * sheen[..., None]
    rgb[0, :, :] = rgb[0, :, :] * (0.7 if dark else 0.5) + 255.0 * (0.3 if dark else 0.5)
    rgb[-1, :, :] *= 0.55
    rgb[-2, :, :] = rgb[-2, :, :] * 0.8 + 255.0 * 0.2
    return np.clip(rgb[..., ::-1], 0, 255).astype(np.uint8)


def progress_bar(w, h, frac, pal=None) -> np.ndarray:
    """Glossy progress bar (trough + glass fill), BGRA uint8."""
    pal = pal or PAL
    r = h / 2.0 - 0.5
    d = _sdf_rrect(w, h, r)
    alpha = np.clip(0.5 - d, 0, 1)
    y = (np.arange(h) + 0.5)[:, None] / h
    trough = _rgb(pal["trough"])[None, None, :] * (0.88 + 0.12 * y[..., None])
    rgb = np.broadcast_to(trough, (h, w, 3)).copy()
    fw = int(round(max(0.0, min(1.0, frac)) * w))
    if fw > 0:
        top, bot = _mix(_rgb(pal["accent_light"]), _rgb(pal["accent"]), 0.30), _rgb(pal["accent_dark"])
        fy = top[None, None, :] * (1 - y[..., None]) + bot[None, None, :] * y[..., None]
        g = np.where(y < 0.5, 0.45 * (1 - 0.6 * y / 0.5), 0.0)[..., None]
        fy = fy * (1 - g) + 255.0 * g
        fy = np.broadcast_to(fy, (h, w, 3))
        mask = (np.arange(w)[None, :] < fw)[..., None]
        rgb = np.where(mask, fy, rgb)
    ring = np.clip(d + 1.4, 0, 1)
    rgb = rgb * (1 - ring[..., None] * 0.6) + _rgb(pal["border"])[None, None, :] * ring[..., None] * 0.6
    return np.clip(np.dstack([rgb[..., ::-1], alpha * 255.0]), 0, 255).astype(np.uint8)


def glass_splash(w, h, frac, pal=None) -> np.ndarray:
    """The splash background: glass banner on top, soft panel below, progress bar. BGR uint8."""
    pal = pal or PAL
    out = np.zeros((h, w, 3), np.float64)
    y = np.linspace(0, 1, h)[:, None, None]
    out[:] = (_rgb(pal["panel"]) * (1 - y) + _rgb(pal["face"]) * y)[..., ::-1]
    bh = 100
    out[:bh] = glass_banner(w, bh, pal).astype(np.float64)
    bw, bhh, x0, y0 = w - 56, 16, 28, h - 54
    bar = progress_bar(bw, bhh, frac, pal).astype(np.float64)
    a = bar[..., 3:4] / 255.0
    out[y0:y0 + bhh, x0:x0 + bw] = out[y0:y0 + bhh, x0:x0 + bw] * (1 - a) + bar[..., :3] * a
    bc = _rgb(pal["border"])[::-1]
    out[:, 0] = bc; out[:, -1] = bc; out[0, :] = bc; out[-1, :] = bc
    return np.clip(out, 0, 255).astype(np.uint8)


def png_b64(arr) -> str:
    import cv2
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def photo(tk, arr):
    """numpy BGR/BGRA array -> tk.PhotoImage (kept alive)."""
    img = tk.PhotoImage(data=png_b64(arr))
    _KEEP.append(img)
    if len(_KEEP) > 96:
        del _KEEP[:24]
    return img


# --------------------------------------------------------------------------------------------------
# theme (re-runnable, so the mode can be switched live)
# --------------------------------------------------------------------------------------------------

def pick_font_family(root, tkfont) -> str:
    try:
        have = {f.lower(): f for f in tkfont.families(root)}
    except Exception:
        return FONT_CHOICES[-1]
    for name in FONT_CHOICES:
        if name.lower() in have:
            return have[name.lower()]
    return FONT_CHOICES[-1]


def _option_db(root, P):
    for pat, val in (("*Canvas.borderWidth", 1), ("*Canvas.relief", "solid"), ("*Canvas.highlightThickness", 0),
                     ("*Text.borderWidth", 1), ("*Text.relief", "solid"), ("*Menu.activeBackground", P["select"]),
                     ("*Menu.activeForeground", P["select_fg"]), ("*Menu.background", P["panel"]),
                     ("*Menu.foreground", P["text"]), ("*Menu.relief", "flat"), ("*Menu.borderWidth", 1),
                     ("*TCombobox*Listbox.background", P["field"]), ("*TCombobox*Listbox.foreground", P["text"]),
                     ("*TCombobox*Listbox.selectBackground", P["select"]),
                     ("*TCombobox*Listbox.selectForeground", P["select_fg"])):
        _safe(root.option_add, pat, val)


def _style_all(root, tk, ttk, P) -> bool:
    """(Re)configure every ttk style for palette P. Returns True when glass buttons are active."""
    st = ttk.Style(root)
    _safe(st.theme_use, "clam")
    dark = P["mode"] == "dark"
    face, panel, border = P["face"], P["panel"], P["border"]
    hi = P["border"] if dark else "#ffffff"
    _safe(root.configure, background=face)
    specs = [
        (".", dict(background=face, foreground=P["text"], bordercolor=border, darkcolor=border, lightcolor=hi,
                   troughcolor=P["trough"], focuscolor=P["accent_light"], selectbackground=P["select"],
                   selectforeground=P["select_fg"], fieldbackground=P["field"], insertcolor=P["text"])),
        ("TFrame", dict(background=face)),
        ("TLabel", dict(background=face, foreground=P["text"])),
        ("TCheckbutton", dict(background=face, foreground=P["text"], indicatorbackground=P["field"],
                              indicatorforeground=P["text"], focuscolor=face)),
        ("TRadiobutton", dict(background=face, foreground=P["text"], indicatorbackground=P["field"],
                              indicatorforeground=P["text"], focuscolor=face)),
        ("TLabelframe", dict(background=face, relief="solid", borderwidth=1, bordercolor=border)),
        ("TLabelframe.Label", dict(background=face, foreground=P["heading"])),
        ("TNotebook", dict(background=face, borderwidth=0, tabmargins=(6, 6, 6, 0), bordercolor=border)),
        ("TNotebook.Tab", dict(padding=(14, 5), background=P["status"], foreground=P["subtext"], bordercolor=border,
                               lightcolor=hi, darkcolor=border, borderwidth=1)),
        ("TEntry", dict(fieldbackground=P["field"], foreground=P["text"], bordercolor=border, lightcolor=P["field"],
                        darkcolor=border, padding=4)),
        ("TSpinbox", dict(fieldbackground=P["field"], foreground=P["text"], bordercolor=border,
                          lightcolor=P["field"], darkcolor=border, arrowcolor=P["heading"], padding=4)),
        ("TCombobox", dict(fieldbackground=P["field"], foreground=P["text"], bordercolor=border,
                           lightcolor=P["field"], darkcolor=border, arrowcolor=P["heading"], padding=4)),
        ("TScrollbar", dict(background=P["status"], troughcolor=P["trough"], bordercolor=border,
                            arrowcolor=P["heading"], lightcolor=hi, darkcolor=border, gripcount=0)),
        ("TScale", dict(background=P["accent"] if dark else P["accent_light"], troughcolor=P["trough"],
                        bordercolor=border, lightcolor=hi, darkcolor=border)),
        ("Treeview", dict(background=P["field"], fieldbackground=P["field"], foreground=P["text"], rowheight=24,
                          bordercolor=border, borderwidth=1)),
        ("Treeview.Heading", dict(background=P["status"], foreground=P["heading"], relief="flat", bordercolor=border,
                                  lightcolor=hi, darkcolor=border, padding=(6, 4))),
        ("Horizontal.TProgressbar", dict(background=P["accent"], troughcolor=P["trough"], bordercolor=border,
                                         lightcolor=P["accent_light"], darkcolor=P["accent_dark"])),
        ("TSeparator", dict(background=border)),
        ("Glass.Status.TLabel", dict(background=P["status"], foreground=P["subtext"], padding=(10, 3))),
    ]
    for name, opts in specs:
        _safe(st.configure, name, **opts)
    maps = [
        ("TNotebook.Tab", dict(background=[("selected", panel), ("active", P["trough"])],
                               foreground=[("selected", P["heading"])], expand=[("selected", (0, 0, 0, 0))])),
        ("Treeview", dict(background=[("selected", P["select"])], foreground=[("selected", P["select_fg"])])),
        ("TEntry", dict(fieldbackground=[("disabled", face)])),
        ("TSpinbox", dict(fieldbackground=[("disabled", face)])),
        ("TCombobox", dict(fieldbackground=[("disabled", face), ("readonly", P["field"])])),
        ("TCheckbutton", dict(indicatorbackground=[("selected", P["accent"] if dark else P["accent_light"])])),
    ]
    for name, opts in maps:
        _safe(st.map, name, **opts)
    try:                                     # readable read-out colours for the simulator tab, per mode
        import liquid_mirror_tk
        liquid_mirror_tk.configure_label_styles(st, P["mode"])
    except Exception:
        pass
    ok = _glass_buttons(tk, st, P)
    if not ok:      # flat fallback so buttons stay usable
        _safe(st.configure, "TButton", background=P["status"], foreground=P["text"], bordercolor=border,
              padding=(12, 4), anchor="center")
        _safe(st.map, "TButton", background=[("active", P["accent_light"] if not dark else P["accent_dark"]),
                                             ("pressed", P["accent_light"] if not dark else P["accent_dark"])])
    return ok


def apply(root, tk, ttk, tint="blue", opacity=1.0, mode=None) -> dict:
    """Apply the glass look (mode: light / dark / auto / None = saved preference). Never raises."""
    global FONT_FAMILY
    STATE["requested"] = requested_mode(mode)
    set_palette(tint, resolve_mode(mode))
    P = PAL
    try:
        import tkinter.font as tkfont
    except Exception:  # pragma: no cover
        tkfont = None
    if tkfont is not None:
        FONT_FAMILY = pick_font_family(root, tkfont)
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkCaptionFont",
                     "TkSmallCaptionFont", "TkTooltipFont", "TkIconFont"):
            _safe(lambda n=name: tkfont.nametofont(n).configure(family=FONT_FAMILY, size=FONT_SIZE))
        _safe(lambda: tkfont.nametofont("TkFixedFont").configure(size=FONT_SIZE))
    try:
        import liquid_mirror_tk
        liquid_mirror_tk.FONT_FAMILY = FONT_FAMILY
    except Exception:
        pass
    _option_db(root, P)
    if opacity < 0.999:
        _safe(root.attributes, "-alpha", max(0.55, min(1.0, float(opacity))))
    glass_buttons = _style_all(root, tk, ttk, P)
    return {"family": FONT_FAMILY, "glass_buttons": glass_buttons, "mode": P["mode"]}


def switch(root, tk, ttk, mode=None, tint=None, save=True) -> dict:
    """Switch light / dark / auto (and optionally the tint) while the application is running."""
    old = dict(PAL)
    if mode is not None:
        STATE["requested"] = mode if mode in ("light", "dark", "auto") else "auto"
    set_palette(tint, resolve_mode(STATE["requested"]))
    _option_db(root, PAL)
    glass_buttons = _style_all(root, tk, ttk, PAL)
    _recolor_tree(root, old, PAL)
    _notify()
    if save:
        save_prefs(mode=STATE["requested"], tint=STATE["tint"])
    return {"mode": PAL["mode"], "requested": STATE["requested"], "glass_buttons": glass_buttons}


def _recolor_tree(root, old, new):
    """Recolour the tk (non-ttk) widgets that ttk styles cannot reach: menus, themed canvases, dialogs, drop-downs."""
    olds = {old["face"].lower(), old["panel"].lower()}

    def walk(w):
        cls = _safe(w.winfo_class)
        if cls == "Menu":
            _safe(w.configure, background=new["panel"], foreground=new["text"], activebackground=new["select"],
                  activeforeground=new["select_fg"])
        elif cls in ("Canvas", "Toplevel", "Tk"):
            bg = _safe(lambda: str(w.cget("background")).lower())
            if bg in olds:
                _safe(w.configure, background=new["face"])
        elif cls == "TCombobox":
            _safe(root.tk.call, f"{w}.popdown.f.l", "configure", "-background", new["field"], "-foreground",
                  new["text"], "-selectbackground", new["select"], "-selectforeground", new["select_fg"])
        for c in (_safe(w.winfo_children) or []):
            walk(c)

    walk(root)


def register_listener(fn):
    _LISTENERS.append(fn)


def _notify():
    for fn in list(_LISTENERS):
        try:
            fn()
        except Exception:
            try:
                _LISTENERS.remove(fn)
            except ValueError:
                pass


def _glass_buttons(tk, st, P) -> bool:
    """Create (once per tint+mode) the image element for TButton and point the layout at it."""
    try:
        name = f"Glass.Button.bg.{P['mode']}.{P['tint']}"
        if name not in _ELEMENTS:
            imgs = {s: photo(tk, glass_button(44, 30, 8, s, P)) for s in ("normal", "active", "pressed", "disabled")}
            st.element_create(name, "image", imgs["normal"], ("disabled", imgs["disabled"]),
                              ("pressed", imgs["pressed"]), ("active", imgs["active"]), border=(10, 10, 10, 10),
                              sticky="nsew")
            _ELEMENTS.add(name)
        st.layout("TButton", [(name, {"sticky": "nsew", "children": [
            ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]})]})])
        st.configure("TButton", padding=(14, 5), anchor="center", foreground=P["text"])
        st.map("TButton", foreground=[("disabled", button_text_color("disabled", P))])
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------------------------------
# widgets
# --------------------------------------------------------------------------------------------------

def _paint(canvas, prims, bg, clear=True):
    from liquid_mirror_tk import paint_canvas
    paint_canvas(canvas, prims, bg=bg, clear=clear)


def banner_text_primitives(w, h, title, subtitle, version, right_line="Liquid Mirror Telescope Suite") -> list:
    out = icon_primitives(36, h / 2 + 1, 22)
    out.append(("text", 74, h * 0.37 + 1, title, "#06172f", "w", 17, True))
    out.append(("text", 73, h * 0.37, title, "#ffffff", "w", 17, True))
    out.append(("text", 74, h * 0.74, subtitle, "#eaf3ff", "w", 10))
    out.append(("text", w - 16, h * 0.37 + 1, f"Version {version}", "#06172f", "e", 10, True))
    out.append(("text", w - 17, h * 0.37, f"Version {version}", "#ffffff", "e", 10, True))
    out.append(("text", w - 15, h * 0.74 + 1, right_line, "#06172f", "e", 10))
    out.append(("text", w - 16, h * 0.74, right_line, "#f2f7ff", "e", 10))
    return out


class Banner:
    """Glass title banner (a tk.Canvas showing a generated image). Redraws itself when the mode changes."""

    def __init__(self, master, tk, title, subtitle, version, height=64, right_line="Liquid Mirror Telescope Suite"):
        self.tk, self.title, self.subtitle, self.version, self.h = tk, title, subtitle, version, height
        self.right_line = right_line
        self.photo = None
        self._w = 0
        self.canvas = tk.Canvas(master, height=height, highlightthickness=0, borderwidth=0, relief="flat",
                                background=PAL["accent_dark"])
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        register_listener(self._on_theme)

    def _on_theme(self):
        self.photo, self._w = None, 0
        self.canvas.configure(background=PAL["accent_dark"])
        self.redraw()

    def redraw(self):
        w = max(int(self.canvas.winfo_width()), 200)
        if self.photo is None or w != self._w:
            try:
                self.photo = photo(self.tk, glass_banner(w, self.h))
            except Exception:
                self.photo = None
            self._w = w
        c = self.canvas
        c.delete("all")
        if self.photo is not None:
            c.create_image(0, 0, image=self.photo, anchor="nw")
        _paint(c, banner_text_primitives(w, self.h, self.title, self.subtitle, self.version, self.right_line),
               PAL["accent_dark"], clear=False)


class StatusBar:
    """Flat glass status strip with three panels separated by thin lines."""

    def __init__(self, master, tk, ttk, widths=(0, 46, 22)):
        self.frame = ttk.Frame(master)
        self.vars = [tk.StringVar(value="") for _ in widths]
        for i, (var, wd) in enumerate(zip(self.vars, widths)):
            if i:
                ttk.Separator(self.frame, orient="vertical").pack(side="left", fill="y", pady=3)
            lab = ttk.Label(self.frame, textvariable=var, style="Glass.Status.TLabel", anchor="w",
                            width=wd if wd else 10)
            lab.pack(side="left", fill="x", expand=(wd == 0))

    def set(self, i: int, text: str):
        self.vars[i].set(text)


class Splash:
    """Borderless start-up splash: a generated glass background plus text."""

    W, H = 500, 290
    TITLE = "ß17-Astrosuite"
    SUBTITLE = "Liquid Mirror Telescope Suite"

    def __init__(self, root, tk, version="", title=None, subtitle=None):
        self.tk, self.version, self.msg, self.frac = tk, version, "Starting...", 0.0
        self.title, self.subtitle = title or self.TITLE, subtitle or self.SUBTITLE
        self.top = tk.Toplevel(root)
        _safe(self.top.overrideredirect, True)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        self.top.geometry(f"{self.W}x{self.H}+{max(0, (sw - self.W) // 2)}+{max(0, (sh - self.H) // 3)}")
        self.canvas = tk.Canvas(self.top, width=self.W, height=self.H, highlightthickness=0, borderwidth=0,
                                relief="flat", background=PAL["face"])
        self.canvas.pack(fill="both", expand=True)
        self.photo = None
        _safe(self.top.lift)
        self.draw()
        _safe(self.top.update)

    def draw(self):
        c = self.canvas
        c.delete("all")
        try:
            self.photo = photo(self.tk, glass_splash(self.W, self.H, self.frac))
            c.create_image(0, 0, image=self.photo, anchor="nw")
        except Exception:
            self.photo = None
            c.configure(background=PAL["face"])
        prims = icon_primitives(56, 50, 32)
        prims += [("text", 111, 41, self.title, "#06172f", "w", 21, True),
                  ("text", 110, 40, self.title, "#ffffff", "w", 21, True),
                  ("text", 111, 72, self.subtitle, "#eaf3ff", "w", 11),
                  ("text", 30, 128, "Burst stacking  -  Multi-point alignment  -  DeepRFT deconvolution", PAL["text"], "w", 10),
                  ("text", 30, 150, "Liquid mirror simulator: ghost and master images", PAL["text"], "w", 10),
                  ("text", 30, 184, f"Version {self.version}    x86_64 Linux    CPU inference" if self.version else "",
                   PAL["subtext"], "w", 9),
                  ("text", 30, self.H - 70, self.msg, PAL["text"], "w", 10)]
        _paint(c, prims, PAL["face"], clear=False)

    def step(self, msg: str, frac: float):
        self.msg, self.frac = msg, frac
        self.draw()
        _safe(self.top.update)

    def close(self):
        _safe(self.top.destroy)


def show_about(root, tk, ttk, app_name, version, extra_lines=()):
    """About dialog with the glass banner. Falls back to a plain message box on any error."""
    try:
        dlg = tk.Toplevel(root)
        dlg.title(f"About {app_name}")
        dlg.resizable(False, False)
        _safe(dlg.transient, root)
        dlg.configure(background=PAL["face"])
        ban = Banner(dlg, tk, app_name, "Stacking + restoration + liquid mirror simulator", version, height=70)
        ban.canvas.configure(width=480)
        ban.canvas.pack(fill="x")
        body = ttk.Frame(dlg, padding=16)
        body.pack(fill="both", expand=True)
        lines = [f"{app_name}  {version}",
                 "Multi-point stacking, ghost calibration, DeepRFT deconvolution",
                 "and a liquid mirror simulator.",
                 "",
                 f"Python {platform.python_version()}   Tk {tk.TkVersion}   {platform.machine()}",
                 f"Appearance: {PAL['mode']}  ({STATE['requested']})",
                 *extra_lines]
        for ln in lines:
            ttk.Label(body, text=ln).pack(anchor="w")
        ttk.Separator(dlg).pack(fill="x", padx=12)
        bar = ttk.Frame(dlg, padding=10)
        bar.pack(fill="x")
        ttk.Button(bar, text="OK", width=10, command=dlg.destroy).pack(side="right")
        _safe(dlg.grab_set)
        dlg.bind("<Escape>", lambda e: dlg.destroy())
        dlg.bind("<Return>", lambda e: dlg.destroy())
        return dlg
    except Exception:
        from tkinter import messagebox
        messagebox.showinfo(f"About {app_name}", f"{app_name} {version}")
        return None
