"""
retro_theme.py - a late-90s / early-2000s desktop look for the ß17-Astrosuite (Tkinter only, no dependencies).

  apply(root, tk, ttk)            classic grey 3D palette, beveled controls, Tahoma/Verdana-style fonts
  Banner                          navy gradient title banner with a small dish logo
  install_menu(root, tk, cmds)    File / View / Help menu bar with accelerators
  StatusBar                       three sunken status panels
  Splash                          start-up splash with a segmented (block) progress bar
  show_about(root, tk, ttk, ...)  boxed About dialog

Everything is cosmetic and wrapped so that a styling problem can never stop the application from starting.
The banner and the splash are described as drawing primitives (see liquid_mirror_tk.py), so they can also be
rendered with OpenCV for testing.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys

NAME = "retro"

PALETTE = {
    "face": "#d4d0c8",        # classic 3D face
    "face_dark": "#bdb9b1",   # inactive tab
    "light": "#ffffff",       # bevel highlight
    "shadow": "#808080",      # bevel shadow
    "dark": "#404040",        # bevel dark edge
    "title_a": "#0a246a",     # banner gradient: navy ...
    "title_b": "#a6caf0",     # ... to light blue
    "select": "#0a246a",
    "select_fg": "#ffffff",
    "field": "#ffffff",
    "text": "#000000",
    "disabled": "#808080",
}

FONT_CHOICES = ("Tahoma", "MS Sans Serif", "Verdana", "Arial", "Liberation Sans", "Arimo", "DejaVu Sans",
                "Noto Sans", "Helvetica")
FONT_FAMILY = "Helvetica"


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------

def _safe(fn, *a, **k):
    """Call fn and swallow any error: styling must never break the application."""
    try:
        return fn(*a, **k)
    except Exception:
        return None


def hex_rgb(h):
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def lerp_color(a: str, b: str, t: float) -> str:
    ca, cb = hex_rgb(a), hex_rgb(b)
    t = max(0.0, min(1.0, t))
    return "#%02x%02x%02x" % tuple(int(round(ca[i] + (cb[i] - ca[i]) * t)) for i in range(3))


def pick_font_family(root, tkfont) -> str:
    try:
        have = {f.lower(): f for f in tkfont.families(root)}
    except Exception:
        return FONT_CHOICES[-1]
    for name in FONT_CHOICES:
        if name.lower() in have:
            return have[name.lower()]
    return FONT_CHOICES[-1]


# --------------------------------------------------------------------------------------------------
# theme
# --------------------------------------------------------------------------------------------------

def apply(root, tk, ttk) -> dict:
    """Apply the classic look. Returns {'family': ...}. Safe: never raises."""
    global FONT_FAMILY
    P = PALETTE
    try:
        import tkinter.font as tkfont
    except Exception:  # pragma: no cover
        tkfont = None
    if tkfont is not None:
        FONT_FAMILY = pick_font_family(root, tkfont)
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkCaptionFont",
                     "TkSmallCaptionFont", "TkTooltipFont", "TkIconFont"):
            _safe(lambda n=name: tkfont.nametofont(n).configure(family=FONT_FAMILY, size=9))
        _safe(lambda: tkfont.nametofont("TkFixedFont").configure(size=9))
    try:  # let the canvas painter use the same family
        import liquid_mirror_tk
        liquid_mirror_tk.FONT_FAMILY = FONT_FAMILY
    except Exception:
        pass

    _safe(root.configure, background=P["face"])
    # Canvas / Text widgets created from now on get a sunken 3D border
    for pat, val in (("*Canvas.borderWidth", 2), ("*Canvas.relief", "sunken"), ("*Canvas.highlightThickness", 0),
                     ("*Text.borderWidth", 2), ("*Text.relief", "sunken"), ("*Menu.activeBackground", P["select"]),
                     ("*Menu.activeForeground", P["select_fg"]), ("*Menu.background", P["face"]),
                     ("*Menu.relief", "raised")):
        _safe(root.option_add, pat, val)

    st = ttk.Style(root)
    _safe(st.theme_use, "clam")
    face, light, shadow, dark = P["face"], P["light"], P["shadow"], P["dark"]
    specs = [
        (".", dict(background=face, foreground=P["text"], bordercolor=shadow, darkcolor=shadow, lightcolor=light,
                   troughcolor="#e8e6e0", focuscolor=face, selectbackground=P["select"],
                   selectforeground=P["select_fg"], fieldbackground=P["field"], insertcolor=P["text"])),
        ("TButton", dict(relief="raised", borderwidth=2, padding=(12, 3), anchor="center", bordercolor=dark,
                         lightcolor=light, darkcolor=shadow)),
        ("TCheckbutton", dict(background=face, indicatorbackground=P["field"])),
        ("TRadiobutton", dict(background=face, indicatorbackground=P["field"])),
        ("TLabel", dict(background=face)),
        ("TFrame", dict(background=face)),
        ("TLabelframe", dict(background=face, relief="groove", borderwidth=2, bordercolor=shadow)),
        ("TLabelframe.Label", dict(background=face, foreground=P["select"])),
        ("TNotebook", dict(background=face, borderwidth=2, bordercolor=shadow, lightcolor=light, darkcolor=shadow,
                           tabmargins=(2, 4, 2, 0))),
        ("TNotebook.Tab", dict(padding=(12, 3), background=P["face_dark"], bordercolor=shadow, lightcolor=light,
                               darkcolor=shadow, borderwidth=2)),
        ("TEntry", dict(fieldbackground=P["field"], bordercolor=shadow, lightcolor=shadow, darkcolor=dark,
                        borderwidth=2, padding=2)),
        ("TSpinbox", dict(fieldbackground=P["field"], bordercolor=shadow, lightcolor=shadow, darkcolor=dark,
                          arrowcolor=P["text"], borderwidth=2, padding=2)),
        ("TCombobox", dict(fieldbackground=P["field"], bordercolor=shadow, lightcolor=shadow, darkcolor=dark,
                           arrowcolor=P["text"], borderwidth=2, padding=2)),
        ("TScrollbar", dict(background=face, troughcolor="#e8e6e0", bordercolor=shadow, arrowcolor=P["text"],
                            lightcolor=light, darkcolor=shadow, relief="raised")),
        ("TScale", dict(background=face, troughcolor="#e8e6e0", bordercolor=shadow, lightcolor=light,
                        darkcolor=shadow)),
        ("Treeview", dict(background=P["field"], fieldbackground=P["field"], foreground=P["text"], rowheight=20,
                          borderwidth=2, relief="sunken", bordercolor=shadow)),
        ("Treeview.Heading", dict(background=face, relief="raised", borderwidth=2, bordercolor=shadow,
                                  lightcolor=light, darkcolor=shadow, padding=(4, 2))),
        ("Horizontal.TProgressbar", dict(background=P["select"], troughcolor=P["field"], bordercolor=shadow,
                                         lightcolor=P["select"], darkcolor=P["select"])),
        ("TSeparator", dict(background=shadow)),
    ]
    for name, opts in specs:
        _safe(st.configure, name, **opts)
    maps = [
        ("TButton", dict(relief=[("pressed", "sunken"), ("!pressed", "raised")],
                         background=[("disabled", face), ("active", "#e4e0d8")],
                         foreground=[("disabled", P["disabled"])])),
        ("TNotebook.Tab", dict(background=[("selected", face), ("!selected", P["face_dark"])],
                               expand=[("selected", (1, 1, 1, 0))])),
        ("Treeview", dict(background=[("selected", P["select"])], foreground=[("selected", P["select_fg"])])),
        ("TEntry", dict(fieldbackground=[("disabled", face)])),
        ("TSpinbox", dict(fieldbackground=[("disabled", face)])),
        ("TCombobox", dict(fieldbackground=[("disabled", face), ("readonly", P["field"])])),
    ]
    for name, opts in maps:
        _safe(st.map, name, **opts)
    return {"family": FONT_FAMILY}


# --------------------------------------------------------------------------------------------------
# drawing primitives (same vocabulary as liquid_mirror_tk: line / polyline / poly / rect / text[, bold])
# --------------------------------------------------------------------------------------------------

def icon_primitives(cx: float, cy: float, s: float) -> list:
    """A tiny logo: parallel light, a parabolic dish, the converging reflection and a magenta focus."""
    out = []

    def bowl(x):
        return cy + 0.6 * s - 0.7 * s * (x / s) ** 2

    focus = (cx, cy - 0.30 * s)
    for fx in (-0.72, -0.36, 0.36, 0.72):
        x = fx * s
        hit = (cx + x, bowl(x))
        out.append(("line", cx + x, cy - 0.95 * s, hit[0], hit[1], "#ffffff", 1, False))
        k = 1.35
        out.append(("line", hit[0], hit[1], hit[0] + (focus[0] - hit[0]) * k, hit[1] + (focus[1] - hit[1]) * k,
                    "#ffd24a", 1, False))
    pts = [(cx + x, bowl(x)) for x in [(-1 + i / 12) * s for i in range(25)]]
    out.append(("polyline", pts, "#f4f4f4", 2))
    out.append(("rect", focus[0] - 2.5, focus[1] - 2.5, focus[0] + 2.5, focus[1] + 2.5, "#ff40ff", "#ff40ff", 1))
    return out


def gradient_primitives(x0, y0, x1, y1, a, b, step=3) -> list:
    out = []
    w = max(1.0, x1 - x0)
    x = x0
    while x < x1:
        col = lerp_color(a, b, (x - x0) / w)
        out.append(("rect", x, y0, min(x + step, x1), y1, col, col, 1))
        x += step
    return out


def banner_primitives(w, h, title, subtitle, version, right_line="Liquid Mirror Telescope Suite") -> list:
    P = PALETTE
    out = gradient_primitives(0, 0, w, h, P["title_a"], P["title_b"])
    out += icon_primitives(34, h / 2, 21)
    out.append(("text", 71, h * 0.36 + 1, title, "#00001a", "w", 17, True))
    out.append(("text", 70, h * 0.36, title, "#ffffff", "w", 17, True))
    out.append(("text", 71, h * 0.74, subtitle, "#e6efff", "w", 9))
    out.append(("text", w - 14, h * 0.36, f"Version {version}", "#ffffff", "e", 10, True))
    out.append(("text", w - 14, h * 0.74, right_line, "#e6efff", "e", 9))
    out.append(("line", 0, h - 1, w, h - 1, P["dark"], 1, False))
    out.append(("line", 0, h - 2, w, h - 2, P["light"], 1, False))
    return out


def bevel_primitives(x0, y0, x1, y1, raised=True) -> list:
    P = PALETTE
    tl, br = (P["light"], P["dark"]) if raised else (P["dark"], P["light"])
    return [("line", x0, y0, x1, y0, tl, 1, False), ("line", x0, y0, x0, y1, tl, 1, False),
            ("line", x0, y1, x1, y1, br, 1, False), ("line", x1, y0, x1, y1, br, 1, False)]


def splash_primitives(w, h, message, frac, version="", title="ß17-Astrosuite", subtitle="Liquid Mirror Telescope Suite") -> list:
    P = PALETTE
    out = [("rect", 0, 0, w, h, P["face"], P["face"], 1)]
    out += gradient_primitives(3, 3, w - 3, 92, P["title_a"], P["title_b"])
    out += icon_primitives(60, 50, 33)
    out.append(("text", 121, 36, title, "#00001a", "w", 21, True))
    out.append(("text", 120, 35, title, "#ffffff", "w", 21, True))
    out.append(("text", 120, 66, subtitle, "#e6efff", "w", 10))
    out.append(("text", 24, 120, "Burst stacking  -  Ghost calibration  -  DeepRFT deconvolution", P["text"], "w", 9))
    out.append(("text", 24, 140, "Liquid mirror simulator: ghost and master images", P["text"], "w", 9))
    out.append(("text", 24, 172, f"Version {version}    x86_64 Linux    CPU inference" if version else "", P["shadow"],
                "w", 9))
    out.append(("text", 24, h - 74, message, P["text"], "w", 9))
    bx0, by0, bx1, by1 = 24, h - 56, w - 24, h - 32
    out.append(("rect", bx0, by0, bx1, by1, P["field"], P["field"], 1))
    out += bevel_primitives(bx0, by0, bx1, by1, raised=False)
    pitch, bw = 14, 11
    n = int(max(0.0, min(1.0, frac)) * ((bx1 - bx0 - 6) / pitch))
    for i in range(n):
        x = bx0 + 4 + i * pitch
        out.append(("rect", x, by0 + 4, x + bw, by1 - 4, P["select"], P["select"], 1))
    out += bevel_primitives(0, 0, w - 1, h - 1, raised=True)
    out += bevel_primitives(1, 1, w - 2, h - 2, raised=True)
    return out


# --------------------------------------------------------------------------------------------------
# widgets
# --------------------------------------------------------------------------------------------------

def _paint(canvas, prims, bg):
    from liquid_mirror_tk import paint_canvas
    paint_canvas(canvas, prims, bg=bg)


class Banner:
    """Gradient title banner (a tk.Canvas). Use Banner(...).canvas.pack(...)."""

    def __init__(self, master, tk, title, subtitle, version, height=58):
        self.title, self.subtitle, self.version, self.h = title, subtitle, version, height
        self.canvas = tk.Canvas(master, height=height, highlightthickness=0, borderwidth=0, relief="flat",
                                background=PALETTE["title_a"])
        self.canvas.bind("<Configure>", lambda e: self.redraw())

    def redraw(self):
        w = max(int(self.canvas.winfo_width()), 200)
        _paint(self.canvas, banner_primitives(w, self.h, self.title, self.subtitle, self.version),
               PALETTE["title_a"])


class StatusBar:
    """Three sunken panels at the bottom of the window."""

    def __init__(self, master, tk, ttk, widths=(0, 46, 22)):
        self.frame = ttk.Frame(master)
        self.vars = [tk.StringVar(value="") for _ in widths]
        for i, (var, wd) in enumerate(zip(self.vars, widths)):
            lab = ttk.Label(self.frame, textvariable=var, relief="sunken", anchor="w", padding=(6, 1),
                            width=wd if wd else 10)
            lab.pack(side="left", fill="x", expand=(wd == 0), padx=(0 if i == 0 else 2, 0))

    def set(self, i: int, text: str):
        self.vars[i].set(text)


class Splash:
    """Borderless start-up splash window drawn on one canvas."""

    W, H = 480, 280

    def __init__(self, root, tk, version="", title="ß17-Astrosuite", subtitle="Liquid Mirror Telescope Suite"):
        self.version, self.msg, self.frac = version, "Starting...", 0.0
        self.title, self.subtitle = title, subtitle
        self.top = tk.Toplevel(root)
        _safe(self.top.overrideredirect, True)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        self.top.geometry(f"{self.W}x{self.H}+{max(0, (sw - self.W) // 2)}+{max(0, (sh - self.H) // 3)}")
        self.canvas = tk.Canvas(self.top, width=self.W, height=self.H, highlightthickness=0, borderwidth=0,
                                relief="flat", background=PALETTE["face"])
        self.canvas.pack(fill="both", expand=True)
        _safe(self.top.lift)
        self.draw()
        _safe(self.top.update)

    def draw(self):
        _paint(self.canvas, splash_primitives(self.W, self.H, self.msg, self.frac, self.version, self.title, self.subtitle), PALETTE["face"])

    def step(self, msg: str, frac: float):
        self.msg, self.frac = msg, frac
        self.draw()
        _safe(self.top.update)

    def close(self):
        _safe(self.top.destroy)


# --------------------------------------------------------------------------------------------------
# menu, dialogs, helpers
# --------------------------------------------------------------------------------------------------

def open_folder(path: str) -> bool:
    """Open a folder in the desktop file manager (xdg-open / open / startfile). True if launched."""
    try:
        if not os.path.isdir(path):
            os.makedirs(path, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


def install_menu(root, tk, cmds: dict, tab_names, appearance=None) -> object:
    """File / View / Help menu bar. cmds: choose_out, open_results, quit, goto(i), quickstart, about.
    appearance (optional): dict(get=() -> "light|dark|auto", set=(mode), toggle=()) adds View > Appearance."""
    mb = tk.Menu(root, tearoff=0)
    f = tk.Menu(mb, tearoff=0)
    f.add_command(label="Choose output folder...", command=cmds["choose_out"], accelerator="Ctrl+O", underline=0)
    f.add_command(label="Open results folder", command=cmds["open_results"], accelerator="Ctrl+R", underline=0)
    f.add_separator()
    f.add_command(label="Exit", command=cmds["quit"], accelerator="Ctrl+Q", underline=1)
    mb.add_cascade(label="File", menu=f, underline=0)
    v = tk.Menu(mb, tearoff=0)
    for i, name in enumerate(tab_names):
        v.add_command(label=name, command=(lambda k=i: cmds["goto"](k)), accelerator=f"Ctrl+{i + 1}")
    if appearance:
        v.add_separator()
        sub = tk.Menu(v, tearoff=0)
        var = tk.StringVar(value=appearance["get"]())
        for label, value in (("Light", "light"), ("Dark", "dark"), ("Auto (follow the system)", "auto")):
            sub.add_radiobutton(label=label, variable=var, value=value, command=(lambda m=value: appearance["set"](m)))
        v.add_cascade(label="Appearance", menu=sub, underline=0)
        v.add_command(label="Toggle light / dark", command=appearance["toggle"], accelerator="Ctrl+M")
        mb._appearance_var = var
    mb.add_cascade(label="View", menu=v, underline=0)
    h = tk.Menu(mb, tearoff=0)
    h.add_command(label="Quick start", command=cmds["quickstart"], accelerator="F1", underline=0)
    h.add_separator()
    h.add_command(label="About ß17-Astrosuite...", command=cmds["about"], underline=0)
    mb.add_cascade(label="Help", menu=h, underline=0)
    root.config(menu=mb)
    for seq, fn in (("<Control-q>", cmds["quit"]), ("<Control-o>", cmds["choose_out"]),
                    ("<Control-r>", cmds["open_results"]), ("<F1>", cmds["quickstart"])):
        root.bind_all(seq, lambda e, fn=fn: fn())
    for i in range(len(tab_names)):
        root.bind_all(f"<Control-Key-{i + 1}>", lambda e, k=i: cmds["goto"](k))
    if appearance:
        root.bind_all("<Control-m>", lambda e: appearance["toggle"]())
    return mb


QUICKSTART = (
    "1. Burst Stacker - open a recording (SER, AVI, folder of images; mono, RGB or raw Bayer) and stack it.\n"
    "    Engine: Classic (star target), Global alignment, or Multi-point (MAP) for planets, Moon and Sun.\n"
    "2. Ghost Calibrator - click the star and its ghost to measure the ghost offset and ratio.\n"
    "3. DeepRFT Deconvolver - restore the stacked image tile by tile.\n"
    "4. Liquid Mirror Simulator - choose the liquid (silicone oils, water, glycerin, cooking oil), the RPM and the\n"
    "    vinyl sheet, and see the ghost and master images, their foci, image quality and design tables.\n\n"
    "Results go to the output folder at the top (File > Open results folder).\n"
    "Shortcuts: Ctrl+1..4 tabs, Ctrl+M light/dark, Ctrl+O output folder, Ctrl+R open results, Ctrl+Q exit."
)


def show_about(root, tk, ttk, app_name, version, extra_lines=()):
    """Boxed About dialog with the gradient banner. Falls back to a plain message box on any error."""
    try:
        dlg = tk.Toplevel(root)
        dlg.title(f"About {app_name}")
        dlg.resizable(False, False)
        _safe(dlg.transient, root)
        dlg.configure(background=PALETTE["face"])
        ban = Banner(dlg, tk, app_name, "Pipeline + Liquid Mirror Simulator", version, height=64)
        ban.canvas.configure(width=460)
        ban.canvas.pack(fill="x")
        body = ttk.Frame(dlg, padding=14)
        body.pack(fill="both", expand=True)
        lines = [f"{app_name}  {version}",
                 "Burst stacking, ghost calibration, DeepRFT deconvolution",
                 "and a liquid mirror simulator.",
                 "",
                 f"Python {platform.python_version()}   Tk {tk.TkVersion}   {platform.machine()}",
                 *extra_lines]
        for ln in lines:
            ttk.Label(body, text=ln).pack(anchor="w")
        ttk.Separator(dlg).pack(fill="x", padx=10)
        bar = ttk.Frame(dlg, padding=8)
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
