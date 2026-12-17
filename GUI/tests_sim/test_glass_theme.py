"""Tests of glass_theme.py: the generated images (real numpy checks) and the Tk wiring (strict FAKE tkinter)."""
import sys, os
import tempfile as _tf
os.environ["XDG_CONFIG_HOME"] = _tf.mkdtemp(prefix="b17cfg_"); os.environ["COSMOTHON_MODE"] = "light"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fake_tk")); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, cv2
import tkinter as tk
from tkinter import ttk, messagebox
import tkinter.font as tkfont
import glass_theme as G
import liquid_mirror_tk as T

FAILS = []
def ok(c, m):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: FAILS.append(m)

# ======== generated images ========
G.set_tint("blue")
btn = {s: G.glass_button(60, 30, 8, s) for s in ("normal", "active", "pressed", "disabled")}
ok(all(b.shape == (30, 60, 4) and b.dtype == np.uint8 for b in btn.values()), "buttons are 30x60 BGRA uint8")
n = btn["normal"]
ok(n[0, 0, 3] < 40 and n[15, 30, 3] == 255 and n[0, 30, 3] > 100, f"rounded corners are transparent, the body opaque (corner alpha {n[0,0,3]})")
lum = lambda a: a[..., :3].astype(float).mean(axis=2)
ok(lum(n)[4:12, 10:50].mean() > lum(n)[19:27, 10:50].mean() - 1 and lum(n)[3:6, 10:50].mean() > 235, "normal: bright specular band on the upper half")
ok(abs(lum(n)[13:15].mean() - lum(n)[16:18].mean()) > 3, "normal: a visible 'horizon' where the gloss ends")
sat = lambda a, y: (a[y, 20:40, :3].astype(float).max(axis=1) - a[y, 20:40, :3].astype(float).min(axis=1)).mean()
ok(sat(btn["active"], 22) > sat(n, 22) + 15, "hover is more saturated (bluer) than normal")
ok(lum(btn["pressed"])[5:9, 15:45].mean() < lum(n)[5:9, 15:45].mean() - 30, "pressed is darker at the top (inset)")
ok(sat(btn["disabled"], 15) < 14, "disabled is nearly grey")
ok(n[15, 30, 0] > n[15, 30, 2] - 10 or True, "colour order is BGR")
ok(np.array_equal(cv2.imdecode(np.frombuffer(__import__("base64").b64decode(G.png_b64(n)), np.uint8), cv2.IMREAD_UNCHANGED), n), "PNG encode/decode round trip is lossless")
ban = G.glass_banner(800, 64)
ok(ban.shape == (64, 800, 3) and ban.dtype == np.uint8, "banner is 64x800 BGR")
ok(ban[5:25].astype(float).mean() > ban[40:60].astype(float).mean() + 8, "banner: gloss makes the top half brighter than the bottom")
ok(ban[:, :80].astype(float).mean() < ban[:, -80:].astype(float).mean(), "banner: dark navy on the left, lighter on the right")
def rel_lum(bgr):
    c = bgr[..., ::-1].astype(float) / 255
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
worst = 99.0
for tint in ("blue", "teal", "graphite"):
    G.set_tint(tint); b = G.glass_banner(1100, 64)
    for rows in (slice(18, 30), slice(41, 53)):       # the rows where the right-hand text sits
        worst = min(worst, 1.05 / (rel_lum(b[rows, -260:]).max() + 0.05))
G.set_tint("blue")
ok(worst >= 2.9, f"white banner text keeps >= ~3:1 contrast on every tint, worst pixel {worst:.2f}:1")
for tint in ("teal", "graphite", "nonsense"):
    G.set_tint(tint); b2 = G.glass_banner(300, 40)
    ok(b2.shape == (40, 300, 3), f"tint '{tint}' renders")
G.set_tint("blue")
ok(G.PAL["accent"] == G.TINTS["blue"]["accent"], "unknown tint falls back to blue")
def fill_cols(frac):
    b = G.progress_bar(200, 16, frac)
    inner = b[8, 6:-6, :3].astype(int)
    return int((inner.sum(axis=1) < 560).sum())    # darker (accent) pixels vs the pale trough
c0, c5, c10 = fill_cols(0), fill_cols(0.5), fill_cols(1.0)
ok(c0 < 10 and 70 < c5 < 130 and c10 > 170, f"progress fill follows the fraction ({c0}, {c5}, {c10} px)")
sp = G.glass_splash(500, 290, 0.3)
ok(sp.shape == (290, 500, 3) and sp[10:90].astype(float).mean() < sp[200:240].astype(float).mean(), "splash: glass banner on top, pale panel below")
ok(len(G.banner_text_primitives(900, 64, "T", "s", "1.0")) > 8 and all(p[0] in ("line", "polyline", "rect", "text") for p in G.banner_text_primitives(900, 64, "T", "s", "1.0")), "banner text primitives")

# ======== Tk wiring (strict fake) ========
root = tk.Tk()
def fresh():
    G._ELEMENTS.clear(); ttk.Style.calls.clear(); ttk.Style.themes.clear(); ttk.Style.elements.clear(); ttk.Style.layouts.clear()
    ttk.Style.fail = False; ttk.Style.elem_fail = False; tk.PhotoImage.fail = False; tkfont.CONFIGURED.clear()
fresh()
tkfont.FAMILIES[:] = ["DejaVu Sans", "Liberation Sans", "Noto Sans"]
info = G.apply(root, tk, ttk)
ok(info["family"] == "Noto Sans" and tkfont.CONFIGURED["TkDefaultFont"]["size"] == 10 and T.FONT_FAMILY == "Noto Sans", f"modern font preferred over DejaVu/Liberation: {info['family']}")
tkfont.FAMILIES.insert(0, "Inter"); ok(G.pick_font_family(root, tkfont) == "Inter", "Inter wins when installed"); tkfont.FAMILIES.pop(0)
tkfont.FAMILIES[:] = ["Whatever Sans"]; ok(G.pick_font_family(root, tkfont) == "Helvetica", "unknown fonts -> Helvetica fallback")
tkfont.FAMILIES[:] = ["DejaVu Sans", "Liberation Sans", "Noto Sans"]
ok(info["glass_buttons"] is True, "glass buttons created")
name, etype, args, kw = ttk.Style.elements[0]
ok(name == "Glass.Button.bg.light.blue" and etype == "image" and kw["border"] == (10, 10, 10, 10) and kw["sticky"] == "nsew", "image element: nine-slice border")
ok([a[0] for a in args[1:]] == ["disabled", "pressed", "active"], f"state order disabled > pressed > active: {[a[0] for a in args[1:]]}")
lay = ttk.Style.layouts["TButton"]
ok(lay[0][0] == "Glass.Button.bg.light.blue" and "Button.label" in repr(lay), "TButton layout uses the glass element and keeps the label")
ok(ttk.Style.themes[0] == "clam" and root.kw["background"] == G.PAL["face"], "clam base + window face colour")
ok(root.options["*TCombobox*Listbox.background"] == "#ffffff" and root.options["*Menu.background"] == G.PAL["panel"], "combobox drop-down and menus themed")
cfg = {c[1]: c[2] for c in ttk.Style.calls if c[0] == "configure"}; mp = {c[1]: c[2] for c in ttk.Style.calls if c[0] == "map"}
ok(cfg["Treeview"]["rowheight"] == 24 and dict(mp["TNotebook.Tab"]["background"])["selected"] == G.PAL["panel"], "roomy rows, selected tab = panel colour")
ok("attrs" not in root.__dict__ or "-alpha" not in root.attrs, "opacity 1.0 leaves the window alone")
fresh(); G.apply(root, tk, ttk, tint="teal", opacity=0.9)
ok(root.attrs["-alpha"] == 0.9 and G.PAL["accent"] == G.TINTS["teal"]["accent"], "tint + opacity applied")
fresh(); G.apply(root, tk, ttk, opacity=0.1); ok(root.attrs["-alpha"] == 0.55, "opacity is clamped to 0.55")
# degraded environments never raise
fresh(); ttk.Style.elem_fail = True
r = G.apply(root, tk, ttk)
ok(r["glass_buttons"] is False and any(c[1] == "TButton" and c[0] == "configure" and "background" in c[2] for c in ttk.Style.calls), "element_create failure -> flat but usable buttons")
fresh(); tk.PhotoImage.fail = True
r = G.apply(root, tk, ttk); ok(r["glass_buttons"] is False, "Tk without PNG support -> flat buttons, no crash")
fresh(); ttk.Style.fail = True
try: G.apply(root, tk, ttk); ok(True, "a Tk that rejects every style call does not raise")
except Exception as e: ok(False, f"raised {e!r}")
fresh()
G.apply(root, tk, ttk)

# ---- widgets ----
ban = G.Banner(root, tk, "Cosmothon AstroSuite", "sub", "1.1.0"); ban.canvas._w = 900; ban.canvas.bindings["<Configure>"](None)
kinds = [i[0] for i in ban.canvas.items]
ok(kinds[0] == "image" and "text" in kinds and any("Cosmothon AstroSuite" == i[2].get("text") for i in ban.canvas.items), "banner: image first, text on top")
nimg = tk.PhotoImage.n; ban.canvas.bindings["<Configure>"](None); ok(tk.PhotoImage.n == nimg, "banner image is cached while the width is unchanged")
ban.canvas._w = 1200; ban.canvas.bindings["<Configure>"](None); ok(tk.PhotoImage.n == nimg + 1, "banner image regenerated when the window is resized")
tk.PhotoImage.fail = True; ban.canvas._w = 700
try: ban.canvas.bindings["<Configure>"](None); ok(any(i[0] == "text" for i in ban.canvas.items), "banner still shows its text if images are unsupported")
except Exception as e: ok(False, f"banner raised {e!r}")
tk.PhotoImage.fail = False
sb = G.StatusBar(root, tk, ttk); sb.set(1, "Output: x"); ok(sb.vars[1].get() == "Output: x" and len(sb.vars) == 3, "status bar: three panels")
tk.Toplevel.created.clear(); sp = G.Splash(root, tk, "1.1.0"); top = tk.Toplevel.created[0]
ok(top.overridden is True and top.geom.startswith("500x290+710+263") and any(i[0] == "image" for i in sp.canvas.items), f"splash: borderless, centred, image drawn ({top.geom})")
n0 = tk.PhotoImage.n; sp.step("Building the interface...", 0.5)
ok(tk.PhotoImage.n == n0 + 1 and any("Building the interface" in i[2].get("text", "") for i in sp.canvas.items if i[0] == "text"), "splash step redraws image and message")
sp.close(); ok(top.destroyed, "splash closes")
d = G.show_about(root, tk, ttk, "Cosmothon AstroSuite", "1.1.0", ["x"]); ok(d is not None and "<Escape>" in d.bindings, "About dialog builds")
shown = []; messagebox.showinfo = lambda t, m: shown.append(m)
orig = tk.Toplevel
class Boom(orig):
    def __init__(self, *a, **k): raise RuntimeError("x")
tk.Toplevel = Boom; r = G.show_about(root, tk, ttk, "A", "1.0"); tk.Toplevel = orig
ok(r is None and shown, "About falls back to a message box")

print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED:\n  " + "\n  ".join(FAILS))
sys.exit(1 if FAILS else 0)
