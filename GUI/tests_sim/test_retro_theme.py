"""Tests of retro_theme.py against the strict FAKE tkinter (logic only; nothing is drawn)."""
import sys, os, tempfile
import tempfile as _tf
os.environ["XDG_CONFIG_HOME"] = _tf.mkdtemp(prefix="b17cfg_"); os.environ["COSMOTHON_MODE"] = "light"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fake_tk")); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, cv2
import tkinter as tk
from tkinter import ttk, messagebox
import tkinter.font as tkfont
import retro_theme as R
import liquid_mirror_tk as T

FAILS = []
def ok(c, m):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: FAILS.append(m)

# ---- fonts / theme ----
root = tk.Tk()
ttk.Style.calls.clear(); ttk.Style.themes.clear()
info = R.apply(root, tk, ttk)
ok(info["family"] == "Liberation Sans" and R.FONT_FAMILY == "Liberation Sans" and T.FONT_FAMILY == "Liberation Sans", f"font choice by preference list: {info['family']}")
ok(tkfont.CONFIGURED.get("TkDefaultFont", {}).get("family") == "Liberation Sans" and tkfont.CONFIGURED["TkMenuFont"]["size"] == 9, "named Tk fonts set (family, 9 pt)")
tkfont.FAMILIES.insert(0, "Tahoma"); ok(R.pick_font_family(root, tkfont) == "Tahoma", "Tahoma wins when installed"); tkfont.FAMILIES.pop(0)
ok(ttk.Style.themes[0] == "clam", "base theme is clam")
cfg = {c[1]: c[2] for c in ttk.Style.calls if c[0] == "configure"}
mp = {c[1]: c[2] for c in ttk.Style.calls if c[0] == "map"}
ok(cfg["."]["background"] == "#d4d0c8" and cfg["TButton"]["relief"] == "raised" and cfg["Treeview.Heading"]["relief"] == "raised", "classic grey face + raised buttons / headings")
ok(dict(mp["TButton"]["relief"])["pressed"] == "sunken" and dict(mp["Treeview"]["background"])["selected"] == "#0a246a", "pressed = sunken, selection = navy")
ok(root.options["*Canvas.relief"] == "sunken" and root.kw["background"] == "#d4d0c8", "root + canvas defaults (sunken 3D border)")
ttk.Style.fail = True; ttk.Style.calls.clear()
try: R.apply(root, tk, ttk); ok(True, "apply() survives a Tk that rejects every style option (never raises)")
except Exception as e: ok(False, f"apply raised {e!r}")
ttk.Style.fail = False

# ---- primitives ----
g = R.gradient_primitives(0, 0, 300, 20, "#000000", "#ffffff")
ok(g[0][5] == "#000000" and g[-1][5] != "#000000" and len(g) == 100, "gradient runs from the first to the second colour")
ok(R.lerp_color("#000000", "#ffffff", 0.5) == "#808080" and R.lerp_color("#000000", "#ffffff", 9) == "#ffffff", "lerp_color clamps")
def blocks(frac): return sum(1 for p in R.splash_primitives(480, 280, "x", frac, "1.0") if p[0] == "rect" and p[5] == R.PALETTE["select"] and p[6] == R.PALETTE["select"] and p[2] > 200 and p[4] - p[2] < 20)
b0, b5, b1 = blocks(0), blocks(0.5), blocks(1.0)
ok(b0 == 0 and 0 < b5 < b1 and b1 >= 28, f"splash progress blocks grow with the fraction ({b0}, {b5}, {b1})")
img = T.render_cv2(R.banner_primitives(900, 58, "Cosmothon AstroSuite", "sub", "1.1.0"), 900, 58, bg=R.PALETTE["title_a"])
ok(img.shape == (58, 900, 3) and img[30, 5].tolist() != img[30, 890].tolist(), "banner rasterises with a horizontal gradient")
ok(all(isinstance(c, (int, float, str, list, bool)) or c is None for p in R.banner_primitives(900, 58, "a", "b", "1") for c in p), "primitive fields are plain Python types")

# ---- widgets ----
ban = R.Banner(root, tk, "Cosmothon AstroSuite", "subtitle", "1.1.0"); ban.canvas._w = 900; ban.canvas.bindings["<Configure>"](None)
txt = [i[2]["text"] for i in ban.canvas.items if i[0] == "text"]
ok("Cosmothon AstroSuite" in txt and "Version 1.1.0" in txt and ban.canvas.count("rectangle") > 100, "banner paints title, version and gradient")
sb = R.StatusBar(root, tk, ttk); sb.set(0, "Ready."); sb.set(2, "CPU")
ok(sb.vars[0].get() == "Ready." and len(sb.vars) == 3, "status bar has three panels")
tk.Toplevel.created.clear()
sp = R.Splash(root, tk, "1.1.0")
top = tk.Toplevel.created[0]
ok(top.overridden is True and top.geom.startswith("480x280+720+266"), f"splash: borderless, centred ({top.geom})")
sp.step("Building the interface...", 0.5)
ok(any("Building the interface" in i[2].get("text", "") for i in sp.canvas.items if i[0] == "text"), "splash message updates")
sp.close(); ok(top.destroyed, "splash closes")

# ---- menu ----
calls = []
cmds = {k: (lambda k=k: calls.append(k)) for k in ("choose_out", "open_results", "quit", "quickstart", "about")}
cmds["goto"] = lambda i: calls.append(("goto", i))
mb = R.install_menu(root, tk, cmds, ["1. A", "2. B", "3. C", "4. D"])
labels = [i[1]["label"] for i in mb.items]
ok(labels == ["File", "View", "Help"], f"menu bar: {labels}")
file_m, view_m, help_m = [i[1]["menu"] for i in mb.items]
ok([i[1].get("label") for i in file_m.items if i[0] == "command"] == ["Choose output folder...", "Open results folder", "Exit"], "File menu")
ok([i[1].get("accelerator") for i in view_m.items] == ["Ctrl+1", "Ctrl+2", "Ctrl+3", "Ctrl+4"], "View menu accelerators")
view_m.items[3][1]["command"](); help_m.items[0][1]["command"](); file_m.items[-1][1]["command"]()
ok(calls == [("goto", 3), "quickstart", "quit"], "menu commands call back")
calls.clear()
for seq in ("<Control-q>", "<Control-o>", "<Control-r>", "<F1>", "<Control-Key-2>"):
    root.bindings["all:" + seq](None)
ok(calls == ["quit", "choose_out", "open_results", "quickstart", ("goto", 1)], "keyboard shortcuts")

# ---- about / folder ----
tk.Toplevel.created.clear(); d = R.show_about(root, tk, ttk, "Cosmothon AstroSuite", "1.1.0", ["extra line"])
ok(d is not None and tk.Toplevel.created and "<Escape>" in d.bindings, "About dialog builds (Esc closes)")
shown = []; messagebox.showinfo = lambda t, m: shown.append((t, m))
orig_top = tk.Toplevel
class Boom(orig_top):
    def __init__(self, *a, **k): raise RuntimeError("no toplevel")
tk.Toplevel = Boom
r = R.show_about(root, tk, ttk, "Cosmothon AstroSuite", "1.1.0")
tk.Toplevel = orig_top
ok(r is None and shown and "1.1.0" in shown[0][1], "About falls back to a message box on error")
import subprocess
launched = []
orig_popen = subprocess.Popen
subprocess.Popen = lambda cmd, **k: launched.append(cmd)
with tempfile.TemporaryDirectory() as td:
    ok(R.open_folder(td) and launched and launched[0][0] in ("xdg-open", "open"), f"open_folder launches the file manager {launched[0] if launched else ''}")
    ok(R.open_folder(os.path.join(td, "new", "sub")) and os.path.isdir(os.path.join(td, "new", "sub")), "open_folder creates a missing folder")
def boom(*a, **k): raise OSError("no xdg-open")
subprocess.Popen = boom; ok(R.open_folder(tempfile.gettempdir()) is False, "open_folder reports failure instead of raising")
subprocess.Popen = orig_popen
ok("Burst Stacker" in R.QUICKSTART and "Ctrl+Q" in R.QUICKSTART, "quick-start text")

print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED:\n  " + "\n  ".join(FAILS))
sys.exit(1 if FAILS else 0)
