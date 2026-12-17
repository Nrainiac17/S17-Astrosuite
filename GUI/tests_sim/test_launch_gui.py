"""launch_gui() integration test against a PERMISSIVE fake tkinter (your own tabs use many widgets the strict fake
lacks). Checks the new chrome: splash, classic theme, banner, menu bar, status bar, fallbacks."""
import sys, os, importlib
import tempfile as _tf
os.environ["XDG_CONFIG_HOME"] = _tf.mkdtemp(prefix="b17cfg_"); os.environ["COSMOTHON_MODE"] = "light"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fake_tk")); sys.path.insert(0, os.path.dirname(HERE))
import tkinter as tk
from tkinter import ttk
def _perm(self, name):
    if name.startswith("__"): raise AttributeError(name)
    return lambda *a, **k: None
tk._W.__getattr__ = _perm
for nm in ("PhotoImage", "Entry", "Button", "Checkbutton", "Radiobutton", "LabelFrame", "Scale", "Spinbox", "Scrollbar", "Listbox", "PanedWindow"):
    if not hasattr(tk, nm): setattr(tk, nm, type(nm, (tk._W,), {}))
for nm in ("Entry", "Radiobutton", "PanedWindow", "Sizegrip"):
    if not hasattr(ttk, nm): setattr(ttk, nm, type(nm, (tk._W,), {}))
tk.END = "end"; tk.NORMAL = "normal"; tk.DISABLED = "disabled"
import app

FAILS = []
def ok(c, m):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: FAILS.append(m)

holder = {}
class RootSpy(tk.Tk):
    def __init__(self, *a, **k): super().__init__(*a, **k); holder["root"] = self; self.withdrawn = False; self.hist = []
    def withdraw(self): self.withdrawn = True; self.hist.append("withdraw")
    def deiconify(self): self.withdrawn = False; self.hist.append("deiconify")
tk.Tk = RootSpy
orig_nb = ttk.Notebook
class NB(orig_nb):
    def __init__(self, *a, **k): super().__init__(*a, **k); holder.setdefault("nb", self)
ttk.Notebook = NB

import retro_theme as _R0, glass_theme as _G0
def _spy(mod):
    Orig = mod.StatusBar
    class SBSpy(Orig):
        def __init__(self, *a, **k): super().__init__(*a, **k); holder["sb"] = self
    mod.StatusBar = SBSpy
_spy(_R0); _spy(_G0)

def run(**kw):
    _G0._ELEMENTS.clear(); holder.clear(); tk.Toplevel.created.clear(); ttk.Style.themes.clear(); ttk.Style.elements.clear(); ttk.Style.layouts.clear(); tk._after.clear()
    rc = app.launch_gui(**kw); return rc

# ---- glass (default) + splash ----
rc = run(start_tab=3)
root, nb = holder["root"], holder["nb"]
ok(rc == 0 and nb.tabs == ["1. Burst Stacker", "2. Ghost Calibrator", "3. DeepRFT Deconvolver", "4. Liquid Mirror Simulator"], "four tabs")
ok(root.hist == ["withdraw"] and len(tk.Toplevel.created) == 1 and not tk.Toplevel.created[0].destroyed, "splash shown while the main window is hidden")
tk.run_after()
ok(tk.Toplevel.created[0].destroyed and root.hist[-1] == "deiconify" and not root.withdrawn, "splash closes, main window appears")
import glass_theme as _G
ok(ttk.Style.themes[0] == "clam" and root.options["*Canvas.relief"] == "solid" and any(e[0].startswith("Glass.Button.bg") for e in ttk.Style.elements), "glass theme applied (default): glass button element created")
ok(sum(1 for x in tk.Toplevel.created if x.destroyed) == 1 and all(i[0] != "x" for i in []), "splash window destroyed")
ok("menu" in root.kw, "menu bar installed on the window")
ok(all("all:" + k in root.bindings for k in ("<Control-q>", "<Control-o>", "<Control-r>", "<F1>", "<Control-Key-1>", "<Control-Key-4>")), "keyboard shortcuts bound")
sb = holder["sb"]
ok(sb.vars[1].get().startswith("Output: ") and "CPU" in sb.vars[2].get(), f"status bar panels: {sb.vars[1].get()!r} | {sb.vars[2].get()!r}")
for i, word in ((1, "Ghost Calibrator"), (2, "DeepRFT"), (3, "Liquid Mirror Simulator"), (0, "Burst Stacker")):
    nb._cur = i; nb.bindings["<<NotebookTabChanged>>"](None)
    ok(word in sb.vars[0].get(), f"status bar follows tab {i + 1}: {sb.vars[0].get()[:48]}...")

# ---- light / dark mode through the real menu ----
_G.set_palette("blue", "light"); _G.STATE["requested"] = "auto"
rc = run(splash=False, mode="dark")
ok(_G.PAL["mode"] == "dark" and _G.STATE["requested"] == "dark", "launch_gui(mode='dark') starts in dark mode")
mb = holder["root"].kw["menu"]; view = mb.items[1][1]["menu"]
sub = [i for i in view.items if i[0] == "cascade"][0][1]["menu"]
sub.items[0][1]["command"]()
ok(_G.PAL["mode"] == "light" and "Appearance: light" in holder["sb"].vars[0].get(), f"View > Appearance > Light switches live ({holder['sb'].vars[0].get()})")
[i for i in view.items if i[1].get("label") == "Toggle light / dark"][0][1]["command"]()
ok(_G.PAL["mode"] == "dark" and _G.load_prefs().get("mode") == "dark", "Toggle -> dark, and the choice is saved")
holder["root"].bindings["all:<Control-m>"](None); ok(_G.PAL["mode"] == "light", "Ctrl+M toggles")
sub.items[2][1]["command"](); ok(_G.STATE["requested"] == "auto" and "(auto)" in holder["sb"].vars[0].get(), "Auto is remembered as 'auto'")
rc = run(splash=False, theme="retro")
ok(not any(i[1].get("label") == "Appearance" for i in holder["root"].kw["menu"].items[1][1]["menu"].items if i[0] == "cascade"), "retro theme has no Appearance menu")
_G.set_palette("blue", "light")
# ---- retro theme still available ----
rc = run(theme="retro", splash=False)
ok(rc == 0 and holder["root"].options["*Canvas.relief"] == "sunken" and "menu" in holder["root"].kw and not any(e[0].startswith("Glass.Button.bg") for e in ttk.Style.elements), "theme=retro: classic 3D look, no glass elements")
# ---- tint / opacity reach the glass theme ----
rc = run(splash=False, tint="teal", opacity=0.9)
ok(holder["root"].__dict__.get("attrs", {}).get("-alpha") == 0.9 and _G.PAL["accent"] == _G.TINTS["teal"]["accent"], "tint and opacity reach the glass theme")
_G.set_tint("blue")
rc = run(splash=False)
ok("-alpha" not in holder["root"].__dict__.get("attrs", {}), "default opacity leaves the window untouched")
# ---- --theme clam: the old look, no splash, no banner ----
rc = run(theme="clam")
ok(rc == 0 and not tk.Toplevel.created and ttk.Style.themes == ["clam"] and "menu" not in holder["root"].kw, "theme=clam: no splash / menu, plain clam")
# ---- retro without splash ----
rc = run(splash=False)
ok(rc == 0 and not tk.Toplevel.created and "menu" in holder["root"].kw and holder["root"].hist == [], "splash=False: straight to the window, classic chrome kept")
# ---- glass_theme missing -> falls back to retro; both missing -> clam ----
sys.modules["glass_theme"] = None
rc = run(splash=False)
ok(rc == 0 and len(holder["nb"].tabs) == 4 and holder["root"].options["*Canvas.relief"] == "sunken", "glass_theme missing: falls back to the retro look")
sys.modules["retro_theme"] = None
rc = run()
ok(rc == 0 and len(holder["nb"].tabs) == 4 and not tk.Toplevel.created and "menu" not in holder["root"].kw, "both theme modules missing: plain clam, all four tabs still build")
del sys.modules["glass_theme"]; del sys.modules["retro_theme"]
import glass_theme as _G2
import importlib; _G = importlib.reload(_G2)
# ---- chrome failure must not stop the app ----
R = _G
orig = R.install_menu; R.install_menu = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("menu boom"))
rc = run(splash=False)
ok(rc == 0 and len(holder["nb"].tabs) == 4, "a failing menu does not stop the app")
R.install_menu = orig
# ---- splash failure must not stop the app ----
orig_splash = R.Splash
class BadSplash:
    def __init__(self, *a, **k): raise RuntimeError("no splash")
R.Splash = BadSplash
rc = run()
ok(rc == 0 and holder["root"].hist == ["withdraw", "deiconify"], "a failing splash re-shows the window and continues")
R.Splash = orig_splash
# ---- CLI flags ----
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    try: app.build_parser().parse_args(["--help"])
    except SystemExit: pass
h = buf.getvalue()
ok("--theme {glass,retro,clam}" in h and "--no-splash" in h and "--tint" in h and "--opacity" in h, "CLI: --theme / --tint / --opacity / --no-splash documented")
a = app.build_parser().parse_args(["--sim", "--theme", "clam", "--no-splash", "--tint", "teal", "--opacity", "0.9"])
ok(a.theme == "clam" and a.no_splash and a.sim and a.tint == "teal" and a.opacity == 0.9, "CLI: flags parse")
pa = app.build_parser().parse_args([])
ok(pa.theme == "glass" and pa.tint == "blue" and pa.opacity == 1.0, "CLI: glass / blue / opaque are the defaults")

print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED:\n  " + "\n  ".join(FAILS))
sys.exit(1 if FAILS else 0)
