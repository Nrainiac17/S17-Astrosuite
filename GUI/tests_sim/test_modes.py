"""Light / dark mode: palettes, images, live switching, preferences, system detection, menu."""
import sys, os, json, tempfile
CFG = tempfile.mkdtemp(prefix="b17cfg_"); os.environ["XDG_CONFIG_HOME"] = CFG; os.environ.pop("COSMOTHON_MODE", None)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fake_tk")); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import tkinter as tk
from tkinter import ttk
import glass_theme as G, retro_theme as R, liquid_mirror_tk as T

FAILS = []
def ok(c, m):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: FAILS.append(m)
hexrgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)])
def rl(rgb):
    c = np.asarray(rgb, float) / 255; lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2])
def cr(a, b):
    la, lb = rl(hexrgb(a)), rl(hexrgb(b)); return (max(la, lb) + .05) / (min(la, lb) + .05)

# ---------- palettes ----------
for mode in G.MODES:
    for tint in G.TINTS:
        p = G.make_palette(tint, mode); tag = f"{mode}/{tint}"
        ok(cr(p["text"], p["face"]) >= 7 and cr(p["text"], p["field"]) >= 7, f"{tag}: body text >= 7:1 on face and fields")
        ok(cr(p["subtext"], p["face"]) >= 4.4 and cr(p["heading"], p["face"]) >= 4.5, f"{tag}: secondary text and headings readable")
        ok(cr(p["select_fg"], p["select"]) >= 3.5, f"{tag}: selection text >= 3.5:1")
        cols = T.LABEL_COLORS[mode]
        ok(all(cr(c, p["face"]) >= 4.5 for c in cols.values()), f"{tag}: simulator read-out colours >= 4.5:1 on the window")
ok(G.make_palette("nope", "weird")["mode"] == "light" and G.make_palette("nope", "weird")["tint"] == "blue", "unknown tint/mode -> blue light")
ok(rl(hexrgb(G.make_palette("blue", "dark")["face"])) < 0.05 < 0.5 < rl(hexrgb(G.make_palette("blue", "light")["face"])), "dark face is dark, light face is light")

# ---------- images ----------
for tint in G.TINTS:
    for mode in G.MODES:
        p = G.make_palette(tint, mode)
        for st in ("normal", "active", "pressed"):
            b = G.glass_button(60, 30, 8, st, p)[6:24, 12:48, :3][..., ::-1].reshape(-1, 3)[::5]
            lab = G.button_text_color(st, p); ll = rl(hexrgb(lab))
            worst = min((max(rl(px), ll) + .05) / (min(rl(px), ll) + .05) for px in b)
            if worst < 4.5: ok(False, f"{mode}/{tint}/{st}: label contrast {worst:.1f}")
        ok(True, f"{mode}/{tint}: button labels >= 4.5:1 in normal / hover / pressed")
lum = lambda a: a[..., :3].astype(float).mean()
ok(lum(G.glass_button(60, 30, 8, "normal", G.make_palette("blue", "dark"))[6:24]) < lum(G.glass_button(60, 30, 8, "normal", G.make_palette("blue", "light"))[6:24]) - 60, "dark buttons are much darker than light ones")
bd, bl = G.glass_banner(900, 64, G.make_palette("blue", "dark")), G.glass_banner(900, 64, G.make_palette("blue", "light"))
ok(bd.astype(float).mean() < bl.astype(float).mean(), "dark banner is darker than the light one")
worst = 99
for mode in G.MODES:
    for tint in G.TINTS:
        b = G.glass_banner(1100, 64, G.make_palette(tint, mode))
        for rows in (slice(18, 30), slice(41, 53)):
            c = np.asarray(b[rows, -260:, ::-1], float) / 255; lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
            worst = min(worst, 1.05 / ((0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).max() + 0.05))
ok(worst >= 2.9, f"white banner text >= ~3:1 in every mode and tint (worst {worst:.2f})")
sp = G.glass_splash(500, 290, 0.5, G.make_palette("teal", "dark")); ok(sp.shape == (290, 500, 3), "dark splash renders")
pb = G.progress_bar(200, 16, 0.5, G.make_palette("graphite", "dark")); ok(pb.shape == (16, 200, 4), "dark progress bar renders")

# ---------- prefs ----------
ok(G.load_prefs() == {} and G.save_prefs(mode="dark", tint="teal") and G.load_prefs() == {"mode": "dark", "tint": "teal"}, "prefs round trip")
G.save_prefs(mode="light"); ok(G.load_prefs() == {"mode": "light", "tint": "teal"}, "prefs merge keys")
open(G.prefs_path(), "w").write("{not json"); ok(G.load_prefs() == {}, "corrupt prefs file ignored")
os.remove(G.prefs_path())
bad = os.path.join(CFG, "afile"); open(bad, "w").write("x")
ok(G.save_prefs(env={"XDG_CONFIG_HOME": bad}, mode="dark") is False, "unwritable location -> False, no exception")

# ---------- system detection ----------
home = tempfile.mkdtemp()
noshell = lambda cmd: (_ for _ in ()).throw(FileNotFoundError("gsettings"))
ok(G.detect_system_mode(env={"GTK_THEME": "Adwaita:dark"}, runner=noshell, home=home) == "dark", "GTK_THEME=...:dark")
ok(G.detect_system_mode(env={}, runner=lambda c: "'prefer-dark'\n", home=home) == "dark", "gsettings color-scheme prefer-dark")
ok(G.detect_system_mode(env={}, runner=lambda c: "'default'\n", home=home) == "light", "gsettings default -> light")
ok(G.detect_system_mode(env={}, runner=noshell, home=home) == "light", "nothing detectable -> light")
os.makedirs(os.path.join(home, ".config"), exist_ok=True)
open(os.path.join(home, ".config", "kdeglobals"), "w").write("[General]\nColorScheme=BreezeDark\n")
ok(G.detect_system_mode(env={}, runner=noshell, home=home) == "dark", "KDE ColorScheme=BreezeDark")
os.remove(os.path.join(home, ".config", "kdeglobals"))
os.makedirs(os.path.join(home, ".config", "gtk-3.0"), exist_ok=True)
open(os.path.join(home, ".config", "gtk-3.0", "settings.ini"), "w").write("[Settings]\ngtk-application-prefer-dark-theme=1\n")
ok(G.detect_system_mode(env={}, runner=noshell, home=home) == "dark", "GTK settings.ini prefer-dark")
open(os.path.join(home, ".config", "gtk-3.0", "settings.ini"), "w").write("[Settings]\ngtk-theme-name = Nordic-Dark\n")
ok(G.detect_system_mode(env={}, runner=noshell, home=home) == "dark", "GTK theme name containing 'dark'")

# ---------- precedence ----------
ok(G.resolve_mode("dark", env={}) == "dark" and G.resolve_mode("light", env={"COSMOTHON_MODE": "dark"}) == "light", "CLI beats environment")
ok(G.resolve_mode(None, env={"COSMOTHON_MODE": "dark"}) == "dark", "environment beats saved preference")
G.save_prefs(mode="dark"); ok(G.resolve_mode(None, env={"XDG_CONFIG_HOME": CFG}) == "dark", "saved preference used")
ok(G.resolve_mode("bogus", env={"XDG_CONFIG_HOME": CFG}) == "light", "invalid value -> light")
ok(G.requested_mode(None, env={"XDG_CONFIG_HOME": CFG}) == "dark" and G.requested_mode("auto", env={}) == "auto" and G.requested_mode("zzz", env={}) == "auto", "requested_mode keeps light/dark/auto")
os.remove(G.prefs_path())

# ---------- live switching ----------
def fresh():
    G._ELEMENTS.clear(); G._LISTENERS.clear()
    for a in (ttk.Style.calls, ttk.Style.themes, ttk.Style.elements): a.clear()
    ttk.Style.layouts.clear(); tk._TkCall.calls.clear(); tk._TkCall.fail = False
fresh()
root = tk.Tk(); G.apply(root, tk, ttk, mode="light")
menu = tk.Menu(root, background=G.PAL["panel"]); canvas_theme = tk.Canvas(root, background=G.PAL["face"]); canvas_dark = tk.Canvas(root, background="#101418")
combo = ttk.Combobox(root); top = tk.Toplevel(root); top.configure(background=G.PAL["face"])
ban = G.Banner(root, tk, "ß17-Astrosuite", "sub", "2.0.0"); ban.canvas._w = 900; ban.redraw()
imgs0 = tk.PhotoImage.n
ok(G.STATE["mode"] == "light" and any(e[0] == "Glass.Button.bg.light.blue" for e in ttk.Style.elements), "start in light mode with the light element")
n_elem = len(ttk.Style.elements)
info = G.switch(root, tk, ttk, mode="dark")
ok(info["mode"] == "dark" and G.PAL["mode"] == "dark" and root.kw["background"] == G.PAL["face"], "switch to dark: palette + window colour")
ok(any(e[0] == "Glass.Button.bg.dark.blue" for e in ttk.Style.elements) and ttk.Style.layouts["TButton"][0][0] == "Glass.Button.bg.dark.blue", "dark button element created and wired")
ok(menu.kw["background"] == G.PAL["panel"] and menu.kw["foreground"] == G.PAL["text"] and menu.kw["activebackground"] == G.PAL["select"], "menus recoloured")
ok(canvas_theme.kw["background"] == G.PAL["face"] and canvas_dark.kw["background"] == "#101418", "themed canvases follow the mode; the dark instrument canvas is untouched")
ok(top.kw["background"] == G.PAL["face"], "dialogs recoloured")
ok(any(c[0].endswith(".popdown.f.l") for c in tk._TkCall.calls), "combo-box drop-down list recoloured")
ok(tk.PhotoImage.n > imgs0 and ban.photo is not None, "banner regenerated for the new mode")
cfg = {c[1]: c[2] for c in ttk.Style.calls if c[0] == "configure"}
ok(cfg["Ghost.TLabel"]["foreground"] == T.LABEL_COLORS["dark"]["ghost"] and cfg["."]["background"] == G.PAL["face"], "simulator label styles + base style switched")
ok(G.load_prefs() == {"mode": "dark", "tint": "blue"}, "choice saved")
n_after = len(ttk.Style.elements)
G.switch(root, tk, ttk, mode="light"); G.switch(root, tk, ttk, mode="dark")
ok(len(ttk.Style.elements) == n_after and ttk.Style.layouts["TButton"][0][0] == "Glass.Button.bg.dark.blue", "switching back and forth reuses the image elements")
calls = []; G.register_listener(lambda: (_ for _ in ()).throw(RuntimeError("dead canvas"))); G.register_listener(lambda: calls.append(1))
G.switch(root, tk, ttk, mode="light"); G.switch(root, tk, ttk, mode="dark")
ok(calls == [1, 1] and all(l.__name__ != "<lambda>" or True for l in G._LISTENERS) and len(G._LISTENERS) == 2, "a dead listener is dropped, live ones keep running")
G.detect_system_mode_orig = G.detect_system_mode; G.detect_system_mode = lambda *a, **k: "dark"
G.switch(root, tk, ttk, mode="auto"); ok(G.STATE["requested"] == "auto" and G.STATE["mode"] == "dark" and G.load_prefs()["mode"] == "auto", "auto follows the system and is remembered as 'auto'")
G.detect_system_mode = G.detect_system_mode_orig
G.switch(root, tk, ttk, tint="teal"); ok(G.PAL["tint"] == "teal" and G.PAL["mode"] == G.STATE["mode"], "tint change keeps the mode")
tk._TkCall.fail = True
try: G.switch(root, tk, ttk, mode="light"); ok(True, "switch survives a Tk that rejects the drop-down recolour")
except Exception as e: ok(False, f"raised {e!r}")
tk._TkCall.fail = False

# ---------- apply() honours the saved preference and the environment ----------
fresh(); G.save_prefs(mode="dark")
G.apply(tk.Tk(), tk, ttk); ok(G.PAL["mode"] == "dark" and G.STATE["requested"] == "dark", "apply() with no argument uses the saved preference")
os.environ["COSMOTHON_MODE"] = "light"; fresh(); G.apply(tk.Tk(), tk, ttk); ok(G.PAL["mode"] == "light", "COSMOTHON_MODE overrides the saved preference")
fresh(); G.apply(tk.Tk(), tk, ttk, mode="dark"); ok(G.PAL["mode"] == "dark", "explicit mode overrides the environment")
del os.environ["COSMOTHON_MODE"]

# ---------- label styles ----------
st = ttk.Style(); T._LABEL_MODE = None; T.ensure_label_styles(st, "light"); n = len(ttk.Style.calls); T.ensure_label_styles(st, "dark")
ok(T._LABEL_MODE == "light" and len(ttk.Style.calls) == n, "ensure_label_styles does not override a configured theme")
T.configure_label_styles(st, "dark"); ok(T._LABEL_MODE == "dark", "configure_label_styles switches mode")

# ---------- menu ----------
fresh(); r2 = tk.Tk(); seen = []
app_ = dict(get=lambda: "dark", set=lambda m: seen.append(m), toggle=lambda: seen.append("toggle"))
cmds = {k: (lambda: None) for k in ("choose_out", "open_results", "quit", "quickstart", "about")}; cmds["goto"] = lambda i: None
mb = R.install_menu(r2, tk, cmds, ["a", "b"], appearance=app_)
view = mb.items[1][1]["menu"]
sub = [i for i in view.items if i[0] == "cascade"][0][1]["menu"]
ok([i[1]["label"] for i in sub.items] == ["Light", "Dark", "Auto (follow the system)"] and all(i[0] == "radiobutton" for i in sub.items), "View > Appearance: Light / Dark / Auto radio items")
ok(mb._appearance_var.get() == "dark", "the current mode is pre-selected")
sub.items[0][1]["command"](); sub.items[2][1]["command"](); [i for i in view.items if i[1].get("label") == "Toggle light / dark"][0][1]["command"](); r2.bindings["all:<Control-m>"](None)
ok(seen == ["light", "auto", "toggle", "toggle"], "menu items and Ctrl+M call back")
mb2 = R.install_menu(tk.Tk(), tk, cmds, ["a", "b"]); ok(not any(i[0] == "cascade" for i in mb2.items[1][1]["menu"].items), "no Appearance menu without the glass theme")

print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED:\n  " + "\n  ".join(FAILS))
sys.exit(1 if FAILS else 0)
