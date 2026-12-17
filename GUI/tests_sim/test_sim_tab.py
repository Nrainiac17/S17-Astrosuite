"""Logic test of liquid_mirror_tk.SimTab against a FAKE tkinter (tests_sim/fake_tk). Not a Tk API test."""
import sys, os, json, tempfile
import tempfile as _tf
os.environ["XDG_CONFIG_HOME"] = _tf.mkdtemp(prefix="b17cfg_"); os.environ["COSMOTHON_MODE"] = "light"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fake_tk"))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, cv2
import tkinter as tk
from tkinter import filedialog, messagebox
import lmt_core as C
from lmt_core import Params
import liquid_mirror_tk as T

FAILS = []
def ok(c, m):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: FAILS.append(m)

class Ev:
    def __init__(self, x=0, y=0, delta=0): self.x, self.y, self.delta = x, y, delta

def settle(): tk.run_after()

root = tk.Tk()
tab = T.SimTab(root, "Test App", out_var=tk.StringVar(value=tempfile.gettempdir())); settle()
ok(tab.params.rpm == 30 and tab.diagram is not None and tab.analysis is not None, "tab builds and computes at start-up")
ok(tab.canvas.count("line") > 150 and tab.canvas.count("polygon") == 1, f"ray canvas painted ({tab.canvas.count('line')} lines)")
ok(any("master focus (real)" in i[2].get("text", "") for i in tab.canvas.items if i[0] == "text"), "master focus label (real)")
ok("ghost focus" in " ".join(i[2].get("text", "") for i in tab.canvas.items if i[0] == "text"), "ghost focus label")
ok(tab.ecanvas.count("line") > 10, "energy canvas painted")
ok("Master" in tab.lbl_master.kw["text"] and "real" in tab.lbl_master.kw["text"] and "Ghost" in tab.lbl_ghost.kw["text"], "readout labels")
ok("Seen at the master focal plane" in tab.lbl_gm.kw["text"] and "3.29" in tab.lbl_gm.kw["text"], f"ghost-at-master readout: {tab.lbl_gm.kw['text'][:90]}...")

# ---- ScaleSpin semantics ----
calls = []
ss = T.ScaleSpin(root, 0, 120, 30, 0.1, 1, command=calls.append)
ss.scale.user_move(45.04); ok(ss.value() == 45.0 and calls == [45.0] and ss.txt.get() == "45.0", "slider drag -> rounded value, spin text, one command call")
ss.txt.set("60.26"); ss._on_spin(); ok(abs(ss.value() - 60.3) < 1e-9 and ss.var.get() == 60.3 and calls[-1] == 60.3, "typed spin value -> slider moves, command called")
ss.txt.set("999"); ss._on_spin(); ok(ss.value() == 120.0 and ss.txt.get() == "120.0", "typed value clamped to the range")
n = len(calls); ss.txt.set("abc"); ss._on_spin(); ok(ss.txt.get() == "120.0" and len(calls) == n, "garbage text reverted, no command")
ss.set_value(10); ok(ss.value() == 10.0 and len(calls) == n, "set_value does not fire the command")
ss.scale.user_move(10.0); ok(len(calls) == n, "no command when the value did not change")

# ---- controls -> params ----
tab.rpm.scale.user_move(60.0); settle()
ok(tab.params.rpm == 60.0, "RPM slider -> params")
tab.v_shape.set(T.SHAPE_LABELS["flat"]); settle()
ok(tab.params.vinyl_shape == "flat" and tab.params.kappa == 0 and tab.diagram.master_focus[1] < 0 and "virtual" in tab.lbl_master.kw["text"], "shape Flat -> virtual master focus")
ok("disabled" in tab.kappa.scale._state and tab.lbl_gm.kw["text"] == "", "curvature control disabled; no ghost-at-master readout for a virtual image")
tab.v_shape.set(T.SHAPE_LABELS["concave"]); tab.kappa.scale.user_move(0.7); settle()
ok(abs(tab.params.vinyl_curvature - 0.7) < 1e-9 and "disabled" not in tab.kappa.scale._state, "shape Concave + curvature slider -> params, control enabled")
tab.v_mode.set(T.MODE_LABELS["floating"]); settle()
ok(tab.params.vinyl_mode == "floating" and tab.cb_shape.kw["state"] == "disabled" and "disabled" in tab.kappa.scale._state and "disabled" in tab.btn_solve._state, "floating mode disables shape / curvature / solver")
tab.v_mode.set(T.MODE_LABELS["under_oil"]); settle()
tab.v_source.set(T.SOURCE_LABELS["point"]); settle()
ok(tab.params.source == "point" and tab.sp_sdist.kw["state"] == "normal", "point source enables the source height")
tab.v_source.set(T.SOURCE_LABELS["collimated"]); tab.v_field.set("0.3"); settle()
ok(tab.analysis is None and any("on-axis only" in i[2].get("text", "") for i in tab.ecanvas.items if i[0] == "text"), "tilted beam -> on-axis message on the energy canvas")
tab.v_field.set("0"); tab.rpm.set_value(0); tab.schedule(); settle()
ok("not rotating" in tab.lbl_master.kw["text"] and any("not rotating" in i[2].get("text", "") for i in tab.ecanvas.items if i[0] == "text"), "0 RPM handled")
tab.rpm.set_value(30)
tab.v_diam.set("abc"); settle()
ok(tab.params.diameter == 1.0, "invalid text in a field keeps the previous value")
tab.v_diam.set("2.0"); tab.v_depth.set("5"); tab.v_nrays.set("101"); tab.v_behind.set(True); tab.vrefl.scale.user_move(90.0); settle()
p = tab.params
ok(p.diameter == 2.0 and abs(p.oil_depth - 0.005) < 1e-12 and p.n_rays == 101 and p.vinyl_behind_oil and abs(p.vinyl_reflectivity - 0.9) < 1e-9, "diameter / depth / rays / checkbox / reflectivity reach the core")
ok(len(tab.diagram.ghost) == 101, "diagram uses 101 rays")
tab.reset(); settle()
rp, dp = tab.read_params().to_dict(), Params().to_dict()
ok(all((abs(rp[k]-dp[k]) < 1e-4) if isinstance(dp[k], float) else rp[k] == dp[k] for k in dp), "Reset restores the defaults (curvature to 4 decimals)")

# ---- solve curvature ----
tab.v_ratio.set("2.5"); tab.btn_solve.invoke(); settle()
f = C.master_focus(tab.params)
ok(abs(f / tab.params.f_ghost - 2.5) < 0.05 and "Curvature set" in tab.status.get(), f"'Set curvature': kappa={tab.params.vinyl_curvature:.4f}, ratio={f/tab.params.f_ghost:.3f}")
tab.v_ratio.set("0.5"); tab.btn_solve.invoke(); settle()
ok("cannot be reached" in tab.status.get() and abs(tab.params.vinyl_curvature - 1.0) < 0.01, "unreachable ratio reported and clamped")
tab.reset(); settle()

# ---- design tables ----
tab.sub.select(2); settle()
ok(len(tab.tbl_rpm.rows) == 24 and len(tab.tbl_k.rows) == 21, "design tables filled (24 RPM rows, 21 curvature rows)")
ok(tab.tbl_k.rows[0][3] == "virtual" and tab.tbl_k.rows[20][3] == "real" and tab.tbl_rpm.rows[0][0] == "5", "table contents sane")
tab.tbl_rpm.bindings["<Double-1>"](Ev(y=3)); settle()
ok(abs(tab.params.rpm - 20.0) < 1e-9, "double-click RPM row applies it")
tab.tbl_k.bindings["<Double-1>"](Ev(y=14)); settle()
ok(tab.params.vinyl_shape == "concave" and abs(tab.params.vinyl_curvature - 0.7) < 1e-9, "double-click kappa=0.70 row applies it")
tab.tbl_k.bindings["<Double-1>"](Ev(y=0)); settle()
ok(tab.params.vinyl_shape == "flat", "double-click kappa=0 row selects Flat")
tab.tbl_k.bindings["<Double-1>"](Ev(y=99)); settle()
ok(tab.params.vinyl_shape == "flat", "double-click on empty area does nothing")
tab.set_rpm_for_f(1.0); settle(); ok(abs(tab.params.f_ghost - 1.0) < 0.01, f"calculator: f = 1 m -> {tab.params.rpm:.2f} RPM")
tab.set_rpm_for_f(0.02); ok("above this slider" in tab.status.get(), "calculator warns above 120 RPM")
tab.sub.select(0)

# ---- view interaction ----
tab.fit(); s0 = tab.view.scale; wx0 = (300 - 380) / tab.view.scale + tab.view.cx
tab.canvas.bindings["<MouseWheel>"](Ev(300, 200, 120)); wx1 = (300 - 380) / tab.view.scale + tab.view.cx
ok(tab.view.scale > s0 and tab.user_view and abs(wx0 - wx1) < 1e-9, "wheel zooms about the cursor")
tab.canvas.bindings["<Button-5>"](Ev(300, 200)); ok(tab.view.scale < s0 * 1.15, "Button-5 zooms out")
cx, cy = tab.view.cx, tab.view.cy
tab.canvas.bindings["<ButtonPress-1>"](Ev(100, 100)); tab.canvas.bindings["<B1-Motion>"](Ev(160, 130)); tab.canvas.bindings["<ButtonRelease-1>"](Ev())
ok(tab.view.cx < cx and tab.view.cy > cy, "drag pans")
tab.canvas.bindings["<Double-Button-1>"](Ev()); ok(not tab.user_view and abs(tab.view.scale - s0) < 1e-6, "double-click fits the view")
tab.canvas.bindings["<Configure>"](Ev())
tab.disp_vars["ghost"].set(False); tab.disp_vars["markers"].set(False); tab._on_display()
txt = " ".join(i[2].get("text", "") for i in tab.canvas.items if i[0] == "text")
ok("ghost focus" not in txt and tab.flags["ghost"] is False, "display toggles hide the ghost rays and the focus markers")
tab.disp_vars["ghost"].set(True); tab.disp_vars["markers"].set(True); tab._on_display()
tab.gamma.scale.user_move(1.0); ok(abs(tab.gamma.value() - 1.0) < 1e-9, "ray visibility slider")

# ---- files ----
with tempfile.TemporaryDirectory() as d:
    tab.apply_params(Params(rpm=22.5, vinyl_shape="flat", source="point", source_distance=33.0, n_rays=71)); settle()
    filedialog.SAVE = os.path.join(d, "s.json"); tab.save_settings()
    saved = json.load(open(filedialog.SAVE))
    ok(saved["rpm"] == 22.5 and saved["vinyl_shape"] == "flat" and saved["source"] == "point", "save settings")
    tab.reset(); settle(); filedialog.OPEN = filedialog.SAVE; tab.load_settings(); settle()
    ok(abs(tab.read_params().vinyl_curvature - Params.from_dict(saved).vinyl_curvature) < 1e-4 and {**tab.read_params().to_dict(), "vinyl_curvature": 0} == {**Params.from_dict(saved).to_dict(), "vinyl_curvature": 0}, "load settings restores every control")
    filedialog.SAVE = os.path.join(d, "scene.json"); tab.export_scene()
    sc = json.load(open(filedialog.SAVE)); ok(any(o["type"] == "LiquidMirror" and o["rpm"] == 22.5 for o in sc["objs"]), "scene export")
    filedialog.SAVE = os.path.join(d, "d.png"); tab.export_png()
    im = cv2.imread(filedialog.SAVE)
    ok(im is not None and im.shape == (900, 1400, 3) and im.std() > 5, f"PNG export wrote a real 1400x900 image ({im.shape if im is not None else None})")
    filedialog.OPEN = os.path.join(d, "missing.json"); tab.load_settings()
    ok(any(k == "error" for k, _ in tk.messagebox.LOG), "unreadable settings -> error dialog, no crash")

# ---- primitives / headless ----
d = C.build_diagram(Params(rpm=30)); v = T.fit_view(d, 800, 500)
prims = T.diagram_primitives(d, v, 800, 500)
ok(all(len(pr) >= 3 for pr in prims) and not any(isinstance(c, np.generic) for pr in prims for c in (pr[1:5] if pr[0] in ('line','rect') else [])) and {"line", "polyline", "poly", "rect", "text"} <= {pr[0] for pr in prims}, "primitive kinds present")
big = T.diagram_primitives(d, T.View(0, 0, 1e5), 800, 500)
ok(all(abs(c) < 1e5 for pr in big if pr[0] == "line" for c in pr[1:5]), "extreme zoom: all lines clipped to the viewport")
ok(T.clip_segment(0, 0, 10, 10, 20, 20, 30, 30) is None and T.clip_segment(-5, 5, 15, 5, 0, 0, 10, 10) == (0.0, 5.0, 10.0, 5.0), "Liang-Barsky clipping")
ok(T.blend((255, 255, 255), 0.0) == T.BG and T.blend((255, 0, 0), 1.0) == "#ff0000", "alpha pre-blend")
img = T.render_cv2(T.energy_primitives(C.analyze(Params(rpm=20)), "", 640, 400), 640, 400)
ok(img.shape == (400, 640, 3) and img.std() > 5, "energy plot rasterises")
img = T.render_cv2(T.energy_primitives(None, "No data", 640, 400), 640, 400); ok(img.shape == (400, 640, 3), "message-only plot rasterises")

print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED:\n  " + "\n  ".join(FAILS))
sys.exit(1 if FAILS else 0)
