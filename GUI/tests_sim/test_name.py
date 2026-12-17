"""The product name 'ß17-Astrosuite': constants, encoding safety, glyph coverage, build-script strings."""
import sys, os, subprocess, tempfile
os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="b17cfg_"); os.environ["COSMOTHON_MODE"] = "light"
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "fake_tk")); sys.path.insert(0, ROOT)
import numpy as np
import tkinter as tk
from tkinter import ttk
import app, glass_theme as G, retro_theme as R, liquid_mirror_tk as T
FAILS = []
def ok(c, m):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: FAILS.append(m)
NAME = "\u00df17-Astrosuite"
ok(app.APP_NAME == NAME and app.APP_NAME[0] == "\u00df" and ord(app.APP_NAME[0]) == 0xDF, "APP_NAME is ß17-Astrosuite with U+00DF (eszett), not a lookalike (B, β)")
ok(T._ascii(NAME) == "ss17-Astrosuite", "the OpenCV/ASCII fallback transliterates ß to 'ss' (Hershey fonts have no ß)")
# banner / splash / menu strings
txt = [p[3] for p in G.banner_text_primitives(900, 64, app.APP_NAME, "s", "2.0.0") if p[0] == "text"]
ok(NAME in txt, "glass banner draws the name")
ok(any(p[0] == "text" and p[3] == NAME for p in R.splash_primitives(480, 280, "x", 0.5, "2.0.0")), "retro splash draws the name")
root = tk.Tk(); tk.Toplevel.created.clear(); G.apply(root, tk, ttk, mode="light"); sp = G.Splash(root, tk, "2.0.0", title=NAME)
ok(any(i[0] == "text" and i[2].get("text") == NAME for i in sp.canvas.items), "glass splash draws the name")
mb = R.install_menu(tk.Tk(), tk, {k: (lambda: None) for k in ("choose_out", "open_results", "quit", "quickstart", "about", "goto")}, ["a"])
ok(mb.items[2][1]["menu"].items[-1][1]["label"] == "About " + NAME + "...", "Help menu: 'About ß17-Astrosuite...'")
# output encodings
def run(env_extra):
    env = dict(os.environ); env.update(env_extra)
    return subprocess.run([sys.executable, os.path.join(ROOT, "app.py"), "--version"], capture_output=True, env=env)
r = run({"PYTHONUTF8": "1"}); ok(r.stdout.decode("utf-8").strip() == NAME + " 2.0.0", f"--version prints the name in UTF-8: {r.stdout.decode('utf-8').strip()!r}")
r = run({"LC_ALL": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"})
ok(r.returncode == 0 and b"17-Astrosuite 2.0.0" in r.stdout, f"a terminal that cannot print ß does not crash: {r.stdout.decode('ascii','replace').strip()!r}")
h = subprocess.run([sys.executable, os.path.join(ROOT, "app.py"), "--help"], capture_output=True, env={**os.environ, "PYTHONUTF8": "1"})
ok(h.returncode == 0 and b"17-Astrosuite" in h.stdout and "ß".encode() in h.stdout, "--help mentions the product")
# build script
sh = open(os.path.join(ROOT, "build_appimage.sh"), encoding="utf-8").read()
ok("Name=" + NAME in sh and 'OUT="$HERE/ss17-Astrosuite-x86_64.AppImage"' in sh and "PYTHONUTF8=1" in sh and "Cosmothon" not in sh.replace("COSMOTHON", ""), "build script: desktop Name has ß, file name is ASCII, UTF-8 mode on, no stale product name")
ok(sh.encode("utf-8")[:3] != b"\xef\xbb\xbf", "build script has no BOM")
# glyph coverage in real fonts
try:
    from PIL import ImageFont
    fonts = [p for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf") if os.path.exists(p)]
    for fp in fonts:
        f = ImageFont.truetype(fp, 48)
        m_eszett = np.asarray(f.getmask("\u00df")); m_notdef = np.asarray(f.getmask("\uffff")); m_ss = np.asarray(f.getmask("ss"))
        has = m_eszett.size > 0 and m_eszett.sum() > 0 and (m_eszett.shape != m_notdef.shape or not np.array_equal(m_eszett, m_notdef))
        ok(has and m_eszett.shape != m_ss.shape, f"{os.path.basename(fp)}: has a real ß glyph (not a missing-glyph box, not 'ss')")
    ok(len(fonts) > 0, f"checked {len(fonts)} fonts")
except ImportError:
    print("SKIP  Pillow not installed: glyph check skipped")
print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED:\n  " + "\n  ".join(FAILS))
sys.exit(1 if FAILS else 0)
