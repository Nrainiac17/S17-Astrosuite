"""End-to-end through the real command line: synthetic raw-Bayer SER -> every engine -> 16-bit PNG."""
import sys, os, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import numpy as np, cv2
import frame_io as F, multistack as M
src_ = open(os.path.join(HERE, "test_multistack.py"), encoding="utf-8").read()
FAILS = []
def ok(c, m):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: FAILS.append(m)
code = src_[src_.index("def make_planet"):src_.index("truth = make_planet()")]
g = {"np": np, "cv2": cv2, "F": F, "M": M}; exec(code, g)
truth = g["make_planet"](); frames, sig = g["make_frames"](truth, n=100)
tmp = tempfile.mkdtemp(prefix="b17cli_")
POS = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}
def mosaic(rgb):
    m = np.zeros(rgb.shape[:2], np.float32)
    for (r, c), ch in POS.items(): m[r::2, c::2] = rgb[r::2, c::2, ch]
    return m
F.write_ser(f"{tmp}/jup.ser", np.stack([(mosaic(f) * 65535).astype(np.uint16) for f in frames]), "RGGB", 16)
def cli(*args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "app.py"), *args], capture_output=True, text=True, env={**os.environ, "PYTHONUTF8": "1"})
mse = {}
for eng, extra in (("classic", []), ("global", []), ("map", ["--ap-size", "48"])):
    r = cli("--stack", f"{tmp}/jup.ser", "--engine", eng, "--out", f"{tmp}/o_{eng}", *extra)
    png = f"{tmp}/o_{eng}/jup_stacked_16bit.png" if eng != "classic" else f"{tmp}/o_{eng}/jup_stacked_16bit.png"
    ok(r.returncode == 0 and os.path.exists(png), f"--engine {eng}: exit 0 and a 16-bit PNG written")
    if os.path.exists(png):
        im = cv2.imread(png, cv2.IMREAD_UNCHANGED); ok(im.dtype == np.uint16 and im.shape == (160, 200, 3), f"--engine {eng}: PNG is 16-bit colour {im.shape}")
        mse[eng] = g["mse_vs_truth"](cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 65535, truth)[0]
ok("global" in mse and "map" in mse and mse["map"] < 0.7 * mse["global"], f"CLI: MAP error {mse.get('map', 0):.5f} is >30 % below global {mse.get('global', 0):.5f}")
ok("map" in mse and "classic" in mse and mse["map"] < mse["classic"], f"CLI: MAP beats the classic centroid stack ({mse.get('classic', 0):.5f})")
r = cli("--stack", f"{tmp}/jup.ser", "--engine", "map", "--color", "mono", "--out", f"{tmp}/o_mono", "--ap-size", "48")
im = cv2.imread(f"{tmp}/o_mono/jup_stacked_16bit.png", cv2.IMREAD_UNCHANGED)
ok(r.returncode == 0 and im is not None and np.array_equal(im[..., 0], im[..., 2]), "--color mono gives a grayscale result")
r = cli("--stack", f"{tmp}/jup.ser", "--engine", "map", "--color", "bayer", "--bayer", "BGGR", "--out", f"{tmp}/o_bggr", "--ap-size", "48")
im2 = cv2.imread(f"{tmp}/o_bggr/jup_stacked_16bit.png", cv2.IMREAD_UNCHANGED).astype(float)
im1 = cv2.imread(f"{tmp}/o_map/jup_stacked_16bit.png", cv2.IMREAD_UNCHANGED).astype(float)
ok(r.returncode == 0 and abs(im2.mean() - im1.mean()) / im1.mean() < 0.2 and np.abs(im2[..., 0].sum() / im2[..., 2].sum() - im1[..., 0].sum() / im1[..., 2].sum()) > 0.15, "--bayer overrides the header pattern (wrong layout = wrong colours)")
r = cli("--stack", f"{tmp}/nope.ser", "--engine", "map", "--out", f"{tmp}/o_x"); ok(r.returncode != 0 or "no such file" in (r.stdout + r.stderr).lower(), "a missing recording gives an error, not a crash trace-only failure")
r = cli("--sim-report", "--liquid", "water", "--rpm", "20"); ok("Water" in r.stdout and "2.04" in r.stdout and "Master focus" in r.stdout, "--sim-report --liquid water")
import app
ok(app.COLOR_KEYS["Raw Bayer GRBG"] == ("bayer", "GRBG") and app.COLOR_KEYS["Auto (from the file)"] == ("auto", None) and app.ENGINE_KEYS[app.ENGINE_LABELS["map"]] == "map" and app.TARGET_KEYS[app.TARGET_LABELS["surface"]] == "surface", "GUI label <-> key maps round-trip")
print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED:\n  " + "\n  ".join(FAILS))
sys.exit(1 if FAILS else 0)
