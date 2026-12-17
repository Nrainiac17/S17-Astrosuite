"""multistack: global + MAP stacking on synthetic seeing-distorted recordings (mono, colour, raw Bayer)."""
import sys, os, time, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, cv2
import frame_io as F, multistack as M
FAILS = []
def ok(c, m):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: FAILS.append(m)

def make_planet(H=160, W=200, seed=0, mono=False):
    rng=np.random.default_rng(seed); yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    cx,cy=W/2+3,H/2-2; R=0.34*min(H,W); r=np.hypot(xx-cx,yy-cy)/R
    limb=np.sqrt(np.clip(1-r**2,0,1)); disk=(r<1).astype(np.float32)
    bands=0.55+0.2*np.sin(9*(yy-cy)/R)
    tex=cv2.GaussianBlur(rng.standard_normal((H,W)).astype(np.float32),(0,0),1.3); tex=tex/ tex.std()*0.12
    spots=np.zeros((H,W),np.float32)
    for _ in range(8):
        sx,sy=cx+rng.uniform(-.7,.7)*R,cy+rng.uniform(-.7,.7)*R; spots+=0.25*np.exp(-((xx-sx)**2+(yy-sy)**2)/(2*rng.uniform(1.5,3)**2))
    g=np.clip((bands+tex+spots)*(0.35+0.65*limb),0,1)*disk
    img=np.stack([g*1.0,g*0.85,g*0.6],-1) if not mono else g
    return img.astype(np.float32)

def smooth_field(H,W,amp,rng,cells=(4,5)):
    f=rng.standard_normal(cells).astype(np.float32)*amp
    return cv2.resize(f,(W,H),interpolation=cv2.INTER_CUBIC)

def make_frames(truth,n=120,seed=1,shift=7,distort=1.4,blur=(0.6,2.6),noise=0.02):
    rng=np.random.default_rng(seed); H,W=truth.shape[:2]
    X,Y=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32)); out=[]; sig=[]
    for t in range(n):
        gx,gy=rng.uniform(-shift,shift,2); dx=smooth_field(H,W,distort,rng); dy=smooth_field(H,W,distort,rng)
        w=cv2.remap(truth,(X+dx+gx).astype(np.float32),(Y+dy+gy).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        s=rng.uniform(*blur); w=cv2.GaussianBlur(w,(0,0),s); w=w+rng.standard_normal(w.shape).astype(np.float32)*noise
        out.append(np.clip(w,0,1).astype(np.float32)); sig.append(s)
    return out,np.array(sig)

class ArraySource(F.Source):
    def __init__(self, frames, mono):
        h,w=frames[0].shape[:2]; self.frames_=frames
        info=F.SourceInfo("images",len(frames),w,h,32,"mono" if mono else "rgb",None,"synthetic")
        super().__init__(info,"auto",None)
    def _raw(self,i): return self.frames_[i]

def luma_of(a): return a if a.ndim==2 else F.luma(a)
def mse_vs_truth(stack,truth):
    ls,lt=luma_of(stack).astype(np.float32),luma_of(truth).astype(np.float32)
    pc=M.PhaseCorr(lt[None],12); s,_=pc.shifts(ls[None]); al=M.shift_image(stack,*s[0])
    m=luma_of(truth)>0.05; m=cv2.dilate(m.astype(np.uint8),np.ones((5,5)))>0
    return float(((luma_of(al)-luma_of(truth))[m]**2).mean()), s[0]

truth = make_planet(); frames, sig = make_frames(truth); src = ArraySource(frames, False)
def run(cfg, source=None, ctx=None):
    return M.stack_recording(source or src, cfg, ctx)
# ---------- quality ordering ----------
e_single = mse_vs_truth(frames[int(np.argmin(sig))], truth)[0]
e_naive = mse_vs_truth(run(M.StackConfig(method="global", keep_pct=100, prefilter_pct=100))["image"], truth)[0]
rg = run(M.StackConfig(method="global")); e_glob = mse_vs_truth(rg["image"], truth)[0]
rm = run(M.StackConfig(method="map", ap_size=48)); e_map = mse_vs_truth(rm["image"], truth)[0]
ok(e_naive < e_single and e_glob < e_naive, f"averaging beats one frame, selecting beats averaging (MSE {e_single:.5f} > {e_naive:.5f} > {e_glob:.5f})")
ok(e_map < 0.85 * e_glob, f"MAP beats the global stack by >15 % (MSE {e_map:.5f} vs {e_glob:.5f}, {100*(1-e_map/e_glob):.0f} % better)")
ok(rm["ap_count"] > 10 and rm["n_kept"] == 24 and rm["method"] == "map" and rm["image"].shape == (160, 200, 3) and rm["image"].dtype == np.float32, f"result: {rm['ap_count']} alignment points, 24 frames per point, float32 RGB")
ok(0.0 <= rm["image"].min() and rm["image"].max() <= 1.0 and np.isfinite(rm["image"]).all(), "pixel values finite and in [0, 1]")
ok(rm["ap_shift_rms"] > 0.3, f"local shifts were measured (rms {rm['ap_shift_rms']:.2f} px: the distortions are real and corrected)")
r2 = run(M.StackConfig(method="map", ap_size=48, align="surface")); e_surf = mse_vs_truth(r2["image"], truth)[0]
e_surf_g = mse_vs_truth(run(M.StackConfig(method="global", align="surface"))["image"], truth)[0]
ok(e_surf < e_surf_g and e_surf < e_naive, f"surface (phase correlation) alignment works and MAP still helps (MAP {e_surf:.5f} < global {e_surf_g:.5f} < average-all {e_naive:.5f})")
for q in ("laplace", "gradient"):
    e = mse_vs_truth(run(M.StackConfig(method="map", ap_size=48, quality=q))["image"], truth)[0]
    ok(e < e_naive, f"quality metric '{q}' works (MSE {e:.5f})")
ok(mse_vs_truth(run(M.StackConfig(method="map", ap_size=48, normalize=False))["image"], truth)[0] < e_naive, "brightness normalisation can be switched off")
# ---------- multicore / buffering ----------
a1 = run(M.StackConfig(method="map", ap_size=48, workers=1))["image"]; a4 = run(M.StackConfig(method="map", ap_size=48, workers=4))["image"]
ok(np.abs(a1 - a4).max() < 2e-4, f"1 worker and 4 workers give the same image (max diff {np.abs(a1-a4).max():.1e})")
b0 = run(M.StackConfig(method="map", ap_size=48, buffer_mb=0)); b1 = run(M.StackConfig(method="map", ap_size=48, buffer_mb=512))
ok(np.abs(b0["image"] - b1["image"]).max() < 1.5e-3 and b0["cache_hits"] == 0 and b1["cache_hits"] > 100 and b1["cache_misses"] == 0, f"RAM cache: identical result, {b1['cache_hits']} cached reads vs 0 (cache quantisation diff {np.abs(b0['image']-b1['image']).max():.1e})")
big_f, _ = make_frames(make_planet(240, 320, 3), n=240, seed=5); big = ArraySource(big_f, False)
t1 = time.time(); run(M.StackConfig(method="map", ap_size=48, workers=1), big); t1 = time.time() - t1
t4 = time.time(); run(M.StackConfig(method="map", ap_size=48, workers=4), big); t4 = time.time() - t4
print(f"INFO  240 frames 320x240 colour MAP: 1 worker {t1:.2f}s, 4 workers {t4:.2f}s ({os.cpu_count()} cores here)")
ok(t1 < 60 and t4 < 60, f"240-frame MAP stack finishes in seconds ({t1:.1f}s / {t4:.1f}s)")
# ---------- mono ----------
mt = make_planet(mono=True); mf, ms = make_frames(mt, n=100, seed=2); msrc = ArraySource(mf, True)
rmono = run(M.StackConfig(method="map", ap_size=48), msrc)
ok(rmono["mono"] and rmono["image"].shape == (160, 200, 3) and np.array_equal(rmono["image"][..., 0], rmono["image"][..., 2]), "mono recording -> mono result (3 equal channels for the pipeline)")
ok(mse_vs_truth(rmono["image"], mt)[0] < mse_vs_truth(run(M.StackConfig(method="global"), msrc)["image"], mt)[0], "MAP beats global on mono data too")
# ---------- raw Bayer SER end to end ----------
tmp = tempfile.mkdtemp(prefix="b17ms_")
POS = {"RGGB": {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}}
def mosaic(rgb):
    m = np.zeros(rgb.shape[:2], np.float32)
    for (r, c), ch in POS["RGGB"].items(): m[r::2, c::2] = rgb[r::2, c::2, ch]
    return m
F.write_ser(f"{tmp}/p.ser", np.stack([(mosaic(f) * 65535).astype(np.uint16) for f in frames[:80]]), "RGGB", 16)
sser = F.open_source(f"{tmp}/p.ser")
rser = run(M.StackConfig(method="map", ap_size=48), sser)
e_ser = mse_vs_truth(rser["image"], truth)[0]
ok(not rser["mono"] and sser.decode == "bayer" and e_ser < e_single, f"raw Bayer SER -> demosaic -> MAP stack beats one frame (MSE {e_ser:.5f}, colour kept: R/B ratio {rser['image'][...,0].sum()/rser['image'][...,2].sum():.2f})")
ok(1.4 < rser["image"][..., 0].sum() / rser["image"][..., 2].sum() < 1.9, "colour balance of the Bayer result matches the planet (R:B about 1.67)")
mser = F.open_source(f"{tmp}/p.ser", color="mono"); rm2 = run(M.StackConfig(method="global"), mser); ok(rm2["mono"], "the same SER can be stacked as mono")
# ---------- phase correlation accuracy ----------
rng = np.random.default_rng(7); base = cv2.GaussianBlur(rng.standard_normal((6, 64, 64)).astype(np.float32), (0, 0), 2.0) if False else np.stack([cv2.GaussianBlur(rng.standard_normal((64, 64)).astype(np.float32), (0, 0), 2.0) for _ in range(6)])
pc = M.PhaseCorr(base, 12); true = rng.uniform(-6, 6, (6, 2)).astype(np.float32)
moved = np.stack([M.shift_image(base[i], -true[i, 0], -true[i, 1]) for i in range(6)])    # content displaced by +true
s, conf = pc.shifts(moved)
ok(np.abs(s - true).max() < 0.3 and np.abs(s - true).mean() < 0.12 and conf.min() > 6, f"phase correlation recovers sub-pixel shifts (max error {np.abs(s-true).max():.3f} px, mean {np.abs(s-true).mean():.3f}, min z-score {conf.min():.0f})")
ok(np.abs(pc.shifts(base)[0]).max() < 0.05, "identical patches -> zero shift")
# ---------- grid ----------
ref = luma_of(truth); g = M.make_ap_grid(ref, 48, 0.5, 0.10)
ok(0 < g.count < g.active.size and (g.x0[0], g.y0[0]) == (0, 0) and g.x0[-1] == 200 - 48 and g.y0[-1] == 160 - 48, f"AP grid covers the frame; dark background points dropped ({g.count} of {g.active.size})")
corner = g.active[0, 0]; ok(not corner, "an AP in the black corner is inactive")
filled = M._fill_grid(np.array([[0, 0, 0], [0, 5, 0], [0, 0, 0]], np.float32), np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], bool))
ok(np.allclose(filled, 5.0), "invalid grid cells are filled from valid neighbours")
# ---------- control: progress, cancel, edge cases, validation ----------
class Ctx:
    def __init__(self, cancel_after=None): self.p = []; self.msgs = []; self.n = 0; self.cancel_after = cancel_after
    def log(self, m): self.msgs.append(m)
    def progress(self, f): self.p.append(f)
    def check(self):
        self.n += 1
        if self.cancel_after is not None and self.n > self.cancel_after: raise M.StackCancelled()
c = Ctx(); run(M.StackConfig(method="map", ap_size=48), ctx=c)
ok(c.p[-1] == 1.0 and all(0 <= x <= 1 for x in c.p) and len(c.msgs) >= 3, f"progress reaches 100 % and the log reports the passes ({len(c.msgs)} messages)")
try: run(M.StackConfig(method="map"), ctx=Ctx(cancel_after=15)); ok(False, "cancel")
except M.StackCancelled: ok(True, "cancelling raises StackCancelled promptly")
one = ArraySource(frames[:1], False)
for n_ in (1, 2):
    r = run(M.StackConfig(method="map"), ArraySource(frames[:n_], False)); ok(r["image"].shape == (160, 200, 3) and np.isfinite(r["image"]).all(), f"{n_}-frame recording does not crash (falls back to the global stack)")
blank = ArraySource([np.zeros((60, 80, 3), np.float32)] * 6, False)
r = run(M.StackConfig(method="map"), blank); ok(np.isfinite(r["image"]).all() and r["image"].max() == 0, "all-black frames: finite black result")
r = run(M.StackConfig(method="map", min_bright=1.0), src); ok(r["ap_count"] == 0 or r["ap_count"] < 5, "an impossible brightness threshold falls back gracefully")
cv = M.StackConfig(method="weird", align="x", keep_pct=500, prefilter_pct=-3, ap_size=7, ap_overlap=3, workers=-1, search=999, quality="q").validate()
ok(cv.method == "map" and cv.align == "planet" and cv.keep_pct == 100 and cv.prefilter_pct == 5 and cv.ap_size == 16 and cv.ap_overlap == 0.9 and cv.workers >= 1 and cv.search <= 7 and cv.quality == "laplace", "StackConfig.validate clamps every field")
print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED:\n  " + "\n  ".join(FAILS))
sys.exit(1 if FAILS else 0)
