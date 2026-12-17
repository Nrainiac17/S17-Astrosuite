"""frame_io: SER (mono / Bayer / RGB, 8 and 16 bit, both byte orders), video, image sequences, Bayer decoding."""
import sys, os, tempfile, struct
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, cv2
import frame_io as F

FAILS = []
def ok(c, m):
    print(("PASS  " if c else "FAIL  ") + m)
    if not c: FAILS.append(m)
tmp = tempfile.mkdtemp(prefix="b17io_")
H, W = 48, 64
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
RGB = np.stack([0.5 + 0.4 * np.sin(xx / 9), 0.5 + 0.4 * np.sin(yy / 7 + 1), 0.5 + 0.4 * np.sin((xx + yy) / 11 + 2)], -1).astype(np.float32)
POS = {"RGGB": {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}, "BGGR": {(0, 0): 2, (0, 1): 1, (1, 0): 1, (1, 1): 0},
       "GRBG": {(0, 0): 1, (0, 1): 0, (1, 0): 2, (1, 1): 1}, "GBRG": {(0, 0): 1, (0, 1): 2, (1, 0): 0, (1, 1): 1}}
def mosaic(rgb, pat):
    m = np.zeros(rgb.shape[:2], np.float32)
    for (r, c), ch in POS[pat].items(): m[r::2, c::2] = rgb[r::2, c::2, ch]
    return m
inner = lambda a: a[4:-4, 4:-4]
err = lambda a, b: float(np.abs(inner(a) - inner(b)).mean())

# ---------- Bayer decoding: all four layouts, 8 and 16 bit ----------
for pat in F.BAYER_PATTERNS:
    m = mosaic(RGB, pat)
    e8 = err(F.debayer((m * 255).astype(np.uint8), pat), RGB); e16 = err(F.debayer((m * 65535).astype(np.uint16), pat), RGB)
    wrong = [err(F.debayer((m * 255).astype(np.uint8), q), RGB) for q in F.BAYER_PATTERNS if q != pat]
    ok(e8 < 0.006 and e16 < 0.006 and min(wrong) > 5 * e8, f"debayer {pat}: error {e8:.4f} (8-bit) {e16:.4f} (16-bit); wrong layouts are >=5x worse")
ok(F.debayer(mosaic(RGB, "RGGB"), "RGGB").dtype == np.float32, "float mosaic accepted")
try: F.debayer(np.zeros((8, 8), np.uint8), "XXXX"); ok(False, "unknown pattern rejected")
except F.FrameError: ok(True, "unknown pattern rejected")

# ---------- SER: mono ----------
mono = (np.clip(RGB[..., 1], 0, 1)[None] * np.ones((5, 1, 1)) * np.linspace(0.6, 1, 5)[:, None, None])
m8 = (mono * 255).astype(np.uint8); m16 = (mono * 65535).astype(np.uint16)
F.write_ser(f"{tmp}/m8.ser", m8, "mono", 8)
s = F.open_source(f"{tmp}/m8.ser")
ok(s.n == 5 and s.mono and s.info.native == "mono" and s.info.bit_depth == 8 and s.read(2).shape == (H, W), "SER mono 8-bit: header, shape, mono mode")
ok(np.abs(s.read(3) - m8[3] / 255.0).max() < 1e-6, "SER mono 8-bit: pixel values exact")
for little in (True, False):
    for flag in (None, 0, 1):
        F.write_ser(f"{tmp}/m16.ser", m16, "mono", 16, little_endian=little, header_flag=flag)
        s = F.open_source(f"{tmp}/m16.ser")
        ok(np.abs(s.read(1) - m16[1] / 65535.0).max() < 2e-5, f"SER mono 16-bit {'little' if little else 'big'}-endian data, header flag {flag}: correct whatever the flag says")
F.write_ser(f"{tmp}/m12.ser", (m16 >> 4), "mono", 12)
s = F.open_source(f"{tmp}/m12.ser"); ok(np.abs(s.read(1) - (m16[1] >> 4) / 4095.0).max() < 2e-4, "SER mono 12-bit (right-aligned in 16) scaled by 2^12-1")
# ---------- SER: Bayer (all layouts) ----------
for pat in F.BAYER_PATTERNS:
    fr = np.stack([mosaic(RGB, pat)] * 3); F.write_ser(f"{tmp}/b_{pat}.ser", (fr * 255).astype(np.uint8), pat, 8)
    s = F.open_source(f"{tmp}/b_{pat}.ser")
    ok(s.info.native == "bayer" and s.info.bayer == pat and s.mode == "rgb" and err(s.read(0), RGB) < 0.006, f"SER raw Bayer {pat}: header pattern used, colour image decoded (err {err(s.read(0), RGB):.4f})")
    F.write_ser(f"{tmp}/b16_{pat}.ser", (fr * 65535).astype(np.uint16), pat, 16)
    ok(err(F.open_source(f"{tmp}/b16_{pat}.ser").read(1), RGB) < 0.006, f"SER raw Bayer {pat} 16-bit decodes")
s = F.open_source(f"{tmp}/b_RGGB.ser", bayer="BGGR"); ok(s.pattern == "BGGR" and err(s.read(0), RGB) > 0.02, "a manual pattern override is honoured (wrong one gives wrong colours)")
s = F.open_source(f"{tmp}/b_RGGB.ser", color="mono"); ok(s.mono and s.read(0).shape == (H, W) and abs(float(s.read(0).mean()) - float(F.luma(RGB).mean())) < 0.02, "Bayer recording as MONO = luminance of the decoded image")
# ---------- SER: RGB / BGR ----------
rgbs = np.stack([(RGB * 255).astype(np.uint8)] * 3)
F.write_ser(f"{tmp}/c.ser", rgbs, "rgb", 8); s = F.open_source(f"{tmp}/c.ser")
ok(s.info.native == "rgb" and not s.mono and np.abs(s.read(0) - RGB).max() < 0.005, "SER RGB 8-bit")
F.write_ser(f"{tmp}/c16.ser", (np.stack([RGB] * 3) * 65535).astype(np.uint16), "rgb", 16)
ok(np.abs(F.open_source(f"{tmp}/c16.ser").read(0) - RGB).max() < 2e-4, "SER RGB 16-bit")
F.write_ser(f"{tmp}/bgr.ser", rgbs[..., ::-1], "bgr", 8); ok(np.abs(F.open_source(f"{tmp}/bgr.ser").read(0) - RGB).max() < 0.005, "SER BGR is returned as RGB")
s = F.open_source(f"{tmp}/c.ser", color="mono"); ok(s.mono and s.read(0).ndim == 2, "colour recording as MONO -> grayscale")
# ---------- SER: robustness ----------
open(f"{tmp}/junk.ser", "wb").write(b"not a ser file" * 20)
try: F.open_source(f"{tmp}/junk.ser"); ok(False, "junk rejected")
except F.FrameError as e: ok("LUCAM-RECORDER" in str(e), "a non-SER file is rejected with a clear message")
data = open(f"{tmp}/m8.ser", "rb").read(); open(f"{tmp}/trunc.ser", "wb").write(data[:178 + 3 * H * W + 7])
s = F.open_source(f"{tmp}/trunc.ser"); ok(s.n == 3 and "header says 5" in s.info.note, "a truncated recording reports the frames it really has")
hdr = bytearray(data[:178]); hdr[18:22] = struct.pack("<i", 16); open(f"{tmp}/cmyk.ser", "wb").write(bytes(hdr) + data[178:])
try: F.open_source(f"{tmp}/cmyk.ser"); ok(False, "CMYK rejected")
except F.FrameError: ok(True, "unsupported sensor colour id rejected")
ok(len(list(F.open_source(f"{tmp}/m8.ser").frames([1, 3]))) == 2 and [i for i, _ in F.open_source(f"{tmp}/m8.ser").frames([4, 0])] == [4, 0], "frames(indices) random access")
hdrv = F.read_ser_header(f"{tmp}/m8.ser"); ok(hdrv["observer"] == "ss17" and hdrv["count"] == 5, "SER header fields (observer, count)")

# ---------- image sequences ----------
d = f"{tmp}/seq"; os.makedirs(d)
for i in range(4): cv2.imwrite(f"{d}/f{i:03d}.png", cv2.cvtColor((np.clip(RGB * (0.7 + 0.1 * i), 0, 1) * 65535).astype(np.uint16), cv2.COLOR_RGB2BGR))
s = F.open_source(d); ok(s.n == 4 and not s.mono and s.info.bit_depth == 16 and np.abs(s.read(0) - RGB * 0.7).max() < 2e-4, "folder of 16-bit colour PNGs, sorted, RGB order")
d2 = f"{tmp}/seqm"; os.makedirs(d2)
for i in range(3): cv2.imwrite(f"{d2}/g{i}.png", (np.clip(RGB[..., 1], 0, 1) * 65535).astype(np.uint16))
s = F.open_source(d2); ok(s.mono and s.n == 3 and s.read(0).shape == (H, W), "mono PNG sequence detected as mono")
d3 = f"{tmp}/seqb"; os.makedirs(d3)
for i in range(3): cv2.imwrite(f"{d3}/r{i}.png", (mosaic(RGB, "GRBG") * 65535).astype(np.uint16))
s = F.open_source(d3, color="bayer", bayer="GRBG"); ok(s.mode == "rgb" and err(s.read(1), RGB) < 0.006, "raw mosaic stored in mono PNGs + manual pattern -> colour")
ok(F.open_source(f"{d}/f000.png").n == 1, "a single image file opens as a 1-frame source")
# ---------- video ----------
vp = f"{tmp}/v.avi"; vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, H))
if vw.isOpened():
    for i in range(6): vw.write(cv2.cvtColor((np.clip(RGB * (0.7 + 0.05 * i), 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    vw.release(); s = F.open_source(vp)
    fr = [f for _, f in s.frames()]
    ok(len(fr) == 6 and not s.mono and fr[0].shape == (H, W, 3) and abs(float(fr[0].mean()) - float((RGB * 0.7).mean())) < 0.03, "AVI colour video: all frames, RGB order")
    ok(abs(float(s.read(2).mean()) - float((RGB * 0.8).mean())) < 0.03, "AVI random access read(i)")
    gp = f"{tmp}/g.avi"; vw = cv2.VideoWriter(gp, cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, H), False)
    if vw.isOpened():
        for i in range(4): vw.write((np.clip(RGB[..., 1], 0, 1) * 255).astype(np.uint8))
        vw.release(); sg = F.open_source(gp); ok(sg.mono and sg.read(0).ndim == 2, "gray AVI detected as mono")
else: print("SKIP  no MJPG video writer in this OpenCV build")
# ---------- errors ----------
for bad in (f"{tmp}/nope.ser", f"{tmp}/emptydir"):
    if bad.endswith("emptydir"): os.makedirs(bad)
    try: F.open_source(bad); ok(False, f"{os.path.basename(bad)} rejected")
    except F.FrameError: ok(True, f"{os.path.basename(bad)}: clear error")
try: F.open_source(f"{tmp}/c.ser", color="weird"); ok(False, "bad colour mode rejected")
except F.FrameError: ok(True, "bad colour mode rejected")
print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED:\n  " + "\n  ".join(FAILS))
sys.exit(1 if FAILS else 0)
