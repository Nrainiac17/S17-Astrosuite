# Cosmothon AstroSuite - Hybrid

**Liquid-mirror-telescope pipeline + simulator in one AppImage.**

| | |
|---|---|
| **Tabs 1-3** | Burst Stacker -> Ghost Calibrator -> DeepRFT Deconvolver (your existing pipeline, unchanged) |
| **Tab 4** | Liquid Mirror Simulator: a spinning dish of 5k silicone oil with a reflective vinyl sheet, showing the 2.8 % oil **ghost** image and the 85 % vinyl **master** image |
| **Stack** | standalone Python 3.12 + Tkinter, CPU-only PyTorch, `opencv-python-headless`, numpy, astropy. No Qt, no CUDA |
| **Target** | x86_64 Linux (built and tested for Arch Linux), AppImage |

The simulator needs only numpy and Tkinter, so it adds no dependency to your build.

---

## Contents

1. [Quick start](#quick-start)
2. [Using the app](#using-the-app)
3. [Command line](#command-line)
4. [The liquid mirror model](#the-liquid-mirror-model)
5. [Project layout](#project-layout)
6. [Tests](#tests)
7. [Troubleshooting](#troubleshooting)
8. [Limits and verification status](#limits-and-verification-status)

---

## Quick start

### Build the AppImage

Put these four files in the folder that holds your current `build_appimage.sh` (they replace / sit next to the old ones):

```
app.py                 changed   tab 4, --sim, --sim-report, simulator core in --selftest
build_appimage.sh      changed   bundles the new modules, new output name, new smoke tests
lmt_core.py            new       liquid-mirror optics (numpy only, no GUI)
liquid_mirror_tk.py    new       the Tkinter simulator tab
```

Then:

```bash
./build_appimage.sh                # -> Cosmothon-AstroSuite-Hybrid-x86_64.AppImage
./build_appimage.sh --clean        # wipe ./.cache, AppDir and the old AppImage first
./build_appimage.sh --skip-smoke   # skip the post-build smoke tests
```

The build is otherwise exactly your original: it needs `bash`, `curl` or `wget`, `tar` and network access on the
first run (downloads are cached in `./.cache`). It copies `model_deeprft.py` and `checkpoints/*.pth` from the
folder **above** the build folder (override with `COSMOTHON_SRC=/path/to/project`). Other environment variables:
`PY_VERSION` (default 3.12) and `APPIMAGE_COMP` (`zstd|xz|gzip`).

New in the build:

* preflight checks that `lmt_core.py` and `liquid_mirror_tk.py` are present,
* both modules are copied into the AppDir and byte-compiled with the rest,
* the desktop file gets a **Liquid Mirror Simulator** action (right-click the launcher icon),
* two extra smoke tests on the packaged binary: a headless simulator report, and the simulator optics self-test
  (inside `--selftest`).

The `patches/` folder contains unified diffs of both changed files against your originals (`patch -p1`).

### Run

```bash
./Cosmothon-AstroSuite-Hybrid-x86_64.AppImage            # GUI, tabs 1-4
./Cosmothon-AstroSuite-Hybrid-x86_64.AppImage --sim      # GUI, opens on the simulator tab
APPIMAGE_EXTRACT_AND_RUN=1 ./Cosmothon-AstroSuite-Hybrid-x86_64.AppImage   # no FUSE 2 installed
```

Outputs of the pipeline go to `~/Cosmothon_Results` by default (never inside the read-only AppImage mount).

### Run from source (development)

```bash
python app.py --sim                 # needs tkinter, numpy, opencv-python-headless (+ torch, astropy for tabs 1-3)
python app.py --sim-report          # needs only numpy and opencv
```

---

## Using the app

### Tabs 1-3: the pipeline

Unchanged. Stack a burst, measure the ghost (dx, dy, ratio), then run DeepRFTAstro tiled restoration. The output
folder row at the top of the window is shared by all tabs, including the simulator's file dialogs.

### Tab 4: Liquid Mirror Simulator

**Left panel (controls)**

| group | controls |
|---|---|
| Dish and liquid | **Rounds per minute** slider (0-120), dish diameter (m), gravity, liquid (5k silicone oil, n = 1.40, 2.8 % surface reflectivity), oil depth at the center (mm) |
| Reflective vinyl sheet | position (*under the oil* / *floating on the oil*), shape (*flat* = plano-concave, *concave* = concavo-concave), **curvature** (0 = flat ... 1 = same as the oil), reflectivity (default 85 %), "only sees light not reflected by the oil" |
| Light source | collimated (distant star) or point source, field angle, beam width, source height, number of rays |
| Settings and export | reset, save/load settings (JSON), export diagram (PNG), export a scene for the Ray Optics simulator |

**Master focus = ghost x [ ] + Set curvature** solves the vinyl curvature for a *real* master focus at that multiple of
the ghost focal length (2.5 by default, which is the physical value `g / (2(n-1)w^2)` for n = 1.40).

**Right panel**

* **Ray diagram** - incident rays (grey), ghost rays (amber, 2.8 %), master rays (cyan, 85 %), the oil and vinyl
  surfaces, the dish walls. Mouse wheel zooms, drag pans, double-click fits the view. Magenta **filled square = ghost
  focus**, **hollow square = master focus** (below the dish when virtual, with dashed back-extensions).
  *Ray visibility* only changes how the dim ghost rays are displayed; 1.0 is true brightness.
* **Image quality** - encircled energy of each image at its own best-focus plane (on-axis): RMS radius, r50/r80 radius,
  angular blur in arcseconds, share of the light in each image.
* **Design tables** - focal length, f/# and bowl depth against RPM; master focal length and blur against vinyl
  curvature (double-click a row to apply it). Calculators turn a wanted focal length or f/# into an RPM.

**Readout under the diagram** gives omega, bowl depth, both focal lengths (real/virtual), and a line unique to the
hybrid: *"Seen at the master focal plane, the ghost is defocused to a disk of r80 = ..."*. That is where the 2.8 %
ghost lands on a detector placed at the master image's best focus, and how much of the master's light it carries
(3.29 % = 2.8 / 85). Compare it with what the Ghost Calibrator measures on real frames:

| simulated ghost at the master plane | what it implies |
|---|---|
| compact (millimeters), a few percent | the sheet follows the oil surface (floating, or curvature near 1) |
| a huge, faint halo (decimeters) | master and ghost foci are far apart (e.g. curvature 4/7): the ghost is effectively invisible |

---

## Command line

```
Cosmothon-AstroSuite-Hybrid-x86_64.AppImage [mode flags] [options]

pipeline (unchanged)
  --stack FOLDER|VIDEO        stage 1: burst stacker
  --measure-ghost IMAGE       stage 2: ghost calibrator
  --infer IMAGE               stage 3: DeepRFTAstro restoration
  --weights base|empirical|FILE.pth   --tile N   --overlap N   --device auto|cpu|cuda
  --out DIR   --selftest   --gui   --version

simulator (new)
  --sim                       open the GUI on the simulator tab
  --sim-report                print a report and exit
  --rpm RPM                   rotation speed, rounds per minute        (default 30)
  --dish-diameter M           dish diameter in meters                  (default 1)
  --vinyl flat|concave|floating                                        (default concave)
  --kappa K                   concave vinyl curvature, 0..1            (default 4/7)
  --oil-depth-mm MM           oil depth at the dish center             (default 3)
```

Example:

```console
$ Cosmothon-AstroSuite-Hybrid-x86_64.AppImage --sim-report --rpm 20 --vinyl flat
Liquid mirror simulation
  dish 1.000 m at 20.00 RPM  (omega = 2.094 rad/s, g = 9.81 m/s^2)
  bowl depth 55.89 mm, oil depth at center 3.00 mm
  liquid Silicone oil (5k cSt) (n = 1.40); vinyl: flat sheet under the oil
Ghost focus  : 1.118 m (f/1.12), 2.8 % of the light
Master focus : -2.797 m (VIRTUAL, below the dish), 85.0 % of the light
  ...
```

`--selftest` now also runs the simulator's optics self-test before the pipeline's synthetic burst test.

---

## The liquid mirror model

A 2D slice through the rotation axis; every ray is traced exactly (vector Snell's law), so aberrations are included.

**Rotating liquid.** A dish spinning at omega = 2 pi RPM / 60 has a parabolic surface `y = omega^2 x^2 / (2g)`.
As a mirror its focal length is

```
f_ghost = g / (2 omega^2)          doubling the RPM quarters f
```

**Ghost image (2.8 %).** The oil surface itself reflects the Fresnel fraction `((n-1)/(n+1))^2 = 2.8 %` of the light
(n = 1.40) and acts as that pure parabolic mirror. On axis a parabola is a perfect point focus, so the ghost is
perfectly sharp.

**Master image (85 %).** The vinyl sheet lies under the oil, so the light is refracted into the oil, reflected by
the sheet and refracted back out. In the thin-oil limit, with `kappa` the sheet's curvature as a fraction of the
oil surface's curvature:

```
f_master = f_ghost / (n kappa - (n - 1))
```

| vinyl | kappa | master focus (20 RPM, 1 m dish; ghost 1.118 m) |
|---|---|---|
| flat (plano-concave oil lens) | 0 | **virtual**, -2.797 m = `-g / (2(n-1) omega^2)`: the master rays *diverge* |
| concave | (n-1)/n = 0.286 | parallel exit rays |
| concave (**default**) | 4/7 = 0.571 | **real**, +2.795 m = `g / (2(n-1) omega^2)`, 2.5 x the ghost focus |
| concave | 1 | real, 1.115 m, same as the ghost focus |
| floating on the oil | - | pure mirror, same as the ghost focus (shifted by the oil depth) |

A flat sheet under a bowl-shaped oil surface is a diverging lens (thicker at the rim) and the double pass off the flat
sheet doubles that power, which is why a telescope needs a *curved* sheet. The tables and the *Set curvature* button
let you pick the curvature; image sharpness varies a lot with it (at 20 RPM, kappa about 0.7 is far sharper than 4/7).

---

## Project layout

```
cosmothon-hybrid/
  app.py                     pipeline + CLI + GUI shell (tabs 1-4)
  lmt_core.py                simulator optics: tracing, focus, image quality, report, scene export
  liquid_mirror_tk.py        simulator tab: drawing primitives, Tk + OpenCV renderers, controls
  build_appimage.sh          builds the hybrid AppImage
  patches/                   app.py.patch, build_appimage.sh.patch (against your originals)
  tests_sim/                 test_lmt_core.py, test_sim_tab.py, fake_tk/ (a stand-in for tkinter)
  README.md                  this file
```

`lmt_core.py` has no GUI code. `liquid_mirror_tk.py` turns the optics into backend-independent drawing primitives
that are painted on a Tk canvas or rasterised with OpenCV (PNG export), so what Tk draws can be checked without Tk.
The simulator tab is optional: if its modules are missing, tabs 1-3 still start and print a note.

---

## Tests

No Tk is needed:

```bash
python tests_sim/test_lmt_core.py     # optics (about 50 checks, numpy only)
python tests_sim/test_sim_tab.py      # the tab's logic against a fake tkinter (numpy + opencv)
python app.py --sim-report            # headless report
```

`test_lmt_core.py` covers the formulas (`g/2w^2`, the thin-oil master formula against the exact trace, the 2.5x ratio at
every RPM), brightness (2.8 % / 85 %), flat dish, wall loss and total internal reflection, best-focus analysis,
and the report. `test_sim_tab.py` drives every control, table, dialog, zoom/pan and the PNG export.

---

## Troubleshooting

| symptom | fix |
|---|---|
| `Cannot open a display` / tab does not appear | Tkinter needs X11. On Wayland (Hyprland, Sway, GNOME, KDE) enable XWayland. Headless use: the CLI flags |
| `libfuse.so.2` error when starting the AppImage | `sudo pacman -S fuse2`, or `APPIMAGE_EXTRACT_AND_RUN=1 ./...AppImage` |
| `model_deeprft.py not found` while building | put the build folder inside your project, or set `COSMOTHON_SRC=/path/to/project` |
| simulator tab missing, note on stderr | `lmt_core.py` / `liquid_mirror_tk.py` were not copied next to `app.py` before the build |
| master rays "lost" message in the diagram | at high RPM or with a flat sheet some edge rays hit the dish wall or are totally internally reflected; expected |
| image-quality tab says "on-axis only" | set the field angle to 0 (and the dish must be rotating) |

---

## Limits and verification status

**Not modelled:** Fresnel losses at the oil refractions beyond the stated 2.8 % / 85 % reflectivities, oil spin-up
time (5k oil takes a long time to reach the paraboloid), surface tension, dish wall height, diffraction and seeing.

**Verified in development:** the optics core (about 50 checks, cross-checked against an independent ray trace and the
thin-oil formula), the drawing primitives (rendered with OpenCV and inspected), the tab logic against a fake tkinter,
the modified `app.py` command line, `launch_gui()` building four tabs against a fake Tk, and shell syntax of the build
script.

**Not verified in development:** real Tk rendering, the AppImage build itself (it needs network access, your weights and
`model_deeprft.py`), and the DeepRFT stages. If the build or the window misbehaves, the first error message is what
is needed.
