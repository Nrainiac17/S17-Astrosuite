# ß17-Astrosuite  (version 2.0.0)

**An all comprehensive liquid-mirror astrophotography suite boasting salient features of Planetary / lunar / solar stacking combined with DeepRFT restoration and liquid-mirror simulator in one entire AppImage.**

**Note: The appimage was built in an arch environment dating 18/12/2026, you have been cautioned about dependency version inconsistencies, though its not a lot to worry about.**

The name is spelled with the German eszett. The AppImage *file* is called `ss17-Astrosuite-x86_64.AppImage`

| | |
|---|---|
| **Tab 1** | Stacker: Classic star/pinhole stacker, **Global alignment**, **Multi-point alignment (MAP)**; SER / AVI / image folders; mono, RGB and raw Bayer; 8/16 bit; multi-core |
| **Tabs 2-3** | Ghost Calibrator, DeepRFT Deconvolver (your existing pipeline) |
| **Tab 4** | Liquid Mirror Simulator: seven liquids, ghost (oil surface) and master (vinyl) images |
| **Look** | glass theme with **light and dark mode** (live switch, follows the desktop), classic 3D theme, plain theme |
| **Stack** | standalone Python 3.12 + Tkinter, CPU-only PyTorch, `opencv-python-headless`, numpy, astropy. No Qt, no CUDA |
| **Target** | x86_64 Linux (built for Arch Linux), AppImage |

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
app.py                 changed   tab 4, themes, splash, menu, status bar, --sim, --sim-report, --theme/--tint/--opacity
build_appimage.sh      changed   bundles the new modules, new output name, new smoke tests
lmt_core.py            new       liquid-mirror optics (numpy only, no GUI)
liquid_mirror_tk.py    new       the Tkinter simulator tab
retro_theme.py         new       the classic late-90s / early-2000s look (Tkinter only)
glass_theme.py         new       the modern glass look, the default (Tkinter + numpy + OpenCV)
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

## Stacking planets, Moon and Sun (AutoStakkert-style)

Tab 1 (and `--stack ... --engine`) now has three engines:

| engine | what it does |
|---|---|
| **Classic** | your original star / pinhole stacker (centroid or phase alignment, sigma-based frame rejection) |
| **Global** | every frame is aligned as a whole (planet centre of gravity, or surface correlation for the Moon/Sun); the best `Keep %` are averaged |
| **Multi-point (MAP)** | a grid of small alignment points (APs) over a reference image. For every frame and every AP the local shift and local sharpness are measured; each AP keeps its own best frames, and the result is rebuilt from smoothly warped frames blended with per-AP windows. Seeing distortions across a wide field are corrected locally |

* **Recordings**: `.ser` (all SER layouts, 8/16 bit, either byte order even when the header flag is wrong, truncated
  files are handled), video (`.avi .mp4 .mov .mkv`), folders of `.png .tif .jpg .bmp .fits`.
* **Colour**: Auto (from the file), Mono, RGB, or **raw Bayer** RGGB / BGGR / GRBG / GBRG (from the SER header or chosen
  by hand; mosaics stored in mono AVI/TIFF/PNG work too). Mono recordings are stacked as mono (faster).
* **Speed**: a reader thread with bounded read-ahead feeds a thread pool (OpenCV and numpy's FFT release the GIL);
  all alignment points of a frame are correlated in one batched FFT; decoded frames are kept in a RAM cache
  (`Buffer MB`) so later passes do not re-read the file. `Workers` = 0 uses every core.
* **Options**: keep % per point, AP size (16-256 px), AP overlap, minimum brightness, pre-filter %, Laplacian or
  gradient sharpness, brightness normalisation, planet vs surface alignment.
* **Command line**:
  `ss17-Astrosuite --stack jupiter.ser --engine map --ap-size 48 --keep-pct 25 --out ./res`
  (also `--color`, `--bayer`, `--target`, `--min-bright`, `--workers`, `--buffer-mb`, `--ap-overlap`).

Measured on synthetic seeing-distorted recordings (ground truth known): error of the best single frame 0.0058,
average of everything 0.0031, global top 25 % 0.0017, **MAP 0.0010** (about 45 % lower than global). On the machine
used for development (one core) threading could not be benchmarked; the multi-core path is tested for identical results.

## Liquids

Seven liquids, each with refractive index (which sets the Fresnel surface reflectivity = the ghost brightness),
density and viscosity:

| liquid | n | surface reflectivity | viscosity | note |
|---|---|---|---|---|
| Silicone oil 5k cSt (default) | 1.40 | 2.80 % | 5000 cSt | your oil |
| Silicone oil 100 cSt | 1.403 | 2.81 % | 100 | settles fast |
| Silicone oil 10k cSt | 1.403 | 2.81 % | 10 000 | slow |
| Silicone oil 50k cSt | 1.403 | 2.81 % | 50 000 | very slow (minutes to hours) |
| Water | 1.333 | 2.04 % | 1 | evaporates, meniscus at the rim |
| Glycerin | 1.473 | 3.66 % | ~1100 | hygroscopic |
| Cooking oil | 1.47 | 3.62 % | ~65 | varies with the oil, oxidises |

Values are typical handbook numbers at about 20 C; real batches and temperature change them (viscosity most).
The liquid changes the ghost brightness, the master focus (the curvature that gives a 2.5x master focus is 0.571 for
the 5k oil but 0.550 for water) and the **settling time scale** shown in the readout: the slower of thin-film
redistribution (3 nu R^2 / g h^3) and Ekman spin-up (h / sqrt(nu Omega)). It is an order-of-magnitude estimate, not a
prediction.

## Light and dark mode

The glass theme has a real light and a real dark palette for each tint (blue, teal, graphite): glass buttons,
banner, splash, tables, menus, drop-downs and the simulator's read-outs are all re-drawn for the mode.
**View > Appearance** (Light / Dark / Auto) or **Ctrl+M** switches live, without a restart. Auto follows the desktop
(GTK / GNOME / KDE settings). The choice is remembered in `~/.config/cosmothon/ui.json`.
`--mode light|dark|auto` or `COSMOTHON_MODE` override it. Text contrast is checked in the tests (body text 12-15:1,
secondary text and button labels at least 4.5:1, white banner text about 3:1 at the worst pixel).

---

## The glass look (default)

Tkinter has no blur and no translucent widgets, so the glass is built the way Vista/Win7-era skins were: images
generated at start-up (numpy + OpenCV, both already in the bundle) are fed to ttk.

* **Glossy buttons**: rounded, with a specular highlight on the upper half and a crisp "horizon", a soft glow at the
  bottom edge, and separate hover (bluer), pressed (inset) and disabled states.
* **Glass banner** with a gradient, a gloss band and a diagonal sheen; the same glass on the splash screen, whose
  progress bar is a glossy glass bar.
* Soft blue-grey window, white fields, roomy table rows, flat tabs with the selected tab raised to the panel colour.
* **Modern fonts**: the first installed of Inter, Segoe UI, SF Pro Text, Noto Sans, Cantarell, Open Sans, Roboto,
  Ubuntu, Source Sans, then DejaVu Sans / Liberation Sans, at 10 pt.
* Menu bar, status bar, About box and shortcuts as in the classic look; **light and dark mode** (see above).
* The ray diagrams keep their dark "instrument display" canvases.

Options: `--tint blue|teal|graphite` (accent colour), `--opacity 0.9` (a see-through window; needs a compositing
desktop and is clamped to 0.55-1.0), `--theme retro` or `--theme clam` for the other looks. Environment variables
`COSMOTHON_THEME`, `COSMOTHON_TINT`, `COSMOTHON_OPACITY` set the defaults. If the images cannot be created (a Tk
without PNG support), buttons fall back to a flat style; if a theme module cannot be imported the app falls back
glass -> retro -> clam. The app always starts.

Fonts on Arch: `sudo pacman -S inter-font noto-fonts` (or `ttf-roboto`, `ttf-opensans`, `cantarell-fonts`), then
restart the app. `fc-list | grep -i inter` shows what is installed.

---

## The classic look

The whole application now wears a late-90s / early-2000s desktop style, with no new dependency:

* Windows-2000-style grey 3D controls: raised buttons that sink when pressed, grooved group boxes, sunken fields and
  tables, classic tabs, navy selection.
* A navy-to-sky **gradient title banner** with a small dish logo and the version.
* A real **menu bar**: File (choose / open the output folder, Exit), View (the four tabs), Help (Quick start, About).
  Shortcuts: **Ctrl+1..4** tabs, **Ctrl+O** output folder, **Ctrl+R** open results, **Ctrl+Q** exit, **F1** quick start.
* A three-panel sunken **status bar** (what the current tab does | output folder | CPU / version).
* A **splash screen** with a segmented progress bar while the interface is built.
* The simulator's ghost / master read-outs use darker amber and teal so they stay readable on the grey window.

`--theme clam` gives back the previous plain look, `--no-splash` (or `COSMOTHON_NO_SPLASH=1`) skips the splash, and
`COSMOTHON_THEME=clam` makes the plain look the default. If any part of the styling fails, the application still starts.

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

appearance (new)
  --theme glass|retro|clam    modern glass look (default), classic 3D look, or the plain ttk look
  --tint blue|teal|graphite   accent colour of the glass theme
  --opacity 0.55-1.0          window opacity (see-through glass on a compositing desktop)
  --no-splash                 skip the start-up splash screen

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
  retro_theme.py             classic look: palette, banner, menu bar, status bar, splash, About box
  glass_theme.py             glass look: generated glossy images, light/dark palettes, fonts, banner, splash, About box
  frame_io.py                readers: SER / video / image folders; mono, RGB, raw Bayer; 8/16 bit
  multistack.py              global + multi-point (MAP) stacking engine, multi-core, RAM cache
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
python tests_sim/test_retro_theme.py  # classic theme, banner, splash, menu, About box
python tests_sim/test_glass_theme.py  # glass images (real numpy checks) and Tk wiring
python tests_sim/test_modes.py        # light/dark: palettes, contrast, live switch, preferences, system detection
python tests_sim/test_name.py         # the name with the eszett: encoding safety, glyphs in real fonts
python tests_sim/test_frame_io.py     # SER / video / images, mono / RGB / raw Bayer (44 checks)
python tests_sim/test_multistack.py   # global + MAP stacking on synthetic recordings
python tests_sim/test_stack_cli.py    # the real command line, end to end
python tests_sim/test_launch_gui.py   # launch_gui(): splash, chrome and every fallback (numpy + opencv)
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
| `Tcl/Tk libraries missing in standalone Python` while building | newer python-build-standalone ships Tcl/Tk 9 (`tcl9.0`, `tk9.0`) instead of 8.6; this build script accepts both. If it still fails it prints what it found under `AppDir/usr/python`; send that listing |
| `host paths on sys.path: ['/nonexistent']` in the isolation guard | the old guard set `PYTHONPATH` and never unset it (Python honours it even for missing folders); the guard now scrubs the environment exactly like `AppRun` does |
| `model_deeprft.py not found` while building | put the build folder inside your project, or set `COSMOTHON_SRC=/path/to/project` |
| simulator tab missing, note on stderr | `lmt_core.py` / `liquid_mirror_tk.py` were not copied next to `app.py` before the build |
| master rays "lost" message in the diagram | at high RPM or with a flat sheet some edge rays hit the dish wall or are totally internally reflected; expected |
| image-quality tab says "on-axis only" | set the field angle to 0 (and the dish must be rotating) |

---

## Limits and verification status

**Not modelled in the simulator:** Fresnel losses at the oil refractions beyond the stated reflectivities, surface
tension, dish wall height, diffraction and seeing. Liquid properties are typical values.

**Verified in development** (no real Tk, no GPU, no network): the stacking engine against synthetic recordings with known
ground truth (mono, RGB, raw Bayer SER, 8/16 bit, both byte orders), the readers, the liquids, the two theme modules and
the light/dark switching (images as real arrays, contrast measured, Tk wiring against a fake tkinter), the name handling,
the modified command line end to end, `launch_gui()` building four tabs, shell syntax of the build script.

**Not verified in development:** real Tk rendering of the themes and of the new Stacker controls, the AppImage build
itself (needs network, your weights and `model_deeprft.py`), the DeepRFT stages (torch is not installed there),
multi-core speed-up (one core available), and real recordings from real cameras.

**Not implemented yet** (asked for, not built): the mirror library with per-mirror fine-tuning of the model, the
fine-tune prompt when the liquid changes, and the Ray Optics web simulator's copy of the liquid list.
