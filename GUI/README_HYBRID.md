# Cosmothon AstroSuite - Hybrid (DeepRFT pipeline + Liquid Mirror Simulator)

One AppImage, two feature sets:

| tab | what it does |
|---|---|
| 1. Burst Stacker, 2. Ghost Calibrator, 3. DeepRFT Deconvolver | your existing pipeline, unchanged |
| **4. Liquid Mirror Simulator** | rotating-dish parabola, 2.8 % oil ghost vs 85 % vinyl master image, vinyl curvature, image quality, design tables |

The simulator is numpy + Tkinter only, so the bundle keeps your lean stack (standalone Python, CPU torch,
opencv-python-headless, no Qt) and adds no dependency.

## Install into your project

Copy these four files over the ones next to your current `build_appimage.sh` (same folder as the old `app.py`):

    app.py                 (changed: tab 4, --sim, --sim-report, simulator core in --selftest)
    build_appimage.sh      (changed: bundles the two new modules, new output name, new smoke tests)
    lmt_core.py            (new: liquid-mirror optics, numpy only)
    liquid_mirror_tk.py    (new: the Tkinter tab)

`patches/` holds the diffs against your originals if you prefer to review or apply them (`patch -p1`).

    ./build_appimage.sh            # -> Cosmothon-AstroSuite-Hybrid-x86_64.AppImage

Everything else about the build (uv, standalone Python, CPU torch, weights copied from the parent folder,
read-only copies, guards, smoke tests) is untouched. Two smoke tests were added: a headless simulator report, and
the simulator optics self-test inside `--selftest`.

## New command-line options

    Cosmothon-AstroSuite-Hybrid-x86_64.AppImage --sim                      # GUI, opens on tab 4
    Cosmothon-AstroSuite-Hybrid-x86_64.AppImage --sim-report --rpm 30      # headless report
        [--dish-diameter M] [--vinyl flat|concave|floating] [--kappa K] [--oil-depth-mm MM]

The desktop launcher also gets a "Liquid Mirror Simulator" action (right-click the icon).

## Tab 4 in short

* Left: RPM (rounds per minute) slider, dish diameter, gravity, liquid (5k silicone oil: n = 1.40, 2.8 %), oil depth;
  vinyl position (under the oil / floating), shape (flat = plano-concave, concave = concavo-concave), curvature,
  reflectivity; light source (collimated or point, field angle, beam width).
* "Master focus = ghost x [2.5]" + *Set curvature* solves the vinyl curvature for a real master focus at that ratio.
* Ray diagram: wheel zoom, drag pan, double-click fit. Magenta filled square = ghost focus, hollow square = master
  focus (below the dish when virtual). *Ray visibility* is display-only.
* Image quality: encircled energy, RMS, r80, angular blur at each image's best-focus plane.
* Design tables: f and bowl depth vs RPM; f and blur vs vinyl curvature (double-click a row to apply it).
* Exports: settings JSON, diagram PNG, scene JSON for the Ray Optics simulator.
* Readout line "Seen at the master focal plane, the ghost is ...": where the 2.8 % ghost lands on a detector placed at
  the master's best focus. Compare it with what the Ghost Calibrator measures on real frames: a compact ghost
  of a few percent at a small offset points to a sheet that follows the oil (floating, or curvature near 1); a
  curvature of 4/7 spreads the ghost into a huge, faint halo instead.

## Tests (no Tk needed)

    python tests_sim/test_lmt_core.py     # optics, ~50 checks (numpy only)
    python tests_sim/test_sim_tab.py      # the Tk tab logic against a fake tkinter (needs numpy + opencv)
    python app.py --sim-report            # headless report

## What was and was not verified

Verified here: the optics core, the drawing primitives (rendered with OpenCV and inspected), the tab logic against a
fake tkinter, the CLI of the modified `app.py`, `launch_gui()` building four tabs against a fake Tk, and shell syntax.
NOT run here: real Tk drawing, the AppImage build itself (needs network, your weights and `model_deeprft.py`), and
the DeepRFT stages (torch is not installed in the sandbox).
