#!/usr/bin/env bash
# =============================================================================
# build_appimage.sh - builds ss17-Astrosuite-x86_64.AppImage  (the product is called "ß17-Astrosuite";
# the FILE name uses the ASCII transliteration ss17 so that shells and tools never trip over the ß)
#
# HYBRID: the DeepRFT pipeline (stack -> ghost -> DeepRFT, tabs 1-3) plus the Liquid Mirror Simulator (tab 4).
# The simulator is pure numpy + Tkinter, so it adds no dependencies and ~100 KB to the bundle.
#
# Self-contained + idempotent. Needs only: bash, curl (or wget), tar, and network access
# on the first run (downloads are cached in ./.cache, so re-runs are fast).
# It never touches system Python (PEP 668 safe) and never modifies the parent project:
# model_deeprft.py and checkpoints/*.pth are only COPIED from the folder above this one.
#
# Usage:   ./build_appimage.sh [--clean] [--skip-smoke]
# Env:     COSMOTHON_SRC=/path/to/project   (default: parent of this script's folder)
#          APPIMAGE_COMP=zstd|xz|gzip        (optional squashfs compression override)
#          PY_VERSION=3.12                   (standalone Python minor version)
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${COSMOTHON_SRC:-$(cd "$HERE/.." && pwd)}"
CACHE="$HERE/.cache"
APPDIR="$HERE/AppDir"
OUT="$HERE/ss17-Astrosuite-x86_64.AppImage"
PY_VERSION="${PY_VERSION:-3.12}"
APPIMAGETOOL_URL="https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
UV_URL="https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz"
TORCH_CPU_INDEX="https://download.pytorch.org/whl/cpu"

SKIP_SMOKE=0
for a in "$@"; do
  case "$a" in
    --clean) rm -rf "$CACHE" "$APPDIR" "$OUT"; echo "[clean] removed cache, AppDir and AppImage" ;;
    --skip-smoke) SKIP_SMOKE=1 ;;
    -h|--help) sed -n '2,17p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33mWARN: %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

download() {  # download URL DEST
  if command -v curl >/dev/null 2>&1; then curl -fL --retry 3 --retry-delay 2 -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then wget -q --tries=3 -O "$2" "$1"
  else die "need curl or wget"; fi
}

# ---------------------------------------------------------------- 0. preflight
log "Preflight"
[ "$(uname -m)" = "x86_64" ] || die "x86_64 only (got $(uname -m))"
command -v tar >/dev/null || die "tar not found"
[ -f "$HERE/app.py" ]                       || die "app.py missing next to build_appimage.sh"
[ -f "$HERE/lmt_core.py" ]                  || die "lmt_core.py (liquid-mirror optics) missing next to build_appimage.sh"
[ -f "$HERE/liquid_mirror_tk.py" ]          || die "liquid_mirror_tk.py (simulator tab) missing next to build_appimage.sh"
[ -f "$HERE/retro_theme.py" ]               || die "retro_theme.py (classic look) missing next to build_appimage.sh"
[ -f "$HERE/glass_theme.py" ]               || die "glass_theme.py (glass look) missing next to build_appimage.sh"
[ -f "$HERE/frame_io.py" ]                  || die "frame_io.py (SER / Bayer readers) missing next to build_appimage.sh"
[ -f "$HERE/multistack.py" ]                || die "multistack.py (multi-point stacker) missing next to build_appimage.sh"
[ -f "$SRC/model_deeprft.py" ]              || die "model_deeprft.py not found in $SRC (set COSMOTHON_SRC)"
[ -f "$SRC/checkpoints/deeprft_best.pth" ]  || die "checkpoints/deeprft_best.pth not found in $SRC"
echo "project source : $SRC"
mkdir -p "$CACHE"

# ---------------------------------------------------------------- 1. tools
log "Tools (appimagetool, uv)"
if command -v appimagetool >/dev/null 2>&1; then
  APPIMAGETOOL=(appimagetool)                       # native install
  echo "using system appimagetool"
else
  AT="$CACHE/appimagetool-x86_64.AppImage"
  [ -x "$AT" ] || { download "$APPIMAGETOOL_URL" "$AT"; chmod +x "$AT"; }
  APPIMAGETOOL=("$AT" --appimage-extract-and-run)   # works without libfuse.so.2 (Arch ships fuse3)
  echo "using $AT (extract-and-run, no FUSE needed)"
fi

if command -v uv >/dev/null 2>&1; then
  UV="$(command -v uv)"
else
  UV="$CACHE/uv/uv"
  if [ ! -x "$UV" ]; then
    mkdir -p "$CACHE/uv"
    download "$UV_URL" "$CACHE/uv.tar.gz"
    tar -xzf "$CACHE/uv.tar.gz" -C "$CACHE/uv" --strip-components=1
  fi
fi
echo "uv: $("$UV" --version)"
export UV_CACHE_DIR="$CACHE/uv-cache"
export UV_PYTHON_INSTALL_DIR="$CACHE/python"
export UV_PYTHON_PREFERENCE=only-managed
export UV_NO_CONFIG=1

# ---------------------------------------------------------------- 2. relocatable Python
log "Standalone Python $PY_VERSION (python-build-standalone via uv; includes Tcl/Tk)"
"$UV" python install "$PY_VERSION"
PYSRC="$(find "$UV_PYTHON_INSTALL_DIR" -mindepth 1 -maxdepth 1 -type d -name "cpython-${PY_VERSION}.*" | sort -V | tail -n1)"
[ -n "$PYSRC" ] && [ -x "$PYSRC/bin/python3" ] || die "standalone Python not found under $UV_PYTHON_INSTALL_DIR"

rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/python" "$APPDIR/usr/share/cosmothon/checkpoints" \
         "$APPDIR/usr/share/applications" "$APPDIR/usr/share/icons/hicolor/256x256/apps"
cp -a "$PYSRC/." "$APPDIR/usr/python/"
PY="$APPDIR/usr/python"
PYBIN="$PY/bin/python3"
find "$PY" -name EXTERNALLY-MANAGED -delete          # PEP 668 marker lives in OUR private copy only

# Tcl/Tk must be inside the AppDir. python-build-standalone ships Tcl/Tk 8.6 (tcl8.6/tk8.6) or, in newer
# builds, Tcl/Tk 9.x (tcl9.0/tk9.0), so match any "<digit>.<digit>" version.
if ! ls -d "$PY"/lib/tcl[0-9].[0-9]* "$PY"/lib/tk[0-9].[0-9]* >/dev/null 2>&1; then
  echo "Tcl/Tk related files found under $PY:" >&2
  { ls -d "$PY"/lib/*tcl* "$PY"/lib/*tk* "$PY"/lib/python3*/lib-dynload/_tkinter* 2>&1 || true; } | sed 's/^/  /' >&2
  die "Tcl/Tk libraries missing in standalone Python ($PY/lib) - tkinter GUI would not start"
fi

# ---------------------------------------------------------------- 3. CPU-only dependencies
log "Installing CPU-only PyTorch (no CUDA / nvidia-* / triton)"
"$UV" pip install --python "$PYBIN" --break-system-packages --index-url "$TORCH_CPU_INDEX" torch
log "Installing numpy, opencv-python-headless, astropy (NEVER opencv-python)"
"$UV" pip install --python "$PYBIN" --break-system-packages numpy opencv-python-headless astropy

log "Verifying dependency set"
"$PYBIN" - <<'PYEOF'
import importlib.metadata as md, sys
names = {d.metadata["Name"].lower() for d in md.distributions() if d.metadata["Name"]}
bad = sorted(n for n in names if n.startswith(("nvidia", "triton", "cuda", "cupy")) or n == "opencv-python")
assert not bad, f"forbidden packages installed: {bad}"
assert "opencv-python-headless" in names, "opencv-python-headless missing"
import torch
assert torch.version.cuda is None, f"torch is a CUDA build ({torch.version.cuda})"
print("torch", torch.__version__, "(CPU-only)")
x = torch.randn(1, 4, 16, 16)
assert torch.allclose(torch.fft.irfft2(torch.fft.rfft2(x, norm="ortho"), s=(16, 16), norm="ortho"), x, atol=1e-5)
print("torch.fft.rfft2/irfft2 OK")
import cv2, numpy, astropy
print("opencv", cv2.__version__, "| numpy", numpy.__version__, "| astropy", astropy.__version__)
import tkinter, _tkinter
print("Tcl/Tk", tkinter.Tcl().eval("info patchlevel"))
PYEOF

# informational: tkinter needs host libX11 at runtime
TKSO="$(find "$PY/lib" -name '_tkinter*.so' | head -n1)"
if [ -n "$TKSO" ] && command -v ldd >/dev/null 2>&1; then
  MISSING="$(ldd "$TKSO" 2>/dev/null | grep 'not found' || true)"
  [ -z "$MISSING" ] || warn "_tkinter needs libs missing on THIS host (they must exist on user machines):\n$MISSING"
fi

# ---------------------------------------------------------------- 4. app code + weights
log "Copying app code and weights (read-only copies; originals untouched)"
cp "$HERE/app.py"        "$APPDIR/usr/share/cosmothon/app.py"
cp "$HERE/lmt_core.py"   "$APPDIR/usr/share/cosmothon/lmt_core.py"                  # liquid-mirror optics (numpy only)
cp "$HERE/liquid_mirror_tk.py" "$APPDIR/usr/share/cosmothon/liquid_mirror_tk.py"    # simulator tab (Tkinter)
cp "$HERE/retro_theme.py"       "$APPDIR/usr/share/cosmothon/retro_theme.py"          # classic 90s/2000s look (Tkinter)
cp "$HERE/glass_theme.py"       "$APPDIR/usr/share/cosmothon/glass_theme.py"          # modern glass look (Tkinter + numpy + OpenCV)
cp "$HERE/frame_io.py"          "$APPDIR/usr/share/cosmothon/frame_io.py"             # SER / video / image readers, mono + RGB + raw Bayer
cp "$HERE/multistack.py"        "$APPDIR/usr/share/cosmothon/multistack.py"           # global + multi-point (MAP) stacking engine
cp "$SRC/model_deeprft.py" "$APPDIR/usr/share/cosmothon/model_deeprft.py"
cp "$SRC/checkpoints/deeprft_best.pth" "$APPDIR/usr/share/cosmothon/checkpoints/"
if [ -f "$SRC/checkpoints/deeprft_empirical_best.pth" ]; then
  cp "$SRC/checkpoints/deeprft_empirical_best.pth" "$APPDIR/usr/share/cosmothon/checkpoints/"
  echo "bundled: deeprft_empirical_best.pth"
else
  echo "note: deeprft_empirical_best.pth not found - bundling base weights only"
fi

# ---------------------------------------------------------------- 5. prune + precompile
log "Pruning and pre-compiling (the AppImage mount is read-only, so .pyc must ship inside)"
find "$PY" -type d \( -name test -o -name tests -o -name idlelib -o -name turtledemo -o -name __pycache__ \) \
     -path '*/lib/python3*' ! -path '*/site-packages/*' -prune -exec rm -rf {} + 2>/dev/null || true
rm -rf "$PY"/include "$PY"/share/man "$PY"/lib/tk[0-9].*/demos "$PY"/lib/pkgconfig
find "$PY" -name '*.a' -delete
rm -rf "$PY"/lib/python3*/site-packages/torch/include "$PY"/lib/python3*/site-packages/torch/test
"$PYBIN" -m compileall -q -j 0 --invalidation-mode unchecked-hash "$PY/lib" "$APPDIR/usr/share/cosmothon" || true

# ---------------------------------------------------------------- 6. AppRun, desktop file, icon
log "Writing AppRun, .desktop and icon"
cat > "$APPDIR/AppRun" <<'APPRUN'
#!/bin/sh
# ß17-Astrosuite launcher. Everything resolves relative to the AppImage mount.
HERE="$(dirname "$(readlink -f "$0")")"
export APPDIR="$HERE"
PY="$APPDIR/usr/python"

# fully isolate from any host Python
unset PYTHONHOME PYTHONPATH PYTHONSTARTUP PYTHONUSERBASE VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONUTF8=1                                      # the product name contains a non-ASCII letter (eszett)     # mount is read-only; .pyc are pre-built

# bundled Tcl/Tk (Tkinter GUI)
for d in "$PY"/lib/tcl[0-9].[0-9]*; do [ -d "$d" ] && export TCL_LIBRARY="$d" && break; done
for d in "$PY"/lib/tk[0-9].[0-9]*;  do [ -d "$d" ] && export TK_LIBRARY="$d"  && break; done
export LD_LIBRARY_PATH="$PY/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# No Qt anywhere (opencv-python-headless + Tkinter), so no QT_QPA_* plugin juggling is needed.
# Tkinter talks X11: on Wayland compositors (Hyprland/Sway/GNOME/KDE) that means XWayland.
if [ -z "${DISPLAY:-}" ] && [ -n "${WAYLAND_DISPLAY:-}" ]; then
  echo "note: DISPLAY is unset - the GUI needs XWayland (enable it in your compositor)." >&2
fi

exec "$PY/bin/python3" -s -B "$APPDIR/usr/share/cosmothon/app.py" "$@"
APPRUN
chmod +x "$APPDIR/AppRun"

cat > "$APPDIR/cosmothon.desktop" <<'DESKTOP'
[Desktop Entry]
Type=Application
Name=ß17-Astrosuite
GenericName=Liquid Mirror Telescope Pipeline and Simulator
Comment=Burst stacking, ghost calibration, DeepRFT deconvolution and a liquid mirror simulator
Exec=AppRun %F
Icon=cosmothon
Terminal=false
Categories=Science;Astronomy;
Actions=Simulator;

[Desktop Action Simulator]
Name=Liquid Mirror Simulator
Exec=AppRun --sim
DESKTOP
cp "$APPDIR/cosmothon.desktop" "$APPDIR/usr/share/applications/cosmothon.desktop"
command -v desktop-file-validate >/dev/null 2>&1 && desktop-file-validate "$APPDIR/cosmothon.desktop" || true

"$PYBIN" - "$APPDIR/cosmothon.png" <<'ICON'
import sys, numpy as np, cv2
n = 256
yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
r = np.hypot(xx - 127.5, yy - 127.5)
disc = np.clip(122 - r, 0, 1)                                    # anti-aliased round icon
ripple = 0.5 + 0.5 * np.cos(r * 0.45) * np.exp(-r / 85.0)        # liquid-mirror ripples
base = 0.10 + 0.28 * np.exp(-(r / 105.0) ** 2) * ripple
def glow(cx, cy, s, a): return a * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
star = glow(127.5, 127.5, 5, 1.0) + glow(127.5, 127.5, 16, 0.35)
ghost = glow(160, 100, 4, 0.22) + glow(160, 100, 11, 0.08)       # the 2.8 % top-surface ghost
v = np.clip(base + star + ghost, 0, 1)
bgr = np.stack([v * 1.0 + 0.10, v * 0.82 + 0.05, v * 0.55 + 0.03], axis=-1).clip(0, 1)
out = np.dstack([(bgr * 255).astype(np.uint8), (disc * 255).astype(np.uint8)])
assert out.shape == (256, 256, 4)
cv2.imwrite(sys.argv[1], out)
ICON
cp "$APPDIR/cosmothon.png" "$APPDIR/usr/share/icons/hicolor/256x256/apps/cosmothon.png"
ln -sf cosmothon.png "$APPDIR/.DirIcon"

# ---------------------------------------------------------------- 7. guards
log "Guards: isolation + no hardcoded paths"
if grep -rIn --include='*.py' --include='AppRun' --include='*.desktop' "/home/nosferatu" \
     "$APPDIR/AppRun" "$APPDIR/cosmothon.desktop" "$APPDIR/usr/share/cosmothon"; then
  die "hardcoded /home/nosferatu path found in packaged files (see above)"
fi
# Same scrubbing as AppRun: a hostile host environment (PYTHONPATH/PYTHONHOME/...) must not leak into sys.path.
# (Python honours PYTHONPATH even for nonexistent directories, so the variables must be unset first, as AppRun does.)
env -i PATH=/usr/bin:/bin PYTHONPATH=/nonexistent PYTHONHOME=/nonexistent VIRTUAL_ENV=/nonexistent \
  sh -c 'unset PYTHONHOME PYTHONPATH PYTHONSTARTUP PYTHONUSERBASE VIRTUAL_ENV; export PYTHONNOUSERSITE=1; exec "$0" -s - "$1"' \
  "$PYBIN" "$APPDIR" <<'ISO'
import sys, os
appdir = sys.argv[1]
assert os.path.realpath(sys.prefix).startswith(os.path.realpath(appdir)), f"sys.prefix escapes AppDir: {sys.prefix}"
bad = [p for p in sys.path if p and not os.path.realpath(p).startswith(os.path.realpath(appdir))]
assert not bad, f"host paths on sys.path: {bad}"
print("isolation OK: sys.prefix =", sys.prefix)
ISO
"$APPDIR/AppRun" --version

# ---------------------------------------------------------------- 8. pack
log "Packaging with appimagetool"
rm -f "$OUT"
COMP_ARGS=(); [ -z "${APPIMAGE_COMP:-}" ] || COMP_ARGS=(--comp "$APPIMAGE_COMP")
ARCH=x86_64 "${APPIMAGETOOL[@]}" "${COMP_ARGS[@]}" "$APPDIR" "$OUT"
chmod +x "$OUT"
echo "built: $OUT ($(du -h "$OUT" | cut -f1))"

# ---------------------------------------------------------------- 9. smoke test of the PACKAGED binary
if [ "$SKIP_SMOKE" -eq 0 ]; then
  log "Smoke test: --help (explicit --appimage-extract-and-run)"
  HELP="$("$OUT" --appimage-extract-and-run --help 2>&1 || true)"
  if grep -q "17-Astrosuite" <<<"$HELP"; then
    echo "--help OK"
  else
    warn "--help via flag did not reach the app; retrying via APPIMAGE_EXTRACT_AND_RUN=1"
    APPIMAGE_EXTRACT_AND_RUN=1 "$OUT" --help | grep -q "17-Astrosuite" || die "packaged --help failed"
  fi

  log "Smoke test: liquid-mirror simulator report (headless)"
  SIM="$(APPIMAGE_EXTRACT_AND_RUN=1 "$OUT" --sim-report --rpm 20 --vinyl concave --liquid water 2>&1 || true)"
  if grep -q "Master focus" <<<"$SIM" && grep -q "Ghost focus" <<<"$SIM"; then
    grep -E "Ghost focus|Master focus" <<<"$SIM"
  else
    echo "$SIM"; die "packaged simulator report FAILED"
  fi

  log "Smoke test: simulator core + synthetic burst -> stack -> ghost -> 256x256 DeepRFT inference"
  APPIMAGE_EXTRACT_AND_RUN=1 "$OUT" --selftest || die "packaged self-test FAILED"
fi

log "SUCCESS -> $OUT"
echo "Run the GUI:   $OUT                 (tab 4 = liquid mirror simulator)"
echo "Simulator:     $OUT --sim            (opens on tab 4)   |   $OUT --sim-report --rpm 30"
echo "Headless:      $OUT --stack ./burst --out ./res   (see --help)"
echo "No FUSE2?      APPIMAGE_EXTRACT_AND_RUN=1 $OUT"
