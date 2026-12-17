import sys
import cv2
import numpy as np

def measure_ghost_offset(image_path: str, exclusion_radius: int = 8):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Smooth slightly to ignore single hot pixels
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.0)

    # 1. Find primary star peak (85% master image)
    _, max_val, _, max_loc = cv2.minMaxLoc(smooth)
    mx, my = max_loc

    # 2. Mask out the primary star core to locate the secondary 2.8% ghost peak
    masked = smooth.copy()
    cv2.circle(masked, (mx, my), exclusion_radius, 0, -1)
    _, ghost_val, _, ghost_loc = cv2.minMaxLoc(masked)
    gx, gy = ghost_loc

    dx = gx - mx
    dy = gy - my
    ratio = (ghost_val / max(max_val, 1e-6)) * 100.0

    print(f"Master Peak at : ({mx}, {my}) | Intensity: {max_val:.1f}")
    print(f"Ghost Peak at  : ({gx}, {gy}) | Intensity: {ghost_val:.1f} (~{ratio:.1f}% of master)")
    print(f"\n>>> LOCK THIS INTO finetune.py:  GHOST_DX = {dx}, GHOST_DY = {dy} <<<")

    # Save visual confirmation for your slides
    vis = img.copy()
    cv2.circle(vis, (mx, my), 12, (0, 255, 0), 2)      # Green = Master
    cv2.circle(vis, (gx, gy), 12, (0, 165, 255), 2)    # Orange = 2.8% Ghost
    cv2.arrowedLine(vis, (mx, my), (gx, gy), (255, 255, 0), 2)
    cv2.imwrite("ghost_measurement_debug.png", vis)
    print("Saved annotated overlay to ghost_measurement_debug.png")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python measure_ghost.py <stacked_pinhole_star.png>")
    else:
        measure_ghost_offset(sys.argv[1])
