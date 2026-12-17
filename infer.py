import os
import sys
import cv2
import numpy as np
from astropy.io import fits
import torch

from model_deeprft import DeepRFTAstro


def load_any_image(path: str, apply_astro_stretch: bool = True) -> np.ndarray:
    """Loads .png/.jpg/.tif or .fits and normalizes into [0, 1] float32 RGB."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".fit", ".fits"):
        with fits.open(path, memmap=False) as hdul:
            data = None
            for hdu in hdul:
                if hdu.data is not None and hdu.data.ndim >= 2:
                    data = hdu.data.astype(np.float32)
                    break
            if data is None:
                raise ValueError(f"No valid image HDU found in {path}")
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        if data.ndim == 2:
            data = np.stack([data] * 3, axis=-1)
        elif data.ndim == 3 and data.shape[0] in (1, 3) and data.shape[0] < data.shape[1]:
            data = np.transpose(data, (1, 2, 0))
    else:
        bgr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if bgr is None:
            raise FileNotFoundError(f"Could not open image: {path}")
        if bgr.ndim == 2:
            bgr = np.stack([bgr] * 3, axis=-1)
        elif bgr.shape[2] == 4:
            bgr = bgr[:, :, :3]
        data = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    if apply_astro_stretch:
        # Matches the exact black-point subtraction + arcsinh stretch from train.py
        p_low, p_high = np.percentile(data, [0.5, 99.9])
        denom = max(float(p_high - p_low), 1e-6)
        norm = np.clip((data - p_low) / denom, 0.0, 1.0)
        return (np.arcsinh(10.0 * norm) / np.arcsinh(10.0)).astype(np.float32)
    else:
        max_val = 65535.0 if data.max() > 255.0 else (255.0 if data.max() > 1.0 else 1.0)
        return np.clip(data / max_val, 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def restore_photo(
    input_path: str,
    weights_path: str = "/home/nosferatu/Documents/cosmothon/checkpoints/deeprft_best.pth",
    output_dir: str = "/home/nosferatu/Documents/cosmothon/results",
    apply_astro_stretch: bool = True,
    tile: int = 512,
    overlap: int = 64,
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load trained DeepRFTAstro model
    model = DeepRFTAstro(in_ch=3, width=32, num_blocks=4).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    # 2. Preprocess input image
    img = load_any_image(input_path, apply_astro_stretch=apply_astro_stretch)
    H, W, _ = img.shape
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)

    # 3. Overlapping tile inference (safe for 8GB VRAM at any resolution)
    out = torch.zeros_like(tensor)
    weight = torch.zeros_like(tensor)
    stride = tile - overlap

    for y in range(0, H, stride):
        for x in range(0, W, stride):
            y1 = min(y + tile, H)
            x1 = min(x + tile, W)
            y0 = max(0, y1 - tile)
            x0 = max(0, x1 - tile)

            patch = tensor[:, :, y0:y1, x0:x1]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                restored_patch = model(patch).float()

            out[:, :, y0:y1, x0:x1] += restored_patch
            weight[:, :, y0:y1, x0:x1] += 1.0

    restored = (out / weight).squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()

    # 4. Save standalone restored image + side-by-side comparison
    stem = os.path.splitext(os.path.basename(input_path))[0]
    restored_path = os.path.join(output_dir, f"{stem}_restored.png")
    compare_path = os.path.join(output_dir, f"{stem}_before_after.png")

    in_uint8 = cv2.cvtColor((img * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
    out_uint8 = cv2.cvtColor((restored * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

    cv2.imwrite(restored_path, out_uint8)

    # Add labels for presentation slide comparison
    labeled_in = in_uint8.copy()
    labeled_out = out_uint8.copy()
    cv2.putText(labeled_in, "Input (Raw/Stacked)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
    cv2.putText(labeled_out, "DeepRFT Restored", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 120), 2)
    side_by_side = np.hstack([labeled_in, labeled_out])
    cv2.imwrite(compare_path, side_by_side)

    print(f"[Done] Restored image saved to : {restored_path}")
    print(f"[Done] Side-by-side PPT figure : {compare_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python infer.py <path_to_photo> [optional_weights.pth]")
        sys.exit(1)

    img_file = sys.argv[1]
    ckpt_file = sys.argv[2] if len(sys.argv) > 2 else "/home/nosferatu/Documents/cosmothon/checkpoints/deeprft_best.pth"
    restore_photo(img_file, weights_path=ckpt_file)
