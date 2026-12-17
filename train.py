import os
import glob
import random
import cv2
import numpy as np
from astropy.io import fits
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model_deeprft import DeepRFTAstro, DualDomainAstroLoss


class FitsAstroPatchDataset(Dataset):
    def __init__(self, data_root: str, patch_size: int = 256, crops_per_epoch_multiplier: int = 4):
        # Recursively find all .fit / .fits files inside Iris, Pacman, M82, etc.
        patterns = [
            os.path.join(data_root, "**", "*.fit"),
            os.path.join(data_root, "**", "*.fits"),
            os.path.join(data_root, "**", "*.FIT"),
            os.path.join(data_root, "**", "*.FITS"),
        ]
        found = []
        for pat in patterns:
            found.extend(glob.glob(pat, recursive=True))

        # Deduplicate while preserving deterministic order
        self.fits_paths = sorted(set(found))
        if not self.fits_paths:
            raise FileNotFoundError(f"No .fit or .fits files found inside: {data_root}")

        self.patch_size = patch_size
        self.multiplier = crops_per_epoch_multiplier
        print(f"[Dataset] Indexed {len(self.fits_paths)} FITS files from {data_root}")

    def __len__(self):
        # Multiple random crops per FITS image per epoch since astrophotographs are large
        return len(self.fits_paths) * self.multiplier

    def _load_fits(self, path: str) -> np.ndarray:
        with fits.open(path, memmap=False) as hdul:
            data = None
            for hdu in hdul:
                if hdu.data is not None and hdu.data.ndim >= 2:
                    data = hdu.data.astype(np.float32)
                    break
            if data is None:
                raise ValueError(f"No valid 2D/3D image HDU in {path}")

        # Replace NaNs/Infs common in calibrated FITS frames
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

        # Standardize layout to (H, W, 3)
        if data.ndim == 2:
            data = np.stack([data] * 3, axis=-1)
        elif data.ndim == 3:
            # Handle FITS cubes stored as (C, H, W)
            if data.shape[0] in (1, 3) and data.shape[0] < data.shape[1] and data.shape[0] < data.shape[2]:
                data = np.transpose(data, (1, 2, 0))
            if data.shape[2] == 1:
                data = np.repeat(data, 3, axis=-1)
            elif data.shape[2] > 3:
                data = data[:, :, :3]

        # Robust astronomical black-point normalization + arcsinh stretch
        p_low, p_high = np.percentile(data, [0.5, 99.9])
        denom = max(float(p_high - p_low), 1e-6)
        norm = np.clip((data - p_low) / denom, 0.0, 1.0)
        stretched = np.arcsinh(10.0 * norm) / np.arcsinh(10.0)
        return stretched.astype(np.float32)

    def _apply_liquid_mirror_degradation(self, clean: np.ndarray) -> np.ndarray:
        """
        Forward optical model for the Mirror-Under-Oil liquid telescope:
        - 85% master reflection through spinning 5,000 cSt PDMS oil (slight ripple/defocus PSF)
        - 2.8% top-surface Fresnel ghost reflection (spatially offset & broader defocus)
        - Sensor read + shot noise matching 10-30 ms burst stacks
        """
        h, w, _ = clean.shape

        # 1. Master image (85% reflectivity) with slight ripple/coma blur
        k_master = random.choice([3, 5, 7])
        sigma_master = random.uniform(0.5, 1.8)
        master = 0.85 * cv2.GaussianBlur(clean, (k_master, k_master), sigmaX=sigma_master)

        # 2. Top-surface air-oil ghost reflection (2.8% reflectivity, shifted & defocused)
        dx = random.randint(-20, 20)
        dy = random.randint(-20, 20)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        k_ghost = random.choice([11, 15, 19])
        sigma_ghost = random.uniform(2.5, 5.5)
        ghost_blur = cv2.GaussianBlur(clean, (k_ghost, k_ghost), sigmaX=sigma_ghost)
        ghost = 0.028 * cv2.warpAffine(ghost_blur, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        # Normalize total throughput (0.85 + 0.028 = 0.878) so brightness stays calibrated
        degraded = (master + ghost) / 0.878

        # 3. Additive Gaussian read noise + mild Poisson shot noise
        read_sigma = random.uniform(0.002, 0.015)
        noise = np.random.normal(0.0, read_sigma, degraded.shape).astype(np.float32)
        return np.clip(degraded + noise, 0.0, 1.0)

    def __getitem__(self, idx: int):
        # Retry with another file if a single FITS header in the dump is malformed
        for attempt in range(5):
            path = self.fits_paths[(idx + attempt) % len(self.fits_paths)]
            try:
                clean = self._load_fits(path)
                break
            except Exception:
                if attempt == 4:
                    raise

        # Random geometric augmentation (flips & 90-deg rotations)
        if random.random() < 0.5:
            clean = np.fliplr(clean).copy()
        if random.random() < 0.5:
            clean = np.flipud(clean).copy()
        k_rot = random.randint(0, 3)
        if k_rot > 0:
            clean = np.rot90(clean, k_rot).copy()

        # Crop a 256x256 patch first (much faster than blurring full 4K FITS frames!)
        ps = self.patch_size
        pad_margin = 24  # Extra border so ghost affine shift doesn't create edge artifacts
        crop_sz = ps + pad_margin * 2

        h, w, _ = clean.shape
        if h < crop_sz or w < crop_sz:
            pad_h = max(0, crop_sz - h)
            pad_w = max(0, crop_sz - w)
            clean = np.pad(clean, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            h, w, _ = clean.shape

        top = random.randint(0, h - crop_sz)
        left = random.randint(0, w - crop_sz)
        clean_window = clean[top : top + crop_sz, left : left + crop_sz]

        degraded_window = self._apply_liquid_mirror_degradation(clean_window)

        # Extract inner 256x256 patch
        clean_patch = clean_window[pad_margin : pad_margin + ps, pad_margin : pad_margin + ps]
        deg_patch = degraded_window[pad_margin : pad_margin + ps, pad_margin : pad_margin + ps]

        return (
            torch.from_numpy(deg_patch).permute(2, 0, 1),
            torch.from_numpy(clean_patch).permute(2, 0, 1),
        )


def train():
    base_dir = "/home/nosferatu/Documents/cosmothon"
    data_dir = os.path.join(base_dir, "dataset-dump")
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[System] Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Performance tweak for RTX 50-series Tensor Cores
    torch.set_float32_matmul_precision("high")

    model = DeepRFTAstro(in_ch=3, width=32, num_blocks=4).to(device)
    criterion = DualDomainAstroLoss(fft_weight=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

    epochs = 60
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    dataset = FitsAstroPatchDataset(
        data_root=data_dir,
        patch_size=256,
        crops_per_epoch_multiplier=4,
    )

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )

    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch:02d}/{epochs:02d}")

        for step, (deg, clean) in enumerate(pbar, start=1):
            deg = deg.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(deg)
                loss = criterion(pred, clean)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{running_loss / step:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        scheduler.step()
        avg_loss = running_loss / len(loader)
        print(f"Epoch {epoch:02d} finished | Avg Loss: {avg_loss:.4f}")

        # Save latest and best weights
        latest_path = os.path.join(ckpt_dir, "deeprft_latest.pth")
        torch.save(model.state_dict(), latest_path)

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = os.path.join(ckpt_dir, "deeprft_best.pth")
            torch.save(model.state_dict(), best_path)
            print(f"  -> New best model saved to {best_path} (loss: {best_loss:.4f})")


if __name__ == "__main__":
    train()
