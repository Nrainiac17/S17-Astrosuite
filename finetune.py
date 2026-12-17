import os
import random
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from model_deeprft import DeepRFTAstro, DualDomainAstroLoss
from train import FitsAstroPatchDataset

# ==============================================================================
# PLUG IN YOUR MEASURED HARDWARE VALUES FROM measure_ghost.py HERE:
GHOST_DX = 12       # Replace with measured dx (pixels)
GHOST_DY = -8       # Replace with measured dy (pixels)
JITTER_PX = 2       # Small ±2 px tolerance for slight RPM/alignment drift
# ==============================================================================


class EmpiricalLiquidMirrorDataset(FitsAstroPatchDataset):
    """Overrides random ghost offset with your hardware-measured (GHOST_DX, GHOST_DY)."""
    def _apply_liquid_mirror_degradation(self, clean: np.ndarray) -> np.ndarray:
        h, w, _ = clean.shape

        # 1. 85% Master reflection with tight empirical ripple/defocus PSF
        k_master = random.choice([3, 5])
        sigma_master = random.uniform(0.6, 1.4)
        master = 0.85 * cv2.GaussianBlur(clean, (k_master, k_master), sigmaX=sigma_master)

        # 2. 2.8% Ghost reflection locked to your real camera sensor offset (±2 px jitter)
        dx = GHOST_DX + random.randint(-JITTER_PX, JITTER_PX)
        dy = GHOST_DY + random.randint(-JITTER_PX, JITTER_PX)
        M = np.float32([[1, 0, dx], [0, 1, dy]])

        k_ghost = random.choice([11, 15])
        sigma_ghost = random.uniform(2.5, 4.5)
        ghost_blur = cv2.GaussianBlur(clean, (k_ghost, k_ghost), sigmaX=sigma_ghost)
        ghost = 0.028 * cv2.warpAffine(ghost_blur, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        # Normalize throughput (0.85 + 0.028 = 0.878) + burst-stack read noise
        degraded = (master + ghost) / 0.878
        read_sigma = random.uniform(0.002, 0.010)
        noise = np.random.normal(0.0, read_sigma, degraded.shape).astype(np.float32)
        return np.clip(degraded + noise, 0.0, 1.0)


def finetune():
    base_dir = "/home/nosferatu/Documents/cosmothon"
    data_dir = os.path.join(base_dir, "dataset-dump")
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    pretrained_path = os.path.join(ckpt_dir, "deeprft_best.pth")
    out_path = os.path.join(ckpt_dir, "deeprft_empirical_best.pth")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")

    model = DeepRFTAstro(in_ch=3, width=32, num_blocks=4).to(device)
    model.load_state_dict(torch.load(pretrained_path, map_location=device))
    print(f"[Fine-Tune] Loaded base weights from {pretrained_path}")
    print(f"[Fine-Tune] Locked empirical ghost vector: dx={GHOST_DX}±{JITTER_PX}, dy={GHOST_DY}±{JITTER_PX}")

    criterion = DualDomainAstroLoss(fft_weight=0.15)  # Slightly higher FFT weight to sharpen ghost notch
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-4)

    # multiplier=1 -> ~10-12 minutes per epoch on RTX 5050
    dataset = EmpiricalLiquidMirrorDataset(
        data_root=data_dir,
        patch_size=256,
        crops_per_epoch_multiplier=1,
    )
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    epochs = 2
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(loader, desc=f"Empirical Fine-Tune {epoch}/{epochs}")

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
            pbar.set_postfix(loss=f"{running_loss / step:.4f}")

        torch.save(model.state_dict(), out_path)
        print(f"Saved empirical fine-tuned weights to {out_path}")


if __name__ == "__main__":
    finetune()
