import torch
import torch.nn as nn
import torch.nn.functional as F

class ResFFTBlock(nn.Module):
    """Residual Fast Fourier Transform Block: combines local spatial convs with global 2D FFT filtering."""
    def __init__(self, channels: int):
        super().__init__()
        # Spatial branch (sharp local star pinpoints & crater edges)
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
        )
        # Frequency branch (global ghost offset & concentric mirror ripple removal)
        self.freq_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels * 2, kernel_size=1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels * 2, channels * 2, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        spatial_out = self.spatial(x)

        # 2D Real FFT (run in float32 for numerical stability under AMP)
        x_fp32 = x.float()
        fft_feat = torch.fft.rfft2(x_fp32, norm="ortho")
        fft_cat = torch.cat([fft_feat.real, fft_feat.imag], dim=1).to(x.dtype)
        fft_cat = self.freq_conv(fft_cat).float()

        real, imag = torch.chunk(fft_cat, 2, dim=1)
        fft_complex = torch.complex(real, imag)
        freq_out = torch.fft.irfft2(fft_complex, s=(H, W), norm="ortho").to(x.dtype)

        return x + spatial_out + freq_out


class DeepRFTAstro(nn.Module):
    """Lightweight DeepRFT U-Net tailored for 8GB VRAM (RTX 5050) & astronomical PSF deconvolution."""
    def __init__(self, in_ch: int = 3, width: int = 32, num_blocks: int = 4):
        super().__init__()
        self.intro = nn.Conv2d(in_ch, width, kernel_size=3, padding=1)

        # Encoder
        self.enc1 = nn.Sequential(*[ResFFTBlock(width) for _ in range(num_blocks)])
        self.down1 = nn.Conv2d(width, width * 2, kernel_size=2, stride=2)

        self.enc2 = nn.Sequential(*[ResFFTBlock(width * 2) for _ in range(num_blocks)])
        self.down2 = nn.Conv2d(width * 2, width * 4, kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = nn.Sequential(*[ResFFTBlock(width * 4) for _ in range(num_blocks)])

        # Decoder
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(*[ResFFTBlock(width * 2) for _ in range(num_blocks)])

        self.up1 = nn.ConvTranspose2d(width * 2, width, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(*[ResFFTBlock(width) for _ in range(num_blocks)])

        self.outro = nn.Conv2d(width, in_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Global residual connection: network only predicts the optical correction delta
        f0 = self.intro(x)
        e1 = self.enc1(f0)
        e2 = self.enc2(self.down1(e1))
        b = self.bottleneck(self.down2(e2))
        d2 = self.dec2(self.up2(b) + e2)
        d1 = self.dec1(self.up1(d2) + e1)
        return x + self.outro(d1)


class DualDomainAstroLoss(nn.Module):
    """Spatial Charbonnier L1 + 2D FFT Amplitude/Phase Loss."""
    def __init__(self, fft_weight: float = 0.1, eps: float = 1e-3):
        super().__init__()
        self.fft_weight = fft_weight
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        charbonnier = torch.mean(torch.sqrt((pred - target) ** 2 + self.eps ** 2))
        pred_fft = torch.fft.rfft2(pred.float(), norm="ortho")
        targ_fft = torch.fft.rfft2(target.float(), norm="ortho")
        fft_l1 = F.l1_loss(pred_fft.real, targ_fft.real) + F.l1_loss(pred_fft.imag, targ_fft.imag)
        return charbonnier + self.fft_weight * fft_l1
