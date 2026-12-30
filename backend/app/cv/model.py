"""Compact 2-channel Storm U-Net (PyTorch for Colab GPU training + pure NumPy/SciPy for local CPU inference)."""

from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _conv2d_numpy(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Exact 2D convolution (padding=1, stride=1) for N=1 BCHW tensors."""
    _, c_in, h, w = x.shape
    c_out, _, kh, kw = weight.shape
    pad_h, pad_w = kh // 2, kw // 2
    x_pad = np.pad(x[0], ((0, 0), (pad_h, pad_h), (pad_w, pad_w)), mode="constant")
    # windows shape: (c_in, h, w, kh, kw)
    windows = sliding_window_view(x_pad, (kh, kw), axis=(1, 2))
    out = np.einsum("chwkl,ockl->ohw", windows, weight, optimize=True) + bias[:, None, None]
    return out[None, :, :, :].astype(np.float32)


def _batchnorm2d_numpy(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    scale = weight / np.sqrt(var + eps)
    shift = bias - mean * scale
    return x * scale[None, :, None, None] + shift[None, :, None, None]


def _maxpool2x2_numpy(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def _upsample_nearest2x_numpy(x: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)


class NumpyCompactStormUNet:
    """
    Zero-PyTorch CPU inference implementation matching CompactStormUNet weights (.npz).

    Architecture (192x192x2 -> 192x192x1):
      enc1(2->16) -> pool -> enc2(16->32) -> pool -> bottleneck(32->64)
      -> up2 + concat -> dec2(96->32) -> up1 + concat -> dec1(48->16) -> head(16->1) -> sigmoid
    """

    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        self.w = weights

    def _double_conv(self, x: np.ndarray, prefix: str) -> np.ndarray:
        x = _conv2d_numpy(x, self.w[f"{prefix}.c1.weight"], self.w[f"{prefix}.c1.bias"])
        x = _batchnorm2d_numpy(
            x,
            self.w[f"{prefix}.bn1.weight"],
            self.w[f"{prefix}.bn1.bias"],
            self.w[f"{prefix}.bn1.running_mean"],
            self.w[f"{prefix}.bn1.running_var"],
        )
        x = np.maximum(x, 0.0)
        x = _conv2d_numpy(x, self.w[f"{prefix}.c2.weight"], self.w[f"{prefix}.c2.bias"])
        x = _batchnorm2d_numpy(
            x,
            self.w[f"{prefix}.bn2.weight"],
            self.w[f"{prefix}.bn2.bias"],
            self.w[f"{prefix}.bn2.running_mean"],
            self.w[f"{prefix}.bn2.running_var"],
        )
        return np.maximum(x, 0.0)

    def predict_proba(self, tensor_chw: np.ndarray) -> np.ndarray:
        """Run forward pass on (2, 192, 192) float32 tensor and return (192, 192) probability mask."""
        x = tensor_chw[None, :, :, :].astype(np.float32)
        e1 = self._double_conv(x, "enc1")
        e2 = self._double_conv(_maxpool2x2_numpy(e1), "enc2")
        b = self._double_conv(_maxpool2x2_numpy(e2), "bottleneck")

        u2 = _upsample_nearest2x_numpy(b)
        d2 = self._double_conv(np.concatenate([u2, e2], axis=1), "dec2")
        u1 = _upsample_nearest2x_numpy(d2)
        d1 = self._double_conv(np.concatenate([u1, e1], axis=1), "dec1")

        logits = _conv2d_numpy(d1, self.w["head.weight"], self.w["head.bias"])[0, 0]
        logits = np.clip(logits, -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def build_torch_storm_unet(in_channels: int = 2, base_channels: int = 16) -> Any:
    """Build PyTorch CompactStormUNet (used in Colab GPU training or environments with torch)."""
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    class DoubleConv(nn.Module):
        def __init__(self, c_in: int, c_out: int) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(c_out)
            self.c2 = nn.Conv2d(c_out, c_out, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(c_out)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.relu(self.bn1(self.c1(x)))
            return self.relu(self.bn2(self.c2(x)))

    class CompactStormUNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc1 = DoubleConv(in_channels, base_channels)
            self.enc2 = DoubleConv(base_channels, base_channels * 2)
            self.bottleneck = DoubleConv(base_channels * 2, base_channels * 4)
            self.pool = nn.MaxPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.dec2 = DoubleConv(base_channels * 4 + base_channels * 2, base_channels * 2)
            self.dec1 = DoubleConv(base_channels * 2 + base_channels, base_channels)
            self.head = nn.Conv2d(base_channels, 1, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            b = self.bottleneck(self.pool(e2))
            d2 = self.dec2(torch.cat([self.up(b), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
            return self.head(d1)

    return CompactStormUNet()
