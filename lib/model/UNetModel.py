from typing import Tuple

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ("UNet", "UNet2")


class DoubleConv(nn.Module):
    """Two consecutive conv-batchnorm-relu blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        return self.net(x)


class UpBlock(nn.Module):
    """Upsample block for classic U-Net using bilinear resize."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class ConvDownBlock(nn.Module):
    """Strided convolution based downsampling block for UNet2."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeconvUpBlock(nn.Module):
    """Transpose convolution based upsampling block for UNet2."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.deconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.deconv(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """Classic U-Net with max pooling and bilinear upsampling."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        num_classes: int = 1,
    ) -> None:
        super().__init__()

        self.enc0 = DoubleConv(in_channels, base_channels)
        self.pool0 = nn.MaxPool2d(2)
        self.enc1 = DoubleConv(base_channels, base_channels * 2)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(base_channels * 2, base_channels * 4)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(base_channels * 4, base_channels * 8)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(base_channels * 8, base_channels * 16)

        self.up3 = UpBlock(base_channels * 16 + base_channels * 8, base_channels * 8)
        self.up2 = UpBlock(base_channels * 8 + base_channels * 4, base_channels * 4)
        self.up1 = UpBlock(base_channels * 4 + base_channels * 2, base_channels * 2)
        self.up0 = UpBlock(base_channels * 2 + base_channels, base_channels)

        self.head = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool0(e0))
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        d0 = self.up0(d1, e0)
        return self.head(d0)


class UNet2(nn.Module):
    """U-Net variant with strided convolutions and transpose convolutions."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        num_classes: int = 1,
    ) -> None:
        super().__init__()

        self.enc0 = DoubleConv(in_channels, base_channels)
        self.down1 = ConvDownBlock(base_channels, base_channels * 2)
        self.down2 = ConvDownBlock(base_channels * 2, base_channels * 4)
        self.down3 = ConvDownBlock(base_channels * 4, base_channels * 8)
        self.down4 = ConvDownBlock(base_channels * 8, base_channels * 16)

        self.bottleneck = DoubleConv(base_channels * 16, base_channels * 16)

        self.up3 = DeconvUpBlock(base_channels * 16, base_channels * 8)
        self.up2 = DeconvUpBlock(base_channels * 8, base_channels * 4)
        self.up1 = DeconvUpBlock(base_channels * 4, base_channels * 2)
        self.up0 = DeconvUpBlock(base_channels * 2, base_channels)

        self.head = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(x)
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        e3 = self.down3(e2)
        b = self.bottleneck(self.down4(e3))

        d3 = self.up3(b, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        d0 = self.up0(d1, e0)
        return self.head(d0)
