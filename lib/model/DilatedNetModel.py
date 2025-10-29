from typing import Sequence

import torch
from torch import nn

__all__: Sequence[str] = ("DilatedNet",)


class DilatedNet(nn.Module):
    """Simple dilated convolution network for segmentation."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        num_layers: int = 5,
        num_classes: int = 1,
    ) -> None:
        super().__init__()

        layers = []
        dilation = 1
        prev_channels = in_channels

        for _ in range(num_layers):
            layers.extend(
                [
                    nn.Conv2d(
                        prev_channels,
                        base_channels,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                        bias=False,
                    ),
                    nn.BatchNorm2d(base_channels),
                    nn.ReLU(inplace=True),
                ]
            )
            prev_channels = base_channels
            dilation *= 2
            base_channels = min(base_channels * 2, 512)

        self.features = nn.Sequential(*layers)
        self.head = nn.Conv2d(prev_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.head(x)
