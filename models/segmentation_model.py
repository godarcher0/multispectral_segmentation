import torch
from torch import nn
from torch.nn import functional as F

'''输入图像[4, 128, 128]
输入影像
[B,4,128,128]
        │
        ▼
DoubleConv(4→16)
        │
        ├──────── x1：[B,16,128,128] ───────────────┐
        │                                           │
        ▼                                           │
MaxPool + DoubleConv(16→32)                         │
        │                                           │
        ├──────── x2：[B,32,64,64] ───────┐         │
        │                                 │         │
        ▼                                 │         │
MaxPool + DoubleConv(32→64)               │         │
        │                                 │         │
        ▼                                 │         │
x3：[B,64,32,32]                          │         │
        │                                 │         │
        ▼                                 │         │
上采样：[B,32,64,64]                      │         │
        │                                 │         │
        ├──── 与 x2 拼接 ◀────────────────┘         │
        │                                           │
        ▼                                           │
[B,64,64,64] → DoubleConv → [B,32,64,64]            │
        │                                           │
        ▼                                           │
上采样：[B,16,128,128]                              │
        │                                           │
        ├──── 与 x1 拼接 ◀──────────────────────────┘
        │
        ▼
[B,32,128,128] → DoubleConv → [B,16,128,128]
        │
        ▼
1×1 Conv(16→3)
        │
        ▼
logits：[B,3,128,128]
        │
        ▼
argmax
        │
        ▼
预测 mask：[B,128,128]'''
class DoubleConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class Down(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))


class Up(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class TinyUNet(nn.Module):
    """A small two-level U-Net suitable for pipeline smoke tests.
    """

    def __init__(self, in_channels: int = 4, num_classes: int = 3, base: int = 16) -> None:
        super().__init__()
        self.stem = DoubleConv(in_channels, base)  #[4, 128, 128]->[16, 128, 128]
        self.down1 = Down(base, base * 2)  #最大池化+双卷积 [16, 128, 128]->[16, 64, 64]->[32, 64, 64]
        self.down2 = Down(base * 2, base * 4)#最大池化+双卷积 [32, 64, 64]->[32, 32, 32]->[64, 32, 32]
        self.up1 = Up(base * 4, base * 2, base * 2)
        self.up2 = Up(base * 2, base, base)
        self.head = nn.Conv2d(base, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.stem(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        return self.head(self.up2(self.up1(x3, x2), x1))
