"""实现用于四波段语义分割流程测试的两级轻量 U-Net。"""

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Sequential):
    """连续执行两组卷积、批归一化和 ReLU。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """构建保持空间尺寸并转换通道数的双卷积模块。"""
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class Down(nn.Sequential):
    """通过最大池化降低分辨率，再使用双卷积提取特征。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """构建一次二倍下采样模块。"""
        super().__init__(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))


class Up(nn.Module):
    """上采样特征图，与编码器特征拼接后进行融合。"""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        """构建转置卷积和跳跃连接后的双卷积模块。"""
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """上采样 x、对齐尺寸、拼接 skip 并返回融合特征。"""
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class TinyUNet(nn.Module):
    """使用两次下采样和两次上采样完成像素级分类。"""

    def __init__(self, in_channels: int = 4, num_classes: int = 3, base: int = 16) -> None:
        """按照输入波段数、类别数和基础通道数构建 U-Net。"""
        super().__init__()
        self.stem = DoubleConv(in_channels, base)
        self.down1 = Down(base, base * 2)
        self.down2 = Down(base * 2, base * 4)
        self.up1 = Up(base * 4, base * 2, base * 2)
        self.up2 = Up(base * 2, base, base)
        self.head = nn.Conv2d(base, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行编码、跳跃连接解码，输出 [B,C,H,W] logits。"""
        x1 = self.stem(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        return self.head(self.up2(self.up1(x3, x2), x1))
