# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Type


class MLPBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        mlp_dim: int,
        act: Type[nn.Module] = nn.GELU,
    ) -> None:
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self.act = act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(self.act(self.lin1(x)))


# From https://github.com/facebookresearch/detectron2/blob/main/detectron2/layers/batch_norm.py # noqa
# Itself from https://github.com/facebookresearch/ConvNeXt/blob/d1fa8f6fef0a165b27399986cc2bdacc92777e40/models/convnext.py#L119  # noqa
class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class PDC(nn.Module):
    def __init__(self, in_channels, kernel_size=3, stride=1, padding=1, bias=True):
        super(PDC, self).__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0, bias=bias)

    def forward(self, x):
        # 原图像中心像素
        unfolded = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding)
        unfolded = unfolded.view(x.size(0), x.size(1), self.kernel_size * self.kernel_size, -1)
        center_idx = self.kernel_size * self.kernel_size // 2
        center_pixel = unfolded[:, :, center_idx:center_idx + 1, :]
        diff = unfolded - center_pixel  # Pixel-wise difference
        diff = diff.view(x.size(0), x.size(1) * (self.kernel_size * self.kernel_size), x.size(2), x.size(3))
        out = self.conv(diff)
        return out


class FourierPDC(nn.Module):
    def __init__(self, in_channels):
        super(FourierPDC, self).__init__()
        self.pdc = PDC(in_channels)

    def forward(self, x):
        # 傅里叶变换并取幅度谱
        fft = torch.fft.fft2(x)
        mag = torch.abs(fft)
        # log 频谱作为特征引导
        log_mag = torch.log1p(mag)
        # 与PDC融合
        pdc_out = self.pdc(x)
        # 确保形状匹配，可能需要扩展维度
        if log_mag.shape != pdc_out.shape:
            log_mag = log_mag.expand_as(pdc_out)
        out = pdc_out * log_mag
        return out