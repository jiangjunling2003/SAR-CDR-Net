"""Polarization Contrast Attention (PCA) module.

Implements a lightweight channel + spatial contrast attention to emphasize
polarization-distinctive features. This module is applied per feature map.
"""
import torch
import torch.nn as nn

class PolarizationContrastAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        mid = max(8, channels // 8)
        self.conv_reduce = nn.Conv2d(channels, mid, 1)
        self.bn = nn.BatchNorm2d(mid)
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid, max(4, mid//2), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(4, mid//2), mid, 1),
            nn.Sigmoid()
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(mid, 1, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B,C,H,W)
        f = self.conv_reduce(x)
        f = self.bn(f)
        ch = self.channel_att(f)
        sp = self.spatial_att(f)
        att = ch * sp
        return x * att

def build(**kwargs):
    channels = kwargs.get('channels', 256)
    return PolarizationContrastAttention(channels)
