"""SEAA: Spatial-Enhanced and Channel-Attention module.

Implements a squeeze-and-excitation style channel attention followed by a
light spatial attention map.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels//reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels//reduction, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.fc(x)
        return x * w

class SpatialAttention(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 1, 3, padding=1)

    def forward(self, x):
        att = torch.sigmoid(self.conv(x))
        return x * att

class SEAA(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.se = SEBlock(channels)
        self.sa = SpatialAttention(channels)

    def forward(self, x):
        x = self.se(x)
        x = self.sa(x)
        return x

def build(**kwargs):
    channels = kwargs.get('channels', 256)
    return SEAA(channels=channels)
