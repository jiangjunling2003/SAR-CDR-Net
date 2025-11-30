"""FasterNet simplified implementation: depthwise-separable conv blocks.

This module offers a small stack of depthwise-separable convolutions
to act as a lightweight feature extractor or plugin block.
"""
import torch
import torch.nn as nn

class DWConv(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, k, stride=s, padding=p, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return self.act(x)

class FasterNet(nn.Module):
    def __init__(self, in_ch=256, out_ch=256, num_blocks=3):
        super().__init__()
        blocks = []
        for _ in range(num_blocks):
            blocks.append(DWConv(in_ch, out_ch))
            in_ch = out_ch
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)

def build(**kwargs):
    in_ch = kwargs.get('in_ch', 256)
    out_ch = kwargs.get('out_ch', 256)
    num_blocks = kwargs.get('num_blocks', 3)
    return FasterNet(in_ch=in_ch, out_ch=out_ch, num_blocks=num_blocks)
