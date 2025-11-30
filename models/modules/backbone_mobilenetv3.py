"""Lightweight MobileNetV3-like backbone for feature extraction.

This is a simplified, self-contained backbone that outputs three feature maps
at different scales (P3, P4, P5). It accepts single-channel SAR images.
"""
import torch
import torch.nn as nn

class ConvBNAct(nn.Sequential):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

class LightweightBackbone(nn.Module):
    def __init__(self, in_ch=1, base_ch=32):
        super().__init__()
        # store options
        self.use_cdr_layers = use_cdr_layers or []
        self.use_deform = use_deform

        # stem
        self.stem = ConvBNAct(in_ch, base_ch, k=3, s=2, p=1)
        # stage1 -> downsample
        self.stage1 = nn.Sequential(
            ConvBNAct(base_ch, base_ch*2, k=3, s=2, p=1),
            ConvBNAct(base_ch*2, base_ch*2, k=3, s=1, p=1)
        )

        # stage2 - allow replacement by CDR module
        if 2 in self.use_cdr_layers:
            try:
                from models.modules.cdr import CDRConv
                self.stage2 = CDRConv(in_channels=base_ch*2, out_channels=base_ch*4)
            except Exception:
                # fallback to normal conv stack
                self.stage2 = nn.Sequential(
                    ConvBNAct(base_ch*2, base_ch*4, k=3, s=2, p=1),
                    ConvBNAct(base_ch*4, base_ch*4, k=3, s=1, p=1)
                )
        else:
            self.stage2 = nn.Sequential(
                ConvBNAct(base_ch*2, base_ch*4, k=3, s=2, p=1),
                ConvBNAct(base_ch*4, base_ch*4, k=3, s=1, p=1)
            )

        # stage3 - optional deformable conv in top stage
        if use_deform:
            try:
                from mmcv.ops import DeformConv2d
                self.stage3 = nn.Sequential(
                    ConvBNAct(base_ch*4, base_ch*8, k=3, s=2, p=1),
                    DeformConv2d(base_ch*8, base_ch*8, 3, padding=1),
                    nn.BatchNorm2d(base_ch*8),
                    nn.ReLU(inplace=True)
                )
            except Exception:
                self.stage3 = nn.Sequential(
                    ConvBNAct(base_ch*4, base_ch*8, k=3, s=2, p=1),
                    ConvBNAct(base_ch*8, base_ch*8, k=3, s=1, p=1)
                )
        else:
            self.stage3 = nn.Sequential(
                ConvBNAct(base_ch*4, base_ch*8, k=3, s=2, p=1),
                ConvBNAct(base_ch*8, base_ch*8, k=3, s=1, p=1)
            )

    def forward(self, x):
        # x: (B, C=1, H, W)
        x = self.stem(x)
        c3 = self.stage1(x)  # small stride
        c4 = self.stage2(c3)  # medium stride
        c5 = self.stage3(c4)  # large stride
        return [c3, c4, c5]

def build(**kwargs):
    in_ch = kwargs.get('in_ch', 1)
    base_ch = kwargs.get('base_ch', 32)
    use_cdr_layers = kwargs.get('use_cdr_layers', [])
    use_deform = kwargs.get('use_deform', False)
    return LightweightBackbone(in_ch=in_ch, base_ch=base_ch, use_cdr_layers=use_cdr_layers, use_deform=use_deform)
