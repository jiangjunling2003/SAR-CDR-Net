"""CDR: use complexPyTorch if available for proper complex conv layers, and optionally mmcv DeformConv2d.

This module prefers real complexPyTorch operators for better handling of polarization data.
If `complexPyTorch` is not installed, it falls back to the earlier two-real-convs approximation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from complexPyTorch.complexLayers import ComplexConv2d, ComplexBatchNorm2d
    HAS_COMPLEX = True
except Exception:
    ComplexConv2d = None
    ComplexBatchNorm2d = None
    HAS_COMPLEX = False

try:
    from mmcv.ops import DeformConv2d
    HAS_DEFORM = True
except Exception:
    DeformConv2d = None
    HAS_DEFORM = False


class FallbackComplexConv(nn.Module):
    """Fallback complex conv implemented using two real convs."""
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.real_conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding)
        self.imag_conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding)

    def forward(self, x):
        # accept (B,1,H,W) or (B,2,H,W) or complex tensor
        if torch.is_complex(x):
            real = x.real
            imag = x.imag
        else:
            if x.size(1) == 1:
                real = x
                imag = torch.zeros_like(x)
            elif x.size(1) == 2:
                real = x[:, 0:1]
                imag = x[:, 1:2]
            else:
                # split channels
                mid = x.size(1) // 2
                real = x[:, :mid]
                imag = x[:, mid:mid+mid]

        A = self.real_conv
        B = self.imag_conv
        real_out = A(real) - B(imag)
        imag_out = B(real) + A(imag)
        return torch.cat([real_out, imag_out], dim=1)


class CDRConv(nn.Module):
    def __init__(self, in_channels=1, out_channels=256, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        if HAS_COMPLEX:
            # complexPyTorch ComplexConv2d expects complex channel semantics; here we use it directly
            self.complex_conv = ComplexConv2d(in_channels, out_channels, kernel_size, stride=1, padding=pad)
            self.complex_bn = ComplexBatchNorm2d(out_channels)
            conv_out_ch = out_channels * 2
        else:
            self.complex_conv = FallbackComplexConv(in_channels, out_channels, kernel_size, padding=pad)
            self.complex_bn = None
            conv_out_ch = out_channels * 2

        # deformable / dynamic receptive field
        if HAS_DEFORM:
            self.deform = DeformConv2d(conv_out_ch, conv_out_ch, kernel_size, padding=pad)
        else:
            self.deform = nn.Conv2d(conv_out_ch, conv_out_ch, kernel_size, padding=pad)

        self.fusion = nn.Sequential(
            nn.Conv2d(conv_out_ch * 2, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        # x: (B,1,H,W) or (B,2,H,W) or complex
        c = self.complex_conv(x)
        if self.complex_bn is not None:
            c = self.complex_bn(c)
            # complex batchnorm returns complex; map to real tensor by concatenation
            if torch.is_complex(c):
                c = torch.cat([c.real, c.imag], dim=1)
        else:
            # fallback conv already returns concatenated real/imag
            pass

        c = F.relu(c)
        deform_out = F.relu(self.deform(c))
        fused = self.fusion(torch.cat([c, deform_out], dim=1))
        return fused


def build(**kwargs):
    in_ch = kwargs.get('in_ch', 1)
    out_ch = kwargs.get('out_ch', 256)
    k = kwargs.get('kernel_size', 3)
    return CDRConv(in_channels=in_ch, out_channels=out_ch, kernel_size=k)

