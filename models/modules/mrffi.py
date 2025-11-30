"""MRFFI (Multi-Resolution Feature Fusion Injector).

This implementation provides a simple multi-resolution fusion block that
accepts a list of feature maps and adaptively fuses them using
1x1 reductions and upsampling. It is lightweight and suitable as a
replaceable component in experiments.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class MRFFI(nn.Module):
    def __init__(self, in_channels_list=(64, 128, 256), out_channels=256):
        super().__init__()
        self.reductions = nn.ModuleList([nn.Conv2d(c, out_channels, 1) for c in in_channels_list])
        self.fuse = nn.Sequential(nn.Conv2d(out_channels*3, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU())

    def forward(self, feats):
        # feats: list of three tensors [C3, C4, C5]
        assert len(feats) == len(self.reductions)
        processed = []
        target_size = feats[0].shape[-2:]
        for f, r in zip(feats, self.reductions):
            p = r(f)
            if p.shape[-2:] != target_size:
                p = F.interpolate(p, size=target_size, mode='nearest')
            processed.append(p)
        cat = torch.cat(processed, dim=1)
        out = self.fuse(cat)
        return out

def build(**kwargs):
    in_channels = kwargs.get('in_channels', (64,128,256))
    out_channels = kwargs.get('out_channels', 256)
    return MRFFI(in_channels_list=in_channels, out_channels=out_channels)
