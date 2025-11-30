"""A lightweight YOLO-like head producing class logits and bbox predictions.

This head is intentionally simple: for each feature map it outputs a
classification score map and a 4-channel bbox regression map.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class DecoupledHeadLayer(nn.Module):
    def __init__(self, in_ch, num_classes):
        super().__init__()
        self.cls_branch = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, num_classes, 1)
        )
        self.reg_branch = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, 4, 1)
        )

    def forward(self, x):
        return self.cls_branch(x), self.reg_branch(x)


class YOLOHead(nn.Module):
    def __init__(self, in_channels=256, num_classes=1, apply_pca=False):
        super().__init__()
        self.apply_pca = apply_pca
        self.layers = nn.ModuleList([DecoupledHeadLayer(in_channels, num_classes) for _ in range(3)])

    def forward(self, features):
        # features: list of 3 tensors [P3, P4, P5]
        cls_outputs = []
        reg_outputs = []
        for i, f in enumerate(features):
            cls_out, reg_out = self.layers[i](f)
            cls_outputs.append(cls_out)
            reg_outputs.append(reg_out)
        return {'cls': cls_outputs, 'box': reg_outputs}


def build(**kwargs):
    in_ch = kwargs.get('in_channels', 256)
    num_classes = kwargs.get('num_classes', 1)
    apply_pca = kwargs.get('apply_pca', False)
    return YOLOHead(in_channels=in_ch, num_classes=num_classes, apply_pca=apply_pca)
