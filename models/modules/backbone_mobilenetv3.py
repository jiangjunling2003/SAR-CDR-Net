"""MobileNetV3-based backbone adapted for SAR.

This backbone returns three feature maps (C3, C4, C5) suitable for a neck/FPN.
It supports:
- variable input channels (`in_ch`, 1 or 2 for SAR complex channels)
- scaling via `base_ch` (mapped to MobileNet multiplier)
- optional application of `CDRConv` to selected extracted features (via `use_cdr_layers`)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def h_sigmoid(x, inplace=True):
    return F.relu6(x + 3., inplace=inplace) / 6.


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        return h_sigmoid(x, self.inplace)


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        out = F.relu6(x + 3., inplace=self.inplace) / 6.
        return out * x


def _make_divisible(v, divisor=8, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class SqueezeBlock(nn.Module):
    def __init__(self, exp_size, divide=4):
        super(SqueezeBlock, self).__init__()
        self.dense = nn.Sequential(
            nn.Linear(exp_size, exp_size // divide),
            nn.ReLU(inplace=True),
            nn.Linear(exp_size // divide, exp_size),
            h_sigmoid()
        )

    def forward(self, x):
        batch, channels, height, width = x.size()
        out = F.avg_pool2d(x, kernel_size=[height, width]).view(batch, -1)
        out = self.dense(out)
        out = out.view(batch, channels, 1, 1)
        return out * x


class MobileBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernal_size, stride, nonLinear, SE, exp_size):
        super(MobileBlock, self).__init__()
        self.out_channels = out_channels
        self.nonLinear = nonLinear
        self.SE = SE
        padding = (kernal_size - 1) // 2

        self.use_connect = stride == 1 and in_channels == out_channels

        if self.nonLinear == "RE":
            activation = nn.ReLU
        else:
            activation = h_swish

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, exp_size, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(exp_size),
            activation(inplace=True)
        )
        self.depth_conv = nn.Sequential(
            nn.Conv2d(exp_size, exp_size, kernel_size=kernal_size, stride=stride, padding=padding, groups=exp_size),
            nn.BatchNorm2d(exp_size),
        )

        if self.SE:
            self.squeeze_block = SqueezeBlock(exp_size)

        self.point_conv = nn.Sequential(
            nn.Conv2d(exp_size, out_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(out_channels),
            activation(inplace=True)
        )

    def forward(self, x):
        out = self.conv(x)
        out = self.depth_conv(out)
        if self.SE:
            out = self.squeeze_block(out)
        out = self.point_conv(out)
        if self.use_connect:
            return x + out
        else:
            return out


class MobileNetV3Backbone(nn.Module):
    def __init__(self, model_mode="LARGE", in_ch=1, base_ch=32, use_cdr_layers=None, use_deform=False):
        super(MobileNetV3Backbone, self).__init__()
        multiplier = float(base_ch) / 32.0
        self.model_mode = model_mode
        self.in_ch = in_ch
        self.use_cdr_layers = set(use_cdr_layers or [])
        self.use_deform = use_deform

        if model_mode == "LARGE":
            layers = [
                [16, 16, 3, 1, "RE", False, 16],
                [16, 24, 3, 2, "RE", False, 64],
                [24, 24, 3, 1, "RE", False, 72],
                [24, 40, 5, 2, "RE", True, 72],
                [40, 40, 5, 1, "RE", True, 120],
                [40, 40, 5, 1, "RE", True, 120],
                [40, 80, 3, 2, "HS", False, 240],
                [80, 80, 3, 1, "HS", False, 200],
                [80, 80, 3, 1, "HS", False, 184],
                [80, 80, 3, 1, "HS", False, 184],
                [80, 112, 3, 1, "HS", True, 480],
                [112, 112, 3, 1, "HS", True, 672],
                [112, 160, 5, 1, "HS", True, 672],
                [160, 160, 5, 2, "HS", True, 672],
                [160, 160, 5, 1, "HS", True, 960],
            ]
        else:
            layers = [
                [16, 16, 3, 2, "RE", True, 16],
                [16, 24, 3, 2, "RE", False, 72],
                [24, 24, 3, 1, "RE", False, 88],
                [24, 40, 5, 2, "RE", True, 96],
                [40, 40, 5, 1, "RE", True, 240],
                [40, 40, 5, 1, "RE", True, 240],
                [40, 48, 5, 1, "HS", True, 120],
                [48, 48, 5, 1, "HS", True, 144],
                [48, 96, 5, 2, "HS", True, 288],
                [96, 96, 5, 1, "HS", True, 576],
                [96, 96, 5, 1, "HS", True, 576],
            ]

        init_conv_out = _make_divisible(16 * multiplier)
        self.init_conv = nn.Sequential(
            nn.Conv2d(in_channels=in_ch, out_channels=init_conv_out, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(init_conv_out),
            h_swish(inplace=True),
        )

        blocks = []
        for in_c, out_c, k, s, nonlinear, se, exp in layers:
            in_c = _make_divisible(in_c * multiplier)
            out_c = _make_divisible(out_c * multiplier)
            exp = _make_divisible(exp * multiplier)
            blocks.append(MobileBlock(in_c, out_c, k, s, nonlinear, se, exp))
        self.block = nn.Sequential(*blocks)

        out_conv1_in = _make_divisible(layers[-1][0] * multiplier)
        out_conv1_out = _make_divisible(960 * multiplier)
        self.out_conv1 = nn.Sequential(
            nn.Conv2d(out_conv1_in, out_conv1_out, kernel_size=1, stride=1),
            nn.BatchNorm2d(out_conv1_out),
            h_swish(inplace=True),
        )

        self.apply(self._weights_init)

    def _weights_init(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
        elif isinstance(m, nn.Linear):
            n = m.weight.size(1)
            m.weight.data.normal_(0, 0.01)
            m.bias.data.zero_()

    def forward(self, x):
        # x: (B, in_ch, H, W)
        x = self.init_conv(x)
        feats = []
        out = x
        # collect outputs after blocks that downsample (stride=2)
        for i, b in enumerate(self.block):
            out = b(out)
            try:
                stride = b.depth_conv[0].stride[0]
            except Exception:
                stride = 1
            if stride == 2:
                feats.append(out)

        out = self.out_conv1(out)
        feats.append(out)

        if len(feats) >= 3:
            c3, c4, c5 = feats[-3], feats[-2], feats[-1]
        else:
            while len(feats) < 3:
                feats.insert(0, feats[0])
            c3, c4, c5 = feats[-3], feats[-2], feats[-1]

        outputs = [c3, c4, c5]
        if len(self.use_cdr_layers) > 0:
            try:
                from models.modules.cdr import CDRConv
                for idx in list(self.use_cdr_layers):
                    if 0 <= idx < 3:
                        in_ch = outputs[idx].shape[1]
                        cdr = CDRConv(in_channels=in_ch if in_ch <= 2 else 1, out_channels=in_ch)
                        outputs[idx] = cdr(outputs[idx])
            except Exception:
                pass

        return outputs


def build(**kwargs):
    in_ch = kwargs.get('in_ch', 1)
    base_ch = kwargs.get('base_ch', 32)
    use_cdr_layers = kwargs.get('use_cdr_layers', [])
    use_deform = kwargs.get('use_deform', False)
    return MobileNetV3Backbone(model_mode=kwargs.get('model_mode', 'LARGE'), in_ch=in_ch, base_ch=base_ch, use_cdr_layers=use_cdr_layers, use_deform=use_deform)
