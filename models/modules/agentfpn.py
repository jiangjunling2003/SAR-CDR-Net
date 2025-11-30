"""Agent-FPN implementation with proxy (agent) attention.

This module accepts a list of feature maps [C3, C4, C5] and returns fused
feature maps [P3, P4, P5] with the same spatial ordering.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class AgentAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.agent_token = nn.Parameter(torch.randn(1, channels, 1, 1))
        self.q = nn.Conv2d(channels, channels // 8, 1)
        self.k = nn.Conv2d(channels, channels // 8, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        B, C, H, W = x.shape
        agent = self.agent_token.expand(B, -1, -1, -1)

        Q = self.q(x).view(B, -1, H*W).permute(0, 2, 1)  # (B, HW, C')
        K = self.k(x).view(B, -1, H*W)  # (B, C', HW)
        V = self.v(x).view(B, -1, H*W).permute(0, 2, 1)  # (B, HW, C)

        agent_K = self.k(agent).view(B, -1, 1)  # (B, C', 1)
        agent_V = self.v(agent).view(B, -1, 1).permute(0, 2, 1)  # (B, 1, C)

        att = torch.softmax(torch.matmul(Q, agent_K), dim=1)  # (B,HW,1)
        # att (B, HW, 1)  matmul agent_V (B, 1, C) -> (B, HW, C)
        agent_att = torch.matmul(att, agent_V).permute(0, 2, 1).view(B, C, H, W)

        out = x + agent_att
        out = self.bn(out)
        return out

class AgentFPN(nn.Module):
    def __init__(self, in_channels=(64, 128, 256), out_channels=256):
        super().__init__()
        self.agent_atts = nn.ModuleList([AgentAttention(ch) for ch in in_channels])
        self.lateral_convs = nn.ModuleList([nn.Conv2d(ch, out_channels, 1) for ch in in_channels])
        self.fusion_convs = nn.ModuleList([nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in in_channels])

    def forward(self, inputs):
        # inputs: [C3, C4, C5]
        C3, C4, C5 = inputs
        C3 = self.agent_atts[0](C3)
        C4 = self.agent_atts[1](C4)
        C5 = self.agent_atts[2](C5)

        P5 = self.lateral_convs[2](C5)
        P4 = self.lateral_convs[1](C4) + F.interpolate(P5, size=C4.shape[2:], mode='nearest')
        P3 = self.lateral_convs[0](C3) + F.interpolate(P4, size=C3.shape[2:], mode='nearest')

        P5 = self.fusion_convs[2](P5)
        P4 = self.fusion_convs[1](P4)
        P3 = self.fusion_convs[0](P3)

        return [P3, P4, P5]

def build(**kwargs):
    in_channels = kwargs.get('in_channels', (64, 128, 256))
    out_channels = kwargs.get('out_channels', 256)
    return AgentFPN(in_channels=in_channels, out_channels=out_channels)
