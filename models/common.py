"""
Common building blocks for TDDNet — YOLO-based defect detection.
ELAN-style CSP blocks with concatenated intermediate outputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Basic blocks
# ---------------------------------------------------------------------------

class Conv(nn.Module):
    """Conv2d + BatchNorm2d + SiLU."""
    def __init__(self, in_ch, out_ch, kernel=1, stride=1, padding=None, bias=False):
        super().__init__()
        if padding is None:
            padding = kernel // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


# ---------------------------------------------------------------------------
# CSP blocks (backbone & neck variants)
# ---------------------------------------------------------------------------

class CSPBlockBackbone(nn.Module):
    """
    Backbone CSP (ELAN-style).

    cv1: Conv(in_ch → hidden, 1x1)
    cv2: Conv(in_ch → hidden, 1x1)
    cv3: n × Conv(hidden→hidden, 3x3) sequential
         ALL intermediate outputs concatenated
    cv4: Conv(n * hidden → out_ch, 1x1)   [out_ch == n * hidden for backbone]

    cv1 output is NOT used in forward (exists for weight compatibility only).
    """

    def __init__(self, in_ch, out_ch, n=4, hidden=None):
        super().__init__()
        if hidden is None:
            hidden = out_ch // n
        self.hidden = hidden
        self.n = n

        self.cv1 = Conv(in_ch, hidden, 1)
        self.cv2 = Conv(in_ch, hidden, 1)

        cv3_list = []
        for _ in range(n):
            cv3_list.append(Conv(hidden, hidden, 3))
        self.cv3 = nn.ModuleList(cv3_list)

        self.cv4 = Conv(n * hidden, out_ch, 1)

    def forward(self, x):
        y2 = self.cv2(x)
        intermediates = []
        for m in self.cv3:
            y2 = m(y2)
            intermediates.append(y2)
        return self.cv4(torch.cat(intermediates, dim=1))


class CSPBlockNeck(nn.Module):
    """
    Neck CSP (FPN/PAN style).

    cv1: Conv(in_ch → hidden, 1x1)
    cv2: Conv(in_ch → hidden, 1x1)
    cv3: n blocks, first reduces hidden→hidden//2, rest hidden//2→hidden//2
         ALL intermediate outputs concatenated with cv1 and cv2
    cv4: Conv((hidden + hidden + half * n) → out_ch, 1x1)
           = Conv(hidden * (n/2 + 2) → out_ch, 1x1)
    """

    def __init__(self, in_ch, out_ch, n=4, hidden=None, half=None):
        super().__init__()
        if hidden is None:
            # Infer from cv1 weight shape. Use in_ch // 2 as fallback.
            hidden = in_ch // 2
        if half is None:
            half = hidden // 2
        self.hidden = hidden
        self.half = half
        self.n = n

        self.cv1 = Conv(in_ch, hidden, 1)
        self.cv2 = Conv(in_ch, hidden, 1)

        # cv3: first block hidden→half, rest half→half
        cv3_list = [Conv(hidden, half, 3)]
        for _ in range(n - 1):
            cv3_list.append(Conv(half, half, 3))
        self.cv3 = nn.ModuleList(cv3_list)

        # cv4_in = hidden + hidden + half*n
        cv4_in = hidden * 2 + half * n
        self.cv4 = Conv(cv4_in, out_ch, 1)

    def forward(self, x):
        y1 = self.cv1(x)              # hidden channels
        y2 = self.cv2(x)              # hidden channels (kept, NOT consumed by cv3)

        # cv3 chain runs on a copy; the original y2 is preserved for the concat.
        # cv4_in = hidden*2 + half*n  -> matches checkpoint cat width.
        intermediates = []
        t = y2
        for m in self.cv3:
            t = m(t)
            intermediates.append(t)

        cat = torch.cat([y1, y2] + intermediates, dim=1)
        return self.cv4(cat)


# ---------------------------------------------------------------------------
# SPPCSPC (Spatial Pyramid Pooling + CSP)
# ---------------------------------------------------------------------------

class SPPCSPC(nn.Module):
    """
    SPPCSPC neck module.
    cv1(in→hidden), cv2(in→hidden), cv3,cv4(hidden), SPP(3 pools),
    cv5(4*hidden→hidden), cv6(hidden), cv7(2*hidden→out)
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()
        hidden = out_ch
        self.cv1 = Conv(in_ch, hidden, 1)
        self.cv2 = Conv(in_ch, hidden, 1)
        self.cv3 = Conv(hidden, hidden, 3)
        self.cv4 = Conv(hidden, hidden, 1)
        self.m = nn.ModuleList([
            nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2) for k in (5, 9, 13)
        ])
        self.cv5 = Conv(hidden * 4, hidden, 1)
        self.cv6 = Conv(hidden, hidden, 3)
        self.cv7 = Conv(hidden * 2, out_ch, 1)

    def forward(self, x):
        x1 = self.cv4(self.cv3(self.cv1(x)))
        y1 = self.cv2(x)
        y2_spp = torch.cat([x1] + [m(x1) for m in self.m], dim=1)
        y2 = self.cv6(self.cv5(y2_spp))
        return self.cv7(torch.cat([y1, y2], dim=1))


# ---------------------------------------------------------------------------
# ACmix — Self-Attention + Convolution hybrid (simplified)
# ---------------------------------------------------------------------------

class ACmix(nn.Module):
    """
    ACmix module — matching checkpoint structure.
    conv1: Conv2d (no BN, no activation) — originally Conv+BN+SiLU but ckpt has plain Conv2d
    conv2, conv3: plain Conv2d
    conv_p: Conv2d(2→32)
    fc: Conv2d(12→9)
    dep_conv: Conv2d(9→128)
    rate1, rate2: learnable fusion scalars
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.rate1 = nn.Parameter(torch.ones(1))
        self.rate2 = nn.Parameter(torch.ones(1))
        # Plain Conv2d (no BN/activation) to match checkpoint keys exactly
        self.conv1 = nn.Conv2d(in_ch, out_ch, 1, bias=True)
        self.conv2 = nn.Conv2d(in_ch, out_ch, 1, bias=True)
        self.conv3 = nn.Conv2d(in_ch, out_ch, 1, bias=True)
        self.conv_p = nn.Conv2d(2, 32, 1, bias=True)
        self.fc = nn.Conv2d(12, 9, 1, bias=False)
        self.dep_conv = nn.Conv2d(9, out_ch, 3, padding=1, bias=False)

    def forward(self, x):
        identity = x
        conv_out = F.silu(self.conv1(x))
        attn_out = self.conv2(x)
        return identity + self.rate1 * conv_out + self.rate2 * attn_out


# ---------------------------------------------------------------------------
# RepConv — Reparameterizable Convolution
# ---------------------------------------------------------------------------

class RepConv(nn.Module):
    """
    RepConv with training-time 3-branch structure.
    rbr_dense: 3×3 conv + BN
    rbr_1x1: 1×1 conv + BN
    rbr_identity: BN only (when in_ch == out_ch and stride == 1)
    """

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride

        self.rbr_dense = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.rbr_1x1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride, 0, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        if in_ch == out_ch and stride == 1:
            self.rbr_identity = nn.BatchNorm2d(out_ch)
        else:
            self.rbr_identity = None

    def forward(self, x):
        out = self.rbr_dense(x) + self.rbr_1x1(x)
        if self.rbr_identity is not None:
            out = out + self.rbr_identity(x)
        return F.silu(out)
