"""
TDDNet — Tunnel Defect Detection Network

Reconstructed from state_dict keys of best_epoch_weights.pth.
Uses EXACT attribute names matching the checkpoint for lossless weight loading.

Architecture: YOLO-based with Darknet backbone, SPPCSPC, FPN-PAN, ACmix, RepConv.
4 detection heads: P2, P3, P4, P5.
Head output: na * (nc + 5) channels per scale.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.common import Conv, CSPBlockBackbone, CSPBlockNeck, SPPCSPC, ACmix, RepConv


class TDDNet(nn.Module):
    """
    TDDNet — exact name match with checkpoint.

    Key naming:
      backbone.stem.*
      backbone.dark{2,3,4,5}.*
      sppcspc.*
      conv_for_P5, conv_for_P4, conv_for_feat{1,2}
      conv3_for_upsample{1,2}.*
      cbs.*, acmix.*, h4_conv.*, rep_conv_{1,2,3,4}.*
      down_sample{1,2}.*, conv3_for_downsample{1,2}.*
      yolo_head_P{2,3,4,5}.*
    """

    def __init__(self, num_classes=3, anchors_per_scale=3):
        super().__init__()
        self.num_classes = num_classes
        self.na = anchors_per_scale
        self.no = num_classes + 5            # outputs per anchor: x,y,w,h,obj,cls...
        h_out = self.na * (num_classes + 5)  # 24 for na=3, nc=3

        # --- Backbone ---
        # backbone.stem (nn.Sequential)
        stem = nn.Sequential()
        stem.add_module('0', Conv(3, 32, 3, stride=2))
        stem.add_module('1', Conv(32, 64, 3, stride=2))
        stem.add_module('2', Conv(64, 64, 3, stride=1))
        self.backbone = nn.Module()
        self.backbone.add_module('stem', stem)

        # backbone.dark2
        dark2 = nn.Sequential()
        dark2.add_module('0', Conv(64, 128, 3, stride=2))                   # dark2.0 (plain Conv)
        dark2.add_module('1', CSPBlockBackbone(128, 256, n=4, hidden=64))   # dark2.1
        self.backbone.add_module('dark2', dark2)

        # backbone.dark3
        dark3 = nn.Sequential()
        dark3.add_module('0', _make_transition(256, 128))                    # dark3.0 (cv1+cv2+cv3)
        dark3.add_module('1', CSPBlockBackbone(256, 512, n=4, hidden=128))  # dark3.1
        self.backbone.add_module('dark3', dark3)

        # backbone.dark4
        dark4 = nn.Sequential()
        dark4.add_module('0', _make_transition(512, 256))                    # dark4.0 (cv1+cv2+cv3)
        dark4.add_module('1', CSPBlockBackbone(512, 1024, n=4, hidden=256))  # dark4.1
        self.backbone.add_module('dark4', dark4)

        # backbone.dark5
        dark5 = nn.Sequential()
        dark5.add_module('0', _make_transition(1024, 512))                   # dark5.0 (cv1+cv2+cv3)
        dark5.add_module('1', CSPBlockBackbone(1024, 1024, n=4, hidden=256))  # dark5.1
        self.backbone.add_module('dark5', dark5)

        # --- SPPCSPC ---
        self.sppcspc = SPPCSPC(1024, 512)

        # --- FPN Top-Down ---
        self.conv_for_P5 = Conv(512, 256, 1)
        self.conv_for_feat2 = Conv(1024, 256, 1)    # d4 → 256
        # CSP: 512 in, 256 out; hidden=256, half=128
        self.conv3_for_upsample1 = CSPBlockNeck(512, 256, n=4, hidden=256, half=128)

        self.conv_for_P4 = Conv(256, 128, 1)
        self.conv_for_feat1 = Conv(512, 128, 1)     # d3 → 128
        # CSP: 256 in, 128 out; hidden=128, half=64
        self.conv3_for_upsample2 = CSPBlockNeck(256, 128, n=4, hidden=128, half=64)

        # --- P2 extra branch ---
        self.cbs = Conv(256, 128, 1)
        self.acmix = ACmix(128, 128)
        # h4_conv: 256 in, 128 out; hidden=128, half=64
        self.h4_conv = CSPBlockNeck(256, 128, n=4, hidden=128, half=64)
        self.rep_conv_4 = RepConv(128, 128)
        self.yolo_head_P2 = nn.Conv2d(128, h_out, 1, bias=True)

        # --- PAN Bottom-Up ---
        # down_sample1: 128 in, produces 256 out (dual 128 paths)
        ds1 = nn.Module()
        ds1.add_module('cv1', Conv(128, 128, 1))
        ds1.add_module('cv2', Conv(128, 128, 1))
        ds1.add_module('cv3', Conv(128, 128, 3, stride=2))
        self.down_sample1 = ds1
        # CSP: 512 in, 256 out; hidden=256, half=128
        self.conv3_for_downsample1 = CSPBlockNeck(512, 256, n=4, hidden=256, half=128)

        # down_sample2: 256 in, produces 512 out (dual 256 paths)
        ds2 = nn.Module()
        ds2.add_module('cv1', Conv(256, 256, 1))
        ds2.add_module('cv2', Conv(256, 256, 1))
        ds2.add_module('cv3', Conv(256, 256, 3, stride=2))
        self.down_sample2 = ds2
        # CSP: 1024 in, 512 out; hidden=512, half=256
        self.conv3_for_downsample2 = CSPBlockNeck(1024, 512, n=4, hidden=512, half=256)

        # RepConv heads
        self.rep_conv_1 = RepConv(128, 256)   # P3 level
        self.rep_conv_2 = RepConv(256, 512)   # P4 level
        self.rep_conv_3 = RepConv(512, 1024)  # P5 level

        # Detection heads
        self.yolo_head_P3 = nn.Conv2d(256, h_out, 1, bias=True)
        self.yolo_head_P4 = nn.Conv2d(512, h_out, 1, bias=True)
        self.yolo_head_P5 = nn.Conv2d(1024, h_out, 1, bias=True)

    def forward(self, x):
        # --- Backbone ---
        x = self.backbone.stem(x)                    # [B,64,H/4,W/4]

        x = self.backbone.dark2[0](x)                # [B,128,H/8,W/8]  (Conv with stride=2)
        d2 = self.backbone.dark2[1](x)               # [B,256,H/8,W/8]

        x = _transition_forward(self.backbone.dark3[0], d2)  # [B,128,H/16,W/16]
        d3 = self.backbone.dark3[1](x)               # [B,512,H/16,W/16]

        x = _transition_forward(self.backbone.dark4[0], d3)  # [B,256,H/32,W/32]
        d4 = self.backbone.dark4[1](x)               # [B,1024,H/32,W/32]

        x = _transition_forward(self.backbone.dark5[0], d4)  # [B,512,H/64,W/64]
        d5 = self.backbone.dark5[1](x)               # [B,1024,H/64,W/64]

        # SPPCSPC
        p5_spp = self.sppcspc(d5)                    # [B,512,H/64,W/64]

        # --- FPN ---
        # P5 → P4
        p5 = self.conv_for_P5(p5_spp)                # [B,256,H/64,W/64]
        p5_up = F.interpolate(p5, scale_factor=2, mode='nearest')  # [B,256,H/32,W/32]
        d4_feat = self.conv_for_feat2(d4)            # [B,256,H/32,W/32]
        p4_cat = torch.cat([p5_up, d4_feat], dim=1)  # [B,512,H/32,W/32]
        p4 = self.conv3_for_upsample1(p4_cat)        # [B,256,H/32,W/32]

        # P4 → P3
        p4_red = self.conv_for_P4(p4)                # [B,128,H/32,W/32]
        p4_up = F.interpolate(p4_red, scale_factor=2, mode='nearest')  # [B,128,H/16,W/16]
        d3_feat = self.conv_for_feat1(d3)            # [B,128,H/16,W/16]
        p3_cat = torch.cat([p4_up, d3_feat], dim=1)  # [B,256,H/16,W/16]
        p3 = self.conv3_for_upsample2(p3_cat)         # [B,128,H/16,W/16]

        # --- P2 branch ---
        p2_feat = self.cbs(p3_cat)                    # [B,128,H/16,W/16]
        p2_feat = self.acmix(p2_feat) + p2_feat       # residual
        p2_cat = torch.cat([p2_feat, p3], dim=1)      # [B,256,H/16,W/16]
        p2_out = self.h4_conv(p2_cat)                  # [B,128,H/16,W/16]
        p2_out = self.rep_conv_4(p2_out)               # [B,128,H/16,W/16]
        out_p2 = self.yolo_head_P2(p2_out)

        # --- PAN ---
        # P3 → P4
        ds1_out = _downsample_dual(self.down_sample1, p3)  # [B,256,H/32,W/32]
        p4_pan_in = torch.cat([ds1_out, p4], dim=1)        # [B,512,H/32,W/32]
        p4_pan = self.conv3_for_downsample1(p4_pan_in)     # [B,256,H/32,W/32]

        # P4 → P5
        ds2_out = _downsample_dual(self.down_sample2, p4_pan)  # [B,512,H/64,W/64]
        p5_pan_in = torch.cat([ds2_out, p5_spp], dim=1)         # [B,1024,H/64,W/64]
        p5_pan = self.conv3_for_downsample2(p5_pan_in)          # [B,512,H/64,W/64]

        # RepConv + Heads
        out_p3 = self.yolo_head_P3(self.rep_conv_1(p3))        # P3 FPN feat → head
        out_p4 = self.yolo_head_P4(self.rep_conv_2(p4_pan))    # P4 PAN feat → head
        out_p5 = self.yolo_head_P5(self.rep_conv_3(p5_pan))    # P5 PAN feat → head

        return [out_p2, out_p3, out_p4, out_p5]

    def load_backbone_weights(self, state_dict, verbose=True):
        """Load weights, reporting mismatches."""
        model_dict = self.state_dict()
        matched = {}
        missing, shape_err, unused = [], [], []

        for k, v in state_dict.items():
            if k in model_dict:
                if model_dict[k].shape == v.shape:
                    matched[k] = v
                else:
                    shape_err.append((k, list(model_dict[k].shape), list(v.shape)))
            else:
                unused.append(k)
        for k in model_dict:
            if k not in state_dict:
                missing.append(k)

        if verbose:
            print(f'Matched: {len(matched)}/{len(model_dict)}')
            if missing:
                print(f'  Missing ({len(missing)}): {missing[:5]}...')
            if shape_err:
                print(f'  Shape errors ({len(shape_err)}):')
                for k, ms, cs in shape_err[:5]:
                    print(f'    {k}: model={ms}, ckpt={cs}')
            if unused:
                print(f'  Unused ({len(unused)}): {unused[:5]}...')

        self.load_state_dict(matched, strict=False)
        return len(matched), len(missing), len(shape_err)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_transition(in_ch, out_ch):
    """Build a Transition module (cv1+cv2+cv3). Used for dark3/4/5.0."""
    m = nn.Module()
    m.add_module('cv1', Conv(in_ch, out_ch, 1))
    m.add_module('cv2', Conv(in_ch, out_ch, 1))
    m.add_module('cv3', Conv(out_ch, out_ch, 3, stride=2))
    return m


def _transition_forward(trans, x):
    """
    Forward through a transition block (dark3/4/5.0).

    Channel math (derived from checkpoint weights):
      cv1: Conv(in_ch → out_ch, 1x1)   e.g. 256→128
      cv2: Conv(in_ch → out_ch, 1x1)   e.g. 256→128
      cv3: Conv(out_ch → out_ch, 3x3, stride=2)  e.g. 128→128 @ H/(next)

    The transition must output 2*out_ch channels (256 / 512 / 1024) to feed the
    following CSPBlockBackbone (whose cv1/cv2 are Conv(2*out_ch → out_ch)).
    Since cv3 is a single Conv with in_ch=out_ch, we apply it to BOTH reduced
    branches and concatenate the stride-2 results:
        cat(cv3(cv1(x)), cv3(cv2(x)))  -> 2*out_ch @ H/(next)
    """
    b1 = trans.cv3(trans.cv1(x))
    b2 = trans.cv3(trans.cv2(x))
    return torch.cat([b1, b2], dim=1)


def _downsample_dual(ds_module, x):
    """Dual-path downsample for PAN: cv1+cv3 + cv2+avgpool → double channels."""
    path1 = ds_module.cv3(ds_module.cv1(x))
    path2 = F.avg_pool2d(ds_module.cv2(x), 2, 2)
    return torch.cat([path1, path2], dim=1)
