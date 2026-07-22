"""
YOLOv5-style loss for TDDNet.

Targets (in dataset) are [class, cx, cy, w, h] normalized to [0, 1] (per image,
already letterbox-adjusted). The model head outputs raw logits shaped
[B, na*(nc+5), H, W] per scale.

Decode (see detect.py) in closed form:
    box_xy_norm = (sigmoid(txy) * 2 - 0.5 + grid) / W
    box_wh_norm = (sigmoid(twh) * 2) ** 2 * stride / img_size

We invert these to obtain the raw-logit targets so we can train with
BCEWithLogitsLoss directly on the raw outputs (standard YOLO practice).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-7


def _make_grid(H, W, device):
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, device=device),
        torch.arange(W, device=device),
        indexing='ij',
    )
    return torch.stack((grid_x, grid_y), dim=-1).float()  # [H, W, 2]


def _logit(p):
    """Numerically stable logit of a probability p (clamped)."""
    p = p.clamp(_EPS, 1 - _EPS)
    return torch.log(p / (1 - p))


def build_yolo_targets(targets, strides, img_size, num_classes, na, device):
    """
    Build per-scale target tensors.

    Returns tuple of parallel lists (one entry per scale):
        t_obj  : [B, na, H, W]      objectness (0/1)
        t_box  : [B, na, H, W, 4]   raw-logit box targets (tx,ty,tw,th)
        t_cls  : [B, na, H, W, nc]  one-hot class targets

    Each ground-truth box is assigned to ALL scales (anchor-free multi-level
    assignment) at its centre grid cell and to every anchor, so every detection
    head receives a training signal. The inverted decode guarantees the target
    box, when decoded, is geometrically correct at each stride.
    """
    B = len(targets)
    t_obj, t_box, t_cls = [], [], []
    grids = []

    for si, stride in enumerate(strides):
        H = int(round(img_size / stride))
        W = H
        t_obj.append(torch.zeros((B, na, H, W), device=device))
        t_box.append(torch.zeros((B, na, H, W, 4), device=device))
        t_cls.append(torch.zeros((B, na, H, W, num_classes), device=device))
        grids.append(_make_grid(H, W, device))

    for b in range(B):
        tgt = targets[b]
        if tgt is None or tgt.numel() == 0:
            continue
        tgt = tgt.to(device)
        cls_ids = tgt[:, 0].long()
        for si, stride in enumerate(strides):
            H = t_obj[si].shape[-2]
            W = t_obj[si].shape[-1]
            cxn = tgt[:, 1]
            cyn = tgt[:, 2]
            gx = (cxn * W).floor().long().clamp(0, W - 1)
            gy = (cyn * H).floor().long().clamp(0, H - 1)
            tcx = (cxn * W - gx).clamp(_EPS, 1 - _EPS)
            tcy = (cyn * H - gy).clamp(_EPS, 1 - _EPS)

            w_norm = tgt[:, 3].clamp(_EPS, 1 - _EPS)
            h_norm = tgt[:, 4].clamp(_EPS, 1 - _EPS)
            sw = torch.sqrt(w_norm * img_size / stride) / 2.0
            sh = torch.sqrt(h_norm * img_size / stride) / 2.0

            tx_t = _logit((tcx + 0.5) / 2.0)
            ty_t = _logit((tcy + 0.5) / 2.0)
            tw_t = _logit(sw)
            th_t = _logit(sh)

            for i in range(len(cls_ids)):
                c, gyi, gxi = cls_ids[i].item(), gy[i].item(), gx[i].item()
                t_obj[si][b, :, gyi, gxi] = 1.0
                t_box[si][b, :, gyi, gxi, 0] = tx_t[i]
                t_box[si][b, :, gyi, gxi, 1] = ty_t[i]
                t_box[si][b, :, gyi, gxi, 2] = tw_t[i]
                t_box[si][b, :, gyi, gxi, 3] = th_t[i]
                t_cls[si][b, :, gyi, gxi, c] = 1.0

    return t_obj, t_box, t_cls


def compute_yolo_loss(preds, targets, img_size, num_classes, na=3, device='cpu',
                      box_gain=0.05, obj_gain=1.0, cls_gain=0.5):
    """
    Compute YOLO-style loss.

    Args:
        preds: list of 4 tensors [B, na*no, H, W] (no = num_classes + 5)
        targets: list (len B) of [N, 5] tensors ([class, cx, cy, w, h] norm)
        img_size: square training size (e.g. 640)
    Returns:
        (total_loss, dict_of_component_losses)
    """
    no = num_classes + 5
    strides = [img_size / p.shape[-2] for p in preds]  # one per scale

    t_obj, t_box, t_cls = build_yolo_targets(targets, strides, img_size, num_classes, na, device)

    obj_loss = torch.zeros(1, device=device)
    box_loss = torch.zeros(1, device=device)
    cls_loss = torch.zeros(1, device=device)
    n_scales = len(preds)

    for si, pred in enumerate(preds):
        B, C, H, W = pred.shape
        # Permute so the `no` (outputs-per-anchor) axis is LAST, matching detect.py.
        # This makes `...4:5` / `...:4` / `...5:` slice the correct channels.
        p = pred.view(B, na, no, H, W).permute(0, 1, 3, 4, 2).contiguous()  # [B, na, H, W, no]
        p_obj = p[..., 4:5].squeeze(-1)          # [B, na, H, W]
        p_box = p[..., :4]                        # [B, na, H, W, 4]
        p_cls = p[..., 5:]                        # [B, na, H, W, nc]

        tobj = t_obj[si]
        tbox = t_box[si]
        tcls = t_cls[si]

        # --- objectness (balanced BCE) ---
        n_pos = tobj.sum().clamp(min=1)
        n_neg = tobj.numel() - n_pos
        pos_weight = (n_neg / n_pos).clamp(max=1000.0)
        obj_bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        obj_loss = obj_loss + obj_bce(p_obj, tobj)

        # --- box + cls only on positive cells ---
        pos_mask = tobj > 0.5  # [B, na, H, W]
        if pos_mask.any():
            box_loss = box_loss + F.smooth_l1_loss(
                p_box[pos_mask], tbox[pos_mask], reduction='sum'
            ) / pos_mask.sum().clamp(min=1)
            cls_bce = nn.BCEWithLogitsLoss()
            cls_loss = cls_loss + cls_bce(p_cls[pos_mask], tcls[pos_mask])

    obj_loss = obj_loss / n_scales
    box_loss = box_loss / n_scales
    cls_loss = cls_loss / n_scales

    total = box_gain * box_loss + obj_gain * obj_loss + cls_gain * cls_loss
    return total, {
        'box': box_loss.item(),
        'obj': obj_loss.item(),
        'cls': cls_loss.item(),
        'total': total.item(),
    }
