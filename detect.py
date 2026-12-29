"""
Inference script for TDDNet — Metro Tunnel Defect Detection.

Usage:
    # Single image
    python detect.py --weights weights-TDDNet/best_epoch_weights.pth --source image.jpg
    
    # Folder
    python detect.py --weights weights-TDDNet/best_epoch_weights.pth --source path/to/images/
    
    # Webcam
    python detect.py --weights weights-TDDNet/best_epoch_weights.pth --source 0
"""

import os
import sys
import argparse
from pathlib import Path

import cv2
import torch
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from models.tddnet import TDDNet
from dataset import letterbox


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------

CLASS_NAMES = ['Class_0', 'Class_1', 'Class_2']  # Update with actual names
COLORS = [
    (0, 255, 0),    # green
    (0, 0, 255),    # red
    (255, 0, 0),    # blue
    (255, 255, 0),  # cyan
    (255, 0, 255),  # magenta
    (0, 255, 255),  # yellow
    (128, 0, 128),  # purple
    (128, 128, 0),  # teal
]


def decode_predictions(predictions, img_shape, conf_thres=0.25, iou_thres=0.45, num_classes=3):
    """
    Decode TDDNet raw predictions to bounding boxes.
    Simplified NMS-based decoding.

    Args:
        predictions: list of [B, na*(nc+5), H, W] tensors
        img_shape: original image (height, width)
        conf_thres: confidence threshold

    Returns:
        List of detections (x1,y1,x2,y2,conf,cls) per image
    """
    device = predictions[0].device
    all_dets = []

    for feat in predictions:
        B, C, H, W = feat.shape
        na = 3
        nc = num_classes
        no = nc + 5

        # Reshape: [B, na, no, H, W] → [B, na, H, W, no]
        feat = feat.view(B, na, no, H, W).permute(0, 1, 3, 4, 2).contiguous()

        # Sigmoid for box and obj
        box = feat[..., :4].sigmoid()  # tx, ty, tw, th
        obj = feat[..., 4:5].sigmoid()  # objectness
        cls = feat[..., 5:].sigmoid()   # class scores

        # Grid
        grid_y, grid_x = torch.meshgrid(torch.arange(H, device=device),
                                         torch.arange(W, device=device), indexing='ij')
        grid = torch.stack((grid_x, grid_y), dim=-1).float()

        # Anchor-based decoding (simplified: treat as anchor-free with stride)
        stride_h = img_shape[0] / H
        stride_w = img_shape[1] / W

        # Decode box centers relative to grid
        box_xy = (box[..., :2] * 2 - 0.5 + grid) / torch.tensor([W, H], device=device)
        box_wh = (box[..., 2:4] * 2) ** 2 * torch.tensor([stride_w, stride_h], device=device) / img_shape[1]

        # Since these are normalized: scale back to pixel
        box_xy = box_xy * torch.tensor([img_shape[1], img_shape[0]], device=device)
        box_wh = box_wh * torch.tensor([img_shape[1], img_shape[0]], device=device)

        # Convert to x1, y1, x2, y2
        half_wh = box_wh / 2
        x1 = box_xy[..., 0] - half_wh[..., 0]
        y1 = box_xy[..., 1] - half_wh[..., 1]
        x2 = box_xy[..., 0] + half_wh[..., 0]
        y2 = box_xy[..., 1] + half_wh[..., 1]

        # Score = obj * cls_max
        cls_score, cls_id = cls.max(dim=-1)  # [B, na, H, W]
        score = obj.squeeze(-1) * cls_score  # [B, na, H, W]

        # Filter by confidence
        mask = score > conf_thres
        if mask.any():
            dets = []
            for b in range(B):
                b_mask = mask[b]
                if b_mask.any():
                    b_dets = torch.stack([
                        x1[b][b_mask], y1[b][b_mask], x2[b][b_mask], y2[b][b_mask],
                        score[b][b_mask], cls_id[b][b_mask].float(),
                    ], dim=-1)
                    dets.append(b_dets)
                else:
                    dets.append(torch.zeros((0, 6), device=device))
            all_dets.append(dets)
        else:
            all_dets.append([torch.zeros((0, 6), device=device) for _ in range(B)])

    # Combine across scales
    B = predictions[0].shape[0]
    combined = []
    for b in range(B):
        b_dets = []
        for scale_dets in all_dets:
            if len(scale_dets[b]) > 0:
                b_dets.append(scale_dets[b])
        if b_dets:
            combined.append(torch.cat(b_dets, dim=0))
        else:
            combined.append(torch.zeros((0, 6), device=device))

    # NMS per image
    results = []
    for dets in combined:
        if len(dets) == 0:
            results.append(np.zeros((0, 6)))
        else:
            # Simple NMS
            keep = torchvision_nms(dets[:, :4], dets[:, 4], iou_thres)
            results.append(dets[keep].cpu().numpy())

    return results


def torchvision_nms(boxes, scores, iou_threshold):
    """Simple NMS implementation."""
    if len(boxes) == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)

    # Sort by score
    _, order = scores.sort(descending=True)
    keep = []

    while order.numel() > 0:
        if order.numel() == 1:
            keep.append(order.item())
            break
        i = order[0]
        keep.append(i.item())

        # IoU with remaining
        xx1 = torch.max(boxes[i, 0], boxes[order[1:], 0])
        yy1 = torch.max(boxes[i, 1], boxes[order[1:], 1])
        xx2 = torch.min(boxes[i, 2], boxes[order[1:], 2])
        yy2 = torch.min(boxes[i, 3], boxes[order[1:], 3])

        w = (xx2 - xx1).clamp(min=0)
        h = (yy2 - yy1).clamp(min=0)
        inter = w * h

        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_o = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / (area_i + area_o - inter + 1e-16)

        idx = (iou <= iou_threshold).nonzero(as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            break
        order = order[idx + 1]

    return torch.tensor(keep, device=boxes.device)


def draw_detections(img, detections, class_names=None, colors=None):
    """Draw bounding boxes on image."""
    if class_names is None:
        class_names = CLASS_NAMES
    if colors is None:
        colors = COLORS

    for det in detections:
        if len(det) == 0:
            continue
        x1, y1, x2, y2, conf, cls_id = det
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cls_id = int(cls_id)
        color = colors[cls_id % len(colors)]
        label = f'{class_names[cls_id]}: {conf:.2f}'

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 2)

    return img


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Load model
    print(f'Loading model from {args.weights}...')
    model = TDDNet(num_classes=args.num_classes).to(device)
    state_dict = torch.load(args.weights, map_location=device, weights_only=True)
    model.load_backbone_weights(state_dict)
    model.eval()
    print('Model loaded.')

    # Load class names
    class_names = CLASS_NAMES
    if args.names and os.path.exists(args.names):
        with open(args.names, 'r') as f:
            class_names = [line.strip() for line in f if line.strip()]
    if len(class_names) < args.num_classes:
        class_names.extend([f'Class_{i}' for i in range(len(class_names), args.num_classes)])
    print(f'Classes: {class_names[:args.num_classes]}')

    # Determine source type
    source = args.source
    if source.isdigit() or source == '0':
        # Webcam
        cap = cv2.VideoCapture(int(source))
        print(f'Webcam opened. Press "q" to quit.')
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            process_and_display(model, frame, device, args, class_names)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
    elif os.path.isdir(source):
        # Image folder
        img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')
        img_paths = [p for p in Path(source).rglob('*') if p.suffix.lower() in img_exts]
        print(f'Found {len(img_paths)} images.')

        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        for img_path in tqdm(img_paths, desc='Detecting'):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            result = process_image(model, img, device, args)
            result_img = draw_detections(img, result, class_names)
            out_path = output_dir / img_path.name
            cv2.imwrite(str(out_path), result_img)
        print(f'Results saved to {output_dir}')
    else:
        # Single image
        img = cv2.imread(source)
        if img is None:
            print(f'Error: Cannot read image {source}')
            return
        process_and_display(model, img, device, args, class_names)
        cv2.waitKey(0)

    cv2.destroyAllWindows()


def process_image(model, img, device, args):
    """Run inference on a single image."""
    h0, w0 = img.shape[:2]

    # Preprocess
    img_pp, ratio, (dw, dh) = letterbox(img, args.img_size, auto=False)
    inp = img_pp[:, :, ::-1].transpose(2, 0, 1).copy()  # RGB, CHW
    inp = torch.from_numpy(inp).float().unsqueeze(0).to(device) / 255.0

    with torch.no_grad():
        preds = model(inp)

    # Decode
    detections = decode_predictions(preds, (h0, w0), conf_thres=args.conf_thres,
                                     num_classes=args.num_classes)
    return detections[0]  # Single image


def process_and_display(model, img, device, args, class_names):
    """Process image and display results."""
    dets = process_image(model, img, device, args)
    img_out = draw_detections(img.copy(), dets, class_names)
    cv2.imshow('TDDNet Detection', img_out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TDDNet Inference')
    parser.add_argument('--weights', type=str,
                        default='weights-TDDNet/best_epoch_weights.pth',
                        help='Model weights path')
    parser.add_argument('--source', type=str, default='0',
                        help='Image path / folder / webcam (0)')
    parser.add_argument('--output', type=str, default='outputs/detections',
                        help='Output directory for results')
    parser.add_argument('--img-size', type=int, default=640,
                        help='Inference image size')
    parser.add_argument('--conf-thres', type=float, default=0.25,
                        help='Confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45,
                        help='NMS IoU threshold')
    parser.add_argument('--num-classes', type=int, default=3,
                        help='Number of classes')
    parser.add_argument('--names', type=str, default='',
                        help='Class names file (one per line)')

    args = parser.parse_args()
    main(args)
