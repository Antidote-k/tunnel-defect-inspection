"""
TDDNet + TLCNet unified pipeline for metro tunnel defect inspection.

Two-stage architecture:
  1. TDDNet (detection) → locates defect regions in image
  2. TLCNet (classification) → classifies cropped regions into fine-grained types

Usage:
    from pipeline import DefectInspectionPipeline
    
    pipe = DefectInspectionPipeline(
        tddnet_path='weights-TDDNet/best_epoch_weights.pth',
        tlcnet_dir='weights-TLCNet/',
        num_classes=3,
    )
    results = pipe.detect_and_classify('tunnel_image.jpg')
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from pathlib import Path

from models.tddnet import TDDNet
from models.tlcnet import DynamicTLCNet, TLCNetEnsemble
from dataset import letterbox


class DefectInspectionPipeline:
    """
    End-to-end tunnel defect inspection pipeline.
    
    Flow:
      image → TDDNet → bounding boxes → crop regions → TLCNet → class labels
    """

    def __init__(self, tddnet_path, tlcnet_dir, num_classes=3, device=None,
                 img_size=640, conf_thres=0.25, ensemble=True):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.img_size = img_size
        self.conf_thres = conf_thres
        self.num_classes = num_classes

        # Load TDDNet
        print('Loading TDDNet...')
        self.tddnet = TDDNet(num_classes=num_classes).to(self.device)
        state_dict = torch.load(tddnet_path, map_location=self.device, weights_only=True)
        self.tddnet.load_backbone_weights(state_dict, verbose=False)
        self.tddnet.eval()
        print(f'  TDDNet: {sum(p.numel() for p in self.tddnet.parameters()):,} params')

        # Load TLCNet
        print('Loading TLCNet...')
        if ensemble:
            self.tlcnet = DynamicTLCNet.load_ensemble(tlcnet_dir, self.device)
        else:
            import os
            path = os.path.join(tlcnet_dir, 'TLCNet_onefold_final.pt')
            self.tlcnet = DynamicTLCNet.from_checkpoint(path, self.device)
        self.tlcnet.eval()
        print(f'  TLCNet: {sum(p.numel() for p in self.tlcnet.parameters()):,} params')

        # Class name mapping (from competition spec)
        self.class_names = [
            '裂缝', '渗漏水', '管片脱落掉块',   # 土建 (0-2)
            '扣件缺失', '扣件松动', '扣件断裂',  # 轨道 (3-5)
            '管线支架松脱', '接触轨异物侵限',     # 设备 (6-7)
        ]
        self.domain_map = {
            0: '土建结构', 1: '土建结构', 2: '土建结构',
            3: '轨道系统', 4: '轨道系统', 5: '轨道系统',
            6: '系统设备', 7: '系统设备',
        }

    @torch.no_grad()
    def detect_and_classify(self, image_path_or_array, return_visualization=True):
        """
        Run full pipeline on an image.

        Args:
            image_path_or_array: str path or np.ndarray (BGR)
            return_visualization: if True, return annotated image

        Returns:
            dict with keys: 'detections', 'classifications', 'visualization'
        """
        # Load image
        if isinstance(image_path_or_array, str):
            img = cv2.imread(image_path_or_array)
        else:
            img = image_path_or_array.copy()

        h0, w0 = img.shape[:2]

        # Preprocess for TDDNet
        img_pp, ratio, (dw, dh) = letterbox(img, self.img_size, auto=False)
        inp = img_pp[:, :, ::-1].transpose(2, 0, 1).copy()
        inp = torch.from_numpy(inp).float().unsqueeze(0).to(self.device) / 255.0

        # Stage 1: TDDNet detection
        preds = self.tddnet(inp)
        detections = self._decode_tddnet(preds, (h0, w0))

        # Stage 2: TLCNet classification per detection
        classifications = []
        for det in detections:
            if len(det) == 0:
                continue
            x1, y1, x2, y2, conf, cls_id = det
            x1, y1, x2, y2 = map(int, [max(0, x1), max(0, y1), min(w0, x2), min(h0, y2)])

            # Crop and classify
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                cls_pred = -1
                cls_conf = 0.0
            else:
                cls_pred, cls_conf = self._classify_crop(crop)

            classifications.append({
                'bbox': [x1, y1, x2, y2],
                'det_conf': float(conf),
                'det_class': int(cls_id),
                'det_name': self.class_names[int(cls_id)] if int(cls_id) < len(self.class_names) else f'Class_{int(cls_id)}',
                'cls_pred': int(cls_pred),
                'cls_conf': float(cls_conf),
                'domain': self.domain_map.get(int(cls_id), '其他'),
            })

        result = {
            'detections': detections,
            'classifications': classifications,
        }

        if return_visualization:
            result['visualization'] = self._draw_results(img, classifications)

        return result

    def _classify_crop(self, crop):
        """Classify a cropped defect region using TLCNet."""
        # Resize to 224×224
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_resized = cv2.resize(crop_rgb, (224, 224))
        inp = torch.from_numpy(crop_resized.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device) / 255.0

        logits = self.tlcnet(inp)
        prob = logits.softmax(dim=1)
        cls_pred = prob.argmax(dim=1).item()
        cls_conf = prob.max().item()
        return cls_pred, cls_conf

    def _decode_tddnet(self, predictions, img_shape):
        """Decode TDDNet predictions into bounding boxes (simplified)."""
        detections = []
        # Simplified: collect all grid predictions above threshold
        for feat in predictions:
            B, C, H, W = feat.shape
            na = self.tddnet.na
            no = self.tddnet.no
            feat = feat.view(B, na, no, H, W).permute(0, 1, 3, 4, 2)

            box = feat[..., :4].sigmoid()
            obj = feat[..., 4:5].sigmoid()
            cls = feat[..., 5:].sigmoid()

            grid_y, grid_x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
            grid = torch.stack((grid_x, grid_y), dim=-1).float().to(feat.device)

            box_xy = (box[..., :2] * 2 - 0.5 + grid) / torch.tensor([W, H], device=feat.device)
            box_wh = (box[..., 2:4] * 2) ** 2

            score = obj.squeeze(-1) * cls.max(dim=-1)[0]

            mask = score > self.conf_thres
            if mask.any():
                x1 = (box_xy[..., 0] - box_wh[..., 0] / 2) * img_shape[1]
                y1 = (box_xy[..., 1] - box_wh[..., 1] / 2) * img_shape[0]
                x2 = (box_xy[..., 0] + box_wh[..., 0] / 2) * img_shape[1]
                y2 = (box_xy[..., 1] + box_wh[..., 1] / 2) * img_shape[0]

                indices = mask[0].nonzero(as_tuple=False)
                for idx in indices:
                    a, h, w = idx.tolist()
                    detections.append([
                        float(x1[0, a, h, w]), float(y1[0, a, h, w]),
                        float(x2[0, a, h, w]), float(y2[0, a, h, w]),
                        float(score[0, a, h, w]),
                        int(cls[0, a, h, w].argmax().item()),
                    ])

        return detections

    def _draw_results(self, img, classifications):
        """Draw detection and classification results."""
        colors = [
            (0, 255, 0), (0, 255, 255), (255, 0, 0),
            (255, 255, 0), (255, 0, 255), (0, 0, 255),
            (128, 255, 0), (255, 128, 0),
        ]
        for cls_info in classifications:
            x1, y1, x2, y2 = cls_info['bbox']
            det_cls = cls_info['det_class']
            color = colors[det_cls % len(colors)]

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{cls_info['det_name']} ({cls_info['det_conf']:.2f})"
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, 2)

        return img


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--tddnet', default='weights-TDDNet/best_epoch_weights.pth')
    parser.add_argument('--tlcnet', default='weights-TLCNet/')
    parser.add_argument('--source', default='')
    parser.add_argument('--num-classes', type=int, default=3)
    parser.add_argument('--no-ensemble', action='store_true')
    args = parser.parse_args()

    pipe = DefectInspectionPipeline(
        tddnet_path=args.tddnet,
        tlcnet_dir=args.tlcnet,
        num_classes=args.num_classes,
        ensemble=not args.no_ensemble,
    )

    if args.source:
        result = pipe.detect_and_classify(args.source)
        print(f'Found {len(result["classifications"])} defects:')
        for cls_info in result['classifications']:
            print(f'  {cls_info["det_name"]} @ {cls_info["bbox"]} (conf={cls_info["det_conf"]:.2f})')
        cv2.imwrite('outputs/result.jpg', result['visualization'])
        print('Result saved to outputs/result.jpg')
    else:
        print('Pipeline ready. Use --source <image> to test.')
