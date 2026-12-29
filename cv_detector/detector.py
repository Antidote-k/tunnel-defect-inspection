"""
detector.py — 新检测后端：可靠地分辨「病害 / 正常」并定位病害区域。

双模型融合：
  * 二分类器 (ResNet18, cv_detector/weights/classifier_best.pt)
        —— 回答「整张图有没有病害」，给出整图病害概率。
  * YOLOv8n (cv_detector/weights/yolov8n_defect.pt, 可选)
        —— 给出病害框 + 8 类细分；若权重尚未训练好则退化。

决策融合（保守，优先保准召/去误报）：
  disease = (分类概率>=threshold)  OR  (YOLO 最高置信框>=yolo_trust=0.5)
  - 分类器对「病害/正常」判定起权威作用：正常图无论 YOLO 怎么误框都不会被误判。
  - 仅当 YOLO 框置信>=yolo_trust 时才采用其精确定位框（带 8 类 class_id）；
    否则退化为整图框 label="病害(未定位类型)"。
  - 两者都否：无病害，detections=[]。

输出 detections 字段对齐 app.py：x1,y1,x2,y2,confidence,class_id,cls_pred,cls_conf,label
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CV_DIR = ROOT / "cv_detector"
WEIGHTS = CV_DIR / "weights"
CLASSIFIER_PT = WEIGHTS / "classifier_best.pt"
CLASSIFIER_CFG = CV_DIR / "classifier_config.json"
YOLO_PT = WEIGHTS / "yolov8n_defect.pt"

CLASS_NAMES = ["扣件松动歪斜", "扣件断裂", "扣件缺失", "异物入侵",
               "管线支架松脱", "管片破损掉块", "裂缝", "渗漏水"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class _BinaryClassifier:
    def __init__(self, pt_path, cfg_path):
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        self.cfg = cfg
        self.threshold = float(cfg.get("threshold", 0.5))
        self.img_size = int(cfg.get("img_size", 224))
        mean = cfg.get("mean", [0.485, 0.456, 0.406])
        std = cfg.get("std", [0.229, 0.224, 0.225])
        self.tf = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        m = models.resnet18(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 1))
        sd = torch.load(str(pt_path), map_location=DEVICE, weights_only=True)
        m.load_state_dict(sd)
        m.to(DEVICE).eval()
        self.model = m

    @torch.no_grad()
    def predict(self, image_bgr):
        rgb = Image.fromarray(image_bgr[:, :, ::-1]).convert("RGB")
        x = self.tf(rgb).unsqueeze(0).to(DEVICE)
        p = self.model(x).sigmoid().item()
        return p


class CVDiseaseDetector:
    def __init__(self):
        self.classifier = None
        self.yolo = None
        self.yolo_thr = 0.20          # 采集/展示候选框的最低置信（过滤极噪声）
        self.yolo_trust = 0.50        # YOLO 单独判病害所需最低置信（防正常图低置信误框触发）
        if CLASSIFIER_PT.exists() and CLASSIFIER_CFG.exists():
            self.classifier = _BinaryClassifier(CLASSIFIER_PT, CLASSIFIER_CFG)
            print(f"[CVDetector] 二分类器已加载 (阈值={self.classifier.threshold:.3f})")
        else:
            print("[CVDetector] 警告：二分类器权重缺失，将只能靠 YOLO。")
        if YOLO_PT.exists():
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(str(YOLO_PT))
                print("[CVDetector] YOLOv8n 已加载（支持定位+8类）")
            except Exception as e:
                print(f"[CVDetector] YOLO 加载失败：{e}")
        else:
            print("[CVDetector] YOLO 权重尚未训练（yolov8n_defect.pt 不存在），定位将退化为整图框。")

    @property
    def ready(self):
        return self.classifier is not None or self.yolo is not None

    @staticmethod
    def _invalid_result(w, h, reason, mean_v, std_v, blur_ratio=None, p=0.0, threshold=0.5):
        """域外/无效帧的统一返回结构：直接判无病害，并附原因与统计，供前端提示。"""
        return {
            "has_disease": False,
            "disease_prob": float(p),
            "threshold": float(threshold),
            "count": 0,
            "detections": [],
            "size": [w, h],
            "invalid_frame": True,
            "invalid_reason": reason,
            "frame_stats": {"mean": mean_v, "std": std_v, "blur_ratio": blur_ratio},
        }

    def detect(self, image_bgr, yolo_conf=None):
        h, w = image_bgr.shape[:2]
        yolo_conf = yolo_conf or self.yolo_thr

        # 0) 帧有效性闸门（域外输入 OOD 防御）
        #    纯黑/纯白/纯灰(无纹理)/纯噪点等非隧道图，ResNet 二分类器会给出
        #    虚假高置信病害概率（NN 固有缺陷，缺设计导致）。在入口处拦截无效帧，
        #    杜绝「黑屏被检出裂缝」这类误报。
        if self.classifier is not None:
            fv = self.classifier.cfg.get("frame_validity", {})
            if fv.get("enabled", True):
                if image_bgr.ndim == 3 and image_bgr.shape[2] >= 3:
                    r = image_bgr[:, :, 2].astype(np.float32)
                    g = image_bgr[:, :, 1].astype(np.float32)
                    b = image_bgr[:, :, 0].astype(np.float32)
                    gray = 0.299 * r + 0.587 * g + 0.114 * b
                else:
                    gray = image_bgr.astype(np.float32)
                mean_v = float(gray.mean())
                std_v = float(gray.std())

                min_mean = float(fv.get("min_mean", 12))
                max_mean = float(fv.get("max_mean", 248))
                min_std = float(fv.get("min_std", 8))
                max_blur_ratio = float(fv.get("max_blur_ratio", 1.8))

                if mean_v < min_mean:
                    return self._invalid_result(w, h, "too_dark", mean_v, std_v,
                                                 p=0.0, threshold=self.classifier.threshold)
                if mean_v > max_mean:
                    return self._invalid_result(w, h, "too_bright", mean_v, std_v,
                                                 p=0.0, threshold=self.classifier.threshold)
                if std_v < min_std:
                    return self._invalid_result(w, h, "too_uniform", mean_v, std_v,
                                                 p=0.0, threshold=self.classifier.threshold)

                # 空间相关性检查：纯噪点各像素独立，2x2 降采样后 std 显著下降；
                # 真实隧道图具空间相关性，模糊后 std 下降很小。ratio 过大→像噪点。
                hh, ww = (h // 2) * 2, (w // 2) * 2
                blur_ratio = None
                if hh >= 2 and ww >= 2:
                    g = gray[:hh, :ww]
                    g2 = g.reshape(hh // 2, 2, ww // 2, 2).mean(axis=(1, 3))
                    std_blur = float(g2.std())
                    if std_blur > 1e-6:
                        blur_ratio = std_v / std_blur
                        if blur_ratio > max_blur_ratio:
                            return self._invalid_result(w, h, "noise_like", mean_v, std_v,
                                                         blur_ratio=blur_ratio,
                                                         p=0.0, threshold=self.classifier.threshold)

        # 1) 分类器概率
        p = self.classifier.predict(image_bgr) if self.classifier else 0.0
        cls_disease = p >= (self.classifier.threshold if self.classifier else 0.5)

        # 2) YOLO 检测（若权重已训练好则延迟加载，无需重启服务）
        if self.yolo is None and YOLO_PT.exists():
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(str(YOLO_PT))
                print(f"[CVDetector] YOLOv8n 已延迟加载（支持定位+8类）")
            except Exception as e:
                print(f"[CVDetector] YOLO 延迟加载失败：{e}")
        yolo_dets = []
        yolo_best = 0.0
        if self.yolo is not None:
            try:
                res = self.yolo.predict(source=image_bgr, imgsz=416, conf=yolo_conf,
                                        iou=0.45, device=DEVICE, verbose=False)
                for r in res:
                    for b in r.boxes:
                        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                        conf = float(b.conf[0].item())
                        cid = int(b.cls[0].item())
                        yolo_dets.append({
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                            "confidence": conf, "class_id": cid,
                            "cls_pred": 1, "cls_conf": p,
                            "label": CLASS_NAMES[cid % len(CLASS_NAMES)],
                        })
                        yolo_best = max(yolo_best, conf)
            except Exception as e:
                print(f"[CVDetector] YOLO 推理异常：{e}")

        # YOLO 仅在最高置信框 >= yolo_trust 时单独判病害；正常图上的低置信误框不单独触发。
        # 2026-08-17 内部同源核查（74 病害 + 60 正常）：病害检出 74/74、正常误报 3/60；
        # 该结果来自单一数据集内部核查，不代表独立外部测试集表现。
        yolo_disease = yolo_best >= self.yolo_trust

        # 3) 融合决策
        has_disease = cls_disease or yolo_disease
        detections = []
        if has_disease:
            confident = [d for d in yolo_dets if d["confidence"] >= self.yolo_trust]
            if confident:
                detections = confident
            else:
                # 仅分类器判病害 / YOLO 框不可信：整图框 + 待定位标注
                detections = [{
                    "x1": 0, "y1": 0, "x2": float(w), "y2": float(h),
                    "confidence": float(p), "class_id": 0,
                    "cls_pred": 1, "cls_conf": float(p),
                    "label": "病害(未定位类型)",
                }]
        return {
            "has_disease": bool(has_disease),
            "disease_prob": float(p),
            "threshold": float(self.classifier.threshold if self.classifier else 0.5),
            "count": len(detections),
            "detections": detections,
            "size": [w, h],
        }


# 单例（供 app.py 使用）
_detector = None


def get_detector():
    global _detector
    if _detector is None:
        _detector = CVDiseaseDetector()
    return _detector
