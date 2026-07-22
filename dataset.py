"""
Dataset and data loading for metro tunnel defect detection.

Uses PIL instead of OpenCV to avoid OpenCV/PyTorch ABI conflicts in the
same process. The webapp still uses OpenCV for video/camera on demand.

Supports:
- YOLO-format labels (class x_center y_center width height, normalized)
- Classification labels (folder name = class name)
- Train/val split
"""

import os
import zipfile
import random
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# YOLO detection dataset
# ---------------------------------------------------------------------------

class TunnelDefectDataset(Dataset):
    """
    Dataset for YOLO-style defect detection from the training zip.

    Args:
        zip_path: path to 病害训练集+正常状态.zip
        img_size: target image size (will be resized & padded to square)
        augment: whether to apply data augmentation
        mode: 'train' or 'val'
        val_split: fraction for validation (default 0.2)
        seed: random seed for reproducible splits
    """

    def __init__(self, zip_path, img_size=640, augment=False, mode='train',
                 val_split=0.2, seed=42):
        self.zip_path = zip_path
        self.img_size = img_size
        self.augment = augment and mode == 'train'
        self.mode = mode

        # Load data from zip
        self.samples = []
        with zipfile.ZipFile(zip_path, 'r') as zf:
            # Disease images with labels (tolerate both observed and legacy prefixes)
            disease_imgs = sorted([n for n in zf.namelist()
                                   if ('病害训练集+正常状态/病害训练集/images/' in n
                                       or '病害训练集/images/' in n)
                                   and not n.endswith('/')
                                   and n.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
            disease_labels = sorted([n for n in zf.namelist()
                                     if ('病害训练集+正常状态/病害训练集/labels/' in n
                                         or '病害训练集/labels/' in n)
                                     and n.endswith('.txt')])

            # Normal images (no defects) — each as empty label
            # Map class ID from folder name: 土建=0, 设备=1, 轨道=2  (safe default)
            normal_samples = []
            for domain, cls_id in [('土建', 0), ('设备', 1), ('轨道', 2)]:
                prefix = f'病害训练集+正常状态/正常状态/{domain}/'
                imgs = [n for n in zf.namelist()
                        if prefix in n and not n.endswith('/')
                        and n.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                for img in imgs:
                    normal_samples.append({
                        'img_path': img,
                        'labels': [],  # empty = no defects
                        'is_normal': True,
                        'domain': domain,
                    })

            # Disease samples
            for img_path, lbl_path in zip(disease_imgs, disease_labels):
                content = zf.read(lbl_path).decode().strip()
                labels = []
                for line in content.split('\n'):
                    line = line.strip()
                    if line:
                        parts = line.split()
                        cls = int(parts[0])
                        cx, cy, w, h = map(float, parts[1:5])
                        labels.append([cls, cx, cy, w, h])
                self.samples.append({
                    'img_path': img_path,
                    'labels': labels,
                    'is_normal': False,
                })

            self.samples.extend(normal_samples)

        # Shuffle and split
        rng = random.Random(seed)
        rng.shuffle(self.samples)
        split_idx = int(len(self.samples) * (1 - val_split))
        if mode == 'train':
            self.samples = self.samples[:split_idx]
        else:
            self.samples = self.samples[split_idx:]

        self.zf = None  # lazy open per worker

    def _get_zf(self):
        if self.zf is None:
            import zipfile
            self.zf = zipfile.ZipFile(self.zip_path, 'r')
        return self.zf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        zf = self._get_zf()

        # Load image with PIL
        img_bytes = zf.read(sample['img_path'])
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        w0, h0 = img.size

        # Resize with letterbox (PIL-based)
        img, ratio, (dw, dh) = letterbox_pil(img, self.img_size)

        # Labels
        labels = sample['labels']
        if len(labels) == 0:
            target = torch.zeros((0, 5), dtype=torch.float32)
        else:
            target = torch.tensor(labels, dtype=torch.float32)
            # Adjust for letterbox padding
            target[:, 1] = (target[:, 1] * w0 + dw) / self.img_size  # cx
            target[:, 2] = (target[:, 2] * h0 + dh) / self.img_size  # cy
            target[:, 3] = target[:, 3] * w0 / self.img_size          # w
            target[:, 4] = target[:, 4] * h0 / self.img_size          # h

        # Optional augmentation
        if self.augment:
            img, target = random_hsv_pil(img, target)
            img, target = random_flip_pil(img, target)

        # Convert to tensor (RGB, CHW, normalize to 0-1)
        img = np.array(img).transpose(2, 0, 1).copy()
        img = torch.from_numpy(img).float() / 255.0

        return img, target, sample['img_path']

    def collate_fn(self, batch):
        """Custom collate: stack images and pad targets."""
        imgs, targets, paths = zip(*batch)
        imgs = torch.stack(imgs, 0)
        return imgs, targets, paths

    @staticmethod
    def create_dataloader(zip_path, img_size=640, batch_size=8, workers=0,
                          augment=True, val_split=0.2, seed=42):
        """Create train and val dataloaders."""
        train_ds = TunnelDefectDataset(zip_path, img_size, augment=True,
                                        mode='train', val_split=val_split, seed=seed)
        val_ds = TunnelDefectDataset(zip_path, img_size, augment=False,
                                      mode='val', val_split=val_split, seed=seed)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=workers, pin_memory=False,
                                  collate_fn=train_ds.collate_fn)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                num_workers=workers, pin_memory=False,
                                collate_fn=val_ds.collate_fn)
        return train_loader, val_loader


# ---------------------------------------------------------------------------
# Utility functions (PIL-based)
# ---------------------------------------------------------------------------

def letterbox_pil(img, new_shape=640, color=(114, 114, 114), auto=False, stride=32):
    """Resize and pad PIL image to meet stride-multiple constraints."""
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    w0, h0 = img.size
    r = min(new_shape[0] / h0, new_shape[1] / w0)
    new_unpad = (int(round(w0 * r)), int(round(h0 * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = dw % stride, dh % stride
    dw /= 2
    dh /= 2

    if new_unpad != (w0, h0):
        img = img.resize(new_unpad, Image.BILINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = ImageOps.expand(img, (left, top, right, bottom), fill=color)
    return img, (r, r), (dw, dh)


def random_hsv_pil(img, targets, hgain=0.015, sgain=0.7, vgain=0.4):
    """Random HSV color augmentation (PIL)."""
    import torchvision.transforms.functional as F
    img = F.adjust_hue(img, random.uniform(-hgain, hgain))
    img = F.adjust_saturation(img, random.uniform(1 - sgain, 1 + sgain))
    img = F.adjust_brightness(img, random.uniform(1 - vgain, 1 + vgain))
    return img, targets


def random_flip_pil(img, targets):
    """Random horizontal flip augmentation (PIL)."""
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if len(targets):
            targets[:, 1] = 1 - targets[:, 1]
    return img, targets


# Keep old cv2-based letterbox for compatibility (used by detect.py / app.py)
def letterbox(img, new_shape=640, color=(114, 114, 114), auto=True, stride=32):
    """Resize and pad image to meet stride-multiple constraints (OpenCV)."""
    import cv2
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, ratio, (dw, dh)
