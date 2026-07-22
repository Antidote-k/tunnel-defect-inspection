"""
Dataset inspection utilities for the training page.

Supports:
- The built-in 病害训练集+正常状态.zip
- Uploaded YOLO-format datasets (images/ + labels/ + optional data.yaml)
"""

import os
import io
import zipfile
import yaml
import random
from pathlib import Path
from collections import Counter
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from dataset import letterbox_pil, random_hsv_pil, random_flip_pil


def _is_image(name):
    return name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))


def _is_label(name):
    return name.lower().endswith('.txt')


def _read_yolo_label(content):
    """Parse YOLO-format label text. Returns list of [class, cx, cy, w, h]."""
    labels = []
    for line in content.strip().split('\n'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            labels.append([cls, cx, cy, w, h])
        except ValueError:
            continue
    return labels


def _load_yaml(path):
    if not path.exists():
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _resolve_paths(root, is_zip=False, zip_file=None):
    """
    Discover images and labels under root.

    Returns list of {
        'img_path': relative or absolute path,
        'label_path': label path or None,
        'labels': parsed labels list,
        'is_normal': bool,
        'source': descriptive string
    }
    """
    samples = []

    # Helper to read file content
    def read_text(rel_path):
        if is_zip:
            return zip_file.read(rel_path).decode('utf-8', errors='ignore')
        else:
            with open(root / rel_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()

    # Helper to list entries
    def list_entries(rel_dir=''):
        if is_zip:
            prefix = rel_dir + '/' if rel_dir else ''
            names = []
            for n in zip_file.namelist():
                if n.startswith(prefix) and not n.endswith('/'):
                    rest = n[len(prefix):]
                    if '/' not in rest:
                        names.append(rest)
            return names
        else:
            d = root / rel_dir if rel_dir else root
            if not d.exists():
                return []
            return [p.name for p in d.iterdir()]

    # Helper to build path
    def rel(*parts):
        return '/'.join(parts) if is_zip else str(Path(*parts).relative_to(root))

    # ------------------------------------------------------------------
    # 1) Built-in default zip layout
    # ------------------------------------------------------------------
    normal_root = '病害训练集+正常状态/正常状态'

    # The observed zip has disease images under 病害训练集+正常状态/病害训练集/images;
    # also tolerate the originally-expected 病害训练集/images layout.
    disease_img_dir = None
    disease_lbl_dir = None
    for prefix in ['病害训练集+正常状态/病害训练集', '病害训练集']:
        img_dir = f'{prefix}/images'
        lbl_dir = f'{prefix}/labels'
        if is_zip:
            if any((img_dir + '/') in n for n in zip_file.namelist()):
                disease_img_dir = img_dir
                disease_lbl_dir = lbl_dir
                break
        else:
            if (root / img_dir).exists():
                disease_img_dir = img_dir
                disease_lbl_dir = lbl_dir
                break

    has_default = disease_img_dir is not None

    if has_default:
        # Disease images with labels
        disease_imgs = sorted([
            f'{disease_img_dir}/{n}' for n in list_entries(disease_img_dir) if _is_image(n)
        ])
        disease_labels = sorted([
            f'{disease_lbl_dir}/{n}' for n in list_entries(disease_lbl_dir) if _is_label(n)
        ])

        # Pair by basename
        label_by_name = {Path(p).stem: p for p in disease_labels}
        for img_path in disease_imgs:
            stem = Path(img_path).stem
            lbl_path = label_by_name.get(stem)
            labels = []
            if lbl_path:
                labels = _read_yolo_label(read_text(lbl_path))
            samples.append({
                'img_path': img_path,
                'label_path': lbl_path,
                'labels': labels,
                'is_normal': False,
                'source': '病害训练集',
                'split_hint': 'disease',
            })

        # Normal images (no defects)
        domain_map = {'土建': 0, '设备': 1, '轨道': 2}
        for domain, cls_id in domain_map.items():
            prefix = f'{normal_root}/{domain}'
            imgs = sorted([
                f'{prefix}/{n}' for n in list_entries(prefix) if _is_image(n)
            ])
            for img_path in imgs:
                samples.append({
                    'img_path': img_path,
                    'label_path': None,
                    'labels': [],
                    'is_normal': True,
                    'source': f'正常状态/{domain}',
                    'split_hint': 'normal',
                })

        return samples

    # ------------------------------------------------------------------
    # 2) Generic YOLO dataset layout
    # ------------------------------------------------------------------
    # Prefer explicit images/ + labels/ folders
    images_dir_candidates = ['images', 'train/images', 'valid/images', 'test/images']
    labels_dir_candidates = ['labels', 'train/labels', 'valid/labels', 'test/labels']

    found_pairs = []
    for img_dir in images_dir_candidates:
        imgs = sorted([f'{img_dir}/{n}' for n in list_entries(img_dir) if _is_image(n)])
        if not imgs:
            continue
        # Find matching labels dir
        labels_dir = None
        for lbl_dir in labels_dir_candidates:
            if Path(lbl_dir).name == Path(img_dir).name.replace('images', 'labels'):
                labels_dir = lbl_dir
                break
        if labels_dir is None:
            # Fallback: labels folder at same level
            labels_dir = str(Path(img_dir).parent / 'labels') if Path(img_dir).parent.name else 'labels'
        label_files = sorted([f'{labels_dir}/{n}' for n in list_entries(labels_dir) if _is_label(n)])
        label_by_name = {Path(p).stem: p for p in label_files}
        for img_path in imgs:
            stem = Path(img_path).stem
            lbl_path = label_by_name.get(stem)
            labels = []
            if lbl_path:
                labels = _read_yolo_label(read_text(lbl_path))
            samples.append({
                'img_path': img_path,
                'label_path': lbl_path,
                'labels': labels,
                'is_normal': len(labels) == 0,
                'source': f'YOLO/{Path(img_dir).parent if img_dir.count("/") else img_dir}',
                'split_hint': Path(img_dir).parent.name if img_dir.count('/') else 'all',
            })
        found_pairs.extend(imgs)

    # If still nothing, scan root for loose image+txt pairs
    if not samples:
        imgs = sorted([n for n in list_entries() if _is_image(n)])
        txts = {Path(n).stem: n for n in list_entries() if _is_label(n)}
        for img_path in imgs:
            stem = Path(img_path).stem
            lbl_path = txts.get(stem)
            labels = _read_yolo_label(read_text(lbl_path)) if lbl_path else []
            samples.append({
                'img_path': img_path,
                'label_path': lbl_path,
                'labels': labels,
                'is_normal': len(labels) == 0,
                'source': '根目录',
                'split_hint': 'all',
            })

    return samples


def inspect_dataset(path_or_zip, val_split=0.2, seed=42, max_samples=50):
    """
    Inspect a dataset and return a structured summary.

    path_or_zip can be:
      - a .zip file
      - an extracted directory
    """
    path = Path(path_or_zip)
    is_zip = path.is_file() and path.suffix.lower() == '.zip'

    root = None
    zip_file = None
    if is_zip:
        zip_file = zipfile.ZipFile(path, 'r')
        # Use the zip file itself as root concept; paths are relative strings
        root = path
    else:
        root = Path(path_or_zip)
        if not root.exists():
            return {'error': f'数据集路径不存在: {path_or_zip}'}

    samples = _resolve_paths(root, is_zip=is_zip, zip_file=zip_file)

    # Try to load class names from data.yaml
    class_names = None
    if is_zip:
        for n in zip_file.namelist():
            if n.lower().endswith('data.yaml') or n.lower().endswith('classes.yaml'):
                try:
                    cfg = yaml.safe_load(zip_file.read(n).decode('utf-8', errors='ignore')) or {}
                    class_names = cfg.get('names') or cfg.get('classes')
                except Exception:
                    pass
                break
    else:
        for yaml_name in ['data.yaml', 'dataset.yaml', 'classes.yaml']:
            cfg = _load_yaml(root / yaml_name)
            class_names = cfg.get('names') or cfg.get('classes')
            if class_names:
                break

    # Class distribution from labels
    class_counts = Counter()
    for s in samples:
        for lbl in s['labels']:
            class_counts[int(lbl[0])] += 1

    # Train/val split preview (same seed as TunnelDefectDataset)
    rng = random.Random(seed)
    shuffled = samples[:]
    rng.shuffle(shuffled)
    split_idx = int(len(shuffled) * (1 - val_split))
    train_samples = shuffled[:split_idx]
    val_samples = shuffled[split_idx:]

    # Per-split class distribution
    train_class_counts = Counter()
    val_class_counts = Counter()
    for s in train_samples:
        for lbl in s['labels']:
            train_class_counts[int(lbl[0])] += 1
    for s in val_samples:
        for lbl in s['labels']:
            val_class_counts[int(lbl[0])] += 1

    # Total objects / normal images
    total_objects = sum(len(s['labels']) for s in samples)
    normal_images = sum(1 for s in samples if s['is_normal'])
    disease_images = len(samples) - normal_images

    # Image dimensions (first few)
    def get_size(sample):
        try:
            if is_zip:
                data = zip_file.read(sample['img_path'])
                img = Image.open(io.BytesIO(data))
            else:
                img = Image.open(root / sample['img_path'])
            return {'w': img.width, 'h': img.height}
        except Exception:
            return {'w': None, 'h': None}

    preview = []
    for s in samples[:max_samples]:
        p = {
            'img_path': s['img_path'],
            'label_path': s['label_path'],
            'is_normal': s['is_normal'],
            'source': s['source'],
            'object_count': len(s['labels']),
            'classes': [int(l[0]) for l in s['labels']],
            'size': get_size(s),
        }
        preview.append(p)

    if zip_file:
        zip_file.close()

    return {
        'path': str(path_or_zip),
        'is_zip': is_zip,
        'total_images': len(samples),
        'disease_images': disease_images,
        'normal_images': normal_images,
        'total_objects': total_objects,
        'val_split': val_split,
        'train_count': len(train_samples),
        'val_count': len(val_samples),
        'num_classes': len(class_counts),
        'class_names': class_names,
        'class_distribution': {str(k): v for k, v in sorted(class_counts.items())},
        'train_class_distribution': {str(k): v for k, v in sorted(train_class_counts.items())},
        'val_class_distribution': {str(k): v for k, v in sorted(val_class_counts.items())},
        'preview': preview,
        'inspected_at': datetime.now().isoformat(),
    }


def find_datasets(upload_dir):
    """Return available dataset paths: default zip + uploaded extracted dirs."""
    datasets = []
    base = Path(__file__).resolve().parent.parent
    default_zip = base / '病害训练集+正常状态.zip'
    if default_zip.exists():
        datasets.append({
            'name': '病害训练集+正常状态（默认）',
            'path': str(default_zip),
            'type': 'zip',
            'is_default': True,
        })

    upload_root = Path(upload_dir) / 'datasets'
    if upload_root.exists():
        for d in sorted(upload_root.iterdir()):
            if d.is_dir():
                datasets.append({
                    'name': d.name,
                    'path': str(d),
                    'type': 'folder',
                    'is_default': False,
                })
    return datasets


# ---------------------------------------------------------------------------
# Generic YOLO Dataset for training on default zip or uploaded datasets
# ---------------------------------------------------------------------------

class YOLODataset(Dataset):
    """
    Universal YOLO-format dataset.

    Supports:
      - .zip archives (like the built-in training zip)
      - extracted folders (uploaded datasets)

    Auto-discovers images + labels via `_resolve_paths`.
    """

    def __init__(self, path, img_size=640, augment=False, mode='train',
                 val_split=0.2, seed=42):
        self.path = path
        self.img_size = img_size
        self.augment = augment and mode == 'train'
        self.mode = mode

        self.is_zip = str(path).lower().endswith('.zip')
        self.zf = zipfile.ZipFile(path, 'r') if self.is_zip else None

        self.samples = _resolve_paths(
            Path(path) if not self.is_zip else path,
            is_zip=self.is_zip,
            zip_file=self.zf,
        )

        rng = random.Random(seed)
        shuffled = self.samples[:]
        rng.shuffle(shuffled)
        split_idx = int(len(shuffled) * (1 - val_split))
        if mode == 'train':
            self.samples = shuffled[:split_idx]
        else:
            self.samples = shuffled[split_idx:]

    def _read_image(self, sample):
        if self.is_zip:
            data = self.zf.read(sample['img_path'])
            return Image.open(io.BytesIO(data)).convert('RGB')
        return Image.open(Path(self.path) / sample['img_path']).convert('RGB')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = self._read_image(sample)
        w0, h0 = img.size

        img, ratio, (dw, dh) = letterbox_pil(img, self.img_size)

        labels = sample['labels']
        if len(labels) == 0:
            target = torch.zeros((0, 5), dtype=torch.float32)
        else:
            target = torch.tensor(labels, dtype=torch.float32)
            target[:, 1] = (target[:, 1] * w0 + dw) / self.img_size
            target[:, 2] = (target[:, 2] * h0 + dh) / self.img_size
            target[:, 3] = target[:, 3] * w0 / self.img_size
            target[:, 4] = target[:, 4] * h0 / self.img_size

        if self.augment:
            img, target = random_hsv_pil(img, target)
            img, target = random_flip_pil(img, target)

        img = np.array(img).transpose(2, 0, 1).copy()
        img = torch.from_numpy(img).float() / 255.0

        return img, target, sample['img_path']

    def collate_fn(self, batch):
        imgs, targets, paths = zip(*batch)
        return torch.stack(imgs, 0), targets, paths

    @staticmethod
    def create_loaders(path, img_size=640, batch_size=8, val_split=0.2, seed=42):
        train_ds = YOLODataset(path, img_size=img_size, augment=True,
                               mode='train', val_split=val_split, seed=seed)
        val_ds = YOLODataset(path, img_size=img_size, augment=False,
                             mode='val', val_split=val_split, seed=seed)
        from torch.utils.data import DataLoader
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=0, pin_memory=False,
                                  collate_fn=train_ds.collate_fn)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                num_workers=0, pin_memory=False,
                                collate_fn=val_ds.collate_fn)
        return train_loader, val_loader

    def close(self):
        if self.zf:
            self.zf.close()
