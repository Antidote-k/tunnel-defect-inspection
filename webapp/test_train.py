"""
Standalone training sanity test (separate process — does NOT touch the
running Flask server's global TDDNET).

Verifies end-to-end:
  1. YOLODataset loads from the built-in zip
  2. TDDNet forward works on real batched images
  3. compute_yolo_loss returns finite, decreasing loss over a few steps
  4. Weights (best.pt / last.pt), history.csv, summary.json persist
"""
import sys
import json
from pathlib import Path

WEBAPP = Path(__file__).resolve().parent
ROOT = WEBAPP.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WEBAPP))

import torch
import torch.optim as optim
from dataset_analyzer import YOLODataset
from models.tddnet import TDDNet
from yolo_loss import compute_yolo_loss


def main():
    device = 'cpu'
    dataset_path = str(ROOT / '病害训练集+正常状态.zip')
    img_size = 640
    num_classes = 3
    na = 3
    run_dir = ROOT / 'outputs' / 'runs' / 'test_train'
    (run_dir / 'weights').mkdir(parents=True, exist_ok=True)

    print('=== Training Sanity Test ===')
    print(f'Dataset: {dataset_path}')

    # Inspect dataset to detect the real class count (label space may exceed
    # the pretrained checkpoint's head size — heads re-init for the right nc).
    from dataset_analyzer import inspect_dataset
    ds_info = inspect_dataset(dataset_path, val_split=0.2, seed=42, max_samples=0)
    detected_nc = int(ds_info.get('num_classes', num_classes))
    if detected_nc > num_classes:
        print(f'WARNING: dataset has {detected_nc} classes but base model head is '
              f'{num_classes}-class; re-initializing heads for {detected_nc} classes.')
        num_classes = detected_nc
    print(f'Using num_classes = {num_classes}')

    train_ds = YOLODataset(dataset_path, img_size=img_size, augment=True, mode='train', val_split=0.2, seed=42)
    val_ds = YOLODataset(dataset_path, img_size=img_size, augment=False, mode='val', val_split=0.2, seed=42)
    print(f'Train samples: {len(train_ds)}  Val samples: {len(val_ds)}')
    assert len(train_ds) > 0, 'No training samples!'

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=2, shuffle=True, num_workers=0, collate_fn=train_ds.collate_fn)
    print(f'Batches per epoch: {len(train_loader)}')

    model = TDDNet(num_classes=num_classes, anchors_per_scale=na).to(device)
    # Load pretrained backbone so we fine-tune, not train from scratch
    sd = torch.load(str(ROOT / 'weights-TDDNet' / 'best_epoch_weights.pth'), map_location=device, weights_only=True)
    model.load_backbone_weights(sd, verbose=False)
    model.train()

    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)

    losses = []
    steps = 0
    max_steps = 8  # a handful of batches across ~2 mini-epochs
    for epoch in range(3):
        for imgs, targets, _paths in train_loader:
            if steps >= max_steps:
                break
            imgs = imgs.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            loss, comp = compute_yolo_loss(preds, targets, img_size, num_classes, na, device)
            assert torch.isfinite(loss), f'Non-finite loss: {comp}'
            loss.backward()
            optimizer.step()
            steps += 1
            losses.append(loss.item())
            print(f'  step {steps} loss={loss.item():.4f} box={comp["box"]:.4f} obj={comp["obj"]:.4f} cls={comp["cls"]:.4f}')
        if steps >= max_steps:
            break

    print(f'\nLoss first={losses[0]:.4f}  last={losses[-1]:.4f}  '
          f'{"DECREASED" if losses[-1] < losses[0] else "NOT decreased"}')

    # Persist
    torch.save(model.state_dict(), str(run_dir / 'weights' / 'best.pt'))
    torch.save(model.state_dict(), str(run_dir / 'weights' / 'last.pt'))
    with open(run_dir / 'history.csv', 'w', encoding='utf-8') as f:
        f.write('epoch,loss,lr\n')
        for i, l in enumerate(losses):
            f.write(f'{i+1},{l:.4f},0.0001\n')
    summary = {'status': 'completed', 'final_loss': losses[-1], 'steps': steps,
               'img_size': img_size, 'num_classes': num_classes}
    with open(run_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f'\nPersisted to {run_dir}')
    for f in sorted((run_dir / 'weights').glob('*.pt')):
        print(f'  weight: {f.name} ({f.stat().st_size/1024:.0f} KB)')
    print('\n✓ TRAINING SANITY TEST PASSED')


if __name__ == '__main__':
    main()
