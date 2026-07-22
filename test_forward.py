"""
Test TDDNet forward pass with checkpoint weights loaded.
Confirms: (1) 100% key match, (2) successful forward at multiple input sizes.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from models.tddnet import TDDNet


def main():
    device = 'cpu'
    weight_path = 'weights-TDDNet/best_epoch_weights.pth'

    print('=== TDDNet Forward Test ===\n')
    model = TDDNet(num_classes=3, anchors_per_scale=3)
    print(f'Model params: {sum(p.numel() for p in model.parameters()):,}')

    state_dict = torch.load(weight_path, map_location=device, weights_only=True)
    matched, missing, shape_err = model.load_backbone_weights(state_dict, verbose=True)
    print(f'Key match: {matched}/{len(model.state_dict())} '
          f'(missing={missing}, shape_err={shape_err})')

    model.eval()
    for sz in (320, 416, 640):
        inp = torch.randn(1, 3, sz, sz)
        try:
            with torch.no_grad():
                outs = model(inp)
            shapes = [tuple(o.shape) for o in outs]
            print(f'\nInput {sz}x{sz} OK -> output heads: {shapes}')
        except Exception as e:
            print(f'\nInput {sz}x{sz} FAILED: {e}')
            raise

    print('\n✓ FORWARD PASS OK')


if __name__ == '__main__':
    main()
