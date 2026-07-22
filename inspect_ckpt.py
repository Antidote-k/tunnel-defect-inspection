"""
Inspect TDDNet checkpoint to deduce the EXACT channel architecture.
Dumps every Conv/BN weight shape grouped by prefix so we can trace
input/output channels at each layer and fix the forward-pass channel math.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch


def main():
    weight_path = 'weights-TDDNet/best_epoch_weights.pth'
    sd = torch.load(weight_path, map_location='cpu', weights_only=True)
    print(f'Checkpoint: {weight_path}')
    print(f'Total keys: {len(sd)}\n')

    # Group by top-level prefix
    groups = {}
    for k, v in sd.items():
        parts = k.split('.')
        top = parts[0]
        groups.setdefault(top, []).append((k, v.shape))

    for top in sorted(groups.keys()):
        print(f'===== {top} ({len(groups[top])} tensors) =====')
        for k, shape in groups[top]:
            print(f'  {k:55s} {list(shape)}')
        print()


if __name__ == '__main__':
    main()
