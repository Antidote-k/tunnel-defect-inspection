"""
Quick verification: test that TDDNet model can load the pretrained weights.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from models.tddnet import TDDNet


def main():
    device = 'cpu'
    weight_path = 'weights-TDDNet/best_epoch_weights.pth'
    
    print('=== TDDNet Weight Loading Test ===\n')
    
    # Create model
    model = TDDNet(num_classes=3)
    print(f'Model created with {sum(p.numel() for p in model.parameters()):,} parameters')
    
    # Load weights
    print(f'\nLoading weights from: {weight_path}')
    state_dict = torch.load(weight_path, map_location=device)
    print(f'Checkpoint has {len(state_dict)} keys')
    
    # Check compatibility
    model_dict = model.state_dict()
    print(f'Model expects {len(model_dict)} keys')
    
    matched = 0
    missing = []
    shape_mismatch = []
    unused = []
    
    for k, v in state_dict.items():
        if k in model_dict:
            if model_dict[k].shape == v.shape:
                matched += 1
            else:
                shape_mismatch.append((k, list(model_dict[k].shape), list(v.shape)))
        else:
            unused.append(k)
    
    for k in model_dict:
        if k not in state_dict:
            missing.append(k)
    
    print(f'\nResults:')
    print(f'  Matched: {matched}/{len(model_dict)} ({100*matched/len(model_dict):.1f}%)')
    print(f'  Missing: {len(missing)}')
    print(f'  Shape mismatch: {len(shape_mismatch)}')
    print(f'  Unused (in ckpt): {len(unused)}')
    
    if missing:
        print(f'\nMissing keys (first 10):')
        for k in missing[:10]:
            print(f'  - {k}')
    
    if shape_mismatch:
        print(f'\nShape mismatches:')
        for k, m_s, c_s in shape_mismatch[:10]:
            print(f'  - {k}: model={m_s}, ckpt={c_s}')
    
    if unused:
        print(f'\nUnused checkpoint keys (first 10):')
        for k in unused[:10]:
            print(f'  - {k}')
    
    if matched == len(model_dict) and len(missing) == 0 and len(shape_mismatch) == 0:
        print('\n✓ PERFECT MATCH — all weights compatible!')
    else:
        print(f'\n⚠ Compatibility issues detected. Match rate: {100*matched/len(model_dict):.1f}%')


if __name__ == '__main__':
    main()
