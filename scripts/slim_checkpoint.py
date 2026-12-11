"""Drop optimizer/RNG state from a finished checkpoint, in place (weights unchanged; no longer resumable).

Full-backbone checkpoints are ~11 GB with AdamW state and ~4.5 GB without. Verifies that every
model tensor is bit-identical before replacing the file.
"""
import argparse
from pathlib import Path
import torch

KEEP = ('model', 'weights_format', 'base', 'epoch', 'step', 'signature', 'run_id', 'best', 'epoch_losses', 'next_epoch', 'next_batch')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('checkpoint'); args = ap.parse_args()
    path = Path(args.checkpoint)
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if state.get('slimmed'):
        print('already slim', path); return
    slim = {k: state[k] for k in KEEP if k in state}
    slim['slimmed'] = True
    tmp = path.with_suffix('.slim.partial')
    torch.save(slim, tmp)
    again = torch.load(tmp, map_location='cpu', weights_only=True, mmap=True)
    assert set(again['model']) == set(state['model'])
    assert all(torch.equal(again['model'][k], state['model'][k]) for k in state['model'])
    tmp.replace(path)
    print('slimmed', path, round(path.stat().st_size / 1e9, 2), 'GB')


if __name__ == '__main__':
    main()
