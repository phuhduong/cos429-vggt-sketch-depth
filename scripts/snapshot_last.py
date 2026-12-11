"""Weights-only snapshots for runs started before `snapshot_every` existed, taken from their epoch checkpoints.

Usage (on the training host, from the repo root):  python -m scripts.snapshot_last ARM [ARM ...] [--every 10000]

For each arm's newest run, reads last.pt (written at every epoch end); when its step has entered a new
--every bucket that has no snapshot yet (pulled ones are remembered in snapshots/taken.json), writes
snapshots/stepNNNNNN.pt in the same format as the trainer's snapshot_every (scripts/pull_snapshots.py copies
and scores it). Idempotent; run it periodically (the Mac puller does, via --legacy).
"""
import argparse
import json
from pathlib import Path

import torch

KEEP = ('model', 'weights_format', 'base', 'epoch', 'step', 'signature', 'run_id')


def snapshot(run, every):
    last = run / 'last.pt'
    if not last.exists():
        return None
    folder = run / 'snapshots'
    folder.mkdir(exist_ok=True)
    taken_path = folder / 'taken.json'
    taken = json.loads(taken_path.read_text()) if taken_path.exists() else []
    state = torch.load(last, map_location='cpu', weights_only=True, mmap=True)
    step = int(state['step'])
    bucket = step // every
    if bucket == 0 or any(s // every == bucket for s in taken):
        return None
    out = folder / f'step{step:06d}.pt'
    tmp = out.with_suffix('.partial')
    torch.save({**{k: state[k] for k in KEEP if k in state}, 'snapshot': True}, tmp)
    tmp.replace(out)
    taken_path.write_text(json.dumps(sorted(taken + [step])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('arms', nargs='+'); ap.add_argument('--every', type=int, default=10000)
    ap.add_argument('--runs', default='runs/sketchdata')
    args = ap.parse_args()
    for arm in args.arms:
        runs = sorted(p.parent for p in Path(args.runs, arm).glob('2*/run.json'))
        if runs and (out := snapshot(runs[-1], args.every)):
            print(f'snapshot {out}', flush=True)


if __name__ == '__main__':
    main()
