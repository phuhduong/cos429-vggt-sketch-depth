"""Translate OpenSketch protocol drawings with the frozen Informative Drawings style-1 generator.

Same preprocessing as the training drawings: RGB on white at 512 px -> generator -> uint8 grayscale.
Output: data/generated/opensketch-informative-style1/<sample_id>/view{1,2}.png (512 px, same framing,
so the protocol's normalized landmark coordinates still apply).
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from scripts.prepare_informative_drawings import load_generator

OUT = Path('data/generated/opensketch-informative-style1')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--device', default='mps')
    ap.add_argument('--protocol', default='runs/adroit/baseline/human/protocol.json')
    args = ap.parse_args()
    model, _ = load_generator(args.device)
    rows = json.loads(Path(args.protocol).read_text())['samples']
    for i, row in enumerate(rows):
        for v, src in enumerate(row['images'], 1):
            with Image.open(src) as im:
                rgba = im.convert('RGBA')
                rgb = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
            rgb = np.asarray(rgb.resize((512, 512), Image.Resampling.LANCZOS))
            x = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()[None].to(args.device) / 255
            with torch.inference_mode():
                y = model(x)[0, 0].cpu().numpy()
            dest = OUT / row['sample_id'] / f'view{v}.png'; dest.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.round(np.clip(y, 0, 1) * 255).astype(np.uint8)).save(dest)
        if (i + 1) % 25 == 0: print(f'{i + 1}/{len(rows)}', flush=True)
    print('wrote', OUT, flush=True)


if __name__ == '__main__':
    main()
