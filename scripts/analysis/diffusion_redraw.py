"""Pilot: can an off-the-shelf ControlNet redraw our training drawings as human-looking sketches without breaking
their alignment with the depth labels?

Three steps (the middle one runs in a separate environment that has diffusers; it imports nothing from this repo):
  1. python -m scripts.analysis.diffusion_redraw export   --out DIR [--n 200]
       training samples -> DIR/in/<id>.npz (drawing, mask, true feature lines) and DIR/in/<id>.png (control image)
  2. python scripts/analysis/diffusion_redraw.py generate --out DIR
       for each variant in VARIANTS: DIR/gen/<variant>/<id>.png
  3. python -m scripts.analysis.diffusion_redraw score    --out DIR
       alignment of every generated drawing with the true geometry; DIR/report.txt and DIR/sheet-<variant>.jpg

Alignment (all at 518 px, ink = darker than 200/255):
  outline   % of the true outline with ink within 3 px             (DifferSketching: novices 84.8, professionals 92.7)
  outside   % of ink more than 4 px off the object                 (novices 5.7, professionals 2.5)
  recall    % of the true feature lines (outline, depth jumps, creases) with ink within 3 px
  matched   % of ink within 3 px of the source drawing's ink: the rest was invented or moved by the generator
A drawing passes if recall >= 70, outside <= 15 and matched >= 60.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SIZE = 518  # the model's input size; the generator works at GEN and its output is resized back
GEN = 512
BASE = 'stable-diffusion-v1-5/stable-diffusion-v1-5'
PROMPT = 'a rough freehand pencil sketch of an object, line drawing by a beginner, wobbly uneven strokes, white paper'
NEGATIVE = 'photo, color, shading, texture, 3d render, text, watermark, frame, background, table'
VARIANTS = {  # name: (controlnet, conditioning scale, fraction of steps the control is applied for)
    'lineart-1.0': ('lllyasviel/control_v11p_sd15_lineart', 1.0, 1.0),
    'lineart-0.7': ('lllyasviel/control_v11p_sd15_lineart', 0.7, 1.0),
    'scribble-1.0': ('lllyasviel/control_v11p_sd15_scribble', 1.0, 1.0),
    'scribble-0.7': ('lllyasviel/control_v11p_sd15_scribble', 0.7, 0.8),
}


def export(args):
    import cv2
    import random
    from sketch_depth.data import SketchDataset
    from sketch_depth.design_sketch import feature_lines
    out = Path(args.out, 'in'); out.mkdir(parents=True, exist_ok=True)
    ds = SketchDataset('data', args.dataset, 'train', size=SIZE, training=True, verify=False)
    ds.epoch = 0
    for j in random.Random(args.seed).sample(range(len(ds)), args.n):
        s = ds[j]
        gray = (s['images'][0].numpy()[0] * 255).round().astype(np.uint8)
        mask = s['point_masks'][0].numpy().astype(bool)
        depth, k = s['depths'][0].numpy(), s['intrinsics'][0].numpy()
        sil, jump, crease = feature_lines(depth, mask, k)
        stem = ds.rows[j]['object_id']
        np.savez_compressed(out / f'{stem}.npz', drawing=gray, mask=mask, lines=sil | jump | crease)
        cv2.imwrite(str(out / f'{stem}.png'), cv2.resize(255 - gray, (GEN, GEN), interpolation=cv2.INTER_AREA))  # ControlNet line conditioning: white lines on black
    print('exported', args.n, out)


def generate(args):
    import torch
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler
    from PIL import Image
    files = sorted(Path(args.out, 'in').glob('*.png'))
    for name, (repo, scale, end) in VARIANTS.items():
        dest = Path(args.out, 'gen', name); dest.mkdir(parents=True, exist_ok=True)
        todo = [f for f in files if not (dest / f.name).exists()]
        if not todo:
            continue
        control = ControlNetModel.from_pretrained(repo, torch_dtype=torch.float16)
        pipe = StableDiffusionControlNetPipeline.from_pretrained(BASE, controlnet=control, torch_dtype=torch.float16,
                                                                 safety_checker=None).to('cuda')
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        for i in range(0, len(todo), args.batch):
            chunk = todo[i:i + args.batch]
            images = [Image.open(f).convert('RGB') for f in chunk]
            gen = [torch.Generator('cuda').manual_seed(args.seed + i + n) for n in range(len(chunk))]
            result = pipe([PROMPT] * len(chunk), image=images, negative_prompt=[NEGATIVE] * len(chunk), num_inference_steps=20,
                          guidance_scale=7., controlnet_conditioning_scale=scale, control_guidance_end=end, generator=gen).images
            for f, im in zip(chunk, result):
                im.convert('L').save(dest / f.name)
            print(name, min(i + args.batch, len(todo)), '/', len(todo), flush=True)
        del pipe, control
        torch.cuda.empty_cache()


def flatten_paper(gray):
    """Remove paper tone and soft shading so only strokes stay dark: divide by the local background level."""
    import cv2
    paper = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))), (0, 0), 8)
    return np.clip(gray.astype(np.float32) / np.maximum(paper.astype(np.float32), 1) * 255, 0, 255).astype(np.uint8)


def align(gray, z):
    import cv2
    ink = gray < 200
    n = max(int(ink.sum()), 1)
    m = z['mask'].astype(np.uint8)
    k7 = np.ones((7, 7), np.uint8)
    near = cv2.dilate(ink.astype(np.uint8), k7).astype(bool)
    rim = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    source = cv2.dilate((z['drawing'] < 200).astype(np.uint8), k7).astype(bool)
    return {'ink': 100 * ink.mean(), 'outline': 100 * near[rim].mean(), 'recall': 100 * near[z['lines']].mean(),
            'outside': 100 * ink[~cv2.dilate(m, np.ones((9, 9), np.uint8)).astype(bool)].sum() / n,
            'matched': 100 * ink[source].sum() / n}


def score(args):
    import cv2
    out = Path(args.out)
    inputs = {f.stem: np.load(f) for f in sorted((out / 'in').glob('*.npz'))}
    keys = ('ink', 'outline', 'recall', 'outside', 'matched')
    report = {}
    lines = [f'{"variant":14s}' + ''.join(f'{k:>9s}' for k in keys) + '   pass%    n']
    def add(name, rows):
        ok = [r['recall'] >= 70 and r['outside'] <= 15 and r['matched'] >= 60 for r in rows]
        report[name] = {**{k: float(np.median([r[k] for r in rows])) for k in keys}, 'pass': 100 * float(np.mean(ok)), 'n': len(rows)}
        lines.append(f'{name:14s}' + ''.join(f'{report[name][k]:9.1f}' for k in keys) + f'{report[name]["pass"]:8.1f}{len(rows):5d}')
    add('source', [align(z['drawing'], z) for z in inputs.values()])
    for d in sorted((out / 'gen').glob('*')):
        rows, tiles = [], []
        for stem, z in inputs.items():
            g = cv2.imread(str(d / f'{stem}.png'), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            g = flatten_paper(cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR))
            rows.append(align(g, z))
            if len(tiles) < 24:
                truth = np.full((SIZE, SIZE), 255, np.uint8); truth[z['lines']] = 0
                pair = np.concatenate([z['drawing'], g, truth], 1)
                tiles.append(cv2.resize(pair, (576, 192), interpolation=cv2.INTER_AREA))
        if rows:
            add(d.name, rows)
            sheet = np.concatenate([np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles) - 1, 2)], 0)
            cv2.imwrite(str(out / f'sheet-{d.name}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    lines.append('medians over drawings; sheets show source drawing | generated, paper tone removed | true feature lines')
    (out / 'report.txt').write_text('\n'.join(lines) + '\n')
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print('\n'.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=('export', 'generate', 'score'))
    ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--dataset', default='data/datasets/shape-adaptation-10k-v1-design-sketch')
    ap.add_argument('--seed', type=int, default=20261213); ap.add_argument('--batch', type=int, default=8)
    a = ap.parse_args()
    {'export': export, 'generate': generate, 'score': score}[a.step](a)
