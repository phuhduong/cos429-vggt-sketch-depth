"""Gradient-balanced loss weights for auxiliary terms on a training recipe.

Usage: python -m scripts.calibrate_loss_weights --config configs/sketchdata/E3.json --samples 48 --out OUT.json [--weights CKPT]

Training clips the global gradient norm to 1 (it is typically ~60-100), so what a term contributes is the
direction and size of its gradient relative to the main depth loss, not its loss value. For each of N
training samples (seeded, same data/inputs as the recipe) this measures, on the shared backbone
(aggregator.*) parameters, the gradient of the recipe's own loss (VGGT depth loss, plus mask/background if
the recipe has them) and of each auxiliary term at weight 1: multi-scale depth-normal, virtual-normal,
ranking, camera and point. It reports the median norm ratio |g_term| / |g_main| and the median cosine
between them, and the weight that puts each term's gradient at a target fraction of the main one:
w = target / median ratio, for targets 0.25, 0.5 and 1.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from sketch_depth.data import open_dataset
from sketch_depth.model import (attach_mask_head, depth_normal_loss, geometry_loss, line_consistency_loss, load_model, ranking_loss,
                                train_forward, upstream, virtual_normal_loss)
from sketch_depth.train import single_sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True); ap.add_argument('--samples', type=int, default=48)
    ap.add_argument('--weights', default='pretrained'); ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda'); ap.add_argument('--seed', type=int, default=20261211)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = load_model(args.weights, device)
    if cfg.get('mask_weight'):
        attach_mask_head(model)
    for p in model.parameters():
        p.requires_grad_(True)
    shared = [p for n, p in model.named_parameters() if n.startswith('aggregator.')]
    ds = open_dataset(cfg.get('root', 'data'), cfg['dataset'], 'train', size=cfg.get('size', 518), views=1, training=True, verify=False)
    ds.epoch = 0
    idx = random.Random(args.seed).sample(range(len(ds)), args.samples)
    upstream()
    from loss import compute_camera_loss  # VGGT training loss module (pinned)
    model.train()
    rows = []
    for n, i in enumerate(idx):
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in single_sample([ds[i]]).items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            pred = train_forward(model, batch['images'], 'joint', camera=True)
            main, _ = geometry_loss(pred, batch, 'depth', background_weight=cfg.get('background_weight', 0.),
                                    mask_weight=cfg.get('mask_weight', 0.))
            terms = {'normal_weight': depth_normal_loss(pred, batch, steps=(1, 2, 4), max_jump=.05),
                     'virtual_normal_weight': virtual_normal_loss(pred, batch),
                     'rank_weight': ranking_loss(pred, batch),
                     'line_weight': line_consistency_loss(pred, batch),
                     'line_recall_only': line_consistency_loss(pred, batch, recall_weight=1.) - line_consistency_loss(pred, batch),
                     'camera_weight': compute_camera_loss(pred, batch)['loss_camera'],
                     'point_weight': geometry_loss(pred, batch, 'point')[0]}
        g_main = torch.autograd.grad(main, shared, retain_graph=True, allow_unused=True)
        flat_main = torch.cat([(x if x is not None else torch.zeros_like(p)).flatten().float() for x, p in zip(g_main, shared)])
        norm_main = flat_main.norm()
        row = {'sample': i, 'main_grad_norm': float(norm_main)}
        for name, value in terms.items():
            g = torch.autograd.grad(value, shared, retain_graph=True, allow_unused=True)
            flat = torch.cat([(x if x is not None else torch.zeros_like(p)).flatten().float() for x, p in zip(g, shared)])
            row[name] = {'value': float(value), 'ratio': float(flat.norm() / norm_main),
                         'cosine': float((flat @ flat_main) / (flat.norm() * norm_main).clamp_min(1e-12))}
            del g, flat
        del g_main, flat_main, pred
        rows.append(row)
        if (n + 1) % 8 == 0:
            print(f'{n + 1}/{len(idx)} samples', flush=True)
    summary = {}
    for name in rows[0]:
        if name in ('sample', 'main_grad_norm'):
            continue
        ratio = float(np.median([r[name]['ratio'] for r in rows]))
        summary[name] = {'median_ratio': ratio, 'median_cosine': float(np.median([r[name]['cosine'] for r in rows])),
                         'median_value': float(np.median([r[name]['value'] for r in rows])),
                         'weight_for_target': {str(t): t / ratio for t in (.25, .5, 1.)}}
    out = {'config': args.config, 'weights': args.weights, 'samples': len(rows), 'seed': args.seed,
           'median_main_grad_norm': float(np.median([r['main_grad_norm'] for r in rows])), 'terms': summary, 'rows': rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    for name, s in summary.items():
        print(f"{name:22s} ratio {s['median_ratio']:.4f} cos {s['median_cosine']:+.3f} value {s['median_value']:.4f} "
              f"w@0.5 {s['weight_for_target']['0.5']:.3g}", flush=True)


if __name__ == '__main__':
    main()
