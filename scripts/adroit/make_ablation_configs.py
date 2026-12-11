"""Loss, multi-task and field-of-view ablations on E3's recipe (G-Objaverse 10k + procedural design sketches).

Writes configs/sketchdata/<ARM>.json (so scripts/adroit/run_e.sh and scripts/aws/run_e.sh run them unchanged)
and configs/sketchdata/arms-ablations.txt. Every arm changes one thing relative to its baseline and trains
UPDATES = 20,000 optimizer updates (2 G-Objaverse epochs), exactly E3's epoch-2 checkpoint, which was scored
on the DifferSketching selection split (runs/sketchdata/E3/peek/step20000): A1-A5 compare to E3 at a matched
step. (E3 at step 10,000 beat every CAD2Sketch arm on ordering, AbsRel and normals, so it is the baseline.)

  A1 depth-normal  multi-scale depth-normal loss (steps 1, 2, 4 px; occlusion edges dropped)
  A2 virtual       virtual-normal loss (random long-range triplets)
  A3 rank          depth-ordering loss (misordered pairs only)
  A4 camera        multi-task: camera head trained (pose + field of view)
  A5 point         multi-task: point head trained too (joint depth + point)
  F1 c2sfix        CAD2Sketch meshes re-rendered at G-Objaverse's fixed 39.6 deg, our design sketches
  F2 c2sfov        same objects and camera directions, FOV U(15, 55) deg with dolly zoom      (vs F1)
  F3 gobjfix       G-Objaverse 10k re-rendered at fixed 39.6 deg, our design sketches
  F4 gobjfov       same, FOV-varied                                                           (vs F3)

F1-F4 also stop at 20,000 updates. F1/F2 use our design-sketch generator, not CAD2Sketch's own drawings (which exist only for their fixed
45 deg cameras), so F2 is compared with F1, not with E2. Loss weights put each new term on the scale of the
existing depth loss's gradient at initialisation (gradient-balanced, see WEIGHTS).
"""
import json
from pathlib import Path

OUT = Path('configs/sketchdata')
UPDATES = 20000
# Gradient-balanced on E3's recipe (scripts/calibrate_loss_weights.py, 48 training samples, pretrained weights;
# runs/sketchdata/calibration/E3-pretrained.json). Gradients are clipped to norm 1 (raw norm ~60-100), so a term's
# influence is its backbone-gradient size relative to the main depth loss, not its loss value. At weight 1:
#   depth-normal 1.46x the depth-loss gradient (cosine +0.45), virtual-normal 2.40x (+0.65),
#   ranking 0.136x (+0.65), camera 0.044x (+0.07), point 1.52x (+0.70; A5 keeps VGGT's joint weighting).
# Each weight puts its term at half the depth-loss gradient (w = 0.5 / ratio, rounded), so the new term is
# clearly felt but the depth loss still leads. (The earlier 1/1/10/1, from loss values on E2's recipe, would have
# made normal/VN terms 1.5-2.4x the depth gradient and left camera at 0.04x.)
WEIGHTS = {'normal_weight': 0.35, 'virtual_normal_weight': 0.2, 'rank_weight': 3.5, 'camera_weight': 12.0}


def base():
    cfg = json.loads((OUT / 'E3.json').read_text())
    assert cfg['dataset'].endswith('shape-adaptation-10k-v1-design-sketch') and not cfg.get('mask_weight')
    # Weights-only snapshots every 10k updates, pulled to the Mac by scripts/pull_snapshots.py (<= 2 kept remotely).
    return {**cfg, 'max_updates': UPDATES, 'snapshot_every': 10000, 'snapshot_keep': 2}


def arms():
    b = base()
    out = {
        'A1': {**b, 'normal_weight': WEIGHTS['normal_weight'], 'normal_steps': [1, 2, 4], 'normal_max_jump': .05},
        'A2': {**b, 'virtual_normal_weight': WEIGHTS['virtual_normal_weight']},
        'A3': {**b, 'rank_weight': WEIGHTS['rank_weight']},
        'A4': {**b, 'camera_weight': WEIGHTS['camera_weight'], 'trainable': b['trainable'] + ['camera_head.*']},
        'A5': {**b, 'mode': 'joint', 'trainable': b['trainable'] + ['point_head.*']},
    }
    for arm, ds, epochs in (('F1', 'c2sfix-v1-design-sketch', 12), ('F2', 'c2sfov-v1-design-sketch', 12),
                            ('F3', 'gobjfix-v1-design-sketch', 3), ('F4', 'gobjfov-v1-design-sketch', 3)):
        out[arm] = {**b, 'dataset': f'data/datasets/{ds}', 'epochs': epochs}
    for name, cfg in out.items():
        cfg['runs'] = f'runs/sketchdata/{name}'
    return out


def main():
    configs = arms()
    for name, cfg in configs.items():
        (OUT / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n')
    (OUT / 'arms-ablations.txt').write_text('\n'.join(configs) + '\n')
    print('wrote', ', '.join(configs))


if __name__ == '__main__':
    main()
