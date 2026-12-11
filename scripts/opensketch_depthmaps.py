"""Save compact 1-view depth/point-z maps for every OpenSketch protocol drawing, for visualization."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sketch_depth.opensketch import image_input, score_landmarks
from sketch_depth.model import load_model
from sketch_depth.evaluate import predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', default='runs/adroit/baseline/human/protocol.json')
    ap.add_argument('--weights', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--size', type=int, default=259, help='saved map resolution')
    ap.add_argument('--image-root', help='replace drawings with <root>/<sample_id>/view1.png (same framing)')
    args = ap.parse_args()
    protocol = json.loads(Path(args.protocol).read_text())
    device = torch.device(args.device)
    model = load_model(args.weights, device)
    model.eval()
    maps, scores = {}, {}
    for i, row in enumerate(protocol['samples']):
        src = Path(args.image_root) / row['sample_id'] / 'view1.png' if args.image_root else row['images'][0]
        img = torch.from_numpy(image_input(src)[None])
        with torch.no_grad():
            pred = predict(model, {"images": img}, device)
        depth = pred['depth'][0, ..., 0]
        point_z = pred['world_points'][0, ..., 2]
        sid = row['sample_id']
        scores[sid] = {h: score_landmarks(d, row['landmarks'])['ordering_accuracy'] for h, d in (('depth', depth), ('point', point_z))}
        t = torch.from_numpy(np.stack([depth, point_z]).astype(np.float32))[None]
        small = torch.nn.functional.interpolate(t, size=(args.size, args.size), mode='area')[0].numpy()
        maps[f'{sid}/depth'] = small[0].astype(np.float16)
        maps[f'{sid}/point'] = small[1].astype(np.float16)
        if (i + 1) % 20 == 0:
            print(f'{i + 1}/{len(protocol["samples"])}', flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **maps)
    Path(args.out).with_suffix('.json').write_text(json.dumps({'weights': args.weights, 'scores': scores}, indent=1))
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    main()
