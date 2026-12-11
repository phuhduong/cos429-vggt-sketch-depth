"""Pixel agreement between the Mac (MPS/CPU) and Adroit (CUDA) drawing caches on shared images."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

A, B = Path('data/generated/informative-style1-v1'), Path('data/generated/informative-style1-cuda-v1')


def main():
    diffs = []; exact = 0
    for meta in sorted(A.glob('*/*.json')):
        other = B / meta.relative_to(A)
        if not other.exists():
            continue
        a = np.asarray(Image.open(A / meta.relative_to(A).with_suffix('.png')), dtype=np.int16)
        b = np.asarray(Image.open(B / meta.relative_to(A).with_suffix('.png')), dtype=np.int16)
        d = np.abs(a - b); diffs.append((float(d.mean()), int(d.max()), float((d > 2).mean())))
        exact += not d.any()
    d = np.array(diffs)
    out = {'shared_images': len(diffs), 'identical_images': exact, 'mean_abs_uint8': float(d[:, 0].mean()),
           'max_abs_uint8': int(d[:, 1].max()), 'mean_fraction_pixels_over_2': float(d[:, 2].mean()),
           'p99_image_mean_abs': float(np.percentile(d[:, 0], 99))}
    (B / 'device-comparison.json').write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
