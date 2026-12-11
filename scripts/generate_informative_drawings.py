"""Render Informative Drawings sketches for every prepared view of a dataset version.

Uses the official pretrained generator (vendor/informative-drawings, pinned) exactly as its
test.py does: RGB input, bicubic resize, tensor in [0,1], sigmoid output saved as PNG.
The RGB render is composited on white first, as sketch_depth.data does for Canny. Resumable:
existing outputs are kept; views whose raw render is not downloaded yet are skipped and counted.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from sketch_depth.manifests import load_version
from sketch_depth.model import device_for

ID_COMMIT = "2349aee4daf7cb01d8de645b0bbb4f4392fd1395"
STYLES = ("contour_style", "anime_style", "opensketch_style")


def load_generator(source, style, device):
    source = Path(source).resolve()
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != ID_COMMIT:
        raise ValueError(f"Expected informative-drawings commit {ID_COMMIT}; found {commit}")
    sys.path.insert(0, str(source))
    from model import Generator  # official implementation
    ckpt = source / "checkpoints" / style / "netG_A_latest.pth"
    net = Generator(3, 1, 3)  # input_nc=3, output_nc=1, n_blocks=3: test.py defaults
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return net.to(device).eval(), ckpt, commit


def prepare_input(path, size):
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    if size and rgb.size != (size, size):
        rgb = rgb.resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(rgb).copy()).permute(2, 0, 1).float() / 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/datasets/shape-adaptation-500-v1")
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="data/sketches/informative-drawings-v1")
    ap.add_argument("--source", default="vendor/informative-drawings")
    ap.add_argument("--style", default="contour_style", choices=STYLES)
    ap.add_argument("--size", type=int, default=512, help="generator input size; 0 keeps the native render size")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, help="stop after this many rendered views (smoke test)")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    device = device_for(args.device)
    net, ckpt, commit = load_generator(args.source, args.style, device)
    rows, info = load_version(args.dataset)
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recipe = {"recipe": "informative-drawings-v1", "style": args.style, "checkpoint": str(ckpt),
              "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(), "informative_drawings_commit": commit,
              "generator": "Generator(input_nc=3, output_nc=1, n_blocks=3), netG_A_latest.pth",
              "input": "G-Objaverse campos_512_v4 RGB render composited on white, bicubic resize", "size": args.size,
              "output": "single-channel sigmoid output saved as 8-bit PNG (white background, dark strokes)",
              "dataset": info["name"], "dataset_hash": info["version_hash"],
              "contamination_note": "opensketch_style was trained with OpenSketch drawings as its style set; contour_style and anime_style were not."}
    dest = out / "recipe.json"
    if dest.exists():
        previous = json.loads(dest.read_text())
        if {k: previous.get(k) for k in recipe} != recipe:
            raise ValueError(f"{out} was generated with a different recipe; use a new --out")
    else:
        dest.write_text(json.dumps(recipe, indent=2))
    jobs = []
    for row in rows:
        if row["split"] == "excluded":
            continue
        for v in row["views"].split(";"):
            view = f"{int(v):05d}"
            src = root / "raw" / row["source_id"] / "campos_512_v4" / view / f"{view}.png"
            target = out / row["source_id"] / f"{view}.png"
            jobs.append((src, target))
    missing = [s for s, t in jobs if not s.exists()]
    todo = [(s, t) for s, t in jobs if s.exists() and not t.exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(jobs)} views total; {len(jobs) - len(todo) - len(missing)} done; {len(missing)} raw renders not downloaded; rendering {len(todo)}", flush=True)
    started = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(todo), args.batch):
            chunk = todo[i:i + args.batch]
            x = torch.stack([prepare_input(s, args.size) for s, _ in chunk]).to(device)
            y = net(x).clamp(0, 1).cpu()
            for (s, t), img in zip(chunk, y):
                t.parent.mkdir(parents=True, exist_ok=True)
                arr = (img[0].numpy() * 255).round().astype(np.uint8)
                tmp = t.with_suffix(".partial.png")
                Image.fromarray(arr, mode="L").save(tmp)
                os.replace(tmp, t)
            if (i // args.batch) % 20 == 0:
                print(f"{i + len(chunk)}/{len(todo)} rendered, {(time.perf_counter() - started) / (i + len(chunk)):.2f}s/img", flush=True)
    done = sum(t.exists() for _, t in jobs)
    status = {"views": len(jobs), "rendered": done, "missing_raw": len(missing), "complete": done == len(jobs), "seconds": time.perf_counter() - started}
    (out / "status.json").write_text(json.dumps(status, indent=2))
    print("COMPLETE" if status["complete"] else "PARTIAL", status, flush=True)


if __name__ == "__main__":
    main()
