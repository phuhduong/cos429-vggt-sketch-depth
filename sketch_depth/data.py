# AI-generated implementation.
import json
import random
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .geometry import camera, read_depth, resize_aligned, transform, unproject
from .manifests import load_version, digest
from .source import RECIPE


INPUT_MODES = ("canny", "rgb", "prerendered")


def sketch(rgb):
    # RGB-only edges: no target depth/normal information is leaked into the input.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 70, 140)
    return np.repeat((255 - edges)[..., None], 3, axis=-1)


def prerendered_path(sketch_dir, source_id, view):
    """Pre-rendered sketch (e.g. Informative Drawings) stored as <sketch_dir>/<source_id>/<view>.png."""
    return Path(sketch_dir) / source_id / f"{view}.png"


def load_prerendered(path, size):
    """Read a stored sketch and resize to the model grid; grayscale is repeated to three channels."""
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        arr = np.array(Image.alpha_composite(white, rgba).convert("RGB"))
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected a square pre-rendered sketch: {path}")
    if arr.shape[0] != size:
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA if arr.shape[0] > size else cv2.INTER_CUBIC)
    return arr


def preview_sample(root, row, size=518, views=1):
    """Load just the requested object, even while the rest of the dataset is unprepared."""
    ds = SketchDataset.__new__(SketchDataset)
    ds.root, ds.rows = Path(root), [row]
    ds.info = {"seed": 42}
    ds.size, ds.views, ds.training, ds.epoch = size, views, False, 0
    ds.input_mode, ds.sketch_dir = "canny", None
    ds.indices = {row["object_id"]: json.loads((Path(root) / "index" / f"{row['object_id']}.json").read_text())}
    if views > len(row["views"].split(";")):
        raise ValueError("Not enough views")
    return ds[0]


class SketchDataset(Dataset):
    def __init__(self, root, version, split, size=518, views=1, training=False, verify=True, input_mode="canny", sketch_dir=None):
        if input_mode not in INPUT_MODES:
            raise ValueError(f"input_mode must be one of {INPUT_MODES}")
        if input_mode == "prerendered" and not sketch_dir:
            raise ValueError("prerendered input requires sketch_dir")
        self.input_mode, self.sketch_dir = input_mode, Path(sketch_dir) if sketch_dir else None
        if size < 28 or size % 14:
            raise ValueError("Resolution must be >=28 and divisible by VGGT's patch size 14")
        if views not in (1, 2, 3, 4, "mixed"):
            raise ValueError("views must be 1, 2, 3, 4, or mixed")
        if training and views in (3, 4):
            raise ValueError("Training currently supports 1/2/mixed views; 3/4 views are evaluation-only")
        self.root, self.version = Path(root), Path(version)
        rows, self.info = load_version(version)
        self.rows = [r for r in rows if r["split"] == split]
        self.size, self.views, self.training, self.epoch = size, views, training, 0
        self.indices = {}
        for row in self.rows:
            index = json.loads((self.root / "index" / f"{row['object_id']}.json").read_text())
            self.indices[row["object_id"]] = index
            if index["source_id"] != row["source_id"]:
                raise ValueError("Object index does not match dataset source")
            for v in row["views"].split(";"):
                record = index["views"][f"{int(v):05d}"]
                if verify:
                    for key, sha in record["sha256"].items():
                        if digest((self.root / record[key]).read_bytes()) != sha:
                            raise ValueError(f"Changed raw asset {record[key]}")
                if self.input_mode == "prerendered":
                    path = prerendered_path(self.sketch_dir, row["source_id"], f"{int(v):05d}")
                    if not path.exists():
                        raise ValueError(f"Missing pre-rendered sketch {path}")
                    # Stored sketches are inputs; hash them so runs record exactly what was consumed.
                    record.setdefault("prerendered_sha256", {})[str(self.sketch_dir)] = digest(path.read_bytes())
            needed = 2 if views == "mixed" else views
            if len(row["views"].split(";")) < needed:
                raise ValueError(f"{needed}-view samples require >={needed} views per object")
            if views != 1:
                selected = [f"{int(v):05d}" for v in row["views"].split(";")[:needed]]
                for a, b in zip(selected, selected[1:]):
                    for source, target in ((a,b),(b,a)):
                        if not index["pair_checks"].get(f"{source}->{target}", {}).get("passes"):
                            raise ValueError(f"Pair geometry check failed/missing: {row['object_id']} {source}->{target}; inspect or exclude")
        # Hash the exact index/asset checksums consumed by this split.
        self.asset_hash = digest(json.dumps(self.indices, sort_keys=True).encode())

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        ids = [f"{int(v):05d}" for v in row["views"].split(";")]
        rng = random.Random(f"{self.info['seed']}:{self.epoch}:{row['object_id']}")
        count = rng.choice([1, 2]) if self.views == "mixed" else self.views
        if self.training and count == 2:
            legal = [key.split("->") for key, check in self.indices[row["object_id"]]["pair_checks"].items()
                     if check["passes"] and all(v in ids for v in key.split("->"))]
            ids = rng.choice(legal)
        elif self.training:
            ids = [rng.choice(ids)]
        else:
            ids = ids[:count]
        rgbs, images, depths, masks, ks, poses, points = [], [], [], [], [], [], []
        for view in ids:
            rec = self.indices[row["object_id"]]["views"][view]
            with Image.open(self.root / rec["rgb"]) as im:
                rgba = im.convert("RGBA")
                white = Image.new("RGBA", rgba.size, "white")
                rgb = np.array(Image.alpha_composite(white, rgba).convert("RGB"))
            k, c2w = camera(self.root / rec["camera"], *rgb.shape[:2])
            depth, mask = read_depth(self.root / rec["depth"], c2w)
            rgb, depth, mask, k = resize_aligned(rgb, depth, mask, k, self.size)
            rgbs.append(rgb)
            if self.input_mode == "rgb":
                image = rgb
            elif self.input_mode == "prerendered":
                image = load_prerendered(prerendered_path(self.sketch_dir, row["source_id"], view), self.size)
            else:
                image = sketch(rgb)
            images.append(image.transpose(2, 0, 1).astype(np.float32) / 255)
            depths.append(depth)
            masks.append(mask)
            ks.append(k)
            poses.append(c2w)
            points.append(transform(unproject(depth, k), c2w))
        depths, masks = np.stack(depths), np.stack(masks)
        first_w2c = np.linalg.inv(poses[0])
        points = transform(np.stack(points), first_w2c)
        scale = float(np.linalg.norm(points[masks], axis=-1).mean())
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid scene normalization")
        extrinsics = np.linalg.inv(np.stack(poses)) @ poses[0]
        extrinsics[:, :3, 3] /= scale
        points[~masks] = 0
        return {"images": torch.from_numpy(np.stack(images)),
                "depths": torch.from_numpy(depths / scale),
                "world_points": torch.from_numpy(points / scale),
                "point_masks": torch.from_numpy(masks),
                "intrinsics": torch.from_numpy(np.stack(ks)),
                "extrinsics": torch.from_numpy(extrinsics[:, :3].astype(np.float32)),
                "reference_depth": torch.from_numpy(depths),
                "reference_points": torch.from_numpy(points),
                "c2w": torch.from_numpy(np.stack(poses)),
                "normalization_scale": scale,
                "object_id": row["object_id"], "view_ids": ids, "rgb": np.stack(rgbs),
                "recipe": RECIPE if self.input_mode == "canny" else f"{self.input_mode}:{self.sketch_dir or ''}"}
