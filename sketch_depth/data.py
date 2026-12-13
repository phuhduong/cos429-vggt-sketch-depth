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
    ds.drawing_cache = None
    ds.size, ds.views, ds.training, ds.epoch = size, views, False, 0
    ds.input_mode, ds.sketch_dir, ds.augment, ds.style_cache = "canny", None, None, None
    ds.indices = {row["object_id"]: json.loads((Path(root) / "index" / f"{row['object_id']}.json").read_text())}
    if views > len(row["views"].split(";")):
        raise ValueError("Not enough views")
    return ds[0]


class SketchDataset(Dataset):
    def __init__(self, root, version, split, size=518, views=1, training=False, verify=True, canny_fraction=0.,
                 input_mode="canny", sketch_dir=None, augment=None):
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
        self.drawing_cache = None
        if not 0 <= canny_fraction <= 1 or (canny_fraction and not training):
            raise ValueError("canny_fraction must be in [0, 1] and is training-only")
        self.canny_fraction = canny_fraction
        if augment and not training:
            raise ValueError("augment is training-only")
        from .augment import DEFAULTS
        unknown = set(augment or {}) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown augmentations {sorted(unknown)}")
        self.augment = {**DEFAULTS, **(augment or {})} if augment else None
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
        spec = self.info.get('metadata', {}).get('drawing_cache')
        if spec:
            from .drawing_inputs import DrawingCache
            self.drawing_cache = DrawingCache(self.root, spec, self.indices, self.rows, size, verify)
            self.asset_hash = digest(json.dumps({'raw': self.asset_hash, 'drawing_cache': spec}, sort_keys=True).encode())
        if self.augment and self.augment['redraw'] and not self.drawing_cache:
            raise ValueError("redraw needs a design-sketch drawing cache (for each object's bounding box)")
        self.style_cache = None
        if self.augment and self.augment['style_mix']:
            from .drawing_inputs import DrawingCache
            _, other = load_version(self.augment['style_mix']['version'])
            self.style_cache = DrawingCache(self.root, other['metadata']['drawing_cache'], self.indices, self.rows, size, verify)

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
            aug = self.augment
            arng = np.random.default_rng(int(digest(f"{self.info['seed']}:{self.epoch}:{row['object_id']}:aug:{view}".encode())[:16], 16)) if aug else None
            redrawn = None
            if aug and aug['redraw']:
                # Same drawing pipeline as the frozen cache (512 px, then INTER_AREA to the model size), new seed per epoch.
                from .design_sketch import design_sketch
                lo, hi = self.drawing_cache.records[f"{row['object_id']}/{view}"]['bbox']
                keep = not aug['construction'] or arng.random() < aug['construction'].get('keep', 1.)
                gray = design_sketch(depth, mask, k, c2w, (np.array(lo), np.array(hi)), arng, construction=keep)[..., 0]
                redrawn = np.repeat(cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)[..., None], 3, axis=-1)
            rgb, depth, mask, k = resize_aligned(rgb, depth, mask, k, self.size)
            rgbs.append(rgb)
            if aug and aug['style_mix'] and arng.random() < aug['style_mix'].get('p', 1.):
                image = self.style_cache.read(row['object_id'], view)
            elif redrawn is not None:
                image = redrawn
            elif self.input_mode == "rgb":
                image = rgb
            elif self.input_mode == "prerendered":
                image = load_prerendered(prerendered_path(self.sketch_dir, row["source_id"], view), self.size)
            else:
                # Style mixing draws from its own stream so view/pair selection is unchanged.
                canny = getattr(self, "canny_fraction", 0.) and random.Random(
                    f"{self.info['seed']}:{self.epoch}:{row['object_id']}:style:{view}").random() < self.canny_fraction
                image = self.drawing_cache.read(row['object_id'], view) if self.drawing_cache and not canny else sketch(rgb)
            if aug and aug['hatching'] and arng.random() < aug['hatching'].get('p', 1.):
                from .augment import hatching
                image = hatching(image, depth, mask, k, arng)
            if aug and aug['strokes'] and arng.random() < aug['strokes'].get('p', 1.):
                from .augment import stroke_perturb
                image = stroke_perturb(image, arng)
            if aug and aug['ink'] and arng.random() < aug['ink'].get('p', 1.):
                from .augment import ink_tone
                image = ink_tone(image, arng)
            if aug and aug['novice'] and arng.random() < aug['novice'].get('p', 1.):
                from .augment import novice_marks
                image = novice_marks(image, mask, arng)
            if aug and aug['homography'] and arng.random() < aug['homography'].get('p', 1.):
                from .augment import camera_homography
                hp = {k_: v for k_, v in aug['homography'].items() if k_ != 'p'}
                image, depth, mask, k, c2w = camera_homography(image, depth, mask, k, c2w, arng, **hp)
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
                "object_id": row["object_id"], "view_ids": ids, "rgb": np.stack(rgbs), "recipe": (self.drawing_cache.manifest["recipe"] if self.drawing_cache else RECIPE) if self.input_mode == "canny"
                else f"{self.input_mode}:{self.sketch_dir or ''}"}


def open_dataset(root, version, split, **kwargs):
    """Dispatch on the dataset version's declared loader (default: G-Objaverse-style SketchDataset)."""
    _, info = load_version(version)
    loader = info.get('metadata', {}).get('loader', 'gobjaverse')
    # ABO and our own render sets (scripts/render: loader = the set name) use G-Objaverse's on-disk layout.
    if loader in ('gobjaverse', 'abo') or info.get('metadata', {}).get('layout') == 'campos_512_v4':
        return SketchDataset(root, version, split, **kwargs)
    if loader == 'cad2sketch':
        from .cad2sketch import Cad2SketchDataset
        kwargs.pop('canny_fraction', None)
        return Cad2SketchDataset(root, version, split, **kwargs)
    raise ValueError(f'Unknown dataset loader {loader!r}')


class MixedDataset(Dataset):
    """Samples one source per item, then one object of it, from a seeded stream.

    weighting='objects': probability proportional to each source's object count (= concatenation).
    weighting='equal':   each source equally likely, regardless of size.
    One epoch has as many items as all sources' objects together.
    """

    def __init__(self, root, sources, split='train', weighting='objects', seed=42, augment_sources=None, **kwargs):
        if weighting not in ('objects', 'equal'):
            raise ValueError("weighting must be 'objects' or 'equal'")
        # augment_sources: the sources that get kwargs['augment'] (None = all); the rest train un-augmented.
        if augment_sources is not None and not set(augment_sources) <= set(sources):
            raise ValueError('augment_sources must be a subset of sources')
        augment = kwargs.pop('augment', None)
        self.sources = [open_dataset(root, s, split, **kwargs,
                                     augment=augment if augment_sources is None or s in augment_sources else None)
                        for s in sources]
        if any(len(s) == 0 for s in self.sources):
            raise ValueError('Every mixed source needs objects in the split')
        sizes = np.array([len(s) for s in self.sources], float)
        self.probs = sizes / sizes.sum() if weighting == 'objects' else np.full(len(sizes), 1 / len(sizes))
        self.weighting, self.seed, self.epoch = weighting, seed, 0
        self.size = int(sizes.sum())
        purposes = {s.info['purpose'] for s in self.sources}
        self.info = {'purpose': purposes.pop() if len(purposes) == 1 else 'mixed', 'seed': seed,
                     'version_hash': digest(json.dumps([s.info['version_hash'] for s in self.sources]).encode()),
                     'sources': [{'version': str(v), 'version_hash': s.info['version_hash'], 'objects': len(s),
                                  'probability': float(p)} for v, s, p in zip(sources, self.sources, self.probs)],
                     'weighting': weighting}
        self.asset_hash = digest(json.dumps([s.asset_hash for s in self.sources]).encode())

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        rng = random.Random(f'{self.seed}:{self.epoch}:mix:{idx}')
        k = rng.choices(range(len(self.sources)), weights=self.probs)[0]
        source = self.sources[k]
        source.epoch = self.epoch
        return source[rng.randrange(len(source))]
