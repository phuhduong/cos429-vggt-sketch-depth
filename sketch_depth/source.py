# AI-generated implementation.
"""Selective public downloads and a lightweight on-disk asset index."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import requests
from PIL import Image
import numpy as np

from .geometry import camera, read_depth, reprojection_check
from .manifests import digest, load_version, safe_id

BASE = "https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d"
RECIPE = "rgb-canny-white-v1"


def download(url, dest):
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".partial")
    try:
        with requests.get(url, timeout=(15, 120), stream=True) as response:
            response.raise_for_status()
            with temp.open("wb") as f:
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
        temp.replace(dest)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    return dest


def catalog(root, category="Daily-Used"):
    root = Path(root) / "catalog"
    entries = json.loads(download(f"{BASE}/gobjaverse_280k_split/gobjaverse_280k_{quote(category, safe='')}.json", root / f"{safe_id(category)}.json").read_text())
    mapping = json.loads(download(f"{BASE}/gobjaverse_280k_index_to_objaverse.json", root / "mapping.json").read_text())
    annotations = json.loads(download(f"{BASE}/category_annotation.json", root / "categories.json").read_text())
    labels = {}
    for r in annotations:
        key = r["dictionary_index"] + "/" + r["object_index"]
        labels.setdefault(key, set()).add(r["label"])
    rows = []
    for source in entries:
        asset = mapping.get(source)
        if not asset:
            continue
        rows.append({"object_id": Path(asset).stem, "source_id": source,
                     "category": ";".join(sorted(labels.get(asset, {category}))),
                     "split": "train", "views": "00000;00003", "notes": ""})
    # Mapping can contain aliases of one Objaverse asset. Keep one source per canonical ID.
    return list({r["object_id"]: r for r in sorted(rows, key=lambda r: r["source_id"], reverse=True)}.values())


def fetch_object(root, row):
    root = Path(root)
    dest = root / "raw" / row["source_id"] / "campos_512_v4"
    jobs = []
    for view in row["views"].split(";"):
        view = f"{int(view):05d}"
        for ext in (".json", ".png", "_nd.exr"):
            relative = f"{row['source_id']}/campos_512_v4/{view}/{view}{ext}"
            jobs.append((f"{BASE}/objaverse/{relative}", root / "raw" / relative))
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda x: download(*x), jobs))
    return dest


def lookup_object(root, query):
    """Resolve any mapped release asset, beyond the initial Daily-Used catalog."""
    cache = Path(root) / "catalog"
    mapping = json.loads(download(f"{BASE}/gobjaverse_280k_index_to_objaverse.json", cache / "mapping.json").read_text())
    source = query if query in mapping else next((k for k, v in mapping.items() if Path(v).stem == query), None)
    if source is None:
        raise ValueError("Object ID not present in the release mapping")
    asset = mapping[source]
    annotations = json.loads(download(f"{BASE}/category_annotation.json", cache / "categories.json").read_text())
    labels = sorted({r["label"] for r in annotations if r["dictionary_index"] + "/" + r["object_index"] == asset})
    return {"object_id": Path(asset).stem, "source_id": source, "category": ";".join(labels),
            "split": "excluded", "views": "00000;00003", "notes": ""}


def prepare_object(root, row):
    root = Path(root)
    records, arrays = {}, {}
    for view in row["views"].split(";"):
        view = f"{int(view):05d}"
        base = root / "raw" / row["source_id"] / "campos_512_v4" / view
        files = {"rgb": base / f"{view}.png", "camera": base / f"{view}.json", "depth": base / f"{view}_nd.exr"}
        with Image.open(files["rgb"]) as im:
            w, h = im.size
        if h != w:
            raise ValueError("Expected square campos_512_v4 renders")
        k, c2w = camera(files["camera"], h, w)
        depth, mask = read_depth(files["depth"], c2w)
        if depth.shape != (h, w) or mask.sum() < 100:
            raise ValueError(f"Invalid aligned foreground for {row['object_id']}/{view}")
        camera_meta = json.loads(files["camera"].read_text())
        records[view] = {**{key: str(path.relative_to(root)) for key, path in files.items()},
                         "sha256": {key: digest(path.read_bytes()) for key, path in files.items()},
                         "shape": [h, w], "foreground_fraction": float(mask.mean()),
                         "source_transform_metadata": {key: camera_meta.get(key) for key in ("scale", "offset", "bbox", "x_fov", "y_fov")}}
        arrays[view] = (depth, mask, k, c2w)
    views = list(records)
    checks = {}
    for a, b in zip(views, views[1:]):
        checks[f"{a}->{b}"] = reprojection_check(*arrays[a], *arrays[b])
        checks[f"{b}->{a}"] = reprojection_check(*arrays[b], *arrays[a])
    index = {"object_id": row["object_id"], "source_id": row["source_id"], "views": records,
             "convention": "gobjaverse-campos512-v4-official-warp", "pair_checks": checks,
             "units": "render_units"}
    dest = root / "index" / f"{safe_id(row['object_id'])}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(index, indent=2))
    return index


def prepare_version(root, version, fetch=False):
    rows, _ = load_version(version)
    result = {}
    for i, row in enumerate(rows):
        if row["split"] == "excluded":
            continue
        print(f"[{i+1}/{len(rows)}] {row['object_id']}", flush=True)
        if fetch:
            fetch_object(root, row)
        index = prepare_object(root, row)
        result[row["object_id"]] = index["pair_checks"]
    return result
