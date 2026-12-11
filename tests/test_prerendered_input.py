import numpy as np
import pytest
from PIL import Image
from sketch_depth.data import SketchDataset, sketch, prerendered_path


def test_default_input_is_unchanged_canny(tiny_dataset):
    root, version = tiny_dataset
    ds = SketchDataset(root, version, "train", size=28, views=1)
    s = ds[0]
    expected = sketch(s["rgb"][0]).transpose(2, 0, 1).astype(np.float32) / 255
    assert np.array_equal(s["images"][0].numpy(), expected)
    assert s["recipe"] == "rgb-canny-white-v1"


def test_rgb_mode_feeds_rendering(tiny_dataset):
    root, version = tiny_dataset
    s = SketchDataset(root, version, "train", size=28, views=1, input_mode="rgb")[0]
    assert np.array_equal(s["images"][0].numpy(), s["rgb"][0].transpose(2, 0, 1).astype(np.float32) / 255)


def test_prerendered_reads_hashes_and_fails_when_missing(tiny_dataset):
    root, version = tiny_dataset
    canny = SketchDataset(root, version, "train", size=28, views=1)
    sketch_dir = root / "sketches" / "fixture"
    for row in canny.rows:
        for v in row["views"].split(";"):
            p = prerendered_path(sketch_dir, row["source_id"], f"{int(v):05d}")
            p.parent.mkdir(parents=True, exist_ok=True)
            img = np.full((56, 56), 255, np.uint8); img[10:40, 10:40] = 0  # larger than the model grid: exercises resize
            Image.fromarray(img).save(p)
    ds = SketchDataset(root, version, "train", size=28, views=1, input_mode="prerendered", sketch_dir=sketch_dir)
    s = ds[0]
    assert s["images"].shape == (1, 3, 28, 28) and s["images"].min() < 0.1 and s["images"].max() > 0.9
    assert ds.asset_hash != canny.asset_hash  # stored sketches are part of the consumed assets
    assert s["recipe"].startswith("prerendered:")
    missing = prerendered_path(sketch_dir, ds.rows[0]["source_id"], "00000")
    missing.unlink()
    with pytest.raises(ValueError, match="Missing pre-rendered"):
        SketchDataset(root, version, "train", size=28, views=1, input_mode="prerendered", sketch_dir=sketch_dir)
    with pytest.raises(ValueError, match="requires sketch_dir"):
        SketchDataset(root, version, "train", size=28, views=1, input_mode="prerendered")
