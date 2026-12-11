# Shared tiny fixtures for backbone tests. Synthetic 28px renders; never scientific data.
import json
import numpy as np
import pytest
from PIL import Image
from sketch_depth.manifests import assign_splits, save_version
from sketch_depth.source import prepare_object


def tiny_row(i):
    return {"object_id": f"object{i}", "source_id": f"0/{i}", "category": "test-fixture",
            "split": "train", "views": "00000;00003", "notes": "TEST FIXTURE ONLY"}


@pytest.fixture
def tiny_dataset(tmp_path):
    import cv2
    root = tmp_path / "data"
    rows = [tiny_row(i) for i in range(12)]
    for n, r in enumerate(rows):
        for v in ("00000", "00003"):
            d = root / "raw" / r["source_id"] / "campos_512_v4" / v
            d.mkdir(parents=True)
            (d / f"{v}.json").write_text(json.dumps({"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1], "origin": [0, 0, -2]}))
            rgb = np.full((28, 28, 3), 255, np.uint8)
            rgb[3:25, 3:25] = 100 + 5 * n
            rgb[8:14, 8:20] = 30
            Image.fromarray(rgb).save(d / f"{v}.png")
            nd = np.zeros((28, 28, 4), np.float32)
            yy, xx = np.mgrid[0:28, 0:28]
            nd[3:25, 3:25, 3] = (2 + 0.02 * xx + 0.01 * yy * (n % 3))[3:25, 3:25]  # sloped surface, object-dependent
            assert cv2.imwrite(str(d / f"{v}_nd.exr"), nd)
        prepare_object(root, r)
    version = save_version(root / "datasets", "v1", assign_splits(rows))
    return root, version
