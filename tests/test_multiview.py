# Tests for the multi-view (multi-POV) fusion model and its consistency metric.
import json
import numpy as np
import torch
from sketch_depth.backbones import build_backbone
from sketch_depth.multiview import MultiViewDepthNet, cross_view_consistency, gt_consistency, load_multiview_checkpoint
from sketch_depth.data import SketchDataset


def tiny_model():
    return MultiViewDepthNet(build_backbone("vgg16", "random"), dim=32, heads=4, layers=1)


def test_fusion_handles_any_view_count():
    m = tiny_model().eval()
    with torch.no_grad():
        one = m(torch.rand(2, 1, 3, 32, 32)); two = m(torch.rand(2, 2, 3, 32, 32)); four = m(torch.rand(1, 4, 3, 32, 32))
    assert one.shape == (2, 1, 32, 32) and two.shape == (2, 2, 32, 32) and four.shape == (1, 4, 32, 32)
    assert (one > 0).all() and (two > 0).all()
    counts = m.parameter_counts()
    assert counts["fusion_trainable"] > 0 and counts["trainable"] == counts["backbone_trainable"] + counts["fusion_trainable"] + counts["decoder_trainable"]


def test_views_exchange_information():
    # Changing view 1 must change the prediction for view 0 in the fused model (and not in independent mode).
    m = tiny_model().eval(); torch.manual_seed(0)
    a = torch.rand(1, 2, 3, 32, 32); b = a.clone(); b[:, 1] = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        assert not torch.allclose(m(a)[:, 0], m(b)[:, 0])


def test_gt_consistency_is_perfect_and_training_runs(tiny_dataset, tmp_path):
    from sketch_depth.multiview_train import train
    root, version = tiny_dataset
    ds = SketchDataset(root, version, "train", size=28, views=2, verify=False)
    s = ds[0]
    g = gt_consistency(s)
    assert g["median_relative_depth_error"] is not None and g["median_relative_depth_error"] < 1e-3
    pred = s["reference_depth"].numpy() * 3.0  # consistent up to scale
    assert cross_view_consistency(pred, s, "shared")["median_relative_depth_error"] < 1e-3
    cfg = {"dataset": str(version), "root": str(root), "runs": str(tmp_path / "runs"), "backbone": "vgg16", "init": "random",
           "input_mode": "canny", "sketch_dir": None, "size": 28, "batch_images": 4, "epochs": 2, "lr": 1e-3, "workers": 0,
           "device": "cpu", "amp": False, "progress_every": 0, "seed": 1, "fusion_dim": 32, "fusion_layers": 1}
    run = train(cfg)
    meta = json.loads((run / "run.json").read_text())
    assert meta["status"] == "complete" and meta["multiview"] and (run / "best.pt").exists()
    assert meta["steps_completed"] == 2 * meta["steps_per_epoch"] == 2 * (2 + 4)  # 8 objects: 1-view batches of 4, 2-view batches of 2
    events = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    assert {e["views"] for e in events if "views" in e} == {1, 2}
    assert any("val/absrel_all_views" in e for e in events)
    model, cfg2, ckpt = load_multiview_checkpoint(run / "best.pt")
    assert ckpt["multiview"] and model(torch.rand(1, 2, 3, 28, 28)).shape == (1, 2, 28, 28)
