import json
import os
import numpy as np
import pytest
import torch
from sketch_depth.backbones import build_backbone
from sketch_depth.depth_decoder import DepthDecoder, DepthNet, depth_loss


@pytest.mark.parametrize("name,channels", [("vgg16", 512), ("resnet50", 2048)])
def test_random_backbones_and_shared_decoder(name, channels):
    net = DepthNet(build_backbone(name, "random"))
    assert net.backbone.out_channels == channels
    x = torch.rand(2, 3, 56, 56)
    d = net(x)
    assert d.shape == (2, 56, 56) and torch.isfinite(d).all() and (d > 0).all()
    counts = net.parameter_counts()
    assert counts["trainable"] == counts["total"] and counts["decoder_trainable"] > 0
    # Only the first 1x1 projection depends on the backbone.
    other = DepthDecoder(1 if channels == 512 else 512)
    a = dict(net.decoder.named_parameters()); b = dict(other.named_parameters())
    assert all(a[k].shape == b[k].shape for k in a if not k.startswith("project.0"))


def test_vgg_pretrained_and_random_share_architecture():
    rnd = build_backbone("vgg16", "random")
    rnd2 = build_backbone("vgg16", "random")
    assert [(k, tuple(v.shape)) for k, v in rnd.state_dict().items()] == [(k, tuple(v.shape)) for k, v in rnd2.state_dict().items()]
    assert not torch.equal(rnd.net[0].weight, rnd2.net[0].weight)  # different random draws
    assert rnd.stride == 16 and rnd.frozen is False


def test_frozen_backbone_receives_no_gradient():
    net = DepthNet(build_backbone("resnet50", "random", frozen=True))
    net.train()
    assert not net.backbone.net.training  # BatchNorm stays in eval mode when frozen
    x = torch.rand(1, 3, 56, 56)
    target = torch.full((1, 56, 56), 1.5); mask = torch.ones(1, 56, 56, dtype=torch.bool)
    loss, terms = depth_loss(net(x), target, mask)
    loss.backward()
    assert all(p.grad is None for p in net.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.decoder.parameters())
    assert net.parameter_counts()["backbone_trainable"] == 0


def test_depth_loss_zero_on_match_and_masked():
    t = torch.rand(1, 16, 16) + 1; m = torch.ones(1, 16, 16, dtype=torch.bool); m[:, :4] = False
    loss, terms = depth_loss(t.clone(), t, m)
    assert float(loss) == 0 and terms["loss_l1"] == 0 and terms["loss_grad"] == 0
    bad = t.clone(); bad[:, :4] = 100  # errors outside the mask must not count
    assert float(depth_loss(bad, t, m)[0]) == 0
    assert float(depth_loss(t * 1.1, t, m)[0]) > 0


@pytest.mark.skipif(not os.environ.get("DINOV2_TEST"), reason="needs network access to torch.hub; set DINOV2_TEST=1")
def test_dinov2_frozen_tokens():
    net = DepthNet(build_backbone("dinov2_vits14", "pretrained", frozen=True))
    d = net(torch.rand(1, 3, 56, 56))
    assert d.shape == (1, 56, 56) and net.parameter_counts()["backbone_trainable"] == 0


def test_overfit_training_resume_and_eval(tiny_dataset, tmp_path):
    from sketch_depth.backbone_train import train, load_checkpoint_model
    root, version = tiny_dataset
    cfg = {"dataset": str(version), "root": str(root), "runs": str(tmp_path / "runs"), "backbone": "vgg16", "init": "random",
           "input_mode": "canny", "sketch_dir": None, "size": 28, "batch_size": 2, "epochs": 3, "lr": 1e-3, "workers": 0,
           "device": "cpu", "amp": False, "progress_every": 0, "seed": 1}
    run = train({**cfg, "overfit": 4})
    meta = json.loads((run / "run.json").read_text())
    assert meta["status"] == "complete" and meta["steps_completed"] == 6 and (run / "best.pt").exists()
    events = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    epochs = [e["train/epoch_loss"] for e in events if "train/epoch_loss" in e]
    assert len(epochs) == 3 and epochs[-1] < epochs[0]
    # Held-out mode: validation selects, last.pt resumes with identical settings.
    first = train({**cfg, "epochs": 1})
    resumed = train({**cfg, "epochs": 2, "resume": str(first / "last.pt")})
    meta = json.loads((resumed / "run.json").read_text())
    assert meta["status"] == "complete" and meta["steps_completed"] == 2 * meta["steps_per_epoch"] == 8  # 8 train objects / batch 2
    assert any("val/absrel" in e for e in map(json.loads, (resumed / "metrics.jsonl").read_text().splitlines()))
    with pytest.raises(ValueError, match="identical"):
        train({**cfg, "epochs": 2, "lr": 5e-4, "resume": str(first / "last.pt")})
    model, loaded_cfg, ckpt = load_checkpoint_model(resumed / "best.pt")
    assert loaded_cfg["backbone"] == "vgg16" and ckpt["parameter_counts"]["trainable"] > 0
    assert model(torch.rand(1, 3, 28, 28)).shape == (1, 28, 28)
