"""Shared supervised depth training for conventional backbones (no VGGT involvement).

Run-directory layout mirrors sketch_depth.train: run.json, metrics.jsonl, best.pt (lowest
validation AbsRel on the 20 validation objects), last.pt (resumable). Targets are the
dataset's scene-normalized depths and foreground masks, exactly as in the VGGT runs.
"""
import json
import math
import random
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .backbones import build_backbone
from .data import SketchDataset
from .depth_decoder import DepthNet, depth_loss
from .manifests import digest, utc_id
from .model import device_for
from .shape_metrics import prepare_reference, measure_shape

DEFAULTS = {"root": "data", "runs": "runs/backbones", "backbone": "vgg16", "init": "pretrained", "freeze_backbone": False,
            "input_mode": "prerendered", "sketch_dir": "data/sketches/informative-drawings-v1", "size": 518,
            "batch_size": 8, "epochs": 10, "lr": 1e-4, "weight_decay": 0.01, "gradient_weight": 0.5, "grad_clip": 1.0,
            "workers": 8, "seed": 20261207, "device": "auto", "amp": True, "overfit": None, "max_steps": None,
            "resume": None, "name": None, "progress_every": 25}


def collate(items):
    # Single-view samples: drop the view axis so batches are (B,3,H,W) / (B,H,W).
    return {"images": torch.stack([s["images"][0] for s in items]),
            "depths": torch.stack([s["depths"][0] for s in items]),
            "point_masks": torch.stack([s["point_masks"][0] for s in items]),
            "object_id": [s["object_id"] for s in items], "view_ids": [s["view_ids"][0] for s in items]}


def build_model(cfg):
    backbone = build_backbone(cfg["backbone"], cfg["init"], cfg["freeze_backbone"])
    return DepthNet(backbone)


def autocast(device, enabled):
    use = enabled and device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use)


@torch.inference_mode()
def predict(model, images, device, amp=True):
    model.eval()
    with autocast(device, amp):
        return model(images.to(device)).float().cpu()


@torch.inference_mode()
def validate(model, dataset, device, amp=True):
    """Equal-object mean of reference-median-aligned AbsRel (selection) and ordering accuracy (logged)."""
    absrel, ordering = [], []
    for sample in dataset:
        depth = predict(model, sample["images"][:1], device, amp)[0].numpy()
        ref = prepare_reference(sample["reference_depth"][0].numpy(), sample["point_masks"][0].numpy(),
                                sample["intrinsics"][0].numpy(), sample["object_id"])
        m = measure_shape(depth, ref)
        absrel.append(m["absrel"])
        ordering.append(m["ordering_accuracy"])
    return {"val/absrel": float(np.mean(absrel)), "val/ordering_accuracy": float(np.mean(ordering)), "val/objects": len(absrel)}


def save_checkpoint(path, state):
    path = Path(path)
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(path)


def train(config):
    cfg = {**DEFAULTS, **config}
    if "dataset" not in cfg:
        raise ValueError("config needs 'dataset'")
    torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = device_for(cfg["device"])
    data_kwargs = dict(size=cfg["size"], views=1, input_mode=cfg["input_mode"], sketch_dir=cfg["sketch_dir"])
    if cfg["overfit"]:
        # Smoke-test mode: a few fixed training views, selection by training loss, no validation.
        full = SketchDataset(cfg["root"], cfg["dataset"], "train", training=False, **data_kwargs)
        ds = Subset(full, list(range(min(cfg["overfit"], len(full)))))
        ds.asset_hash, ds.info = full.asset_hash, full.info
        val_ds = None
    else:
        ds = SketchDataset(cfg["root"], cfg["dataset"], "train", training=True, **data_kwargs)
        val_ds = SketchDataset(cfg["root"], cfg["dataset"], "validation", training=False, **data_kwargs)
        if not len(val_ds):
            raise ValueError("Held-out experiments need validation objects")
    if not len(ds):
        raise ValueError("No training objects")
    model = build_model(cfg).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = math.ceil(len(ds) / cfg["batch_size"])
    total_steps = cfg["max_steps"] or cfg["epochs"] * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    signature = {k: cfg[k] for k in ("backbone", "init", "freeze_backbone", "input_mode", "sketch_dir", "size", "batch_size",
                                     "lr", "weight_decay", "gradient_weight", "seed", "overfit")}  # epochs may grow on resume, as in train.py
    signature.update(dataset_hash=ds.info["version_hash"], asset_hash=ds.asset_hash)
    start_epoch, step, best = 0, 0, float("inf")
    old = torch.load(cfg["resume"], map_location="cpu", weights_only=False) if cfg["resume"] else None
    if old:
        if old["signature"] != signature:
            raise ValueError("Resume requires identical data and training settings")
        model.load_state_dict(old["model"]); optimizer.load_state_dict(old["optimizer"]); scheduler.load_state_dict(old["scheduler"])
        start_epoch, step, best = old["epoch"] + 1, old["step"], old["best"]
        if start_epoch >= cfg["epochs"]:
            raise ValueError("Resume epochs must exceed the already completed epoch count")
        torch.set_rng_state(old["rng"])
    label = cfg["name"] or f"{cfg['backbone']}_{cfg['init']}" + ("_frozen" if cfg["freeze_backbone"] else "")
    run = Path(cfg["runs"]) / f"{utc_id()}_{label}"
    run.mkdir(parents=True)
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except Exception:
        git_commit, git_dirty = None, True
    counts = model.parameter_counts()
    meta = {"run_id": run.name, "label": label, "config": cfg, "signature": signature, "dataset": ds.info,
            "backbone_provenance": model.backbone.provenance, "parameter_counts": counts,
            "git_commit": git_commit, "git_dirty": git_dirty, "parent_checkpoint": cfg["resume"],
            "selection_metric": "training loss (overfit smoke test)" if cfg["overfit"] else "equal-object mean reference-median AbsRel on validation objects, 1 view",
            "runtime": {"torch": torch.__version__, "device": str(device)}, "status": "running",
            "steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "training_images_per_epoch": len(ds)}
    (run / "run.json").write_text(json.dumps(meta, indent=2))
    print(f"Run: {run}\nTrainable parameters: {counts['trainable']:,} (backbone {counts['backbone_trainable']:,}, decoder {counts['decoder_trainable']:,})", flush=True)
    started = time.perf_counter()

    def state(epoch):
        return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "epoch": epoch, "step": step, "best": best, "signature": signature, "config": cfg, "rng": torch.get_rng_state(),
                "parameter_counts": counts, "label": label, "run_id": run.name}

    def log(event):
        with (run / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(event) + "\n")

    if old and (Path(cfg["resume"]).parent / "best.pt").exists():
        shutil.copy(Path(cfg["resume"]).parent / "best.pt", run / "best.pt")  # carry the parent's best forward
    try:
        done = False
        for epoch in range(start_epoch, cfg["epochs"]):
            if hasattr(ds, "epoch"):
                ds.epoch = epoch
            loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["workers"], collate_fn=collate,
                                drop_last=False, generator=torch.Generator().manual_seed(cfg["seed"] + epoch), persistent_workers=False)
            model.train()
            losses = []
            for batch in loader:
                images, depths, masks = (batch[k].to(device, non_blocking=True) for k in ("images", "depths", "point_masks"))
                if masks.sum() < 100:
                    raise ValueError("Batch too sparse")
                with autocast(device, cfg["amp"]):
                    pred = model(images)
                loss, terms = depth_loss(pred.float(), depths, masks, cfg["gradient_weight"])
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"], error_if_nonfinite=True)
                optimizer.step(); scheduler.step(); step += 1
                losses.append(float(loss.detach()))
                log({"step": step, "epoch": epoch, "train/loss": losses[-1], "train/grad_norm": float(norm),
                     "lr": scheduler.get_last_lr()[0], "seconds": time.perf_counter() - started, **terms})
                if cfg["progress_every"] and step % cfg["progress_every"] == 0:
                    print(f"step {step}/{total_steps} epoch {epoch+1} loss {losses[-1]:.4f} {(time.perf_counter()-started)/max(step,1):.2f}s/step", flush=True)
                if cfg["max_steps"] and step >= cfg["max_steps"]:
                    done = True
                    break
            if val_ds is not None:
                score = validate(model, val_ds, device, cfg["amp"])
                value = score["val/absrel"]
            else:
                score, value = {}, float(np.mean(losses))
            improved = value < best
            best = min(best, value)
            log({"epoch": epoch, "step": step, "train/epoch_loss": float(np.mean(losses)), "selection_score": value, "best": best,
                 "seconds": time.perf_counter() - started, **score})
            print(f"Epoch {epoch+1}: loss={np.mean(losses):.4f} selection={value:.4f} best={best:.4f}", flush=True)
            s = state(epoch)
            save_checkpoint(run / "last.pt", s)
            if improved:
                save_checkpoint(run / "best.pt", s)
            if done:
                break
        meta["status"] = "complete"
    except BaseException as e:
        meta["status"], meta["error"] = "failed", f"{type(e).__name__}: {e}"
        raise
    finally:
        meta["wall_clock_seconds"] = time.perf_counter() - started
        meta["steps_completed"] = step
        meta["best_selection_score"] = best if math.isfinite(best) else None
        (run / "run.json").write_text(json.dumps(meta, indent=2))
    return run


def load_checkpoint_model(path, device="cpu"):
    """Rebuild a DepthNet from a checkpoint without downloading pretrained weights."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = {**DEFAULTS, **ckpt["config"]}
    model = DepthNet(build_backbone(cfg["backbone"], "random", cfg["freeze_backbone"]))
    model.load_state_dict(ckpt["model"], strict=True)
    model.backbone.init = cfg["init"]
    return model.to(device).eval(), cfg, ckpt
