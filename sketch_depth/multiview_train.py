"""Supervised training of MultiViewDepthNet on 1-view and 2-view sketch sequences.

Each epoch interleaves single-view batches (``batch_images`` objects x 1 view) with two-view
batches (``batch_images``/2 objects x 2 views, legal pairs from the dataset's pair checks), so
every optimizer step sees the same number of images and the model learns to work with either
input. Selection: equal-object mean reference-median AbsRel of view 0 under two-view input on
the validation objects. Run-directory layout matches sketch_depth.backbone_train.
"""
import json
import math
import random
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from .backbone_train import DEFAULTS as SINGLE_DEFAULTS, autocast, save_checkpoint
from .data import SketchDataset
from .depth_decoder import depth_loss
from .manifests import utc_id
from .model import device_for
from .multiview import build_multiview_model, predict_views
from .shape_metrics import prepare_reference, measure_shape

DEFAULTS = {**SINGLE_DEFAULTS, "runs": "runs/multiview", "batch_images": 8, "epochs": 6, "fusion_dim": 256, "fusion_heads": 4,
            "fusion_layers": 2, "train_views": [1, 2], "val_views": 2}


def collate_views(items):
    return {"images": torch.stack([s["images"] for s in items]), "depths": torch.stack([s["depths"] for s in items]),
            "point_masks": torch.stack([s["point_masks"] for s in items]), "object_id": [s["object_id"] for s in items]}


@torch.inference_mode()
def validate(model, dataset, device, amp=True):
    """Two-view input; AbsRel/ordering of view 0 (selection) and the mean over both views (logged)."""
    v0_absrel, v0_order, all_absrel, all_order = [], [], [], []
    for sample in dataset:
        pred = predict_views(model, sample["images"], device, amp, fused=True)
        for i in range(pred.shape[0]):
            ref = prepare_reference(sample["reference_depth"][i].numpy(), sample["point_masks"][i].numpy(), sample["intrinsics"][i].numpy(), sample["object_id"])
            m = measure_shape(pred[i], ref)
            all_absrel.append(m["absrel"]); all_order.append(m["ordering_accuracy"])
            if i == 0:
                v0_absrel.append(m["absrel"]); v0_order.append(m["ordering_accuracy"])
    return {"val/absrel": float(np.mean(v0_absrel)), "val/ordering_accuracy": float(np.mean(v0_order)),
            "val/absrel_all_views": float(np.mean(all_absrel)), "val/ordering_accuracy_all_views": float(np.mean(all_order)),
            "val/objects": len(v0_absrel), "val/views": int(dataset.views)}


def train(config):
    cfg = {**DEFAULTS, **config}
    if "dataset" not in cfg:
        raise ValueError("config needs 'dataset'")
    torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = device_for(cfg["device"])
    kw = dict(size=cfg["size"], input_mode=cfg["input_mode"], sketch_dir=cfg["sketch_dir"])
    train_sets = {v: SketchDataset(cfg["root"], cfg["dataset"], "train", training=True, views=v, **kw) for v in cfg["train_views"]}
    val_ds = SketchDataset(cfg["root"], cfg["dataset"], "validation", training=False, views=cfg["val_views"], **kw)
    if not len(val_ds):
        raise ValueError("Held-out experiments need validation objects")
    n_train = len(next(iter(train_sets.values())))
    if not n_train:
        raise ValueError("No training objects")
    model = build_multiview_model(cfg).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    batch_sizes = {v: max(1, cfg["batch_images"] // v) for v in train_sets}
    steps_per_epoch = sum(math.ceil(n_train / batch_sizes[v]) for v in train_sets)
    total_steps = cfg["max_steps"] or cfg["epochs"] * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    label = cfg["name"] or f"mv_{cfg['backbone']}_{cfg['init']}" + ("_frozen" if cfg["freeze_backbone"] else "")
    run = Path(cfg["runs"]) / f"{utc_id()}_{label}"
    run.mkdir(parents=True)
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except Exception:
        git_commit, git_dirty = None, True
    counts = model.parameter_counts()
    ds0 = next(iter(train_sets.values()))
    meta = {"run_id": run.name, "label": label, "config": cfg, "dataset": ds0.info, "asset_hash": ds0.asset_hash,
            "backbone_provenance": model.backbone.provenance, "parameter_counts": counts, "git_commit": git_commit, "git_dirty": git_dirty,
            "multiview": True, "fusion": "alternating frame/global self-attention over per-view backbone tokens; shared conv decoder",
            "selection_metric": f"equal-object mean reference-median AbsRel of view 0 under {cfg['val_views']}-view input, validation objects",
            "runtime": {"torch": torch.__version__, "device": str(device)}, "status": "running",
            "steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "images_per_step": cfg["batch_images"],
            "train_views": cfg["train_views"], "batch_objects_by_views": batch_sizes}
    (run / "run.json").write_text(json.dumps(meta, indent=2))
    print(f"Run: {run}\nTrainable parameters: {counts['trainable']:,} (backbone {counts['backbone_trainable']:,}, fusion {counts['fusion_trainable']:,}, decoder {counts['decoder_trainable']:,})", flush=True)
    started = time.perf_counter(); step, best = 0, float("inf")

    def log(event):
        with (run / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(event) + "\n")

    def state(epoch):
        return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "epoch": epoch,
                "step": step, "best": best, "config": cfg, "parameter_counts": counts, "label": label, "run_id": run.name, "multiview": True}

    try:
        done = False
        for epoch in range(cfg["epochs"]):
            iters = []
            for v, ds in train_sets.items():
                ds.epoch = epoch
                loader = DataLoader(ds, batch_size=batch_sizes[v], shuffle=True, num_workers=cfg["workers"], collate_fn=collate_views,
                                    generator=torch.Generator().manual_seed(cfg["seed"] + 1000 * v + epoch))
                iters.append((v, iter(loader), len(loader)))
            # Interleave: round-robin over view counts until every loader is exhausted.
            order = []
            for v, it, n in iters:
                order += [v] * n
            rng = random.Random(cfg["seed"] + epoch); rng.shuffle(order)
            its = {v: it for v, it, _ in iters}
            model.train(); losses = []
            for v in order:
                batch = next(its[v])
                images, depths, masks = (batch[k].to(device, non_blocking=True) for k in ("images", "depths", "point_masks"))
                if masks.sum() < 100:
                    raise ValueError("Batch too sparse")
                with autocast(device, cfg["amp"]):
                    pred = model(images)
                loss, terms = depth_loss(pred.float().flatten(0, 1), depths.flatten(0, 1), masks.flatten(0, 1), cfg["gradient_weight"])
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"], error_if_nonfinite=True)
                optimizer.step(); scheduler.step(); step += 1
                losses.append(float(loss.detach()))
                log({"step": step, "epoch": epoch, "views": v, "train/loss": losses[-1], "train/grad_norm": float(norm),
                     "lr": scheduler.get_last_lr()[0], "seconds": time.perf_counter() - started, **terms})
                if cfg["progress_every"] and step % cfg["progress_every"] == 0:
                    print(f"step {step}/{total_steps} epoch {epoch+1} views {v} loss {losses[-1]:.4f} {(time.perf_counter()-started)/max(step,1):.2f}s/step", flush=True)
                if cfg["max_steps"] and step >= cfg["max_steps"]:
                    done = True
                    break
            its.clear(); iters.clear()  # release spawned loader workers before validation / exit
            score = validate(model, val_ds, device, cfg["amp"]); value = score["val/absrel"]
            improved = value < best; best = min(best, value)
            log({"epoch": epoch, "step": step, "train/epoch_loss": float(np.mean(losses)), "selection_score": value, "best": best,
                 "seconds": time.perf_counter() - started, **score})
            print(f"Epoch {epoch+1}: loss={np.mean(losses):.4f} selection={value:.4f} best={best:.4f} (2-view ordering v0 {100*score['val/ordering_accuracy']:.1f}%)", flush=True)
            s = state(epoch); save_checkpoint(run / "last.pt", s)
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
