# AI-generated implementation.
import json
import math
import random
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import SketchDataset
from .evaluate import predict, score_sample
from .manifests import digest, utc_id
from .model import VGGT_COMMIT, checkpoint, device_for, geometry_loss, load_model, select_parameters, train_forward


def single_sample(items):
    # Batch size one permits mixing one/two-view sequences without padding tokens.
    sample = items[0]
    return {k: v.unsqueeze(0) if torch.is_tensor(v) else v for k, v in sample.items()}


def save_checkpoint(path, state):
    path = Path(path)
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(path)


def validate(model, root, version, device, size, mode):
    scores = []
    for views in (1, 2):
        ds = SketchDataset(root, version, "validation", size=size, views=views, verify=False)
        if not len(ds):
            raise ValueError("No validation objects; only overfit-purpose datasets may omit validation")
        for sample in ds:
            if mode == 'camera':
                batch = single_sample([sample])
                batch = {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}
                model.eval()
                with torch.inference_mode():
                    pred = train_forward(model,batch['images'],mode)
                    loss,_ = geometry_loss(pred,batch,mode)
                scores.append(float(loss))
                continue
            pred = predict(model, sample, device)
            score = 0.
            if mode in ("depth", "joint"):
                score += score_sample(pred, sample, "median", "depth")["absrel"]
            if mode in ("point", "joint"):
                score += score_sample(pred, sample, "median", "point")["point_l2_render_units"] / sample["normalization_scale"]
            scores.append(score)
    return float(np.mean(scores))


def train(config):
    cfg = {"root": "data", "runs": "runs", "mode": "depth", "size": 518, "views": "mixed",
           "epochs": 20, "lr": 1e-5, "weight_decay": .01, "grad_accum": 1, "workers": 0,
           "seed": 42, "device": "auto", "init": "pretrained", "resume": None, "trainable": None,
           "depth_weight": 1., "point_weight": 1., "wandb_mode": "disabled", "wandb_project": "vggt-sketch-depth",
           "wandb_entity": None, "progress_every": 0, "checkpoint_every": 0, "consistency_weight": 0., **config}
    if cfg["epochs"] < 1 or cfg["grad_accum"] < 1:
        raise ValueError("epochs and grad_accum must be positive")
    if cfg.get('cpu_threads'):
        torch.set_num_threads(cfg['cpu_threads'])
        import cv2
        cv2.setNumThreads(cfg['cpu_threads'])
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = device_for(cfg["device"])
    ds = SketchDataset(cfg["root"], cfg["dataset"], "train", size=cfg["size"], views=cfg["views"], training=True)
    if not len(ds):
        raise ValueError("No training objects")
    overfit = ds.info["purpose"] == "overfit"
    val_ds = SketchDataset(cfg["root"], cfg["dataset"], "validation", size=cfg["size"], views=2)
    if not overfit and not len(val_ds):
        raise ValueError("Held-out experiments need validation objects")
    old = checkpoint(cfg["resume"]) if cfg["resume"] else None
    model = load_model(cfg["resume"] or cfg["init"], device)
    names = select_parameters(model, cfg["mode"], cfg["trainable"])
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    signature = {"mode": cfg["mode"], "trainable_names": names, "dataset_hash": ds.info["version_hash"],
                 "asset_hash": ds.asset_hash, "validation_asset_hash": val_ds.asset_hash,
                 **{k: cfg[k] for k in ("size", "views", "lr", "weight_decay", "grad_accum", "depth_weight", "point_weight", "seed")}}
    if cfg['consistency_weight']:signature['consistency_weight']=cfg['consistency_weight']
    start_epoch, step, best = 0, 0, float("inf")
    if old:
        if old["signature"] != signature:
            raise ValueError("Resume requires identical data, parameters and training settings. Use init for a new stage.")
        optimizer.load_state_dict(old["optimizer"])
        start_epoch, step, best = old.get("next_epoch", old["epoch"] + 1), old["step"], old["best"]
        torch.set_rng_state(old["rng"])
        if device.type == "cuda" and "cuda_rng" in old:
            torch.cuda.set_rng_state_all(old["cuda_rng"])
        if device.type == "mps" and "mps_rng" in old:
            torch.mps.set_rng_state(old["mps_rng"])
    if start_epoch >= cfg["epochs"]:
        raise ValueError("Resume epochs must exceed the already completed epoch count")
    run_id = f"{utc_id()}_{cfg['mode']}_{digest(json.dumps(names).encode())[:8]}"
    run = Path(cfg["runs"]) / run_id
    run.mkdir(parents=True)
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except subprocess.CalledProcessError:
        git_commit, git_dirty = None, True
    metadata = {"run_id": run_id, "config": cfg, "signature": signature, "dataset": ds.info,
                "upstream_commit": VGGT_COMMIT, "git_commit": git_commit, "git_dirty": git_dirty,
                "parent_checkpoint": cfg["resume"] or (cfg["init"] if cfg["init"] != "pretrained" else None),
                "trainable_parameters": sum(p.numel() for p in parameters), "status": "running",
                "selection_metric": "training loss (overfit only)" if overfit else "equal-object mean camera loss across 1/2 views" if cfg['mode']=='camera' else "equal-object mean across 1/2 views: depth AbsRel and/or normalized point L2"}
    metadata["source_sha256"] = {p.name: digest(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")}
    metadata["runtime"] = {"torch": str(torch.__version__), "numpy": np.__version__, "device": str(device)}
    (run / "run.json").write_text(json.dumps(metadata, indent=2))
    print(f"Run: {run}\nTrainable parameters: {metadata['trainable_parameters']:,}", flush=True)
    tracking = None
    started=time.perf_counter()
    session_start_step=step
    def state_at(epoch, next_epoch, next_batch=0, epoch_losses=None):
        state={"model":model.state_dict(),"optimizer":optimizer.state_dict(),"epoch":epoch,"step":step,
               "best":best,"signature":signature,"run_id":run_id,"rng":torch.get_rng_state(),
               "next_epoch":next_epoch,"next_batch":next_batch,"epoch_losses":epoch_losses or []}
        if device.type=="cuda":state["cuda_rng"]=torch.cuda.get_rng_state_all()
        if device.type=="mps":state["mps_rng"]=torch.mps.get_rng_state()
        return state
    try:
        if cfg["wandb_mode"] != "disabled":
            import wandb
            tracking = wandb.init(project=cfg["wandb_project"], entity=cfg["wandb_entity"], name=run_id, id=run_id,
                                  config=metadata, mode=cfg["wandb_mode"], dir=str(run))
        for epoch in range(start_epoch, cfg["epochs"]):
            ds.epoch = epoch
            loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=cfg["workers"], collate_fn=single_sample,
                                generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
            model.train()
            if not any(p.requires_grad for p in model.aggregator.parameters()):
                model.aggregator.eval()
            optimizer.zero_grad(set_to_none=True)
            skip=int(old.get('next_batch',0)) if old and epoch==start_epoch else 0
            losses = list(old.get('epoch_losses',[])) if skip else []
            for i, batch in enumerate(loader):
                if i<skip:continue
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                if batch["point_masks"].sum() < 100:
                    raise ValueError("Batch too sparse for VGGT loss; increase resolution or exclude object")
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
                    pred = train_forward(model, batch["images"], cfg["mode"])
                    loss, terms = geometry_loss(pred, batch, cfg["mode"], cfg["depth_weight"], cfg["point_weight"], cfg['consistency_weight'])
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                # Correct normalization for the final, possibly shorter accumulation group.
                group_size = min(cfg["grad_accum"], len(loader) - (i // cfg["grad_accum"]) * cfg["grad_accum"])
                (loss / group_size).backward()
                if (i + 1) % cfg["grad_accum"] == 0 or i + 1 == len(loader):
                    norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                step += 1
                losses.append(float(loss.detach()))
                event = {"step": step, "epoch": epoch, "train/loss": losses[-1], "lr": cfg["lr"], **terms}
                if (i + 1) % cfg["grad_accum"] == 0 or i + 1 == len(loader):
                    event["train/grad_norm"] = float(norm)
                with (run / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(event) + "\n")
                if tracking:
                    tracking.log(event, step=step)
                elapsed=time.perf_counter()-started
                progress={"status":"training","epoch":epoch+1,"epochs":cfg['epochs'],"step":step,
                          "total_steps":cfg['epochs']*len(ds),"batch_in_epoch":i+1,"objects_per_epoch":len(ds),
                          "session_seconds":elapsed,"seconds_per_step":elapsed/max(step-session_start_step,1),
                          "last_loss":losses[-1]}
                temp=run/'progress.partial';temp.write_text(json.dumps(progress));temp.replace(run/'progress.json')
                if cfg['progress_every'] and step%cfg['progress_every']==0:
                    print(f"Step {step}/{cfg['epochs']*len(ds)} | epoch {epoch+1}/{cfg['epochs']} | loss {losses[-1]:.5f} | {progress['seconds_per_step']:.2f}s/step",flush=True)
                # Save only at an optimizer boundary; no partially accumulated gradients are lost.
                if cfg['checkpoint_every'] and step%cfg['checkpoint_every']==0 and ((i+1)%cfg['grad_accum']==0 or i+1==len(loader)):
                    save_checkpoint(run/'latest.pt',state_at(epoch-1,epoch,i+1,losses))
            value = float(np.mean(losses)) if overfit else validate(model, cfg["root"], cfg["dataset"], device, cfg["size"], cfg["mode"])
            if not math.isfinite(value):
                raise ValueError("Invalid checkpoint selection score")
            improved = value < best
            best = min(value, best)
            epoch_event = {"epoch": epoch, "step": step, "selection_score": value, "best": best}
            with (run / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(epoch_event) + "\n")
            if tracking:
                tracking.log(epoch_event, step=step)
            state = state_at(epoch,epoch+1)
            save_checkpoint(run / "last.pt", state)
            if cfg['checkpoint_every']:save_checkpoint(run/'latest.pt',state)
            if improved:
                save_checkpoint(run / "best.pt", state)
            print(f"Epoch {epoch+1}: loss={np.mean(losses):.5f}, selection={value:.5f}", flush=True)
        metadata["status"] = "complete"
        (run/'progress.json').write_text(json.dumps({"status":"complete","epoch":cfg['epochs'],"epochs":cfg['epochs'],"step":step,"total_steps":cfg['epochs']*len(ds),"session_seconds":time.perf_counter()-started}))
    except BaseException as e:
        metadata["status"], metadata["error"] = "failed", str(e)
        raise
    finally:
        (run / "run.json").write_text(json.dumps(metadata, indent=2))
        if tracking:
            tracking.finish()
    return run
