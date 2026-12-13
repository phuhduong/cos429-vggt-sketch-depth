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

from .data import MixedDataset, SketchDataset, open_dataset
from .evaluate import predict, score_sample
from .manifests import digest, utc_id
from .schedules import learning_rate
from .model import (TRAINED_ONLY, VGGT_COMMIT, attach_mask_head, base_record, checkpoint, device_for, geometry_loss, load_model,
                    select_parameters, train_forward, trained_state)


def single_sample(items):
    # Batch size one permits mixing one/two-view sequences without padding tokens.
    sample = items[0]
    return {k: v.unsqueeze(0) if torch.is_tensor(v) else v for k, v in sample.items()}


def save_checkpoint(path, state):
    path = Path(path)
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(path)


def save_snapshot(run, state, keep=None):
    """Weights-only copy of the model at this update (no optimizer/RNG): loadable by evaluation and as init."""
    folder = Path(run) / 'snapshots'
    folder.mkdir(exist_ok=True)
    keys = ('model', 'weights_format', 'base', 'epoch', 'step', 'signature', 'run_id')
    save_checkpoint(folder / f"step{state['step']:06d}.pt", {**{k: state[k] for k in keys if k in state}, 'snapshot': True})
    if keep:
        for old in sorted(folder.glob('step*.pt'))[:-keep]:
            old.unlink()


def score_normals(pred, sample):
    """Mean (1 - cos) between normals of predicted depth and the label normal map, inside the mask."""
    from .model import _normals_from_depth
    d = torch.from_numpy(pred['depth'][..., 0])
    k = sample['intrinsics'].to(d.dtype)
    n = torch.nn.functional.normalize(sample['normals'].to(d.dtype), dim=-1)[..., :-1, :-1, :]
    m = sample['point_masks']
    valid = m[..., :-1, :-1] & m[..., :-1, 1:] & m[..., 1:, :-1]
    return float((1 - (_normals_from_depth(d, k) * n).sum(-1))[valid].mean())


def validate(model, root, version, device, size, mode):
    scores = []
    for views in (1, 2):
        ds = open_dataset(root, version, "validation", size=size, views=views, verify=False)
        if views == 2 and getattr(ds, 'single_view_only', False):
            continue  # single-view sources are validated on one view only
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
            if sample.get('label_kind') == 'normals':
                score += score_normals(pred, sample)
                scores.append(score)
                continue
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
           "wandb_entity": None, "progress_every": 0, "checkpoint_every": 0, "consistency_weight": 0., "confidence_loss": True, "lr_schedule": "constant",
           "warmup_fraction": .05, "lr_floor": 1e-8, "save_weights": "trainable", "save_best": True,
           "max_updates": None, "grad_weight": 1., "normal_weight": 0., "canny_fraction": 0.,
           "background_weight": 0., "mask_weight": 0., "label_normal_weight": 1., "sources": None,
           "source_weighting": "objects", "validation_dataset": None,
           # Shape/ordering losses and multi-task camera supervision (all off by default).
           "normal_steps": [1], "normal_max_jump": None, "virtual_normal_weight": 0., "rank_weight": 0.,
           "camera_weight": 0., "line_weight": 0., "line_recall_weight": 0.,
           # Weights-only snapshots every N updates (run/snapshots/stepNNNNNN.pt), for off-site copies;
           # snapshot_keep caps how many stay on the training disk (oldest removed). Not part of the signature.
           "snapshot_every": 0, "snapshot_keep": None,
           # Training-time augmentations (sketch_depth/augment.py); None = off.
           "augment": None,
           # With sources: which sources get the augmentations (None = all), e.g. to leave real drawings untouched.
           "augment_sources": None, **config}
    if cfg["epochs"] < 1 or cfg["grad_accum"] < 1:
        raise ValueError("epochs and grad_accum must be positive")
    if cfg['lr_schedule'] not in ('constant','warmup_cosine'):
        raise ValueError('Unknown learning-rate schedule')
    if cfg['save_weights'] not in ('trainable', 'full'):
        raise ValueError("save_weights must be 'trainable' (head-only checkpoints) or 'full'")
    if not isinstance(cfg['confidence_loss'], bool):
        raise ValueError('confidence_loss must be a boolean')
    if cfg.get('cpu_threads'):
        torch.set_num_threads(cfg['cpu_threads'])
        import cv2
        cv2.setNumThreads(cfg['cpu_threads'])
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = device_for(cfg["device"])
    if cfg["sources"]:
        # Multi-source training; validation uses one named dataset (default: the first source).
        ds = MixedDataset(cfg["root"], cfg["sources"], "train", weighting=cfg["source_weighting"], seed=cfg["seed"],
                          size=cfg["size"], views=cfg["views"], training=True, canny_fraction=cfg["canny_fraction"], augment=cfg["augment"],
                          augment_sources=cfg["augment_sources"])
        cfg["dataset"] = cfg["validation_dataset"] or cfg["sources"][0]
    else:
        ds = open_dataset(cfg["root"], cfg["dataset"], "train", size=cfg["size"], views=cfg["views"], training=True,
                          canny_fraction=cfg["canny_fraction"], augment=cfg["augment"])
    if not len(ds):
        raise ValueError("No training objects")
    overfit = ds.info["purpose"] == "overfit"
    val_ds = open_dataset(cfg["root"], cfg["dataset"], "validation", size=cfg["size"],
                          views=1 if getattr(ds, 'single_view_only', False) else 2)
    if not overfit and not len(val_ds):
        raise ValueError("Held-out experiments need validation objects")
    old = checkpoint(cfg["resume"]) if cfg["resume"] else None
    model = load_model(cfg["resume"] or cfg["init"], device)
    if cfg["mask_weight"]:
        attach_mask_head(model)
    elif hasattr(model, "mask_head"):
        raise ValueError("Model has a mask head; set mask_weight to keep training it")
    if cfg["camera_weight"] and cfg["mode"] == "camera":
        raise ValueError("camera_weight is the multi-task camera loss; camera mode already trains the camera")
    names = select_parameters(model, cfg["mode"], cfg["trainable"], camera=bool(cfg["camera_weight"]))
    # Frozen tensors always equal the run's init weights (resume keeps the original init),
    # so head-only checkpoints point at, and verify, that base instead of copying it.
    base = base_record(cfg["init"]) if cfg["save_weights"] == "trainable" else None
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    signature = {"mode": cfg["mode"], "trainable_names": names, "dataset_hash": ds.info["version_hash"],
                 "asset_hash": ds.asset_hash, "validation_asset_hash": val_ds.asset_hash,
                 **{k: cfg[k] for k in ("size", "views", "lr", "weight_decay", "grad_accum", "depth_weight", "point_weight", "seed")}}
    if cfg['consistency_weight']:signature['consistency_weight']=cfg['consistency_weight']
    if not cfg['confidence_loss']:signature['confidence_loss']=False
    for key, default in (('grad_weight', 1.), ('normal_weight', 0.), ('canny_fraction', 0.), ('max_updates', None),
                         ('background_weight', 0.), ('mask_weight', 0.), ('label_normal_weight', 1.), ('sources', None),
                         ('source_weighting', 'objects'), ('normal_steps', [1]), ('normal_max_jump', None),
                         ('virtual_normal_weight', 0.), ('rank_weight', 0.), ('camera_weight', 0.), ('line_weight', 0.), ('line_recall_weight', 0.), ('augment', None),
                         ('augment_sources', None)):
        if cfg[key] != default: signature[key] = cfg[key]
    updates_per_epoch = math.ceil(len(ds)/cfg['grad_accum'])
    total_updates = cfg['epochs']*updates_per_epoch
    if cfg['max_updates']:
        # Fixed optimizer-update budget, independent of dataset size; may end mid-epoch.
        if cfg['grad_accum'] != 1 or cfg['max_updates'] > total_updates:
            raise ValueError('max_updates needs grad_accum 1 and enough epochs to reach it')
        total_updates = cfg['max_updates']
    if cfg['lr_schedule'] != 'constant':
        signature['schedule'] = {k:cfg[k] for k in ('lr_schedule','warmup_fraction','lr_floor')}
        signature['schedule']['total_updates'] = total_updates
        learning_rate(cfg['lr'],0,total_updates,cfg['lr_schedule'],cfg['warmup_fraction'],cfg['lr_floor'])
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
    if cfg['max_updates'] and step >= cfg['max_updates']:
        raise ValueError("Resume checkpoint already reached max_updates")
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
                "checkpoint_weights": "trainable tensors only; frozen tensors come from base" if base else "full model", "base_weights": base,
                "trainable_parameters": sum(p.numel() for p in parameters), "status": "running",
                "selection_metric": "training loss (overfit only)" if overfit else "equal-object mean camera loss across 1/2 views" if cfg['mode']=='camera' else "equal-object mean across 1/2 views: depth AbsRel and/or normalized point L2"}
    metadata["source_sha256"] = {p.name: digest(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")}
    metadata["runtime"] = {"torch": str(torch.__version__), "numpy": np.__version__, "device": str(device),
                           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    (run / "run.json").write_text(json.dumps(metadata, indent=2))
    print(f"Run: {run}\nTrainable parameters: {metadata['trainable_parameters']:,}", flush=True)
    tracking = None
    started=time.perf_counter()
    session_start_step=step
    def state_at(epoch, next_epoch, next_batch=0, epoch_losses=None):
        weights=trained_state(model,names) if base else model.state_dict()
        state={"model":weights,"optimizer":optimizer.state_dict(),"epoch":epoch,"step":step,
               "best":best,"signature":signature,"run_id":run_id,"rng":torch.get_rng_state(),
               "next_epoch":next_epoch,"next_batch":next_batch,"epoch_losses":epoch_losses or []}
        if base:state.update(weights_format=TRAINED_ONLY,base=base)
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
                update_index = epoch*updates_per_epoch+i//cfg['grad_accum']
                current_lr = learning_rate(cfg['lr'],update_index,total_updates,cfg['lr_schedule'],cfg['warmup_fraction'],cfg['lr_floor'])
                for group in optimizer.param_groups:group['lr']=current_lr
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                if batch["point_masks"].sum() < 100:
                    raise ValueError("Batch too sparse for VGGT loss; increase resolution or exclude object")
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
                    pred = train_forward(model, batch["images"], cfg["mode"], camera=bool(cfg["camera_weight"]))
                    loss, terms = geometry_loss(pred, batch, cfg["mode"], cfg["depth_weight"], cfg["point_weight"], cfg['consistency_weight'],
                                                confidence_loss=cfg['confidence_loss'], grad_weight=cfg['grad_weight'], normal_weight=cfg['normal_weight'],
                                                background_weight=cfg['background_weight'], mask_weight=cfg['mask_weight'],
                                                label_normal_weight=cfg['label_normal_weight'], normal_steps=cfg['normal_steps'],
                                                normal_max_jump=cfg['normal_max_jump'], virtual_normal_weight=cfg['virtual_normal_weight'],
                                                rank_weight=cfg['rank_weight'], camera_weight=cfg['camera_weight'],
                                                line_weight=cfg['line_weight'], line_recall_weight=cfg['line_recall_weight'])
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
                event = {"step": step, "epoch": epoch, "train/loss": losses[-1], "lr": current_lr, **terms}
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
                if cfg['snapshot_every'] and step%cfg['snapshot_every']==0 and ((i+1)%cfg['grad_accum']==0 or i+1==len(loader)):
                    save_snapshot(run,{'model':trained_state(model,names) if base else model.state_dict(),'epoch':epoch,'step':step,
                                       'signature':signature,'run_id':run_id,**({'weights_format':TRAINED_ONLY,'base':base} if base else {})},
                                  cfg['snapshot_keep'])
                if cfg['max_updates'] and step>=cfg['max_updates']:
                    break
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
            if improved and cfg['save_best']:
                save_checkpoint(run / "best.pt", state)
            print(f"Epoch {epoch+1}: loss={np.mean(losses):.5f}, selection={value:.5f}", flush=True)
            if cfg['max_updates'] and step>=cfg['max_updates']:
                break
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
