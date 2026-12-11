"""Save the step-0 (untrained) model of a backbone config so it can be scored with eval_backbone.py.

'Before post-training' = the backbone at its configured initialisation (ImageNet / DINOv2 weights,
or random) plus the randomly initialised depth decoder, seeded exactly as the training run.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from sketch_depth.backbone_train import DEFAULTS, build_model

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True, help="directory; writes <out>/init.pt and run.json")
args = ap.parse_args()
cfg = {**DEFAULTS, **json.loads(Path(args.config).read_text())}
torch.manual_seed(cfg["seed"])
model = build_model(cfg)
label = cfg["name"] or f"{cfg['backbone']}_{cfg['init']}" + ("_frozen" if cfg["freeze_backbone"] else "")
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
counts = model.parameter_counts()
state = {"model": model.state_dict(), "config": cfg, "label": label, "parameter_counts": counts, "epoch": -1, "step": 0,
         "provenance": getattr(model.backbone, "provenance", None), "note": "untrained: step 0 of the training run"}
torch.save(state, out / "init.pt")
(out / "run.json").write_text(json.dumps({"label": label, "config": cfg, "parameter_counts": counts, "status": "untrained",
                                          "steps_completed": 0}, indent=2))
print(out / "init.pt", counts)
