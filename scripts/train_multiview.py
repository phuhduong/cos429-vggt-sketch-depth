"""Train a multi-view (fused) backbone depth model. See docs/multiview-baselines.md."""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sketch_depth.multiview_train import train

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, help="Stop after this many optimizer steps (smoke test)")
    ap.add_argument("--runs"); ap.add_argument("--device"); ap.add_argument("--workers", type=int); ap.add_argument("--epochs", type=int)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    for k, v in (("max_steps", a.steps), ("runs", a.runs), ("device", a.device), ("workers", a.workers), ("epochs", a.epochs)):
        if v is not None:
            cfg[k] = v
    print(train(cfg), flush=True)
    os._exit(0)  # do not wait on lingering spawned loader workers at interpreter shutdown


if __name__ == "__main__":  # required: macOS DataLoader workers spawn by re-importing this file
    main()
