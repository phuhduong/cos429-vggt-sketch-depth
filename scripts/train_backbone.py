"""Train one conventional-backbone depth model from a JSON config."""
import argparse
import json
from pathlib import Path
from sketch_depth.backbone_train import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--overfit", type=int, help="Smoke test: fixed first N training views, no validation")
    ap.add_argument("--steps", type=int, help="Stop after this many optimizer steps")
    ap.add_argument("--resume", help="last.pt of a run with identical settings")
    ap.add_argument("--runs", help="Override output root (keep separate from real experiments for smoke tests)")
    ap.add_argument("--input-mode", choices=["canny", "rgb", "prerendered"], help="Override input domain (label it in the report!)")
    ap.add_argument("--device")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    for k in ("overfit", "resume", "runs", "device", "workers"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if args.steps:
        cfg["max_steps"] = args.steps
    if args.input_mode:
        cfg["input_mode"] = args.input_mode
    print(train(cfg))


if __name__ == "__main__":
    main()
