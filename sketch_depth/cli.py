# AI-generated implementation.
import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="VGGT sketch geometry experiments")
    sub = parser.add_subparsers(dest="cmd", required=True)
    pilot = sub.add_parser("pilot", help="Select real public object IDs; does not download pixels")
    pilot.add_argument("--root", default="data")
    pilot.add_argument("--name", default="pilot20-overfit-v1")
    pilot.add_argument("--count", type=int, default=20)
    pilot.add_argument("--seed", type=int, default=42)
    pilot.add_argument("--split", action="store_true", help="70/10/20 pilot instead of all-train overfit")
    prep = sub.add_parser("prepare", help="Fetch selected views and verify geometry")
    prep.add_argument("dataset")
    prep.add_argument("--root", default="data")
    prep.add_argument("--fetch", action="store_true")
    tr = sub.add_parser("train")
    tr.add_argument("config")
    ev = sub.add_parser("eval")
    ev.add_argument("dataset")
    ev.add_argument("--weights", default="pretrained")
    ev.add_argument("--root", default="data")
    ev.add_argument("--out", required=True)
    ev.add_argument("--split", default="test", choices=["validation", "test", "train"])
    ev.add_argument("--size", type=int, default=518)
    ev.add_argument("--device", default="auto")
    ev.add_argument("--k", type=int, default=10)
    ev.add_argument("--oracle-intrinsics", action="store_true")
    ev.add_argument("--input-mode", choices=["sketch", "rgb"], default="sketch")
    ev.add_argument("--views",type=int,nargs="+",default=[1,2],choices=[1,2,3,4])
    stats = sub.add_parser("stats")
    stats.add_argument("datasets", nargs="+")
    export = sub.add_parser("export")
    export.add_argument("checkpoint")
    export.add_argument("output")
    args = parser.parse_args()
    if args.cmd == "pilot":
        from .source import catalog, RECIPE
        from .manifests import assign_splits, save_version
        rows = catalog(args.root)
        dest = Path(args.root) / "catalog" / "objects.json"
        dest.write_text(json.dumps(rows))
        # Record all source categories; initial quality filter is explicit and reproducible.
        eligible = sorted((r for r in rows if "Poor-quality" not in r["category"].split(";")), key=lambda r: r["object_id"])
        selected = random.Random(args.seed).sample(eligible, args.count)
        selected = assign_splits(selected, args.seed, overfit=not args.split)
        path = save_version(Path(args.root) / "datasets", args.name, selected, seed=args.seed,
                            purpose="pilot" if args.split else "overfit", metadata={"category": "Daily-Used", "quality_filter": "exclude Poor-quality", "sketch_recipe": RECIPE})
        print(path)
    elif args.cmd == "prepare":
        from .source import prepare_version
        print(json.dumps(prepare_version(args.root, args.dataset, args.fetch), indent=2))
    elif args.cmd == "train":
        from .train import train
        print(train(json.loads(Path(args.config).read_text())))
    elif args.cmd == "eval":
        from .evaluate import evaluate
        from .model import load_model, device_for
        device = device_for(args.device)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=False)
        report = evaluate(load_model(args.weights, device), args.root, args.dataset, device, out,
                          args.split, args.size, args.k, args.oracle_intrinsics, args.input_mode,args.views)
        report["weights"] = args.weights
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps(report["summary"], indent=2))
    elif args.cmd == "stats":
        from .manifests import load_version, statistics
        for path in args.datasets:
            rows, info = load_version(path)
            print(json.dumps({"dataset": info["name"], **statistics(rows)}, indent=2))
    elif args.cmd == "export":
        from .model import load_model
        import torch
        if Path(args.output).exists():
            raise FileExistsError(args.output)
        # Head-only checkpoints are merged with their verified base into full weights.
        torch.save(load_model(args.checkpoint, "cpu").state_dict(), args.output)


if __name__ == "__main__":
    main()
