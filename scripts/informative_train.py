"""Train a fixed-budget arm without inspecting its test set."""
import argparse
import json
from pathlib import Path
from scripts.geometry_suite_arm import train_fixed

if __name__ == '__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    train_fixed(json.loads(Path(args.config).read_text()),out)
