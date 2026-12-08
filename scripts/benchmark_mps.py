# AI-generated local benchmark runner; does not train or change weights.
import json
import os
import time
from pathlib import Path

import torch

from sketch_depth.data import SketchDataset
from sketch_depth.evaluate import evaluate, predict, score_sample
from sketch_depth.model import VGGT_COMMIT, load_model


def main():
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable in this process; run with access to the host Metal GPU")
    root = Path("runs") / ("mps-baseline-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    root.mkdir(parents=True, exist_ok=False)
    provenance = {"model": "facebook/VGGT-1B", "weights": json.loads(Path("data/models/VGGT-1B/download-provenance.json").read_text()),
                  "upstream_commit": VGGT_COMMIT, "torch": str(torch.__version__), "device": "mps", "dtype": "float32",
                  "size": 518, "split": "train", "trained": False,
                  "cpu_fallback_environment": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "not set"),
                  "recommended_mps_memory_bytes": torch.mps.recommended_max_memory()}
    (root / "benchmark.json").write_text(json.dumps(provenance, indent=2))
    print(f"BENCHMARK_DIR={root}", flush=True)
    started = time.perf_counter()
    model = load_model("pretrained", torch.device("mps"))
    torch.mps.synchronize()
    provenance["load_seconds"] = time.perf_counter() - started
    print(f"Model loaded on {next(model.parameters()).device} in {provenance['load_seconds']:.1f}s", flush=True)
    dataset = "data/datasets/pilot20-overfit-v1"
    # Warm up and verify both head outputs at the actual evaluation resolution.
    sample = SketchDataset("data", dataset, "train", size=518, views=1)[0]
    started = time.perf_counter()
    pred = predict(model, sample, torch.device("mps"))
    provenance["warmup_seconds"] = time.perf_counter() - started
    print("Warmup", provenance["warmup_seconds"], {k: v.shape for k, v in pred.items()}, flush=True)
    print("First sketch score", score_sample(pred, sample, "median"), flush=True)
    del pred
    (root / "benchmark.json").write_text(json.dumps(provenance, indent=2))
    for mode in ("sketch", "rgb"):
        out = root / mode
        report = evaluate(model, "data", dataset, torch.device("mps"), outdir=out, split="train", size=518, input_mode=mode)
        report["model_provenance"] = provenance
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(mode, json.dumps(report["summary"], indent=2), flush=True)
    provenance["status"] = "complete"
    (root / "benchmark.json").write_text(json.dumps(provenance, indent=2))
    print("COMPLETE", root, flush=True)


if __name__ == "__main__":
    main()
