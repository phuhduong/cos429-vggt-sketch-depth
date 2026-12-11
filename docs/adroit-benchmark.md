# Adroit A100 timing benchmark

Remote workspace: `/scratch/network/<netid>/vggt-benchmark`.
SSH user: `<netid>@adroit.princeton.edu`. The local authenticated multiplexing socket is
`~/.ssh/adroit-shared`; credentials are never stored in the project.

Initial submission: job **3521275**, December 10, 2026. Query Slurm for current status;
submission is not evidence of completion.

## Uploaded inputs

- Current `sketch_depth` and `scripts` source, including local uncommitted changes.
- `adroit-timing-18-v1`: deterministic selection of 12 training and 6 validation
  objects from the existing Informative Drawings 500-object training dataset version.
  Original split membership is preserved; no test objects are used.
- Original RGB/depth/camera assets, object indices, and generated drawings for all
  four stored views of these objects; approximately 22 MB total.
- Official VGGT source pinned to `a288dd0f14786c93483e45524328726ab7b1b4ce`.
- Pretrained weights downloaded directly on Adroit from Hugging Face revision
  `860abec7937da0a4c03c41d3c269c366e82abdf9`.
  Local and remote `model.safetensors` SHA256 both verified:
  `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`.

The full 500-object dataset and fine-tuned experiment checkpoints have not been
transferred. Existing Mac experiments continue independently.

## Protocol

`scripts/adroit/benchmark.sbatch` requests one full `nvidia_a100` GPU (80 GB),
4 CPU cores, 48 GB host RAM, and a 30-minute limit through `gpu-short`.
The Python workload uses one CPU thread to match the local training configuration.
The isolated Python environment uses PyTorch 2.15.0, matching the Mac version;
`environment.txt` on Adroit records all installed versions.

Each precision setting starts with pretrained weights:

1. Full-model one- and two-view inference on six validation objects, measuring
   synchronized GPU forward time and loading + prediction + CPU geometry scoring.
   Both depth and point median-aligned AbsRel are recorded as smoke checks.
2. Independently initialize depth-head and point-head training from pretrained weights.
   Freeze other parameters; AdamW LR 1e-5, weight decay .01, clipping 1,
   batch one, one view, 518 pixels, no-confidence geometry objective, seed 20261207.
3. Exclude five warmup steps per condition; measure 100 updates in BF16 mode and
   25 in FP32 mode. BF16 mode uses the existing training path: autocast backbone,
   FP32 dense heads/loss. TF32 is disabled in both modes.
4. Record per-update timing, peak allocated GPU memory, and a 2,500-update projection.
   No trained checkpoints are saved.

Training timing includes asset loading, transfers, forward/backward, clipping,
optimizer update, and device synchronization. It excludes model setup, dataset
verification, checkpoint writing, epoch validation, and W&B overhead. The same
12 objects repeat, so this is a warm-cache throughput measurement, not a complete
500-object experiment or an accuracy evaluation. The short FP32 run is less stable
than the longer BF16 run. Historical Mac end-to-end timings are context, not a
controlled speedup measurement; do not report their ratio as a precise GPU speedup.

## Commands

From the Mac, reuse the authenticated session:

```bash
ssh -S ~/.ssh/adroit-shared <netid>@adroit.princeton.edu
```

On Adroit:

```bash
cd /scratch/network/<netid>/vggt-benchmark
squeue -u <netid>
sacct -j 3521275 --format=JobID,State,Elapsed,ExitCode
cat runs/a100-bf16.json
cat runs/a100-fp32.json
```

Outputs are `runs/slurm-JOBID.log` and the two JSON reports. A report is complete
only when `status` equals `complete` and Slurm reports success. Future submissions
should use distinct output names to preserve benchmark history.
