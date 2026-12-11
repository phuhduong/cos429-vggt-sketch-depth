"""Queue an arm on several clusters and keep whichever copy starts first.

Usage (on the Mac):  python -m scripts.dedupe_arms --arms A1 A2 A4 A5 F1 F2 E6 [--loop 300] [--dry-run]

Each cycle: an arm counts as started on a Slurm host (adroit, ionic) when a job with that name is RUNNING or
has finished there (runs/sketchdata/<arm>/DONE); a crashed attempt does not count, and on an AWS instance when
runs/sketchdata/logs/aws-queue.log says "start <arm>". Once started somewhere, its *pending* jobs on the other
Slurm hosts are cancelled (scancel by job id, never a running job) and AWS gets runs/sketchdata/<arm>/ELSEWHERE,
which scripts/aws/queue.sh skips. Two hosts running the same arm at once is only reported.
"""
import argparse
import shlex
import time
from pathlib import Path

from scripts.pull_snapshots import HOSTS, remote

SLURM = ('adroit', 'ionic')


def slurm_jobs(host):
    out = remote(host, 'squeue -u $USER -h -o "%i %j %T"', timeout=120)
    if out.returncode:
        return None
    jobs = {}
    for line in out.stdout.split('\n'):
        if line.strip():
            jid, name, st = line.split()
            jobs.setdefault(name, []).append((jid, st))
    return jobs


def started_dirs(host, arms):
    root = HOSTS[host]['root']
    # Finished arms only (DONE marker): a run folder alone may be a crashed attempt that will be resubmitted.
    cmd = f'cd {shlex.quote(root)} && for a in {" ".join(map(shlex.quote, arms))}; do [ -f runs/sketchdata/$a/DONE ] && echo $a; done'
    out = remote(host, cmd, timeout=120)
    return set(out.stdout.split()) if out.returncode == 0 else set()


AWS = ('aws', 'aws2')
MODAL_ARMS = Path.home() / 'vggt-sketch-checkpoints' / 'modal-arms.txt'


def aws_started(host, arms):
    out = remote(host, 'cat ~/vggt-benchmark/runs/sketchdata/logs/aws-queue.log 2>/dev/null', timeout=60)
    return {a for a in arms if f' start {a}\n' in out.stdout + '\n'}


def cycle(arms, dry):
    jobs = {h: slurm_jobs(h) for h in SLURM}
    started = {}
    for h in SLURM:
        if jobs[h] is None:
            continue
        run = {n for n, js in jobs[h].items() for _, st in js if st in ('RUNNING', 'COMPLETING')}
        started[h] = {a for a in arms if a in run} | started_dirs(h, arms)
    for h in AWS:
        started[h] = aws_started(h, arms)
    # Arms launched on Modal (scripts/modal/app.py) are listed one per line in MODAL_ARMS when launched.
    started['modal'] = set(MODAL_ARMS.read_text().split()) & set(arms) if MODAL_ARMS.exists() else set()
    for arm in arms:
        where = [h for h, s in started.items() if arm in s]
        if not where:
            continue
        if len(where) > 1:
            print(f'{arm}: started on {where} (duplicate; not touching running copies)', flush=True)
        keep = where[0]
        for h in SLURM:
            if h in where or not jobs.get(h):
                continue
            for jid, st in jobs[h].get(arm, []):
                if st == 'PENDING':
                    print(f'{arm}: started on {keep}; cancel pending {h} job {jid}', flush=True)
                    if not dry:
                        remote(h, f'scancel {jid}', timeout=60)
        for h in AWS:
            if h in where:
                continue
            marker = f'~/vggt-benchmark/runs/sketchdata/{arm}/ELSEWHERE'
            if not dry:
                remote(h, f'mkdir -p ~/vggt-benchmark/runs/sketchdata/{arm} && [ -f {marker} ] || echo "started on {keep}" > {marker}', timeout=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True); ap.add_argument('--loop', type=int, default=0)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    while True:
        cycle(args.arms, args.dry_run)
        if not args.loop:
            break
        time.sleep(args.loop)


if __name__ == '__main__':
    main()
