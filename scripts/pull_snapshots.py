"""Copy training snapshots (runs/sketchdata/<arm>/<run>/snapshots/stepNNNNNN.pt) from the clusters to this machine,
score them, and keep the best within a disk budget.

Usage (on the Mac, from the repo root):  python -m scripts.pull_snapshots [--loop 600] [--budget-gb 200]

Per new snapshot: copy over the host's existing SSH connection, verify SHA-256 against the remote file, then
delete the remote copy (Adroit's scratch quota is tight), then score it on the DifferSketching *selection* split
on the local GPU (mps). Results go to <dest>/leaderboard.json. When the store exceeds --budget-gb, the
lowest-ranked snapshots are deleted, but each arm's best snapshot is always kept. Rank: depth-head ordering
accuracy, among snapshots whose AbsRel and normal error are no worse than pretrained by more than the guards;
snapshots outside the guards rank below all that pass.
Snapshots are weights only (trainable tensors + pinned base record): loadable with --weights / init, not resumable.
"""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

# Machines and how to reach them live outside the repo (logins, key paths, instance addresses), in
# ~/.config/vggt-sketch/hosts.json: {"<name>": {"ssh": ["ssh", <options...>, "<user>@<host>"], "root": "<repo dir>"}}.
# Names used by the tools: adroit, ionic (Slurm), aws, aws2 (EC2 queues).
HOSTS_FILE = Path(os.environ.get('VGGT_HOSTS', Path.home() / '.config/vggt-sketch/hosts.json'))
HOSTS = json.loads(HOSTS_FILE.read_text()) if HOSTS_FILE.exists() else {}
GUARDS = {'absrel': .01, 'normal_mean_deg': 2.}  # tolerated worsening vs pretrained (selection split, depth head)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def remote(host, command, **kw):
    return subprocess.run(HOSTS[host]['ssh'] + [command], capture_output=True, text=True, stdin=subprocess.DEVNULL, **kw)


def list_remote(host):
    root = HOSTS[host]['root']
    out = remote(host, f'cd {shlex.quote(root)} 2>/dev/null && ls runs/sketchdata/*/*/snapshots/step*.pt 2>/dev/null', timeout=120)
    if out.returncode not in (0, 1, 2):
        print(f'{host}: unreachable ({out.stderr.strip()[:120]})', flush=True)
        return []
    return [line for line in out.stdout.split() if line.endswith('.pt') and not line.endswith('.partial')]


def pull(host, rel, dest):
    """Copy one snapshot; returns the local path once its SHA-256 matches the remote file, else None."""
    arm, run_id, _, name = Path(rel).parts[-4:]
    local = dest / arm / run_id / name
    if local.exists() and (local.parent / f'{name}.verified').exists():
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    root = HOSTS[host]['root']
    want = remote(host, f'sha256sum {shlex.quote(root + "/" + rel)}', timeout=600).stdout.split()
    if not want:
        return None
    tmp = local.with_suffix('.partial')
    with tmp.open('wb') as f:
        copy = subprocess.run(HOSTS[host]['ssh'] + [f'cat {shlex.quote(root + "/" + rel)}'], stdout=f, stdin=subprocess.DEVNULL)
    if copy.returncode or sha256(tmp) != want[0]:
        tmp.unlink(missing_ok=True)
        print(f'{host}: copy of {rel} failed or mismatched; will retry', flush=True)
        return None
    tmp.replace(local)
    (local.parent / f'{name}.verified').write_text(json.dumps({'host': host, 'remote': rel, 'sha256': want[0]}))
    remote(host, f'rm -f {shlex.quote(root + "/" + rel)}', timeout=120)
    # (snapshot_last.py records the steps it took in snapshots/taken.json, so a removed copy is not recreated)
    print(f'{host}: pulled {rel} ({local.stat().st_size / 1e9:.2f} GB), remote copy removed', flush=True)
    return local


def score(local, device, split='selection'):
    out = local.parent / f'{local.stem}-{split}'
    results = out / 'results.json'
    if not (results.exists() and json.loads(results.read_text()).get('complete')):
        subprocess.run([sys.executable, '-m', 'scripts.benchmark_differsketching', '--weights', str(local), '--out', str(out),
                        '--device', device, '--split', split], check=True)
    groups = json.loads(results.read_text())['groups']
    return {head: {k: groups[head][f'split={split}'][k]['value'] for k in ('ordering_accuracy', 'absrel', 'normal_mean_deg')}
            for head in ('depth', 'point')}


def score_best_heldout(board, baseline, device):
    """Each arm's best snapshot (chosen on the selection split) is also scored once on the held-out split,
    the number to report for it. Re-done if a better snapshot of the arm appears later."""
    best = {}
    for k, v in board.items():
        if 'scores' in v and Path(v['path']).exists() and (v['arm'] not in best or rank_key(v, baseline) > rank_key(board[best[v['arm']]], baseline)):
            best[v['arm']] = k
    for arm, k in sorted(best.items()):
        if 'heldout' not in board[k]:
            board[k]['heldout'] = score(Path(board[k]['path']), device, 'heldout')
            d = board[k]['heldout']['depth']
            print(f"held-out {k}: ordering {100 * d['ordering_accuracy']:.2f} absrel {d['absrel']:.4f} normal {d['normal_mean_deg']:.2f}", flush=True)
            return True  # one per cycle, so new snapshots keep being pulled promptly
    return False


def rank_key(entry, baseline):
    d = entry['scores']['depth']
    ok = all(d[k] - baseline[k] <= tol for k, tol in GUARDS.items())
    return (ok, d['ordering_accuracy'])


def prune(dest, board, baseline, budget_gb):
    files = {k: Path(v['path']) for k, v in board.items() if Path(v['path']).exists()}
    size = sum(p.stat().st_size for p in files.values()) / 1e9
    best_per_arm = {}
    for k, v in board.items():
        if k in files and (v['arm'] not in best_per_arm or rank_key(v, baseline) > rank_key(board[best_per_arm[v['arm']]], baseline)):
            best_per_arm[v['arm']] = k
    for k in sorted(files, key=lambda k: rank_key(board[k], baseline)):
        if size <= budget_gb:
            break
        if k in best_per_arm.values():
            continue
        size -= files[k].stat().st_size / 1e9
        files[k].unlink()
        board[k]['pruned'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        print(f'pruned {k} (store {size:.0f} GB / budget {budget_gb} GB)', flush=True)


def legacy_snapshots(host, arms):
    """Ask the host to snapshot runs that predate snapshot_every (scripts/snapshot_last.py), before listing."""
    root = HOSTS[host]['root']
    out = remote(host, f'cd {shlex.quote(root)} && PYTHONPATH=$PWD PYTHONWARNINGS=ignore .venv/bin/python -m scripts.snapshot_last '
                 + ' '.join(map(shlex.quote, arms)), timeout=1800)
    for line in (out.stdout + out.stderr).strip().splitlines()[-3:]:
        print(f'{host}: {line}', flush=True)


def cycle(dest, device, budget_gb, hosts, legacy=()):
    board_path = dest / 'leaderboard.json'
    board = json.loads(board_path.read_text()) if board_path.exists() else {}
    baseline = json.loads(Path('runs/sketchdata/pretrained-selection.json').read_text())['depth']
    for host in hosts:
        arms = [a.split(':', 1)[1] for a in legacy if a.split(':', 1)[0] == host]
        if arms:
            legacy_snapshots(host, arms)
        for rel in list_remote(host):
            local = pull(host, rel, dest)
            if local is None:
                continue
            arm, run_id = local.parts[-3], local.parts[-2]
            key = f'{arm}/{run_id}/{local.stem}'
            if key not in board or 'scores' not in board[key]:
                board[key] = {'arm': arm, 'run_id': run_id, 'step': int(local.stem[4:]), 'host': host, 'path': str(local),
                              'scores': score(local, device)}
                board_path.write_text(json.dumps(board, indent=1, sort_keys=True))
                d = board[key]['scores']['depth']
                print(f"scored {key}: ordering {100 * d['ordering_accuracy']:.2f} absrel {d['absrel']:.4f} "
                      f"normal {d['normal_mean_deg']:.2f}", flush=True)
    if score_best_heldout(board, baseline, device):
        board_path.write_text(json.dumps(board, indent=1, sort_keys=True))
    prune(dest, board, baseline, budget_gb)
    board_path.write_text(json.dumps(board, indent=1, sort_keys=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', default=str(Path.home() / 'vggt-sketch-checkpoints'))
    ap.add_argument('--device', default='mps'); ap.add_argument('--budget-gb', type=float, default=200.)
    ap.add_argument('--hosts', nargs='+', default=list(HOSTS)); ap.add_argument('--loop', type=int, default=0)
    ap.add_argument('--legacy', nargs='*', default=[], help='HOST:ARM runs without snapshot_every, e.g. aws:E3 adroit:E5')
    args = ap.parse_args()
    dest = Path(args.dest); dest.mkdir(parents=True, exist_ok=True)
    while True:
        cycle(dest, args.device, args.budget_gb, args.hosts, args.legacy)
        if not args.loop:
            break
        time.sleep(args.loop)


if __name__ == '__main__':
    main()
