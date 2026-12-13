"""Mirror every training run and evaluation result to Weights & Biases, from this machine.

Usage (on the Mac, from the repo root, after `wandb login`):
    WANDB_BASE_URL=https://api.forge.coreweave.com \\
    python -m scripts.wandb_sync --entity <wandb-entity> --project vggt [--loop 600]

The training jobs run with wandb disabled (Adroit compute nodes have no internet, and a config change
would stop a started arm from resuming). Each cycle walks COLLECTIONS on each host (over the existing SSH
connections; 'mac' is the main checkout here) and:
  - reads only the new lines of every <collection>/<arm>/<run>/metrics.jsonl (offsets in the state file) and
    logs training curves as means over --window updates plus each epoch's validation score (x-axis train/step);
  - logs DifferSketching selection-split scores of snapshots/peeks (x-axis eval/step), from
    ~/vggt-sketch-checkpoints/leaderboard.json and <arm>/peek/step*/results.json;
  - flattens every complete <arm>/results.json and <arm>/*/results.json (in-domain, OpenSketch "human",
    DifferSketching, ...) into the run summary as results/<file>/<group>/<metric> (re-sent when a file changes);
    sketch-data arms also get the headline table (scripts/summarize_sketchdata.py) as final/..., with deltas
    vs pretrained.
Names: the experiment ID where there is one (E3, A1, e07-point500, ...), otherwise the arm's descriptive
folder name; group = collection. An arm with results but no training run (baselines, audits) becomes a
summary-only run (job_type eval). W&B ids are deterministic and runs are resumed in place, so re-running
never duplicates points.
"""
import argparse
import json
import re
import shlex
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from scripts.pull_snapshots import HOSTS, remote

STATE = Path.home() / 'vggt-sketch-checkpoints' / 'wandb-state.json'  # per project: see state_path()
# Compact mode (default): only the charts worth reading. Training: total loss and gradient norm; validation: the
# epoch selection score; evaluation: DifferSketching selection-split depth-head ordering accuracy, AbsRel and
# normal error. The full per-file results stay in the run folders and the results tables, not in W&B.
COMPACT_TRAIN = ('train/loss', 'train/grad_norm')
LEADERBOARD = Path.home() / 'vggt-sketch-checkpoints' / 'leaderboard.json'
# The main checkout (the 'mac' host's runs/), also when this runs from a git worktree.
MAIN = Path(subprocess.run(['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'], capture_output=True, text=True,
                           cwd=Path(__file__).parent).stdout.strip() or Path(__file__).resolve().parents[1] / '.git').parent
METRICS = ('ordering_accuracy', 'absrel', 'normal_mean_deg')
EVAL_NAMES = {'ordering_accuracy': 'DifferSketching ordering accuracy (%)', 'absrel': 'DifferSketching AbsRel',
              'normal_mean_deg': 'DifferSketching normal error (deg)'}

# (collection dir, hosts holding it). runs/adroit on the Mac is a copy of Adroit's and is skipped.
COLLECTIONS = [
    ('runs/sketchdata', ('adroit', 'aws', 'aws2', 'aws3', 'ionic')),
    ('runs/adroit', ('adroit',)),
    ('runs/geometry-suite', ('mac',)), ('runs/informative-suite', ('mac',)), ('runs/recipe-suite', ('mac',)),
    ('runs/shape-adaptation', ('mac',)), ('runs/shape-adaptation-1000', ('mac',)),
    ('runs/opensketch-baseline-v1', ('mac',)), ('runs/opensketch-adapted1000-v1', ('mac',)), ('runs/shape-audit-v1', ('mac',)),
]
# Plan IDs of the Adroit benchmark (docs/adroit-ablations.md), recorded as config.plan_id ("bench-" avoids
# confusion with the sketch-data E/A/F IDs).
BENCH_IDS = [(r'-seed[23]$', 'A1'), (r'-(schedule|no-confidence|both)$', 'A2'), (r'-n\d+-u2500$', 'B1'),
             (r'-n\d+-e5$', 'B2'), (r'^joint$', 'C1'), (r'^joint-consistency$', 'C2'), (r'^camera$', 'C3'),
             (r'mixed-views$', 'C4'), (r'grad2$', 'D1'), (r'^depth-normal$', 'D2'), (r'lr3e-06$', 'D3'),
             (r'backbone', 'E1'), (r'mixed-style$', 'E2')]

LIST = r'''
import json, glob, os, sys
args = json.loads(sys.argv[1])
SKIP = {'records', 'samples', 'object_means', 'worst_reprojection', 'limitations', 'per_object', 'rows', 'objects_list'}
def flat(obj, prefix, out, depth=0):
    if len(out) > 400 or depth > 5: return
    if isinstance(obj, bool): return
    if isinstance(obj, (int, float)):
        out[prefix] = obj; return
    if isinstance(obj, dict):
        if isinstance(obj.get('mean'), (int, float)): out[prefix] = obj['mean']; return
        if isinstance(obj.get('value'), (int, float)): out[prefix] = obj['value']; return
        for k, v in obj.items():
            if k not in SKIP: flat(v, prefix + '/' + str(k), out, depth + 1)
out = {}
for coll in args['collections']:
    if not os.path.isdir(coll): continue
    name = os.path.basename(coll)
    if glob.glob(coll + '/2*/run.json') or os.path.exists(coll + '/results.json'):
        arms = [(name, coll)]
    else:
        arms = [(os.path.basename(a), a) for a in sorted(glob.glob(coll + '/*')) if os.path.isdir(a)]
    for arm, ad in arms:
        runs = {}
        for meta in sorted(glob.glob(ad + '/2*/run.json')):
            d = os.path.dirname(meta); m = os.path.join(d, 'metrics.jsonl')
            start = args['offsets'].get(d, 0); lines = []
            if os.path.exists(m) and not args.get('no_lines'):
                with open(m) as f:
                    for i, line in enumerate(f):
                        if i >= start: lines.append(line)
            r = json.load(open(meta))
            runs[d] = {'run_id': r.get('run_id', os.path.basename(d)), 'status': r.get('status'), 'start': start, 'lines': lines,
                       'info': None if start else {'config': r.get('config'), 'trainable_parameters': r.get('trainable_parameters')}}
        results = {}
        for res in [ad + '/results.json'] + sorted(glob.glob(ad + '/*/results.json')):
            rel = os.path.relpath(res, ad)
            if not os.path.exists(res) or rel.split('/')[0] in ('peek', 'evaluation') or rel.startswith('2'): continue
            mt = os.path.getmtime(res)
            if args['mtimes'].get(res) == mt: continue
            try: g = json.load(open(res))
            except ValueError: continue
            if not g.get('complete', True): continue
            vals = {}
            flat(g.get('groups', g), rel[:-len('/results.json')] if '/' in rel else 'main', vals)
            results[res] = {'mtime': mt, 'values': vals}
        peeks = {}
        for res in glob.glob(ad + '/peek/step*/results.json'):
            g = json.load(open(res))
            if g.get('complete'):
                peeks[int(res.split('/')[-2][4:])] = {h: {k: g['groups'][h]['split=selection'][k]['value'] for k in
                                                     ('ordering_accuracy', 'absrel', 'normal_mean_deg')} for h in ('depth', 'point')}
        final = None
        if name == 'sketchdata' and os.path.exists(ad + '/DONE'):
            sys.path.insert(0, '.')
            from scripts.summarize_sketchdata import row
            final = row(arm)
        if runs or results or peeks or final:
            out[ad] = {'collection': name, 'arm': arm, 'runs': runs, 'results': results, 'peeks': peeks, 'final': final}
print(json.dumps(out))
'''


def fetch(host, collections, offsets, mtimes, no_lines=False):
    payload = json.dumps({'collections': collections, 'offsets': offsets, 'mtimes': mtimes, 'no_lines': no_lines})
    if host == 'mac':
        out = subprocess.run(['python3', '-c', LIST, payload], cwd=MAIN, capture_output=True, text=True, timeout=1200)
    else:
        root = HOSTS[host]['root']
        out = remote(host, f'cd {shlex.quote(root)} && python3 -c {shlex.quote(LIST)} {shlex.quote(payload)}', timeout=1200)
    if out.returncode:
        print(f'{host}: skipped ({out.stderr.strip()[-200:]})', flush=True)
        return None
    return json.loads(out.stdout)


def windows(lines, size, compact=False):
    """Training events averaged over blocks of `size` updates; epoch events passed through."""
    events, block = [], defaultdict(list)
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if 'selection_score' in e:
            events.append({'train/step': e['step'], 'val/selection_score': e['selection_score'],
                           **({} if compact else {'val/epoch': e['epoch'] + 1})})
            continue
        for k, v in e.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                block[k].append(v)
        if e.get('step', 0) % size == 0:
            ev = {('train/step' if k == 'step' else k if '/' in k else f'train/{k}'):
                  (max(v) if k == 'step' else sum(v) / len(v)) for k, v in block.items()}
            if compact:
                ev = {k: v for k, v in ev.items() if k == 'train/step' or k in COMPACT_TRAIN}
            events.append(ev)
            block = defaultdict(list)
    return events


def complete_lines(lines):
    """Drop a trailing partial line so it is re-read next cycle."""
    return lines if not lines or lines[-1].endswith('\n') else lines[:-1]


def eval_rows(arm, run_id, peeks, board):
    rows = {int(step): scores for step, scores in (peeks or {}).items()}
    for v in board.values():
        if v['arm'] == arm and v.get('run_id') == run_id and 'scores' in v:
            rows[int(v['step'])] = v['scores']
    return rows


def flat_eval(step, scores, baseline, compact=False):
    e = {'eval/step': step}
    for head, s in scores.items():
        if compact:
            if head != 'depth':
                continue
            for k in METRICS:
                e[f'eval/{EVAL_NAMES[k]}'] = (100 if k == 'ordering_accuracy' else 1) * s[k]
            continue
        for k in METRICS:
            scale = 100 if k == 'ordering_accuracy' else 1
            e[f'eval/ds_sel_{head}_{k}'] = scale * s[k]
            if baseline:
                e[f'eval/ds_sel_{head}_{k}_vs_pretrained'] = scale * (s[k] - baseline[head][k])
    return e


# Sketch-data experiment IDs (configs/sketchdata, docs/sketch-data-plan.md) -> short description.
DESCRIPTIONS = {
    'pretrained': 'VGGT-1B, no fine-tuning',
    'E1': 'CAD2Sketch', 'E2': 'CAD2Sketch + mask',
    'E3': 'G-Objaverse design sketches', 'E4': 'G-Objaverse design sketches + mask',
    'E5': 'ABO design sketches', 'E6': 'ABO design sketches + mask',
    'E7': 'all sources mixed', 'E8': 'all sources mixed + mask', 'E9': 'all sources, equal weight per source', 'E11': 'G-Objaverse design sketches, 12 views per object',
    'A1': 'E3 + multi-scale depth-normal loss', 'A2': 'E3 + virtual-normal loss', 'A3': 'E3 + ranking loss',
    'A4': 'E3 + camera head (multi-task)', 'A5': 'E3 + point head (joint)',
    'F1': 'CAD2Sketch re-render, fixed 39.6 deg', 'F2': 'CAD2Sketch re-render, FOV 15-55 deg',
    'F3': 'G-Objaverse re-render, fixed 39.6 deg', 'F4': 'G-Objaverse re-render, FOV 15-55 deg',
    'G1': 'E3 + design sketch re-drawn every epoch', 'G2': 'E3 + stroke perturbation',
    'G3': 'E3 + camera-rotation homography (zoom, shift, roll, yaw/pitch)', 'G4': 'E3 + style mix (30% Informative Drawings)',
    'G5': 'E3 + hatching', 'G6': 'E3 + all augmentations (G1-G5)',
    'V2': 'E3 with 2 views per object', 'V5': 'E3 with 5 views per object', 'V20': 'E3 with 20 views per object',
    'E12': 'G-Objaverse design sketches, 20k objects',
}
FAMILIES = {'E': 'E · data sources', 'A': 'A · loss & multi-task ablations', 'F': 'F · field-of-view ablations',
            'G': 'G · data augmentation', 'V': 'V · views per object'}


def run_identity(collection, arm, run_id, superseded=False):
    """(W&B id, display name, group, extra config).

    Sketch-data runs are named '<ID> · <description>' and grouped by family (E/A/F, baselines); an older
    run of the same arm (e.g. an aborted first attempt) is marked superseded. Earlier suites keep their
    descriptive arm names under 'earlier · <suite>'. W&B ids never change (existing runs are renamed in place).
    """
    if collection == 'sketchdata':
        desc = DESCRIPTIONS.get(arm)
        name = f'{arm} · {desc}' if desc else arm
        if superseded:
            name += ' (superseded attempt)'
        group = FAMILIES.get(arm[0], 'baselines') if arm != 'pretrained' else 'baselines'
        if arm == 'E11':  # the 12-view point of the views series
            group = FAMILIES['V']
        return f'{arm}-{run_id}'[:128], name, group, {'experiment_id': arm, 'description': desc, 'superseded': superseded}
    extra = {}
    if collection == 'adroit':
        plan = next((pid for pat, pid in BENCH_IDS if re.search(pat, arm)), None)
        extra = {'plan_id': f'bench-{plan}'} if plan else {}
        collection = 'adroit-benchmark'
    wid = re.sub(r'[^A-Za-z0-9_.-]', '-', f'{collection}-{arm}-{run_id}')[:128]
    return wid, (f'{arm} (superseded attempt)' if superseded else arm), f'earlier · {collection}', {**extra, 'superseded': superseded}


def cycle(args, state):
    import wandb
    board = json.loads(LEADERBOARD.read_text()) if LEADERBOARD.exists() else {}
    base_path = Path('runs/sketchdata/pretrained-selection.json')
    baseline = json.loads(base_path.read_text()) if base_path.exists() else None
    finals = {}
    mt_state = state.setdefault('_results', {})
    for host in args.hosts:
        collections = [c for c, hosts in COLLECTIONS if host in hosts and (c == 'runs/sketchdata' or not args.only_sketchdata)]
        if not collections:
            continue
        hs = state.setdefault(host, {})
        mtimes = mt_state.setdefault(host, {})
        data = fetch(host, collections, {d: s['offset'] for d, s in hs.items()}, mtimes)
        if data is None:
            continue
        for a in data.values():
            if a['final']:
                finals[a['arm']] = a['final']
        for ad, a in data.items():
            newest = sorted(a['runs'])[-1] if a['runs'] else None
            # Summary-only run for an arm with results but no training run here (baselines, audits). Peeks alone
            # do not make one: they belong to the arm's training run, which may live on another host.
            targets = list(a['runs'].items()) or ([(None, None)] if a['results'] else [])
            for d, r in targets:
                key = d or f'{ad}#results'
                s = hs.setdefault(key, {'offset': 0, 'evals': [], 'final': False})
                latest = d == newest
                lines = complete_lines(r['lines']) if r else []
                evals = eval_rows(a['arm'], r['run_id'], a['peeks'], board) if (r and latest) else {}
                new_evals = sorted(st for st in evals if st not in s['evals'])
                results = a['results'] if latest else {}
                final = a['final'] if latest else None
                if not lines and not new_evals and not results and (s['final'] or not final) and not (r and r['info']):
                    continue
                wid, name, group, extra = run_identity(a['collection'], a['arm'], r['run_id'] if r else 'eval',
                                                       superseded=bool(r) and not latest)
                run = wandb.init(project=args.project, entity=args.entity, id=wid, name=name, group=group,
                                 resume='allow', job_type='train' if r else 'eval', reinit='finish_previous',
                                 # No system/console capture: those would be this Mac's stats, not the training machine's.
                                 settings=wandb.Settings(silent=True, x_disable_stats=True, console='off',
                                                         save_code=False, disable_git=True),
                                 tags=[host, group.split(' · ')[0]])
                run.define_metric('train/step'); run.define_metric('eval/step')
                run.define_metric('train/*', step_metric='train/step'); run.define_metric('val/*', step_metric='train/step')
                run.define_metric('eval/*', step_metric='eval/step')
                cfg = {'host': host, 'collection': a['collection'], 'arm_dir': ad, **extra}
                if r and r['info']:
                    cfg.update({**(r['info']['config'] or {}), 'run_dir': d, 'trainable_parameters': r['info']['trainable_parameters']})
                run.config.update(cfg, allow_val_change=True)
                for e in windows(lines, args.window, compact=not args.full):
                    run.log(e)
                for st in new_evals:
                    run.log(flat_eval(st, evals[st], baseline, compact=not args.full))
                for res in (results.values() if args.full else ()):
                    for k, v in res['values'].items():
                        run.summary[f'results/{k}'] = v
                if final and not s['final']:
                    pre = finals.get('pretrained') or {}
                    for k, v in final.items():
                        if k == 'arm' or v is None:
                            continue
                        run.summary[f'final/{k}'] = v
                        if pre.get(k) is not None:
                            run.summary[f'final/{k} vs pretrained'] = v - pre[k]
                    s['final'] = True
                if r:
                    run.summary['status'] = 'complete' if (final or r['status'] == 'complete') else r['status']
                run.finish()
                s['offset'] = (r['start'] + len(lines)) if r else 0
                s['evals'] = sorted(set(s['evals']) | set(new_evals))
                for path, res in results.items():
                    mtimes[path] = res['mtime']
                STATE.write_text(json.dumps(state, indent=1))
                print(f"{host}: {group}/{name} +{len(lines)} lines, +{len(new_evals)} evals, "
                      f"+{sum(len(x['values']) for x in results.values())} result values{' + final' if final else ''}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project', default='vggt'); ap.add_argument('--entity')
    ap.add_argument('--hosts', nargs='+', default=['adroit', 'aws', 'aws2', 'ionic', 'mac'])
    ap.add_argument('--window', type=int, default=50); ap.add_argument('--loop', type=int, default=0)
    ap.add_argument('--full', action='store_true', help='log every metric and result file (the old, cluttered view)')
    ap.add_argument('--only-sketchdata', action='store_true', help='skip the earlier suites (runs/adroit, geometry, ...)')
    args = ap.parse_args()
    global STATE
    if args.project != 'vggt':  # the original project keeps its state file
        STATE = STATE.with_name(f'wandb-state-{args.project}.json')
    STATE.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    while True:
        cycle(args, state)
        if not args.loop:
            break
        time.sleep(args.loop)


if __name__ == '__main__':
    main()
