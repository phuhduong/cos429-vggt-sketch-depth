"""Run sketch-data arms on Modal (A100 80GB), with the same stages as the other clusters (scripts/aws/run_e.sh).

Setup (once): data goes to the Modal volume `vggt-data2` (VolumeFS v2) as tar chunks under /_upload (see docs), then
    modal run scripts/modal/app.py::unpack
Run an arm (detached; stages the data to local disk first, resumes from the runs volume if restarted):
    modal run --detach scripts/modal/app.py::arm --name A2
Fetch results:  modal volume get vggt-runs sketchdata/A2 <local dir>
Packages are pinned to the clusters' environment (scripts/modal/requirements.txt = Adroit's pip freeze).
"""
import subprocess
import threading
from pathlib import Path

import modal

WORK = '/root/work'
data = modal.Volume.from_name('vggt-data2')  # VolumeFS v2: v1 caps files at ~500k; the data has ~560k
runs = modal.Volume.from_name('vggt-runs')

if modal.is_local():  # the image is defined from the repo on the Mac; containers only reference it
    ROOT = Path(__file__).resolve().parents[2]
    image = (modal.Image.debian_slim(python_version='3.12')
             .apt_install('libgl1', 'libglib2.0-0', 'git')  # git: sketch_depth.model.upstream() checks the pinned VGGT commit
             .pip_install_from_requirements(str(ROOT / 'scripts/modal/requirements.txt'))
             # the runners call .venv/bin/python (as on the clusters); point it at the image's Python
             .run_commands(f'mkdir -p {WORK}/.venv/bin && ln -sf "$(command -v python)" {WORK}/.venv/bin/python')
             .env({'GIT_CONFIG_COUNT': '1', 'GIT_CONFIG_KEY_0': 'safe.directory', 'GIT_CONFIG_VALUE_0': '*', 'PYTHONPATH': WORK, 'HF_HUB_OFFLINE': '1', 'OPENCV_IO_ENABLE_OPENEXR': '1', 'PYTHONWARNINGS': 'ignore'})
             .add_local_dir(str(ROOT / 'sketch_depth'), f'{WORK}/sketch_depth', ignore=['__pycache__'])
             .add_local_dir(str(ROOT / 'scripts'), f'{WORK}/scripts', ignore=['__pycache__'])
             .add_local_dir(str(ROOT / 'configs'), f'{WORK}/configs')
             .add_local_dir(str((ROOT / 'vendor').resolve()), f'{WORK}/vendor', ignore=['__pycache__'])
             .add_local_file(str(ROOT / 'pyproject.toml'), f'{WORK}/pyproject.toml'))
else:
    image = modal.Image.debian_slim(python_version='3.12')
app = modal.App('vggt-sketch-depth', image=image)


@app.function(volumes={'/data': data}, cpu=8, memory=16384, timeout=4 * 3600)
def unpack():
    """Extract /_upload/*.tar (paths start with data/) into the volume root, then delete the archives."""
    up = Path('/data/_upload')
    for tar in sorted(up.glob('*.tar')):
        print('extract', tar.name, flush=True)
        subprocess.run(['tar', 'xf', str(tar), '-C', '/data', '--strip-components=1'], check=True)
        tar.unlink()
        data.commit()
    print(subprocess.run(['du', '-sh', '/data'], capture_output=True, text=True).stdout)


def stage(src='/vol/data', dst=f'{WORK}/data', workers=64):
    """Copy the data volume to the container's local disk with many parallel reads.

    Reading files one by one from the network volume costs tens of ms each, which made the loader's
    per-file checksum pass take hours; parallel copying hides that latency, then everything runs locally.
    """
    import os
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor
    t = time.time(); files = []
    for root, dirs, names in os.walk(src):
        dirs[:] = [d for d in dirs if d != '_upload']
        rel = os.path.relpath(root, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        files += [os.path.join(rel, n) for n in names]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda f: shutil.copyfile(os.path.join(src, f), os.path.join(dst, f)), files))
    print(f'staged {len(files)} files in {time.time() - t:.0f}s', flush=True)
    return len(files), time.time() - t


@app.function(cpu=8, memory=16384, timeout=3 * 3600, volumes={'/vol/data': data}, ephemeral_disk=200 * 1024)
def stage_test():
    """CPU-only check of how long staging takes (no GPU billed)."""
    return stage()


@app.function(gpu='A100-80GB', cpu=8, memory=65536, timeout=24 * 3600, ephemeral_disk=200 * 1024,
              volumes={'/vol/data': data, f'{WORK}/runs': runs})
def arm(name: str):
    stage()
    stop = threading.Event()

    def commit_loop():  # persist logs/checkpoints while the arm runs
        while not stop.wait(600):
            runs.commit()

    threading.Thread(target=commit_loop, daemon=True).start()
    Path(f'{WORK}/runs/sketchdata/logs').mkdir(parents=True, exist_ok=True)
    try:
        with open(f'{WORK}/runs/sketchdata/logs/{name}-modal.log', 'a') as log:
            proc = subprocess.Popen(['bash', 'scripts/aws/run_e.sh', name], cwd=WORK, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                print(line, end='', flush=True)
                log.write(line); log.flush()
            code = proc.wait()
    finally:
        stop.set()
        runs.commit()
    if code:
        raise RuntimeError(f'{name} failed with exit code {code}')


@app.function(cpu=2, memory=8192, timeout=1200)
def check():
    """Cheap image check: pinned packages import and the repo's code loads."""
    out = subprocess.run(['python', '-c', 'import torch, numpy, cv2; from sketch_depth.model import upstream; upstream(); '
                          'import vggt; print(torch.__version__, torch.version.cuda, numpy.__version__, cv2.__version__)'],
                         cwd=WORK, capture_output=True, text=True)
    print(out.stdout, out.stderr[-2000:])
    assert out.returncode == 0
