"""One-shot scaling job: prepare, train, evaluate synthetic/human, then build report."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime,timezone


def main():
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    out=root/'runs/shape-adaptation-1000';out.mkdir(parents=True,exist_ok=True)
    status=out/'job.json'
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MPLCONFIGDIR':str(root/'tmp/matplotlib'),
         'FONTCONFIG_FILE':str(root/'tmp/fonts.conf'),'PYTHONWARNINGS':'ignore::FutureWarning'}
    runtime=Path(os.environ.get('CODEX_RUNTIME_DEPS', Path.home() / '.cache/codex-runtimes/codex-primary-runtime/dependencies'))
    info={'pid':os.getpid(),'started_at':datetime.now(timezone.utc).isoformat(),'status':'running','stages':[]}
    def save():
        p=status.with_suffix('.partial');p.write_text(json.dumps(info,indent=2));p.replace(status)
    def stage(name,cmd):
        info['stage']=name;save();print('STAGE',name,flush=True)
        t=time.perf_counter();subprocess.run(cmd,env=env,check=True)
        info['stages'].append({'stage':name,'seconds':time.perf_counter()-t});save()
    inhibitor=subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())]) if sys.platform=='darwin' else None
    try:
        stage('prepare',[sys.executable,'scripts/prepare_adaptation1000.py'])
        stage('train_and_synthetic_evaluation',[sys.executable,'-m','scripts.pilot_adaptation','--config','configs/shape-adaptation-1000.json','--out',str(out)])
        selected=json.loads((out/'selected-run.json').read_text())
        stage('human_drawing_evaluation',[sys.executable,'scripts/benchmark_opensketch.py','--weights',selected['checkpoint'],'--out','runs/opensketch-adapted1000-v1','--device','mps'])
        stage('comparison_and_figures',[sys.executable,'scripts/report_adaptation1000.py','figures'])
        stage('pdf',[str(runtime/'python/bin/python3'),'scripts/report_adaptation1000.py','pdf'])
        render=root/'tmp/pdfs/adaptation1000';render.mkdir(parents=True,exist_ok=True)
        stage('render',[str(runtime/'bin/override/pdftoppm'),'-scale-to','1100','-png','output/pdf/vggt-1000-object-adaptation-report.pdf',str(render/'page')])
        info.update(status='complete',stage='ready_for_visual_review',completed_at=datetime.now(timezone.utc).isoformat());save()
        print('COMPLETE 1000-object experiment and PDF',flush=True)
    except BaseException as e:
        info.update(status='failed',error=f'{type(e).__name__}: {e}');save();raise
    finally:
        if inhibitor is not None:inhibitor.terminate()


if __name__=='__main__':main()
