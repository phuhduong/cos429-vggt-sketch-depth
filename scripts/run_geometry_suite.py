"""Serial local queue: respect the active 1,000-object job; resume all remaining arms."""
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path
from scripts.geometry_suite_arm import write


def alive(pid):
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False


def main():
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    out=root/'runs/geometry-suite';out.mkdir(parents=True,exist_ok=True)
    lock=(out/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=json.loads((out/'plan.json').read_text())
    runtime=Path(os.environ.get('CODEX_RUNTIME_DEPS', Path.home() / '.cache/codex-runtimes/codex-primary-runtime/dependencies'))
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MPLCONFIGDIR':str(root/'tmp/matplotlib'),
         'FONTCONFIG_FILE':str(root/'tmp/fonts.conf'),'PYTHONWARNINGS':'ignore::FutureWarning'}
    info={'pid':os.getpid(),'status':'running','started_at':datetime.now(timezone.utc).isoformat(),'plan_version':plan['version'],'stages':[],'failures':[]}
    def save():write(out/'job.json',info)
    def stage(name,cmd):
        info['stage']=name;save();print('STAGE',name,flush=True)
        started=time.perf_counter()
        with (out/(name.replace('/','-')+'.log')).open('a') as log:
            result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        info['stages'].append({'stage':name,'exit_code':result.returncode,'seconds':time.perf_counter()-started});save()
        if result.returncode:raise RuntimeError(f'{name} failed ({result.returncode}); see its log')
    def report():
        stage('report_figures',[sys.executable,'scripts/report_geometry_suite.py','figures'])
        stage('report_pdf',[str(runtime/'python/bin/python3'),'scripts/report_geometry_suite.py','pdf'])
        complete=json.loads((out/'report-data.json').read_text())['complete']
        name='vggt-ten-experiment-report' if complete else 'vggt-geometry-diagnostics-interim'
        render=root/'tmp/pdfs/geometry-suite'/name;render.mkdir(parents=True,exist_ok=True)
        stage('report_render',[str(runtime/'bin/override/pdftoppm'),'-scale-to','1100','-png',f'output/pdf/{name}.pdf',str(render/'page')])
    inhibitor=subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())]) if sys.platform=='darwin' else None
    try:
        info['stage']='waiting_for_existing_1000_job';save()
        current=root/'runs/shape-adaptation-1000/job.json'
        while current.exists():
            state=json.loads(current.read_text())
            if state['status']!='running' or not alive(state['pid']):break
            info['waiting_on']={'pid':state['pid'],'stage':state.get('stage'),'checked_at':datetime.now(timezone.utc).isoformat()};save()
            time.sleep(30)
        if not (out/'diagnostics/results.json').exists():
            stage('diagnostics',[sys.executable,'scripts/diagnose_reprojection.py'])
        # Reuse E06 first, then execute five new 500-object conditions sequentially.
        arms=sorted(plan['experiments'][4:],key=lambda e:(e['id']!='e06',e['id']))
        for e in arms:
            arm=out/f"{e['id']}-{e['name']}";arm.mkdir(exist_ok=True)
            try:
                cmd=[sys.executable,'-m','scripts.geometry_suite_arm','--config',e['config'],'--out',str(arm)]
                if e['id']=='e06':
                    selected=json.loads((root/'runs/shape-adaptation-1000/selected-run.json').read_text())
                    write(arm/'selected-run.json',selected);cmd+=['--weights',selected['checkpoint']]
                stage(e['id']+'_train_evaluate',cmd)
                selected=json.loads((arm/'selected-run.json').read_text())
                stage(e['id']+'_verify_weights',[sys.executable,'-m','scripts.verify_suite_weights','--config',e['config'],
                    '--weights',selected['checkpoint'],'--out',str(arm/'weight-verification.json')])
                human=root/'runs/opensketch-adapted1000-v1' if e['id']=='e06' else arm/'human'
                if not (human/'results.json').exists() or not json.loads((human/'results.json').read_text())['complete']:
                    stage(e['id']+'_human',[sys.executable,'scripts/benchmark_opensketch.py','--weights',selected['checkpoint'],
                        '--out',str(human),'--device','mps'])
                if (arm/'failure.json').exists():(arm/'failure.json').unlink()
            except Exception as err:
                failure={'experiment':e['id'],'error':str(err),'time':datetime.now(timezone.utc).isoformat()}
                write(arm/'failure.json',failure);info['failures'].append(failure);save();print(failure,flush=True)
            try:report()
            except Exception as err:
                info['failures'].append({'report_after':e['id'],'error':str(err)});save()
        report()
        complete=json.loads((out/'report-data.json').read_text())['complete'] and not info['failures']
        info.update(status='complete' if complete else 'incomplete',stage='ready_for_visual_review',finished_at=datetime.now(timezone.utc).isoformat());save()
        print('SUITE FINISHED',info['status'],flush=True)
    except BaseException as err:
        info.update(status='failed',error=str(err));save();raise
    finally:
        if inhibitor is not None:inhibitor.terminate()


if __name__=='__main__':main()
