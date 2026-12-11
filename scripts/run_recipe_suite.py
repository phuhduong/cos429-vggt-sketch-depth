"""Run six schedule/confidence ablations serially on MPS with resumable stages."""
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from scripts.geometry_suite_arm import write

OUT=Path('runs/recipe-suite')
CONFIGS=Path('configs/recipe-suite')
NAMES=[f'{mode}-{variant}' for mode in ('depth','point') for variant in ('schedule','no-confidence','both')]


def main():
    root=Path(__file__).resolve().parents[1];os.chdir(root);OUT.mkdir(parents=True,exist_ok=True)
    own=(OUT/'queue.lock').open('a');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan={'arms':{name:json.loads((CONFIGS/(name+'.json')).read_text()) for name in NAMES},
          'control':'runs/informative-suite/{depth,point}-lr1e-05',
          'selection':'Final epoch for every arm. No evaluation-based checkpoint selection.',
          'schedule':'125 warmup updates from 1e-8 to 1e-5; 2375 cosine updates down to 1e-8.',
          'loss':'confidence=false excludes loss_conf_* only; loss_reg_* and loss_grad_* unchanged.'}
    pp=OUT/'plan.json'
    if pp.exists() and json.loads(pp.read_text())!=plan:raise ValueError('Suite plan changed')
    write(pp,plan)
    info={'pid':os.getpid(),'status':'running','stage':'initializing','started_at':datetime.now(timezone.utc).isoformat(),'stages':[],'failures':[]}
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MPLCONFIGDIR':str(root/'tmp/matplotlib'),'PYTHONWARNINGS':'ignore::FutureWarning'}
    def save():write(OUT/'job.json',info)
    def stage(name,cmd):
        info['stage']=name;save();print('STAGE',name,flush=True);start=time.perf_counter()
        with (OUT/(name+'.log')).open('a') as log:
            result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        info['stages'].append({'name':name,'exit_code':result.returncode,'seconds':time.perf_counter()-start});save()
        if result.returncode:raise RuntimeError(f'{name} failed; see {OUT/(name+".log")}')
    def report():stage('report',[sys.executable,'-m','scripts.report_recipe_suite'])
    locks=[];inhibitor=subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())]) if sys.platform=='darwin' else None
    try:
        for previous in ('informative-suite','geometry-suite'):
            lock=Path('runs',previous,'queue.lock').open('a');locks.append(lock)
            info['stage']='waiting_for_'+previous;save()
            while True:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:time.sleep(20)
        stage('dataset_audit',[sys.executable,'-m','scripts.validate_informative_data'])
        report()
        for name in NAMES:
            config=CONFIGS/(name+'.json');arm=OUT/name
            try:
                stage(name+'_train',[sys.executable,'-m','scripts.informative_train','--config',str(config),'--out',str(arm)])
                checkpoint=json.loads((arm/'selected-run.json').read_text())['checkpoint']
                stage(name+'_verify',[sys.executable,'-m','scripts.verify_suite_weights','--config',str(config),'--weights',checkpoint,'--out',str(arm/'weight-verification.json')])
                stage(name+'_evaluate',[sys.executable,'-m','scripts.informative_arm','--config',str(config),'--out',str(arm)])
                hp=arm/'human/results.json'
                if not hp.exists() or not json.loads(hp.read_text()).get('complete'):
                    stage(name+'_human',[sys.executable,'scripts/benchmark_opensketch.py','--weights',checkpoint,'--out',str(hp.parent),'--device','mps'])
                for path in (arm/'results.json',hp):
                    if not json.loads(path.read_text()).get('complete'):raise RuntimeError(f'Incomplete evaluation {path}')
                if (arm/'failure.json').exists():(arm/'failure.json').unlink()
            except Exception as err:
                failure={'experiment':name,'error':str(err)};info['failures'].append(failure);write(arm/'failure.json',failure);save()
                print('FAILED',failure,flush=True)
            report()
        report()
        info.update(status='incomplete' if info['failures'] else 'complete',stage='finished',finished_at=datetime.now(timezone.utc).isoformat());save()
    except BaseException as err:
        info.update(status='failed',error=f'{type(err).__name__}: {err}');save();raise
    finally:
        if inhibitor:inhibitor.terminate()
        for lock in locks:lock.close()

if __name__=='__main__':main()
