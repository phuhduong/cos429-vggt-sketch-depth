"""Isolated VGGT timing run. Never saves or overwrites experiment checkpoints."""
import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from sketch_depth.data import SketchDataset
from sketch_depth.evaluate import score_sample
from sketch_depth.model import load_model, select_parameters, train_forward, geometry_loss, VGGT_COMMIT
from sketch_depth.train import single_sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--precision', choices=['fp32','bf16'], default='bf16')
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.precision == 'bf16' and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('BF16 benchmark requires supported CUDA GPU')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    def sync():
        if device.type == 'cuda': torch.cuda.synchronize()
        elif device.type == 'mps': torch.mps.synchronize()
    def context():
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.precision=='bf16')
    def stats(times):
        return {'mean_seconds':float(np.mean(times)), 'median_seconds':float(np.median(times)),
                'p95_seconds':float(np.quantile(times,.95)), 'count':len(times)}
    def reset_peak():
        if device.type == 'cuda': torch.cuda.reset_peak_memory_stats()
    def peak():
        return torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    version = 'data/datasets/adroit-timing-18-v1'
    report = {'status':'running', 'torch':str(torch.__version__), 'cuda':torch.version.cuda,
              'device':str(device), 'gpu':torch.cuda.get_device_name() if device.type=='cuda' else platform.processor(),
              'precision':args.precision, 'seed':20261207, 'upstream_commit':VGGT_COMMIT,
              'size':518, 'batch_size':1, 'cpu_threads':1, 'warmup_steps':args.warmup,
              'steps':args.steps, 'training':{}, 'evaluation':{},
              'note':'Timing subset only. Data loading included; environment/model setup, checkpoint saves and epoch validation excluded. BF16 applies to backbone; training heads remain FP32.'}
    def save():
        out.write_text(json.dumps(report, indent=2, allow_nan=False))
    ds = SketchDataset('data', version, 'train', size=518, views=1, training=True)
    report['dataset_hash'] = ds.info['version_hash']
    report['asset_hash'] = ds.asset_hash
    report['train_ids'] = [r['object_id'] for r in ds.rows]
    save()
    # Pretrained eval occurs before any updates, with both dense heads and camera head.
    model = load_model('pretrained', device).eval()
    for views in [1,2]:
        eds = SketchDataset('data', version, 'validation', size=518, views=views)
        with torch.inference_mode():
            for i in range(args.warmup):
                x = eds[i % len(eds)]['images'].unsqueeze(0).to(device)
                with context(): warm = model(x)
                del warm, x
            sync()
            reset_peak()
            forward_times, end_to_end_times, scores = [], [], []
            for i in range(len(eds)):
                sync(); start = time.perf_counter()
                sample = eds[i]
                x = sample['images'].unsqueeze(0).to(device)
                sync(); forward_start = time.perf_counter()
                with context(): pred = model(x)
                sync(); forward_times.append(time.perf_counter()-forward_start)
                pred = {k:v.float().cpu().numpy()[0] for k,v in pred.items() if torch.is_tensor(v)}
                scores.append({source:score_sample(pred,sample,'median',source)['absrel'] for source in ['depth','point']})
                sync(); end_to_end_times.append(time.perf_counter()-start)
                del pred,x
        report['evaluation'][str(views)] = {'forward':stats(forward_times), 'load_predict_score':stats(end_to_end_times),
                    'peak_gpu_gib':peak(), 'validation_ids':[r['object_id'] for r in eds.rows], 'absrel_smoke_checks':scores}
        save(); print('EVAL', views, report['evaluation'][str(views)], flush=True)
    del model
    gc.collect()
    if device.type=='cuda': torch.cuda.empty_cache()
    for mode in ['depth','point']:
        torch.manual_seed(20261207)
        model = load_model('pretrained', device)
        select_parameters(model, mode)
        model.train()
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters,lr=1e-5,weight_decay=.01)
        times, losses = [], []
        reset_peak()
        for step in range(args.warmup + args.steps):
            sync(); start = time.perf_counter()
            batch = single_sample([ds[step % len(ds)]])
            batch = {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}
            with context():
                pred = train_forward(model,batch['images'],mode)
                loss,_ = geometry_loss(pred,batch,mode,confidence_loss=False)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            sync(); elapsed = time.perf_counter()-start
            if step>=args.warmup:
                times.append(elapsed); losses.append(float(loss.detach()))
            del batch,pred,loss
            if step % 25 == 0: print('TRAIN',mode,step,elapsed,flush=True)
        report['training'][mode] = {**stats(times), 'peak_gpu_gib':peak(), 'initial_measured_loss':losses[0],
                                   'final_loss':losses[-1], 'projected_2500_update_minutes':2500*np.mean(times)/60,
                                   'confidence_loss':False, 'lr':1e-5, 'weight_decay':.01}
        save(); print('TRAIN RESULT',mode,report['training'][mode],flush=True)
        del model,optimizer,parameters
        gc.collect()
        if device.type=='cuda': torch.cuda.empty_cache()
    report['status']='complete'
    report['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save()

if __name__=='__main__': main()
