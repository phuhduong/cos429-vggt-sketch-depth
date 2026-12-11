import json
import torch
import pytest
from test_pipeline import dataset, TinyModel
from sketch_depth.data import SketchDataset
from sketch_depth.model import train_forward, geometry_loss
from sketch_depth.schedules import learning_rate


def test_warmup_cosine_endpoints_and_direction():
    rates=[learning_rate(1e-5,i,2500,'warmup_cosine') for i in range(2500)]
    assert rates[0]==pytest.approx(1e-8)
    assert rates[124]==pytest.approx(1e-5)
    assert rates[125]==pytest.approx(1e-5)
    assert rates[-1]==pytest.approx(1e-8)
    assert all(a<=b for a,b in zip(rates[:124],rates[1:125]))
    assert all(a>=b for a,b in zip(rates[125:-1],rates[126:]))


@pytest.mark.parametrize('mode',['depth','point'])
def test_no_confidence_retains_regression_and_spatial_loss(dataset,mode):
    root,version=dataset;sample=SketchDataset(root,version,'train',size=28,views=1)[0]
    batch={k:v[None] for k,v in sample.items() if torch.is_tensor(v)}
    model=TinyModel();pred=train_forward(model,batch['images'],mode)
    key='depth_conf' if mode=='depth' else 'world_points_conf'
    pred[key]=pred[key].detach().requires_grad_(True)
    loss,terms=geometry_loss(pred,batch,mode,confidence_loss=False)
    assert float(loss)==pytest.approx(terms['loss_reg_'+mode]+terms['loss_grad_'+mode])
    loss.backward();assert pred[key].grad is None
    pred2={k:v.detach() for k,v in pred.items()};pred2[key]=pred2[key]*100
    altered,_=geometry_loss(pred2,batch,mode,confidence_loss=False)
    assert float(altered)==pytest.approx(float(loss))
    original,terms=geometry_loss(pred2,batch,mode)
    assert float(original)==pytest.approx(sum(terms.values()))


def test_scheduled_no_confidence_resume_is_exact(dataset,tmp_path,monkeypatch):
    import sketch_depth.train as training
    root,version=dataset
    def factory(weights,device):
        model=TinyModel()
        if weights!='pretrained':model.load_state_dict(torch.load(weights,weights_only=True)['model'],strict=False)
        return model.to(device)
    monkeypatch.setattr(training,'load_model',factory)
    cfg={'dataset':str(version),'root':str(root),'runs':str(tmp_path/'full'),'mode':'depth',
         'epochs':2,'size':28,'views':'mixed','device':'cpu','grad_accum':2,'checkpoint_every':2,
         'lr_schedule':'warmup_cosine','confidence_loss':False}
    full=training.train(cfg);save=training.save_checkpoint
    def interrupt(path,state):
        save(path,state)
        if path.name=='latest.pt':raise RuntimeError('interruption')
    monkeypatch.setattr(training,'save_checkpoint',interrupt)
    with pytest.raises(RuntimeError,match='interruption'):
        training.train({**cfg,'runs':str(tmp_path/'partial')})
    resume=next((tmp_path/'partial').glob('*/latest.pt'))
    monkeypatch.setattr(training,'save_checkpoint',save)
    with pytest.raises(ValueError,match='Resume requires'):
        training.train({**cfg,'resume':str(resume),'epochs':3})
    continued=training.train({**cfg,'runs':str(tmp_path/'continued'),'resume':str(resume)})
    a=torch.load(full/'last.pt',weights_only=True);b=torch.load(continued/'last.pt',weights_only=True)
    for k in a['model']:torch.testing.assert_close(a['model'][k],b['model'][k],rtol=0,atol=0)
    rows=[json.loads(s) for s in (continued/'metrics.jsonl').read_text().splitlines()]
    assert [r for r in rows if 'lr' in r][-1]['lr']==pytest.approx(1e-8)
