# AI-generated verification. Tiny models test plumbing, never scientific model quality.
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from sketch_depth.geometry import evaluate_geometry, unproject, reprojection_check
from sketch_depth.manifests import assign_splits, load_version, save_version
from sketch_depth.source import prepare_object
from sketch_depth.data import SketchDataset
from sketch_depth.model import select_parameters, train_forward, geometry_loss


def row(i):
    return {"object_id": f"object{i}", "source_id": f"0/{i}", "category": "test-fixture",
            "split": "train", "views": "00000;00003", "notes": "TEST FIXTURE ONLY"}


@pytest.fixture
def dataset(tmp_path):
    import cv2
    root = tmp_path / "data"
    rows = [row(i) for i in range(10)]
    for r in rows:
        for v in ("00000", "00003"):
            d = root / "raw" / r["source_id"] / "campos_512_v4" / v
            d.mkdir(parents=True)
            meta = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1], "origin": [0, 0, -2]}
            (d / f"{v}.json").write_text(json.dumps(meta))
            rgb = np.full((28, 28, 3), 255, np.uint8)
            rgb[3:25, 3:25] = 100
            Image.fromarray(rgb).save(d / f"{v}.png")
            nd = np.zeros((28, 28, 4), np.float32)
            nd[3:25, 3:25, 3] = 2
            assert cv2.imwrite(str(d / f"{v}_nd.exr"), nd)
        prepare_object(root, r)
    version = save_version(root / "datasets", "v1", assign_splits(rows))
    return root, version


def test_object_splits_and_immutable_version(tmp_path):
    rows = assign_splits([row(i) for i in range(20)])
    assert [sum(r["split"] == s for r in rows) for s in ("train", "validation", "test")] == [14, 2, 4]
    assert rows == assign_splits([row(i) for i in range(20)])
    version = save_version(tmp_path, "v1", rows)
    assert load_version(version)[0] == sorted(rows, key=lambda r: r["object_id"])
    with pytest.raises(FileExistsError):
        save_version(tmp_path, "v1", rows)
    with pytest.raises(ValueError, match="Duplicate"):
        save_version(tmp_path, "bad", rows + [dict(rows[0], split="test")])
    (version / "objects.csv").write_text((version / "objects.csv").read_text().replace("train", "test", 1))
    with pytest.raises(ValueError, match="changed"):
        load_version(version)


def test_both_scale_protocols_and_failure_handling():
    d = np.linspace(1, 2, 400).reshape(20, 20)
    k = np.array([[20., 0, 10], [0, 20, 10], [0, 0, 1]])
    p = unproject(d, k)
    mask = np.ones_like(d, bool)
    for protocol in ("median", "known_distance"):
        result = evaluate_geometry(d / 7, p / 7, d, p, mask, protocol)
        assert result["depth_scale"] == pytest.approx(7, rel=1e-6)
        assert result["absrel"] < 1e-6
        assert result["point_l2_render_units"] < 1e-6
        assert result["pixels"] == (398 if protocol == "known_distance" else 400)
    bad = d.copy()
    bad[1, 1] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        evaluate_geometry(bad, p, d, p, mask, "median")
    with pytest.raises(ValueError, match="collapsed"):
        evaluate_geometry(d, np.ones_like(p), d, p, mask, "known_distance")


def test_reprojection_and_normalization(dataset):
    root, version = dataset
    ds = SketchDataset(root, version, "train", size=28, views=2)
    sample = ds[0]
    assert sample["images"].shape == (2, 3, 28, 28)
    assert sample["depths"].shape == (2, 28, 28)
    p = sample["world_points"].numpy()
    mask = sample["point_masks"].numpy()
    assert np.linalg.norm(p[mask], axis=-1).mean() == pytest.approx(1, abs=1e-6)
    np.testing.assert_allclose(p[0, ..., 2][mask[0]], sample["depths"][0].numpy()[mask[0]], atol=1e-6)
    d = sample["reference_depth"][0].numpy()
    k, pose = sample["intrinsics"][0].numpy(), sample["c2w"][0].numpy()
    assert reprojection_check(d, mask[0], k, pose, d, mask[0], k, pose)["passes"]
    assert not reprojection_check(d, mask[0], k, pose, d * .5, mask[0], k, pose)["passes"]
    # Corrupt an asset and verify the loader refuses silently changed input data.
    rec = ds.indices[ds.rows[0]["object_id"]]["views"]["00000"]
    with (root / rec["rgb"]).open("ab") as f:
        f.write(b"modified")
    with pytest.raises(ValueError, match="Changed raw asset"):
        SketchDataset(root, version, "train", size=28)


class TinyAggregator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 1)

    def forward(self, images):
        b, s, c, h, w = images.shape
        return self.conv(images.reshape(b*s, c, h, w)).reshape(b, s, 4, h, w), 0


class TinyHead(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.conv = torch.nn.Conv2d(4, channels + 1, 1)

    def forward(self, tokens, images, patch_start_idx):
        b, s, c, h, w = tokens.shape
        out = self.conv(tokens.reshape(b*s, c, h, w)).reshape(b, s, self.channels + 1, h, w).permute(0, 1, 3, 4, 2)
        if self.channels == 1:
            value = out[..., :1].exp()
        else:
            y, x = torch.meshgrid(torch.linspace(-.3, .3, h), torch.linspace(-.3, .3, w), indexing="ij")
            value = torch.stack([x + out[..., 0] * .01, y + out[..., 1] * .01, out[..., 2].exp()], -1)
        return value, out[..., -1].exp() + 1


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.aggregator = TinyAggregator()
        self.depth_head, self.point_head = TinyHead(1), TinyHead(3)

    def forward(self, images):
        out = train_forward(self, images, "joint")
        b, s = images.shape[:2]
        pose = torch.zeros(b, s, 9)
        pose[..., 6] = 1
        pose[..., 7:] = .69115
        out["pose_enc"] = pose
        return out


@pytest.mark.parametrize("mode", ["depth", "point", "joint"])
def test_official_loss_updates_only_selected_heads(dataset, mode):
    root, version = dataset
    sample = SketchDataset(root, version, "train", size=28, views=2)[0]
    batch = {k: v[None] for k, v in sample.items() if torch.is_tensor(v)}
    model = TinyModel()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    names = select_parameters(model, mode)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
    loss, _ = geometry_loss(train_forward(model, batch["images"], mode), batch, mode)
    loss.backward()
    opt.step()
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert changed and changed <= set(names)
    assert not any(k.startswith("aggregator") for k in changed)
    with pytest.raises(ValueError, match="matched no"):
        select_parameters(model, mode, ["nonexistent.*"])


def test_training_checkpoint_resume_eval(dataset, tmp_path, monkeypatch):
    import sketch_depth.train as training
    from sketch_depth.evaluate import evaluate
    root, version = dataset

    def factory(weights, device):
        model = TinyModel()
        if weights != "pretrained":
            model.load_state_dict(torch.load(weights, weights_only=True)["model"], strict=False)
        return model.to(device)

    monkeypatch.setattr(training, "load_model", factory)
    cfg = {"dataset": str(version), "root": str(root), "runs": str(tmp_path / "runs"),
           "mode": "joint", "epochs": 1, "size": 28, "views": "mixed", "device": "cpu", "grad_accum": 3}
    run = training.train(cfg)
    state = torch.load(run / "last.pt", weights_only=True)
    assert state["epoch"] == 0 and state["step"] == 7
    assert (run / "best.pt").exists()
    resumed = training.train({**cfg, "resume": str(run / "last.pt"), "epochs": 2})
    assert torch.load(resumed / "last.pt", weights_only=True)["step"] == 14
    with pytest.raises(ValueError, match="Resume requires"):
        training.train({**cfg, "resume": str(run / "last.pt"), "lr": .1})
    report = evaluate(factory(str(resumed / "best.pt"), "cpu"), root, version, torch.device("cpu"), tmp_path / "eval", size=28, k=1)
    assert len(report["records"]) == 16  # 2 objects x 2 views x 2 geometry outputs x 2 protocols
    assert all(len(rows) == 1 for rows in report["worst"].values())
    assert all(group["objects"] == 2 for group in report["summary"].values())


def test_browser_curation_persists_new_version(dataset, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    root, version = dataset
    monkeypatch.setenv("SKETCH_DATA_ROOT", str(root))
    monkeypatch.setenv("SKETCH_RUNS_ROOT", str(tmp_path / "runs"))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert len(app.tabs) == 5
    app.radio(key="label_v1_object0").set_value("excluded").run()
    app.button(key="apply_object0").click().run()
    assert app.session_state["draft"][0]["split"] == "excluded"
    app.selectbox(key="curate_object").set_value("object5").run()
    next(b for b in app.button if b.label == "Next →").click().run()
    assert app.selectbox(key="curate_object").value == "object6"
    next(b for b in app.button if b.label == "← Previous").click().run()
    assert app.selectbox(key="curate_object").value == "object5"
    next(b for b in app.button if b.label == "Freeze draft → new CSV version").click().run()
    assert not app.exception
    saved, child = load_version(root / "datasets" / "v1-review-v2")
    assert saved[0]["split"] == "excluded"
    original, parent = load_version(version)
    assert original[0]["split"] != "excluded"
    assert child["parent"] == parent["version_hash"]


def test_three_four_view_nested_inputs(dataset):
    import shutil
    root,version=dataset
    rows,_=load_version(version)
    for r in rows:
        r['views']='00000;00003;00001;00002'
        base=root/'raw'/r['source_id']/'campos_512_v4'
        for view in ('00001','00002'):
            (base/view).mkdir()
            for suffix in ('.png','.json','_nd.exr'):
                shutil.copyfile(base/'00000'/f'00000{suffix}',base/view/f'{view}{suffix}')
        prepare_object(root,r)
    extended=save_version(root/'datasets','four-view',rows)
    samples={v:SketchDataset(root,extended,'test',size=28,views=v)[0] for v in (1,2,3,4)}
    for v,s in samples.items():
        assert len(s['view_ids'])==v
        assert s['images'].shape==(v,3,28,28)
        assert s['view_ids']==['00000','00003','00001','00002'][:v]
        assert torch.equal(s['reference_depth'][0],samples[1]['reference_depth'][0])
    with pytest.raises(ValueError,match='require >=4'):
        SketchDataset(root,version,'test',size=28,views=4)
    with pytest.raises(ValueError,match='evaluation-only'):
        SketchDataset(root,extended,'train',size=28,views=4,training=True)


def test_summary_tracks_extrema_and_failures():
    from sketch_depth.evaluate import summarize
    rows=[{'source':'depth','protocol':'median','views':4,'object_id':str(i),'absrel':v,'rmse_render_units':v,'point_l2_render_units':v}
          for i,v in enumerate([.1,.2,.9])]
    s=summarize(rows)['depth/median/4view']
    assert s['min_absrel_valid']==.1 and s['max_absrel_valid']==.9
    assert s['min_object_id']=='0' and s['max_object_id']=='2'
    assert s['median_absrel_valid']==.2
    s=summarize(rows+[{'source':'depth','protocol':'median','views':4,'object_id':'bad','error':'invalid'}])['depth/median/4view']
    assert s['failures']==1 and s['absrel'] is None and s['valid_objects']==3


def test_training_preserves_sparse_aggregator_stage_indices():
    class SparseAggregator(torch.nn.Module):
        def forward(self,images):
            return [None,images.to(torch.float16),None,images.to(torch.float16)],1
    class SparseHead(torch.nn.Module):
        def forward(self,tokens,images,patch_start_idx):
            assert len(tokens)==4 and tokens[0] is None and tokens[2] is None
            assert tokens[1].dtype==torch.float32 and patch_start_idx==1
            return tokens[3],tokens[1]
    model=torch.nn.Module()
    model.aggregator=SparseAggregator();model.depth_head=SparseHead()
    result=train_forward(model,torch.ones(1,1,3,4,4),'depth')
    assert result['depth'].shape==(1,1,3,4,4)


def test_mid_epoch_resume_matches_uninterrupted_training(dataset,tmp_path,monkeypatch):
    import sketch_depth.train as training
    root,version=dataset
    def factory(weights,device):
        model=TinyModel()
        if weights!='pretrained':model.load_state_dict(torch.load(weights,weights_only=True)['model'],strict=False)
        return model.to(device)
    monkeypatch.setattr(training,'load_model',factory)
    cfg={'dataset':str(version),'root':str(root),'runs':str(tmp_path/'full'),'mode':'depth',
         'epochs':2,'size':28,'views':'mixed','device':'cpu','grad_accum':2,'checkpoint_every':2}
    full=training.train(cfg)
    original=training.save_checkpoint
    def interrupt(path,state):
        original(path,state)
        if Path(path).name=='latest.pt':raise RuntimeError('simulated interruption')
    monkeypatch.setattr(training,'save_checkpoint',interrupt)
    interrupted=tmp_path/'interrupted'
    with pytest.raises(RuntimeError,match='simulated interruption'):
        training.train({**cfg,'runs':str(interrupted)})
    resume=next(interrupted.glob('*/latest.pt'))
    state=torch.load(resume,weights_only=True)
    assert state['step']==2 and state['next_epoch']==0 and state['next_batch']==2
    monkeypatch.setattr(training,'save_checkpoint',original)
    continued=training.train({**cfg,'runs':str(tmp_path/'continued'),'resume':str(resume)})
    a=torch.load(full/'last.pt',weights_only=True);b=torch.load(continued/'last.pt',weights_only=True)
    assert a['step']==b['step']==14
    for name in a['model']:
        torch.testing.assert_close(a['model'][name],b['model'][name],rtol=0,atol=0)


def test_head_only_checkpoint_saves_trained_head_and_restores_full_model(dataset,tmp_path,monkeypatch):
    import sketch_depth.train as training
    from sketch_depth.model import TRAINED_ONLY,restore_trained
    root,version=dataset
    weights=tmp_path/'base';weights.mkdir();(weights/'model.safetensors').write_bytes(b'stand-in base weights')
    monkeypatch.setenv('VGGT_WEIGHTS',str(weights))
    def factory(w,device):
        model=TinyModel()
        if w!='pretrained':model.load_state_dict(torch.load(w,weights_only=True)['model'],strict=False)
        return model.to(device)
    monkeypatch.setattr(training,'load_model',factory)
    cfg={'dataset':str(version),'root':str(root),'runs':str(tmp_path/'runs'),'mode':'depth','epochs':1,'size':28,
         'views':'mixed','device':'cpu','seed':7}
    run=training.train(cfg)
    state=torch.load(run/'last.pt',weights_only=True)
    assert state['weights_format']==TRAINED_ONLY and state['base']['weights']=='pretrained'
    assert state['model'] and all(k.startswith('depth_head.') for k in state['model'])
    torch.manual_seed(7);base=TinyModel().state_dict()
    assert any(not torch.equal(v,base[k]) for k,v in state['model'].items())
    def load_base(spec):
        torch.manual_seed(7);return TinyModel()
    restored=restore_trained(state,load_base).state_dict()
    for k,v in restored.items():
        torch.testing.assert_close(v,state['model'][k] if k in state['model'] else base[k],rtol=0,atol=0)
    full=training.train({**cfg,'runs':str(tmp_path/'full'),'save_weights':'full'})
    assert set(torch.load(full/'last.pt',weights_only=True)['model'])==set(base)
    (weights/'model.safetensors').write_bytes(b'different base weights')
    with pytest.raises(ValueError,match='do not match'):
        restore_trained(state,load_base)


def test_update_budget_loss_weights_and_style_mixing(dataset,tmp_path,monkeypatch):
    import sketch_depth.train as training
    from sketch_depth.model import depth_normal_loss
    root,version=dataset
    def factory(w,device):
        model=TinyModel()
        if w!='pretrained':model.load_state_dict(torch.load(w,weights_only=True)['model'],strict=False)
        return model.to(device)
    monkeypatch.setattr(training,'load_model',factory)
    cfg={'dataset':str(version),'root':str(root),'runs':str(tmp_path/'runs'),'mode':'depth','epochs':3,'size':28,
         'views':1,'device':'cpu','max_updates':5,'grad_weight':2.,'normal_weight':.5,'canny_fraction':.5,'save_best':False}
    run=training.train(cfg)
    state=torch.load(run/'last.pt',weights_only=True)
    n=len(SketchDataset(root,version,'train',size=28))
    assert state['step']==5 and state['epoch']==-(-5//n)-1 and not (run/'best.pt').exists()
    rows=[json.loads(s) for s in (run/'metrics.jsonl').read_text().splitlines()]
    assert max(r['step'] for r in rows)==5 and all('loss_depth_normal' in r for r in rows if 'train/loss' in r)
    with pytest.raises(ValueError,match='max_updates'):
        training.train({**cfg,'max_updates':10_000})
    # Normals are invariant to global depth scale and zero for the reference itself.
    s=SketchDataset(root,version,'train',size=28)[0]
    batch={k:v[None] for k,v in s.items() if torch.is_tensor(v)}
    pred={'depth':batch['depths'][...,None].float()*3}
    assert float(depth_normal_loss(pred,batch))==pytest.approx(0,abs=1e-5)
    # Style mixing: canny_fraction=1 replaces every drawing; 0 keeps the dataset's own inputs.
    plain=SketchDataset(root,version,'train',size=28,training=True)[0]['images']
    mixed=SketchDataset(root,version,'train',size=28,training=True,canny_fraction=1.)[0]['images']
    assert torch.equal(plain,mixed)  # this fixture has no drawing cache, so both are Canny
    with pytest.raises(ValueError,match='training-only'):
        SketchDataset(root,version,'test',size=28,canny_fraction=.5)
