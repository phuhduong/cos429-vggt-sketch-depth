import numpy as np
import torch
from sketch_depth.model import geometry_loss, upstream, train_forward, select_parameters
from sketch_depth.data import SketchDataset
from sketch_depth.geometry import transform


def test_camera_loss_and_gradients():
    upstream()
    from vggt.utils.pose_enc import extri_intri_to_pose_encoding
    ext=torch.eye(4)[None,None,:3].repeat(1,2,1,1);ext[0,1,0,3]=.3
    k=torch.tensor([[30.,0,14],[0,30,14],[0,0,1]])[None,None].repeat(1,2,1,1)
    batch={'extrinsics':ext,'intrinsics':k,'images':torch.zeros(1,2,3,28,28),'point_masks':torch.ones(1,2,28,28,dtype=torch.bool)}
    gt=extri_intri_to_pose_encoding(ext,k,(28,28))
    pred=(gt+.02).detach().requires_grad_()
    loss,terms=geometry_loss({'pose_enc_list':[pred]},batch,'camera')
    assert loss.item()==terms['loss_camera'] and loss.item()>0
    loss.backward();assert pred.grad.abs().sum()>0
    zero,_=geometry_loss({'pose_enc_list':[gt]},batch,'camera');assert zero.item()<1e-7


def test_reference_camera_normalization_on_real_pair():
    # Uses public prepared geometry when available, otherwise unit loss test still runs.
    from pathlib import Path
    import pytest
    path=Path('data/datasets/shape-adaptation-500-v1')
    if not path.exists():pytest.skip('Prepared real data not installed')
    s=SketchDataset('data',path,'test',views=2,verify=False)[0]
    np.testing.assert_allclose(s['extrinsics'][0],np.eye(4)[:3],atol=1e-6)
    e=np.eye(4);e[:3]=s['extrinsics'][1]
    p=transform(s['world_points'][1].numpy(),e)
    mask=s['point_masks'][1].numpy()
    np.testing.assert_allclose(p[...,2][mask],s['depths'][1].numpy()[mask],atol=1e-5)


def test_camera_forward_supervises_only_selected_head():
    class Camera(torch.nn.Module):
        def __init__(self):super().__init__();self.layer=torch.nn.Linear(4,9)
        def forward(self,tokens):return [self.layer(tokens)]
    class Aggregator(torch.nn.Module):
        def __init__(self):super().__init__();self.layer=torch.nn.Linear(3,4)
        def forward(self,images):return self.layer(images.mean((-2,-1))),0
    model=torch.nn.Module();model.aggregator=Aggregator();model.camera_head=Camera()
    model.depth_head=torch.nn.Linear(4,1)
    select_parameters(model,'camera')
    result=train_forward(model,torch.randn(1,2,3,28,28),'camera')
    result['pose_enc'].sum().backward()
    assert model.camera_head.layer.weight.grad is not None
    assert all(p.grad is None for p in model.aggregator.parameters())
    assert all(p.grad is None for p in model.depth_head.parameters())
