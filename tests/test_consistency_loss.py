import pytest
import torch
from sketch_depth.model import depth_point_consistency


def test_consistency_matches_pinhole_and_backpropagates_to_both_heads():
    k=torch.tensor([[[[10.,0,1],[0,10,1],[0,0,1.]]]])
    d=torch.full((1,1,3,3,1),2.,requires_grad=True)
    y,x=torch.meshgrid(torch.arange(3.),torch.arange(3.),indexing='ij')
    target=torch.stack([(x-1)/5,(y-1)/5,torch.full_like(x,2)],-1)[None,None]
    points=target.clone().requires_grad_();batch={'intrinsics':k,'point_masks':torch.ones(1,1,3,3,dtype=torch.bool)}
    assert depth_point_consistency({'depth':d,'world_points':points},batch).item()==pytest.approx(0,abs=1e-7)
    moved=(target+.1).requires_grad_();loss=depth_point_consistency({'depth':d,'world_points':moved},batch);loss.backward()
    assert loss.item()>0 and d.grad.abs().sum()>0 and moved.grad.abs().sum()>0


def test_consistency_refuses_untransformed_multiview_points():
    with pytest.raises(ValueError,match='single-view'):
        depth_point_consistency({'depth':torch.ones(1,2,3,3,1),'world_points':torch.ones(1,2,3,3,3)}, {'intrinsics':torch.eye(3)[None,None].expand(1,2,3,3)})
