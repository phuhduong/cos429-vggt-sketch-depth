import numpy as np
import pytest
from sketch_depth.opensketch import landmark_protocol,score_landmarks,sample_landmarks


def test_camera_axis_and_consensus():
    cam={'C':[0,0,5],'focal_point':[0,0,0],'mvMatrix':[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,-5,1]]}
    pts={'points_2D_sketch':[[2,3],[5,7],[8,8]],'points_3D_object':[[0,0,1],[0,0,2],[0,0,2.001]]}
    p=landmark_protocol(pts,{'width':10,'restricted':cam,'general':cam},10,10)
    assert p['depth_restricted']==pytest.approx([4,3,2.999])
    assert p['eligible_pairs']==2
    d=np.full((10,10),4.)
    d[7,5]=3;d[8,8]=2.999
    assert score_landmarks(d,p)['ordering_accuracy']==1
    assert score_landmarks(np.ones_like(d),p)['ordering_accuracy']==0
    d[7,5]=np.nan
    assert score_landmarks(d,p)['invalid_pairs']>=1


def test_landmark_resize_pixel_centers():
    p={'xy':[[1,2]],'width':10,'height':10}
    y,x=np.indices((20,20))
    assert sample_landmarks(x.astype(float),p)[0]==pytest.approx(2.5)
    assert sample_landmarks(y.astype(float),p)[0]==pytest.approx(4.5)
