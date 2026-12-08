import numpy as np
import pytest
from sketch_depth.reprojection import project,reference_correspondences,endpoint_metrics,relative_camera
from sketch_depth.geometry import unproject,transform


def test_cross_view_perfect_geometry_and_wrong_translation():
    d=np.full((40,40),2.);mask=np.ones_like(d,bool);k=np.array([[40.,0,20],[0,40,20],[0,0,1.]])
    a=np.eye(4);b=np.eye(4);b[0,3]=.2
    ref=reference_correspondences(d,mask,k,a,d,mask,k,b)
    uv,ok=project(transform(unproject(d,k),np.linalg.inv(b)@a),k)
    assert endpoint_metrics(uv,ok,ref)['mean_pixel_error']<1e-5
    # Ignoring the translated camera must produce a real 4-pixel discrepancy.
    wrong,ok=project(unproject(d,k),k)
    assert endpoint_metrics(wrong,ok,ref)['mean_pixel_error']==pytest.approx(4,abs=1e-5)


def test_invalid_projection_is_not_dropped():
    ref={'uv':np.zeros((2,2,2)),'selected':np.ones((2,2),bool),'shape':(2,2)}
    score=endpoint_metrics(np.full((2,2,2),np.nan),np.zeros((2,2),bool),ref)
    assert score['correspondences']==4 and score['invalid_fraction']==1
    assert score['mean_error_image_diagonal']==pytest.approx(1)


def test_relative_camera_removes_world_gauge():
    a=np.eye(4);a[:3,3]=[1,2,3];b=a.copy();b[0,3]+=2
    relative=relative_camera(np.stack([a[:3],b[:3]]))
    np.testing.assert_allclose(relative[:3,3],[2,0,0])
