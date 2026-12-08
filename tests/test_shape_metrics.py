import numpy as np
import pytest
from sketch_depth.shape_metrics import prepare_reference, measure_shape


def fixture():
    y,x=np.indices((40,40))
    k=np.array([[60.,0,20],[0,60,20],[0,0,1.]])
    d=2.+.15*np.sin(x/10)+.1*y/40
    return d,prepare_reference(d,np.ones_like(d,bool),k,'test')


def test_perfect_shape_and_global_scale():
    d,r=fixture()
    m=measure_shape(d/7,r)
    assert m['mae_over_visible_diagonal']<1e-12
    assert m['ordering_accuracy']==1
    assert m['normal_mean_deg']<.03
    assert m['depth_relief_ratio']==pytest.approx(1)


def test_flat_and_inverted_depth_do_not_score_as_good_shape():
    d,r=fixture()
    flat=measure_shape(np.full_like(d,np.median(d)),r)
    reverse=measure_shape(2*np.median(d)-d,r)
    assert flat['ordering_accuracy']==0
    assert flat['depth_relief_ratio']==0
    assert reverse['ordering_accuracy']==0
    assert reverse['rmse_over_depth_relief']>flat['rmse_over_depth_relief']
    assert reverse['normal_mean_deg']>flat['normal_mean_deg']


def test_reference_pair_selection_and_invalid_prediction():
    d,r=fixture()
    _,again=fixture()
    assert np.array_equal(r['pair_a'],again['pair_a'])
    assert np.all(np.abs(d.ravel()[r['pair_a']]-d.ravel()[r['pair_b']])>.01*r['diagonal'])
    d[20,20]=np.nan
    with pytest.raises(ValueError):measure_shape(d,r)


def test_degenerate_point_normals_are_penalized():
    d,r=fixture()
    m=measure_shape(d,r,np.ones((*d.shape,3)))
    assert m['normal_mean_deg']==180
    assert m['normal_invalid_pixels']==m['normal_pixels']
