"""Sparse landmark ordering on real drawings; fitted cameras are uncertain labels."""
import numpy as np
from PIL import Image


def landmark_protocol(points, cameras, width, height):
    xy=np.asarray(points['points_2D_sketch'],float)
    xyz=np.asarray(points['points_3D_object'],float)
    if xy.shape!=(len(xyz),2) or xyz.shape[1]!=3:
        raise ValueError('Mismatched landmark arrays')
    if cameras['width']!=width or width!=height:
        raise ValueError('Annotation and image coordinate dimensions disagree')
    valid=np.isfinite(xy).all(1)&np.isfinite(xyz).all(1)&(xy[:,0]>=0)&(xy[:,0]<=width-1)&(xy[:,1]>=0)&(xy[:,1]<=height-1)
    depths=[]
    for name in ('restricted','general'):
        cam=cameras[name]
        center=np.asarray(cam['C'],float);forward=np.asarray(cam['focal_point'],float)-center
        forward/=np.linalg.norm(forward)
        z=(xyz-center)@forward
        matrix_z=-(np.c_[xyz,np.ones(len(xyz))]@np.asarray(cam['mvMatrix']))[:,2]
        if not np.allclose(z,matrix_z,atol=1e-5,rtol=1e-5):
            raise ValueError('Camera direction and published view matrix disagree')
        depths.append(z)
        valid &= np.isfinite(z)&(z>0)
    if valid.sum()<2:raise ValueError('Too few valid landmarks')
    a,b=np.triu_indices(len(xy),1)
    d0=depths[0][a]-depths[0][b];d1=depths[1][a]-depths[1][b]
    keep=valid[a]&valid[b]&(np.sign(d0)==np.sign(d1))
    keep &= (np.abs(d0)>=.01*np.median(depths[0][valid]))&(np.abs(d1)>=.01*np.median(depths[1][valid]))
    if not keep.any():raise ValueError('No camera-consensus pairs with sufficient depth gap')
    return {'xy':xy.tolist(),'xyz':xyz.tolist(),'depth_restricted':depths[0].tolist(),'depth_general':depths[1].tolist(),
            'valid_landmarks':valid.tolist(),'pair_a':a[keep].tolist(),'pair_b':b[keep].tolist(),
            'pair_sign':np.sign(d0[keep]).tolist(),'all_pairs':len(a),'eligible_pairs':int(keep.sum()),
            'width':width,'height':height}


def image_input(path,size=518):
    with Image.open(path) as im:
        rgb=im.convert('RGB').resize((size,size),Image.Resampling.LANCZOS)
    return np.asarray(rgb).transpose(2,0,1).astype(np.float32)/255


def sample_landmarks(depth, protocol):
    from scipy.ndimage import map_coordinates
    xy=np.asarray(protocol['xy'])
    h,w=depth.shape
    # Pixel-center-preserving resize, with annotation x/y treated as pixel coordinates.
    x=(xy[:,0]+.5)*w/protocol['width']-.5
    y=(xy[:,1]+.5)*h/protocol['height']-.5
    return map_coordinates(depth,[y,x],order=1,mode='nearest')


def score_landmarks(depth, protocol):
    z=sample_landmarks(depth,protocol)
    a=np.asarray(protocol['pair_a']);b=np.asarray(protocol['pair_b'])
    diff=z[a]-z[b]
    good=np.isfinite(z[a])&np.isfinite(z[b])&(z[a]>0)&(z[b]>0)
    eps=1e-6*max(float(np.median(z[np.isfinite(z)&(z>0)])) if (np.isfinite(z)&(z>0)).any() else 1,1e-8)
    correct=good&(np.abs(diff)>eps)&(np.sign(diff)==protocol['pair_sign'])
    return {'ordering_accuracy':float(correct.mean()),'correct_pairs':int(correct.sum()),'eligible_pairs':len(a),
            'invalid_pairs':int((~good).sum()),'tie_pairs':int((good&(np.abs(diff)<=eps)).sum()),
            'predicted_landmark_depths':z.astype(float).tolist()}
