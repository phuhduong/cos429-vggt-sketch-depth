"""Nontrivial cross-view/independent-head geometry diagnostics.

Reference visibility alone selects correspondences. Native predictions are not
filtered by confidence, visibility, or whether their projections land in-frame.
"""
import numpy as np
from .geometry import unproject,transform


def project(points,k):
    q=np.asarray(points)@np.asarray(k).T
    z=np.asarray(points)[...,2]
    with np.errstate(divide='ignore',invalid='ignore'):
        uv=q[...,:2]/q[...,2:3]
    valid=np.isfinite(uv).all(-1)&np.isfinite(z)&(z>1e-8)
    return uv,valid


def homogeneous(extrinsic):
    out=np.eye(4);out[:3]=extrinsic
    return out


def relative_camera(extrinsics):
    return homogeneous(extrinsics[1])@np.linalg.inv(homogeneous(extrinsics[0]))


def reference_correspondences(depth_a,mask_a,k_a,c2w_a,depth_b,mask_b,k_b,c2w_b):
    relative=np.linalg.inv(c2w_b)@c2w_a
    points=transform(unproject(depth_a,k_a),relative)
    uv,valid=project(points,k_b);h,w=depth_b.shape
    safe_uv=np.where(np.isfinite(uv),uv,0)
    ij=np.rint(safe_uv).astype(np.int64)
    inside=valid&mask_a&(ij[...,0]>=0)&(ij[...,0]<w)&(ij[...,1]>=0)&(ij[...,1]<h)
    observed=np.zeros_like(depth_a);target_mask=np.zeros_like(mask_a)
    observed[inside]=depth_b[ij[...,1][inside],ij[...,0][inside]]
    target_mask[inside]=mask_b[ij[...,1][inside],ij[...,0][inside]]
    # Require agreement on the same visible surface, not merely a point in front.
    selected=inside&target_mask&(np.abs(points[...,2]-observed)<=.02*np.maximum(observed,1e-8))
    if selected.sum()<100:raise ValueError('Too few independently reference-visible correspondences')
    return {'uv':uv,'selected':selected,'relative':relative,'shape':depth_b.shape}


def endpoint_metrics(predicted_uv,valid,reference):
    selected=reference['selected'];h,w=reference['shape'];diagonal=float(np.hypot(h,w))
    finite=valid&np.isfinite(predicted_uv).all(-1)
    # Invalid/behind-camera predictions get one image diagonal; finite errors are not clipped.
    error=np.full(selected.shape,diagonal)
    error[finite]=np.linalg.norm(predicted_uv[finite]-reference['uv'][finite],axis=-1)
    vals=error[selected]
    outside=finite&((predicted_uv[...,0]<0)|(predicted_uv[...,0]>w-1)|(predicted_uv[...,1]<0)|(predicted_uv[...,1]>h-1))
    return {'correspondences':int(selected.sum()),'mean_pixel_error':float(vals.mean()),
            'median_pixel_error':float(np.median(vals)),'p90_pixel_error':float(np.quantile(vals,.9)),
            'fraction_within_5px':float((vals<5).mean()),'mean_error_image_diagonal':float(vals.mean()/diagonal),
            'invalid_fraction':float((selected&~finite).sum()/selected.sum()),
            'outside_image_fraction':float((selected&outside).sum()/selected.sum())}


def camera_errors(pred_relative,gt_relative,pred_k,gt_k,depth_scale):
    r=pred_relative[:3,:3]@gt_relative[:3,:3].T
    rotation=float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1,1))))
    a=pred_relative[:3,3];b=gt_relative[:3,3]
    na=np.linalg.norm(a);nb=np.linalg.norm(b)
    angle=float(np.degrees(np.arccos(np.clip(np.dot(a,b)/(na*nb),-1,1)))) if min(na,nb)>1e-8 else None
    return {'relative_rotation_error_deg':rotation,'translation_direction_error_deg':angle,
            'translation_length_ratio_after_depth_scale':float(na*depth_scale/nb) if nb>1e-8 else None,
            'mean_relative_focal_error':float(np.mean(np.abs(pred_k[:,[0,1],[0,1]]/gt_k[:,[0,1],[0,1]]-1)))}


def diagnose(depth,points,extrinsics,intrinsics,sample):
    gt_depth=sample['reference_depth'].numpy();masks=sample['point_masks'].numpy()
    gt_k=sample['intrinsics'].numpy();c2w=sample['c2w'].numpy()
    ref=reference_correspondences(gt_depth[0],masks[0],gt_k[0],c2w[0],gt_depth[1],masks[1],gt_k[1],c2w[1])
    scale=float(np.median(gt_depth[0][masks[0]])/np.median(depth[masks[0]]))
    relative=relative_camera(extrinsics[:2]);scaled_relative=relative.copy();scaled_relative[:3,3]*=scale
    projections={};metrics={}
    for name,ks,pose in [('native',intrinsics,scaled_relative),('reference_intrinsics',gt_k,scaled_relative),
                          ('reference_pose',intrinsics,ref['relative']),('reference_cameras',gt_k,ref['relative'])]:
        p=transform(unproject(depth*scale,ks[0]),pose);uv,valid=project(p,ks[1])
        projections[name]=(uv,valid);metrics[name]=endpoint_metrics(uv,valid,ref)
    # Independent point map is predicted in world coordinates, separate from the depth head.
    point_b=transform(points,homogeneous(extrinsics[1]));uv,valid=project(point_b,intrinsics[1])
    projections['point_native']=(uv,valid);metrics['point_native']=endpoint_metrics(uv,valid,ref)
    point_a=transform(points,homogeneous(extrinsics[0]));uv_a,valid_a=project(point_a,intrinsics[0])
    y,x=np.indices(depth.shape);self_ref={'uv':np.stack([x,y],-1),'selected':masks[0],'shape':depth.shape}
    metrics['point_camera_same_view']=endpoint_metrics(uv_a,valid_a,self_ref)
    good=masks[0]&np.isfinite(point_a[...,2])&np.isfinite(depth)&(depth>0)
    metrics['head_depth_disagreement']={'relative_z_disagreement':float(np.mean(np.abs(point_a[...,2][good]-depth[good])/depth[good])) if good.any() else None,
                                        'valid_fraction':float(good.sum()/masks[0].sum())}
    metrics['camera']=camera_errors(relative,ref['relative'],intrinsics[:2],gt_k[:2],scale)
    return metrics,projections,ref
