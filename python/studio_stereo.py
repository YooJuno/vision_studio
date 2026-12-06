"""Rectified CPU StereoSGBM; measured disparity is not monocular depth.

Metric output is Z in the left rectified optical frame, with user-supplied
pixel focal length and metric baseline. No extrinsics or vehicle pose is guessed.
https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html
"""
from __future__ import annotations
import math
import time
import cv2
import numpy as np
from studio_vision_tools import _gray


def _real(value,name,positive=False):
    if not isinstance(value,(int,float,np.number)) or isinstance(value,(bool,np.bool_)) or not math.isfinite(value) or (positive and value<=0):
        raise ValueError(name+" must be finite"+(" and positive" if positive else ""))
    return float(value)


def stereo_depth(left,right,fx=None,baseline_m=None,rectified=False,*,cx_left=None,cx_right=None,
                 num_disparities=64,min_disparity=0,block_size=5,max_depth_m=100.,texture_threshold=2.):
    """Return (BGR visualization, JSON-safe info, float32 depth OR disparity).

    Invalid array pixels are NaN. Disparity output is x_left - x_right in pixels.
    Depth uses fx*baseline/(disparity - (cx_left-cx_right)); supplying one of fx /
    baseline or one principal point without its partner is an error. Rectification
    must already be performed with the real stereo calibration.
    """
    started=time.perf_counter()
    if rectified is not True:raise ValueError("StereoSGBM requires explicitly rectified and synchronized left/right images")
    a,b=_gray(left),_gray(right)
    if a.shape!=b.shape:raise ValueError("Rectified stereo images must have equal sizes")
    if (fx is None)!=(baseline_m is None):raise ValueError("Both fx and baseline_m are required for metric depth")
    metric=fx is not None
    if metric:
        fx=_real(fx,"fx",True);baseline_m=_real(baseline_m,"baseline_m",True)
        if not math.isfinite(fx*baseline_m):raise ValueError("fx times baseline_m exceeds finite depth arithmetic")
    if (cx_left is None)!=(cx_right is None):raise ValueError("Both cx_left and cx_right are required for a disparity offset")
    offset=0. if cx_left is None else _real(cx_left,"cx_left")-_real(cx_right,"cx_right")
    if not math.isfinite(offset):raise ValueError("Principal-point disparity offset must be finite")
    max_depth_m=_real(max_depth_m,"max_depth_m",True);texture_threshold=_real(texture_threshold,"texture_threshold")
    if texture_threshold<0:raise ValueError("texture_threshold cannot be negative")
    for name,value in [("num_disparities",num_disparities),("min_disparity",min_disparity),("block_size",block_size)]:
        if not isinstance(value,(int,np.integer)) or isinstance(value,(bool,np.bool_)):raise ValueError(name+" must be an integer")
    num_disparities,min_disparity,block_size=map(int,(num_disparities,min_disparity,block_size))
    if num_disparities<=0 or num_disparities%16:raise ValueError("num_disparities must be a positive multiple of16")
    if not 1<=block_size<=31 or not block_size%2:raise ValueError("block_size must be an odd integer between1 and31")
    height,width=a.shape
    if height<max(16,block_size+2) or width<=num_disparities+block_size or not -width<min_disparity<width or min_disparity+num_disparities>=width-block_size:
        raise ValueError("Stereo images are too small for this disparity search range and block size")
    matcher=cv2.StereoSGBM_create(minDisparity=min_disparity,numDisparities=num_disparities,blockSize=block_size,
        P1=8*block_size**2,P2=32*block_size**2,disp12MaxDiff=1,preFilterCap=31,
        uniquenessRatio=10,speckleWindowSize=50,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    fixed=matcher.compute(a,b)
    disparity=fixed.astype(np.float32)/16.
    valid=fixed>(min_disparity-1)*16
    if texture_threshold>0:
        window=max(5,block_size*2+1)
        def texture(image):
            values=image.astype(np.float32)
            average=cv2.boxFilter(values,-1,(window,window),normalize=True)
            square=cv2.boxFilter(values*values,-1,(window,window),normalize=True)
            return np.sqrt(np.maximum(0.,square-average*average))
        left_texture,right_texture=texture(a),texture(b)
        x=np.arange(width,dtype=np.float32)[None,:]-disparity
        valid&=(x>=0)&(x<width)
        index=np.clip(np.rint(x).astype(np.int32),0,width-1)
        valid&=(left_texture>=texture_threshold)&(right_texture[np.arange(height)[:,None],index]>=texture_threshold)
    disparity[~valid]=np.nan
    valid_disparity=int(valid.sum())
    if metric:
        corrected=disparity-offset
        valid&=np.isfinite(corrected)&(corrected>1e-6)
        output=np.full(disparity.shape,np.nan,np.float32)
        np.divide(fx*baseline_m,corrected,out=output,where=valid)
        valid&=np.isfinite(output)&(output>0)&(output<=max_depth_m)
        output[~valid]=np.nan
        colors=np.where(valid,1-np.nan_to_num(output,nan=0)/max_depth_m,0.)
        units,kind="meters","depth"
    else:
        output=disparity
        colors=np.where(valid,(np.nan_to_num(output,nan=float(min_disparity))-min_disparity)/num_disparities,0.)
        units,kind="pixels","disparity"
    visualization=cv2.applyColorMap(np.asarray(np.clip(colors*255,0,255),np.uint8),cv2.COLORMAP_TURBO)
    visualization[~valid]=0
    values=output[valid]
    return visualization,{"available":bool(valid.any()),"kind":"estimate","method":"StereoSGBM",
        "source":"opencv_stereo_sgbm","provider":"OpenCV / CPU","output_kind":kind,"units":units,
        "image_size":[width,height],"rectified":True,"rectification_performed_here":False,
        "synchronization_verified_here":False,"pair_precondition":"Caller must verify same-time stereo calibration and synchronization",
        "metric_depth":metric,"fx_px":fx,"baseline_m":baseline_m,"disparity_offset_px":float(offset),
        "principal_point_offset_supplied":cx_left is not None,"invalid_value":"NaN in returned array; black visualization",
        "valid_fraction":float(valid.mean()),"valid_pixels":int(valid.sum()),"valid_disparity_pixels":valid_disparity,
        "median":float(np.median(values)) if len(values) else None,"p10":float(np.percentile(values,10)) if len(values) else None,
        "p90":float(np.percentile(values,90)) if len(values) else None,
        "depth_convention":"Z in left rectified optical camera; not Euclidean range" if metric else None,
        "formula":"Z=fx*baseline/(disparity-(cx_left-cx_right))" if metric else None,
        "num_disparities":num_disparities,"min_disparity":min_disparity,"block_size":block_size,
        "texture_threshold_gray_std":texture_threshold,"max_depth_m":max_depth_m if metric else None,
        "visualization_range":[0.,max_depth_m] if metric else [float(min_disparity),float(min_disparity+num_disparities)],
        "scope":"Calibrated stereo baseline only; no ego/world transform, uncertainty bound or collision claim",
        "processing_ms":(time.perf_counter()-started)*1000},output
