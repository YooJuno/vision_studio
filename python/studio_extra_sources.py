"""Explicit calibrated stereo input; camera clocks and metric units stay intact."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import cv2
import numpy as np
from studio_core import read_image


def _integer(value,name):
    if not isinstance(value,int) or isinstance(value,bool) or not -(2**63)<=value<2**63:
        raise ValueError(name+" must be signed64 integer nanoseconds")
    return value


def _matrix(value,shape,name):
    result=np.asarray(value,float)
    if result.shape!=shape or not np.isfinite(result).all():
        raise ValueError(name+" must be a finite "+str(shape)+" matrix")
    return result


def _rotation(value,name):
    result=_matrix(value,(3,3),name)
    if not np.allclose(result.T@result,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(result),1.,atol=1e-6):
        raise ValueError(name+" must be a proper rotation")
    return result


def _path(root,name):
    if not isinstance(name,str) or not name:
        raise ValueError("Stereo frames require explicit relative image paths")
    relative=Path(name)
    if relative.is_absolute() or ".." in relative.parts or not (root/relative).resolve().is_relative_to(root):
        raise ValueError("Stereo image paths must stay within the dataset")
    result=root/relative
    if not result.is_file():raise ValueError("Stereo camera image is missing: "+name)
    return result


class StereoSource:
    synthetic=False
    independent_images=False
    ego_speed_mps=None
    T_vehicle_camera_flu=None
    stereo_supported=True
    dataset_format="calibrated_stereo"

    def __init__(self,path):
        selected=Path(path).expanduser().resolve()
        self.input_path=str(selected)
        manifest=selected/"stereo.json" if selected.is_dir() else selected
        self.root=manifest.parent
        if manifest.stat().st_size>32_000_000:raise ValueError("Stereo manifest exceeds32MB")
        data=json.loads(manifest.read_text(encoding="utf-8"))
        try:json.dumps(data,allow_nan=False)
        except (ValueError,TypeError) as error:raise ValueError("Stereo manifest contains nonfinite values") from error
        if not isinstance(data,dict) or type(data.get("schema_version")) is not int or data.get("schema_version")!=1 or data.get("type")!="stereo":
            raise ValueError("Expected explicit stereo.json schema_version1/type stereo")
        self.manifest_path=str(manifest);self.original=copy.deepcopy(data)
        # Completed sample manifests also protect direct file opening outside
        # the native library; user-owned standard stereo.json needs no SOURCE.
        from studio_datasets import read_source_manifest
        self.source_manifest,_=read_source_manifest([self.root])
        self.name=str(self.root)+" / calibrated stereo"
        timing=data.get("timing",{})
        if not isinstance(timing,dict) or timing.get("shared_clock") is not True or not isinstance(timing.get("clock_id"),str) or not timing["clock_id"]:
            raise ValueError("Stereo timing must declare a shared clock_id")
        if timing.get("left_clock_id",timing["clock_id"])!=timing["clock_id"] or timing.get("right_clock_id",timing["clock_id"])!=timing["clock_id"]:
            raise ValueError("Stereo cameras must use the same declared clock domain")
        if not isinstance(timing.get("synthetic",False),bool):raise ValueError("Stereo synthetic timing flag must be boolean")
        self.clock_id=timing["clock_id"]
        self.max_skew_ns=_integer(timing.get("max_skew_ns"),"max_skew_ns")
        if self.max_skew_ns<0:raise ValueError("Stereo max_skew_ns cannot be negative")
        self.timestamps_recorded=timing.get("synthetic",False) is not True
        self.timing_source=str(timing.get("source",manifest))+" / "+self.clock_id
        frames=data.get("frames")
        if not isinstance(frames,list) or not 1<=len(frames)<=100000:
            raise ValueError("Stereo manifest needs1..100000 explicit frame pairs")
        self.paths=[];self.right_paths=[];left_times=[];right_times=[]
        for frame in frames:
            if not isinstance(frame,dict):raise ValueError("Stereo frame must be an object")
            left_times.append(_integer(frame.get("left_timestamp_ns"),"left_timestamp_ns"))
            right_times.append(_integer(frame.get("right_timestamp_ns"),"right_timestamp_ns"))
            if abs(right_times[-1]-left_times[-1])>self.max_skew_ns:
                raise ValueError("Stereo frame clock skew exceeds declared max_skew_ns")
            self.paths.append(_path(self.root,frame.get("left")));self.right_paths.append(_path(self.root,frame.get("right")))
        for values in [left_times,right_times]:
            if any(b<=a for a,b in zip(values,values[1:])):raise ValueError("Each stereo camera's timestamps must strictly increase")
        self.timestamps_ns=np.asarray(left_times,np.int64);self.right_timestamps_ns=np.asarray(right_times,np.int64)
        self.count=len(frames);self.fps=float(1e9/np.median([b-a for a,b in zip(left_times,left_times[1:])])) if self.count>1 else 0.
        self.observed_max_skew_ns=max(abs(b-a) for a,b in zip(left_times,right_times))
        cameras=data.get("cameras",{})
        if not isinstance(cameras,dict) or not all(isinstance(cameras.get(name),dict) for name in ["left","right"]):
            raise ValueError("Stereo manifest needs cameras.left and cameras.right calibration")
        first=[read_image(self.paths[0]),read_image(self.right_paths[0])]
        if any(image is None for image in first):raise ValueError("Cannot decode first stereo pair")
        if first[0].shape!=first[1].shape:raise ValueError("Stereo left/right images must have equal sizes")
        self.height,self.width=first[0].shape[:2]
        self.camera_view=str(cameras["left"].get("frame_id","rectified_left"))
        self.calibration_source=self.manifest_path;self.calibrated=True
        self.cameras={};self.raw_k=[];self.distortion=[]
        for name,image in zip(["left","right"],first):
            camera=cameras[name]
            if not isinstance(camera,dict) or camera.get("model")!="pinhole" or camera.get("calibrated") is not True:
                raise ValueError("Stereo cameras require explicit calibrated pinhole models")
            if camera.get("distortion_model","radtan") not in {"radtan","plumb_bob","none",""}:
                raise ValueError("Stereo source supports pinhole radial/tangential distortion only")
            if camera.get("width")!=self.width or camera.get("height")!=self.height:
                raise ValueError("Stereo calibration resolution differs from images")
            k=_matrix(camera.get("K"),(3,3),name+" K")
            if min(k[0,0],k[1,1])<=0 or not np.allclose(k[2],[0,0,1],atol=1e-9):raise ValueError("Stereo K must be valid pinhole intrinsics")
            distortion=np.asarray(camera.get("D",[]),float)
            if distortion.ndim!=1 or distortion.size not in {0,4,5,8,12,14} or not np.isfinite(distortion).all():
                raise ValueError("Stereo radial/tangential distortion coefficients are invalid")
            if "P" in camera:_matrix(camera["P"],(3,4),name+" original P")
            if "R_rect" in camera:_rotation(camera["R_rect"],name+" original R_rect")
            self.cameras[name]=copy.deepcopy(camera);self.raw_k.append(k);self.distortion.append(distortion)
        extrinsics=data.get("extrinsics",{})
        if not isinstance(extrinsics,dict) or extrinsics.get("units")!="meters":
            raise ValueError("Stereo extrinsic translation must explicitly use meters")
        rotation=_rotation(extrinsics.get("R_right_left"),"R_right_left")
        translation=_matrix(extrinsics.get("T_right_left_m"),(3,),"T_right_left_m")
        if np.linalg.norm(translation)<=1e-9:raise ValueError("Stereo baseline must be nonzero")
        self.original_rotation=rotation;self.original_translation=translation
        size=(self.width,self.height)
        r1,r2,p1,p2,q,roi1,roi2=cv2.stereoRectify(self.raw_k[0],self.distortion[0],self.raw_k[1],self.distortion[1],
            size,rotation,translation,flags=cv2.CALIB_ZERO_DISPARITY,alpha=0,newImageSize=size)
        if not all(np.isfinite(matrix).all() for matrix in [r1,r2,p1,p2,q]):raise ValueError("Stereo rectification returned invalid matrices")
        if min(p1[0,0],p2[0,0])<=0 or not np.isclose(p1[0,0],p2[0,0],rtol=1e-8) or abs(p2[1,3])>1e-7 or abs(p2[0,3])<1e-9:
            raise ValueError("Only strictly horizontal rectified stereo is supported")
        if p2[0,3]/p2[0,0]-p1[0,3]/p1[0,0]>=0:
            raise ValueError("Left/right camera order must produce positive left-minus-right disparity")
        self.rectification_rotations=[r1,r2];self.projections=[p1,p2];self.q=q
        self.k=p1[:,:3].copy();self.right_k=p2[:,:3].copy()
        self.maps=[cv2.initUndistortRectifyMap(k,d,r,p[:,:3],size,cv2.CV_32FC1)
                   for k,d,r,p in zip(self.raw_k,self.distortion,[r1,r2],[p1,p2])]
        self.rois=[list(map(int,roi1)),list(map(int,roi2))]
        self.baseline_m=float(abs(p2[0,3]/p2[0,0]-p1[0,3]/p1[0,0]))
        self.stereo_parameters={"rectified":True,"horizontal":True,"fx":float(p1[0,0]),"baseline_m":self.baseline_m,
            "cx_left":float(p1[0,2]),"cx_right":float(p2[0,2]),"max_skew_ns":self.max_skew_ns,
            "observed_max_skew_ns":self.observed_max_skew_ns,"clock_id":self.clock_id}
        self.consecutive_frames=data.get("consecutive_frames",True) is not False
        self.vo_supported=self.count>=2 and self.consecutive_frames
        self.stereo_mapping_supported=self.vo_supported and self.width>=22 and self.height>=16
        self.vo_unavailable_reason="" if self.vo_supported else "Ordered monocular VO needs at least two consecutive stereo-left frames"
        self._cached_index=None;self._cached_pair=None

    def timestamp_ns(self,index):return int(self.timestamps_ns[index])
    def time(self,index):return (self.timestamp_ns(index)-self.timestamp_ns(0))/1e9

    def _pair(self,index):
        if not isinstance(index,(int,np.integer)) or isinstance(index,(bool,np.bool_)) or not 0<=index<self.count:
            raise ValueError("Frame outside stereo source")
        hit=self._cached_index==index and self._cached_pair is not None
        if not hit:
            images=[read_image(self.paths[index]),read_image(self.right_paths[index])]
            if any(image is None or image.shape!=(self.height,self.width,3) for image in images):
                raise ValueError("Stereo frame decode failed or image size changed")
            pair=tuple(cv2.remap(image,*mapping,interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                       for image,mapping in zip(images,self.maps))
            self._cached_pair=pair;self._cached_index=int(index)
        return self._cached_pair,hit

    def read(self,index):return self._pair(index)[0][0].copy()
    def frame(self,index):return self.read(index),[]

    def secondary_frame(self,index):
        pair,hit=self._pair(index)
        skew=int(self.right_timestamps_ns[index])-self.timestamp_ns(index)
        return pair[1].copy(),{"available":True,**self.stereo_parameters,"skew_ns":skew,
            "timestamp_ns":int(self.right_timestamps_ns[index]),"left_timestamp_ns":self.timestamp_ns(index),
            "stream":"right","pair_cache_hit":hit,"calibration":self.frame_calibration("right"),
            "stereo_rectification_applied":True}

    def frame_calibration(self,stream="left"):
        if stream not in {"left","right"}:raise ValueError("Unknown stereo camera")
        index=0 if stream=="left" else 1
        return {"source":self.manifest_path,"K":self.projections[index][:,:3].tolist(),
            "projection":self.projections[index].tolist(),"Q":self.q.tolist(),
            "original_K":self.raw_k[index].tolist(),"original_projection":copy.deepcopy(self.cameras[stream].get("P")),
            "original_R_rect":copy.deepcopy(self.cameras[stream].get("R_rect")),"original_distortion":self.distortion[index].tolist(),
            "original_camera_model":"pinhole","processed_camera_model":"pinhole",
            "original_size":[self.width,self.height],"processed_size":[self.width,self.height],
            "width":self.width,"height":self.height,"intrinsics_calibrated":True,
            "undistortion_applied":True,"stereo_rectification_applied":True,
            "rectification_rotation":self.rectification_rotations[index].tolist(),"valid_roi":list(self.rois[index]),
            "original_R_right_left":self.original_rotation.tolist(),"original_T_right_left_m":self.original_translation.tolist(),
            "stereo":dict(self.stereo_parameters),"extrinsics_applied_to_vehicle":False}

    def dataset_metadata(self):
        return {"dataset_format":self.dataset_format,"camera_view":self.camera_view,"primary_stream":"left",
            "stereo_supported":self.width>=22 and self.height>=16,"stereo_mapping_supported":self.stereo_mapping_supported,
            "stereo_rectification_applied":True,"stereo":dict(self.stereo_parameters),
            "timestamp_domain":self.clock_id,"timestamp_origin_ns":self.timestamp_ns(0),
            "relative_time_origin_ns":self.timestamp_ns(0),"original_size":[self.width,self.height],
            "processed_size":[self.width,self.height],"camera_model":"pinhole","consecutive_frames":self.original.get("consecutive_frames"),
            "vo_scope":"monocular rectified-left only; arbitrary scale, not stereo odometry",
            "streams":{"left":{"available":True,"count":self.count,"source":"dataset_sensor","stereo_rectification_applied":True},
                       "right":{"available":True,"count":self.count,"source":"dataset_sensor","stereo_rectification_applied":True},
                       "imu":{"available":False},"ground_truth":{"available":False}},
            "original_stereo_calibration":{"cameras":copy.deepcopy(self.cameras),"extrinsics":copy.deepcopy(self.original["extrinsics"])}}

    def semantic_mask(self,index):return None,{"available":False,"kind":"ground_truth","error":"No stereo semantic annotation supplied"}
    def set_calibration(self,path):raise ValueError("Stereo calibration is bound to both cameras; edit and reopen stereo.json instead of overriding one camera")
    def close(self):self._cached_index=None;self._cached_pair=None



class StereoMappingSource:
    """Expose rectified left images and derived optical-Z depth to metric mapping."""

    def __init__(self, path):
        self.stereo = StereoSource(path)
        if not self.stereo.stereo_mapping_supported:
            raise ValueError("Stereo mapping needs at least two ordered pairs with enough pixels for disparity")
        self.input_path = self.stereo.input_path
        self.path = Path(self.stereo.manifest_path)
        self.count = self.stereo.count
        self.width, self.height = self.stereo.width, self.stereo.height
        self.k = self.stereo.k
        self.camera = {"model": "pinhole", "calibrated": True, "rectified": True,
                       "width": self.width, "height": self.height, "K": self.k.tolist(), "D": []}
        self.initial_flu = np.eye(4)
        self.world = {"frame_id": "camera0_flu", "units": "meters", "gravity_aligned": False}
        self.num_disparities = max(16, min(128, self.width // 64 * 16))
        self.max_depth_m = 40.
        self.depth = {"source": "stereo_sgbm", "derived": True, "registered_to": "rgb",
                      "measurement": "optical_z", "units_per_meter": 1., "invalid_value": 0,
                      "num_disparities": self.num_disparities, "max_depth_m": self.max_depth_m}
        self.timing = {"clock_id": self.stereo.clock_id, "source": self.stereo.timing_source,
                       "synthetic": not self.stereo.timestamps_recorded,
                       "max_rgb_depth_skew_ns": self.stereo.max_skew_ns}

    def read(self, index):
        from studio_stereo import stereo_depth

        pair, _ = self.stereo._pair(index)
        calibration = self.stereo.stereo_parameters
        _, _, depth = stereo_depth(
            *pair, fx=calibration["fx"], baseline_m=calibration["baseline_m"], rectified=True,
            cx_left=calibration["cx_left"], cx_right=calibration["cx_right"],
            num_disparities=self.num_disparities, max_depth_m=self.max_depth_m)
        np.nan_to_num(depth, copy=False, nan=0., posinf=0., neginf=0.)
        return pair[0].copy(), depth, self.stereo.timestamp_ns(index), int(self.stereo.right_timestamps_ns[index])

    def info(self):
        return {"manifest": str(self.path), "count": self.count, "camera": self.camera,
                "depth": self.depth, "timing": self.timing, "world": self.world, "units": "meters",
                "ordered_frames": True, "stereo": dict(self.stereo.stereo_parameters),
                "provenance": self.stereo.original.get("provenance", {})}
