"""Explicit EuRoC MAV and TUM RGB-D adapters.

Original sensor clocks/calibration are retained. Images given to monocular VO
are pinhole/undistorted when supported. No GT pose is silently re-framed into
vehicle coordinates; raw registered depth is not passed off as rectified depth.
"""
from __future__ import annotations
import csv
from datetime import datetime
from decimal import Decimal,InvalidOperation
import json
from pathlib import Path
import re
import cv2
import numpy as np


def timestamp_ns(text,integer_ns=False):
    try:
        number=Decimal(str(text))
    except InvalidOperation as error:
        raise ValueError("Invalid sensor timestamp") from error
    ns=number if integer_ns else number*1_000_000_000
    if not ns.is_finite() or ns!=ns.to_integral_value():
        raise ValueError("Timestamp must have finite nanosecond precision")
    value=int(ns)
    if not -(2**63)<=value<2**63:
        raise ValueError("Timestamp exceeds signed 64-bit nanoseconds")
    return value


def calendar_timestamp_ns(text):
    """KITTI's timezone-free calendar clock, without inventing a UTC offset."""
    match=re.fullmatch(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?",str(text).strip())
    if match is None:
        raise ValueError("KITTI timestamps must retain recorded calendar nanoseconds")
    whole=datetime.strptime(match[1],"%Y-%m-%d %H:%M:%S")-datetime(1970,1,1)
    return timestamp_ns((whole.days*86400+whole.seconds)*1_000_000_000+
                        int((match[2] or "").ljust(9,"0") or "0"),True)


def read_source_manifest(folders):
    for folder in dict.fromkeys(Path(folder) for folder in folders):
        path=folder/"SOURCE.json"
        if not path.is_file():
            continue
        data=json.loads(path.read_text())
        if not isinstance(data,dict):
            raise ValueError("Dataset SOURCE.json must be an object")
        if "complete" in data and data["complete"] is not True:
            raise ValueError("Dataset download is incomplete; finish fetching before opening it")
        # Managed sample manifests are written last. Recheck their cheap size /
        # existence invariants when opened directly, outside the native catalog.
        if data.get("complete") is True:
            files=data.get("files")
            if not isinstance(files,list) or not files:
                raise ValueError("Complete dataset manifest must list its files")
            for item in files:
                if not isinstance(item,dict) or not isinstance(item.get("path"),str):
                    raise ValueError("Dataset manifest file entries need relative paths")
                relative=Path(item["path"])
                if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Dataset manifest paths must stay relative to the dataset")
                # Original small examples used a cache-root-relative prefix.
                if relative.parts[0]==folder.name:
                    relative=Path(*relative.parts[1:])
                actual=folder/relative
                if not actual.is_file():
                    raise ValueError(f"Dataset manifest file is missing: {relative}")
                expected=item.get("bytes")
                if expected is not None and (not isinstance(expected,int) or isinstance(expected,bool) or
                                             expected<0 or actual.stat().st_size!=expected):
                    raise ValueError(f"Dataset manifest file size differs: {relative}")
        return data,folder
    return {},None


def file_recorded_clock(paths,folders,manifest,manifest_root,allow_subset=False):
    """Return exact camera clocks and display times, or None for unknown timing."""
    count=len(paths)
    record=manifest.get("timestamps",{})
    if not isinstance(record,dict):
        raise ValueError("Dataset timestamps metadata must be an object")
    stems=manifest.get("stems")
    selection=None
    if stems is not None:
        if not isinstance(stems,list) or not all(isinstance(s,str) for s in stems) or len(set(stems))!=len(stems):
            raise ValueError("Dataset manifest stems must be unique strings")
        lookup={stem:i for i,stem in enumerate(stems)}
        if any(path.stem not in lookup for path in paths):
            raise ValueError("Camera images do not match the dataset timestamp stems")
        if len(paths)!=len(stems) and not allow_subset:
            raise ValueError("Dataset camera images are incomplete relative to manifest stems")
        selection=[lookup[path.stem] for path in paths]

    def select(values,name,numeric_stems=False):
        if selection is not None:
            if len(values)!=len(stems):
                raise ValueError(f"{name} count differs from manifest stems")
            return [values[i] for i in selection]
        if len(values)==count:
            return list(values)
        if numeric_stems and all(path.stem.isdigit() for path in paths):
            indices=[int(path.stem) for path in paths]
            if indices and max(indices)<len(values):
                return [values[i] for i in indices]
        raise ValueError(f"{name} count differs from camera frames")

    original=record.get("selected_original")
    if original is not None:
        if not isinstance(original,list):
            raise ValueError("Dataset original timestamps must be a list")
        original=select(original,"Original timestamp")
    ns_path=None
    if "ns_file" in record:
        if manifest_root is None or not isinstance(record["ns_file"],str):
            raise ValueError("Dataset timestamps ns_file must be a relative path")
        ns_path=_safe_member(manifest_root,record["ns_file"])
    else:
        ns_path=next((Path(folder)/"timestamps_ns.txt" for folder in folders
                      if (Path(folder)/"timestamps_ns.txt").is_file()),None)
    stamps=None
    if ns_path is not None:
        values=[timestamp_ns(line,True) for line in ns_path.read_text().splitlines() if line.strip()]
        stamps=select(values,"Integer timestamp")
    if original is not None:
        calendar=[calendar_timestamp_ns(value) for value in original]
        if stamps is not None and stamps!=calendar:
            raise ValueError("Integer camera timestamps differ from recorded original timestamps")
        stamps=calendar
    if stamps is not None:
        if any(b<=a for a,b in zip(stamps,stamps[1:])):
            raise ValueError("Camera timestamps must strictly increase")
        relative=[stamp-stamps[0] for stamp in stamps]
        if "relative_ns" in record:
            if not isinstance(record["relative_ns"],list) or not all(isinstance(value,int) and not isinstance(value,bool) for value in record["relative_ns"]):
                raise ValueError("Dataset relative timestamps must be integer nanoseconds")
            declared=select(record["relative_ns"],"Relative timestamp")
            # A single-file import retains its source sequence's original origin.
            if any(int(value)-int(declared[0])!=delta for value,delta in zip(declared,relative)):
                raise ValueError("Relative camera timestamps differ from original timestamps")
        details={"timestamp_domain":"recorded_calendar_timezone_unspecified" if original is not None else "recorded_integer_ns_unspecified_origin",
                 "timestamp_origin_ns":stamps[0],"relative_time_origin_ns":stamps[0],
                 "timestamp_basis":record.get("timestamp_basis",manifest.get("timestamp_basis",record.get("basis","Recorded camera clock; timezone/origin not inferred"))),
                 "timestamp_original":original,"original_timestamps_file":record.get("original_file")}
        return np.asarray(stamps,np.int64),np.asarray(relative,float)/1e9,str(ns_path or "SOURCE.json original timestamps"),details
    for folder in dict.fromkeys(Path(folder) for folder in folders):
        for name in ["times.txt","timestamps.txt"]:
            path=folder/name
            if not path.is_file(): continue
            values=[line.strip() for line in path.read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]
            calendar=bool(values and re.match(r"\d{4}-\d{2}-\d{2} ",values[0]))
            selected=select(values,"Camera timestamp",calendar)
            stamps=[calendar_timestamp_ns(value) if calendar else timestamp_ns(value) for value in selected]
            if any(b<=a for a,b in zip(stamps,stamps[1:])):
                raise ValueError("Camera timestamps must strictly increase")
            times=[(stamp-stamps[0])/1e9 for stamp in stamps] if calendar else [float(value) for value in selected]
            return np.asarray(stamps,np.int64),np.asarray(times,float),str(path),{
                "timestamp_domain":"recorded_calendar_timezone_unspecified" if calendar else "recorded_seconds_unspecified_origin",
                "timestamp_origin_ns":stamps[0],"relative_time_origin_ns":stamps[0] if calendar else 0,
                "timestamp_original":selected if calendar else None,
                "timestamp_basis":"KITTI recorded wall-clock, timezone unspecified" if calendar else "Recorded numeric seconds; origin not inferred"}
    return None


def _safe_member(folder,name,require_file=True):
    relative=Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Dataset index paths must stay relative to the dataset")
    path=folder/relative
    if require_file and not path.is_file():
        raise ValueError(f"Indexed dataset image is missing: {path}")
    return path


def _image_index(path,folder,integer_ns=False,comma=False,require_files=True):
    timestamps,paths=[],[]
    for number,line in enumerate(path.read_text().splitlines(),1):
        line=line.split("#",1)[0].strip()
        if not line: continue
        row=next(csv.reader([line])) if comma else line.split()
        if len(row)!=2:
            raise ValueError(f"{path}:{number}: expected timestamp and filename")
        stamp=timestamp_ns(row[0].strip(),integer_ns)
        if timestamps and stamp<=timestamps[-1]:
            raise ValueError(f"{path}: timestamps must strictly increase")
        timestamps.append(stamp)
        paths.append(_safe_member(folder,row[1].strip(),require_files))
    if not paths:
        raise ValueError(f"No camera frames in {path}")
    return np.asarray(timestamps,np.int64),paths


def _numeric_index(path,minimum_values,integer_ns=False,comma=False):
    if not path.is_file():
        return np.empty(0,np.int64),np.empty((0,minimum_values),float)
    stamps,values=[],[]
    width=None
    for number,line in enumerate(path.read_text().splitlines(),1):
        line=line.split("#",1)[0].strip()
        if not line: continue
        row=next(csv.reader([line])) if comma else line.split()
        if len(row)<minimum_values+1:
            raise ValueError(f"{path}:{number}: incomplete sensor row")
        stamp=timestamp_ns(row[0].strip(),integer_ns)
        data=np.asarray([float(value) for value in row[1:]],float)
        if not np.isfinite(data).all() or (width is not None and len(data)!=width):
            raise ValueError(f"{path}:{number}: invalid sensor values")
        if stamps and stamp<=stamps[-1]:
            raise ValueError(f"{path}: timestamps must strictly increase")
        width=len(data); stamps.append(stamp); values.append(data)
    return np.asarray(stamps,np.int64),np.asarray(values,float)


def _yaml(path):
    try:
        import yaml
    except ImportError as error:
        raise ValueError("EuRoC sensor.yaml requires PyYAML") from error
    text="\n".join(line for line in path.read_text().splitlines() if not line.startswith("%YAML"))
    data=yaml.safe_load(text)
    if not isinstance(data,dict):
        raise ValueError(f"Invalid sensor calibration: {path}")
    return data


def _validate_ground_truth(values,path):
    if len(values) and np.any(np.abs(np.linalg.norm(values[:,3:7],axis=1)-1.)>.01):
        raise ValueError(f"{path}: ground-truth quaternion is not a unit quaternion")


def _rigid_transform(data):
    if data is None:
        return None
    if isinstance(data,dict):
        if data.get("rows")!=4 or data.get("cols")!=4:
            raise ValueError("Sensor T_BS must be a 4x4 transform")
        data=data.get("data")
    transform=np.asarray(data,float).reshape(4,4)
    rotation=transform[:3,:3]
    if not np.isfinite(transform).all() or not np.allclose(transform[3],[0,0,0,1],atol=1e-7):
        raise ValueError("Sensor T_BS is not a finite rigid transform")
    if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-3) or np.linalg.det(rotation)<.99:
        raise ValueError("Sensor T_BS has invalid rotation")
    return transform.tolist()


class CameraCalibration:
    def __init__(self,path,data,size,euroc=False):
        self.path=str(path)
        self.original_size=tuple(size)
        self.processed_size=tuple(size)
        self.model=str(data.get("camera_model",data.get("model","unknown")))
        self.distortion_model=str(data.get("distortion_model","radtan" if "D" in data else "unknown"))
        self.distortion=np.asarray(data.get("distortion_coefficients",data.get("D",[])),float).reshape(-1)
        self.original_intrinsics=data.get("intrinsics")
        if self.original_intrinsics is not None and not np.isfinite(np.asarray(self.original_intrinsics,float)).all():
            raise ValueError("Dataset original intrinsics must be finite")
        self.intrinsics_calibrated=data.get("intrinsics_calibrated",True) is True
        self.calibration_kind=data.get("calibration_kind","dataset_sensor_calibration")
        self.calibration_reference=data.get("calibration_source")
        self.transform=_rigid_transform(data.get("T_BS"))
        self.k=None; self.raw_k=None; self.maps=None; self.error=""
        declared=data.get("resolution",[data.get("width"),data.get("height")])
        if len(declared)!=2 or any(value is None for value in declared):
            raise ValueError("Dataset calibration must declare image resolution")
        if tuple(int(value) for value in declared)!=tuple(size):
            raise ValueError("Dataset calibration resolution does not match camera images")
        if not np.isfinite(self.distortion).all():
            raise ValueError("Dataset distortion coefficients must be finite")
        if self.model not in {"pinhole","fisheye"}:
            self.error=f"Unsupported original camera model: {self.model}; raw preview only"
            return
        if "K" in data:
            k=np.asarray(data["K"],float)
        else:
            intrinsics=np.asarray(data.get("intrinsics",[]),float)
            if intrinsics.shape!=(4,):
                raise ValueError("Pinhole/fisheye intrinsics must be fx, fy, cx, cy")
            fx,fy,cx,cy=intrinsics
            k=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
        if k.shape!=(3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0 or not np.allclose(k[2],[0,0,1]):
            raise ValueError("Dataset calibration K is not a valid pinhole matrix")
        self.raw_k=k.copy()
        fisheye=self.model=="fisheye" or self.distortion_model in {"equidistant","fisheye"}
        if fisheye:
            if self.distortion.size!=4:
                raise ValueError("Equidistant/fisheye calibration requires four coefficients")
            self.k=cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                k,self.distortion.reshape(4,1),size,np.eye(3),balance=0.,new_size=size)
            self.maps=cv2.fisheye.initUndistortRectifyMap(
                k,self.distortion.reshape(4,1),np.eye(3),self.k,size,cv2.CV_32FC1)
        elif self.distortion_model in {"radtan","plumb_bob","none",""}:
            if self.distortion.size and self.distortion.size not in {4,5,8,12,14}:
                raise ValueError("Unsupported radial/tangential coefficient count")
            if self.distortion.size and np.any(np.abs(self.distortion)>1e-12):
                self.k,_=cv2.getOptimalNewCameraMatrix(k,self.distortion,size,0.,size)
                self.maps=cv2.initUndistortRectifyMap(k,self.distortion,np.eye(3),self.k,size,cv2.CV_32FC1)
            else:
                self.k=k.copy()
        else:
            self.error=f"Unsupported distortion model: {self.distortion_model}; raw preview only"
        if self.k is not None and (not np.isfinite(self.k).all() or min(self.k[0,0],self.k[1,1])<=0):
            raise ValueError("Undistortion did not produce valid pinhole intrinsics")

    def apply(self,image):
        if (image.shape[1],image.shape[0])!=self.original_size:
            raise ValueError("Camera frame size changed within the dataset")
        return cv2.remap(image,*self.maps,interpolation=cv2.INTER_LINEAR) if self.maps is not None else image

    def info(self):
        return {"source":self.path,"original_camera_model":self.model,
                "original_intrinsics":self.original_intrinsics,
                "original_K":None if self.raw_k is None else self.raw_k.tolist(),
                "distortion_model":self.distortion_model,"original_distortion":self.distortion.tolist(),
                "processed_camera_model":"pinhole" if self.k is not None else "raw_unsupported",
                "K":None if self.k is None else self.k.tolist(),
                "original_size":list(self.original_size),"processed_size":list(self.processed_size),
                "width":self.processed_size[0],"height":self.processed_size[1],
                "undistortion_applied":self.maps is not None,
                "intrinsics_calibrated":self.intrinsics_calibrated and self.k is not None,
                "calibration_kind":self.calibration_kind,"calibration_reference":self.calibration_reference,
                "T_body_camera_optical":self.transform,"extrinsics_applied":False,
                "error":self.error}


class IndexedCameraSource:
    synthetic=False
    independent_images=False
    ego_speed_mps=None
    T_vehicle_camera_flu=None
    timestamps_recorded=True

    def time(self,i):
        return (int(self.timestamps_ns[i])-int(self.timestamps_ns[0]))/1e9

    def timestamp_ns(self,i):
        return int(self.timestamps_ns[i])

    def _finish(self,calibration):
        first=cv2.imread(str(self.paths[0]),cv2.IMREAD_COLOR)
        if first is None:
            raise ValueError(f"Cannot decode dataset image {self.paths[0]}")
        self.width,self.height=first.shape[1],first.shape[0]
        self.calibration=calibration
        self.source_manifest,_=read_source_manifest([self.root,self.root.parent])
        self.k=calibration.k if calibration is not None else None
        self.calibration_source=calibration.path if calibration is not None else "unavailable: explicit calibration.json required"
        self.vo_supported=self.k is not None and self.source_manifest.get("consecutive_frames") is not False
        self.vo_unavailable_reason=("Sparse example contains nonconsecutive camera frames; use a consecutive recording for VO"
            if self.source_manifest.get("consecutive_frames") is False else
            "A supported calibrated pinhole image is required for VO" if self.k is None else "")
        self.calibrated=calibration is not None and calibration.intrinsics_calibrated and self.k is not None
        self.count=len(self.paths)
        self.fps=float(1e9/np.median(np.diff(self.timestamps_ns))) if self.count>1 else 0.

    def read(self,i):
        if not 0<=i<self.count:
            raise ValueError("Frame outside source")
        image=cv2.imread(str(self.paths[i]),cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {self.paths[i]}")
        if self.calibration is not None:
            return self.calibration.apply(image)
        if image.shape[:2]!=(self.height,self.width):
            raise ValueError("Camera frame size changed within the dataset")
        return image

    def frame(self,i):
        return self.read(i),[]

    def set_calibration(self,path):
        data=json.loads(Path(path).read_text())
        self.calibration=CameraCalibration(path,data,(self.width,self.height))
        self.k=self.calibration.k
        self.calibration_source=str(path)
        self.vo_supported=self.k is not None and self.source_manifest.get("consecutive_frames") is not False
        self.vo_unavailable_reason=("Sparse example contains nonconsecutive camera frames; use a consecutive recording for VO"
            if self.source_manifest.get("consecutive_frames") is False else
            "A supported calibrated pinhole image is required for VO" if self.k is None else "")
        self.calibrated=self.calibration.intrinsics_calibrated and self.k is not None

    def frame_calibration(self):
        if self.calibration is None:
            return {"source":self.calibration_source,"K":None,"original_camera_model":"unknown",
                    "processed_camera_model":"unknown","original_size":[self.width,self.height],
                    "processed_size":[self.width,self.height],"width":self.width,"height":self.height,
                    "undistortion_applied":False,"error":"No calibrated pinhole model; VO disabled"}
        return self.calibration.info()

    def semantic_mask(self,i):
        return None,{"source":None,"kind":"ground_truth","error":"This dataset has no semantic mask annotation"}

    def close(self):
        pass


class EurocSource(IndexedCameraSource):
    dataset_format="euroc_mav"
    def __init__(self,mav,primary="cam0"):
        self.root=Path(mav)
        self.name=str(self.root)
        self.primary_stream=primary
        self.camera_view=primary
        camera=self.root/primary
        if not (camera/"data.csv").is_file() or not (camera/"sensor.yaml").is_file():
            raise ValueError("Incomplete EuRoC camera: data.csv and sensor.yaml are required")
        self.timestamps_ns,self.paths=_image_index(camera/"data.csv",camera/"data",True,True)
        image=cv2.imread(str(self.paths[0]),cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Cannot decode EuRoC camera image")
        calibration=CameraCalibration(camera/"sensor.yaml",_yaml(camera/"sensor.yaml"),
                                      (image.shape[1],image.shape[0]),True)
        self._finish(calibration)
        self.timing_source=str(camera/"data.csv")+" (original integer sensor nanoseconds)"
        self.cameras={}
        for name in ["cam0","cam1"]:
            folder=self.root/name
            if (folder/"data.csv").is_file() and (folder/"sensor.yaml").is_file():
                ts,paths=_image_index(folder/"data.csv",folder/"data",True,True)
                raw=cv2.imread(str(paths[0]),cv2.IMREAD_COLOR)
                if raw is None: raise ValueError(f"Cannot decode EuRoC {name}")
                cal=calibration if name==primary else CameraCalibration(folder/"sensor.yaml",_yaml(folder/"sensor.yaml"),(raw.shape[1],raw.shape[0]),True)
                self.cameras[name]={"timestamps_ns":ts,"paths":paths,"calibration":cal,
                                    "lookup":{int(stamp):i for i,stamp in enumerate(ts)}}
        imu=self.root/"imu0"/"data.csv"
        self.imu_timestamps_ns,self.imu_values=_numeric_index(imu,6,True,True)
        gt=self.root/"state_groundtruth_estimate0"/"data.csv"
        self.ground_truth_timestamps_ns,self.ground_truth_values=_numeric_index(gt,7,True,True)
        _validate_ground_truth(self.ground_truth_values,gt)
        self.imu_path,self.ground_truth_path=imu,gt
        self.imu_calibration=_yaml(self.root/"imu0"/"sensor.yaml") if (self.root/"imu0"/"sensor.yaml").is_file() else None

    def secondary_frame(self,i):
        secondary="cam1" if self.primary_stream=="cam0" else "cam0"
        stream=self.cameras.get(secondary)
        if stream is None:
            return None,{"available":False,"reason":"secondary camera is absent"}
        index=stream["lookup"].get(self.timestamp_ns(i))
        if index is None:
            return None,{"available":False,"reason":"no exact stereo timestamp match"}
        image=cv2.imread(str(stream["paths"][index]),cv2.IMREAD_COLOR)
        if image is None: raise ValueError("Cannot decode secondary camera")
        return stream["calibration"].apply(image),{"available":True,"stream":secondary,
            "timestamp_ns":self.timestamp_ns(i),"calibration":stream["calibration"].info(),
            "stereo_rectification_applied":False}

    def dataset_metadata(self):
        cameras={name:{"available":True,"count":len(stream["paths"]),
                      "calibration":stream["calibration"].info(),"source":"dataset_sensor"}
                 for name,stream in self.cameras.items()}
        cameras.setdefault("cam0",{"available":False}); cameras.setdefault("cam1",{"available":False})
        return {"dataset_format":self.dataset_format,"primary_stream":self.primary_stream,
                "camera_view":self.primary_stream,"timestamp_origin_ns":self.timestamp_ns(0),
                "timestamp_domain":"original_sensor_ns","relative_time_origin_ns":self.timestamp_ns(0),
                "streams":{**cameras,
                    "imu":{"available":bool(len(self.imu_timestamps_ns)),"count":len(self.imu_timestamps_ns),
                           "source":str(self.imu_path),"units":["rad/s","m/s^2"],
                           "extrinsics":None if self.imu_calibration is None else _rigid_transform(self.imu_calibration.get("T_BS"))},
                    "ground_truth":{"available":bool(len(self.ground_truth_timestamps_ns)),
                           "count":len(self.ground_truth_timestamps_ns),"source":str(self.ground_truth_path),
                           "kind":"dataset_ground_truth","pose_frame":"dataset_native_R_S",
                           "quaternion_order":"wxyz","transform_applied":False}},
                "stereo_rectification_applied":False,
                "consecutive_frames":self.source_manifest.get("consecutive_frames"),
                "original_size":[self.width,self.height],
                "processed_size":self.frame_calibration()["processed_size"],
                "camera_model":self.frame_calibration()["processed_camera_model"]}


class TumRgbdSource(IndexedCameraSource):
    dataset_format="tum_rgbd"
    primary_stream="rgb"
    camera_view="rgb"
    def __init__(self,root):
        self.root=Path(root)
        self.name=str(self.root)
        self.timestamps_ns,self.paths=_image_index(self.root/"rgb.txt",self.root)
        image=cv2.imread(str(self.paths[0]),cv2.IMREAD_COLOR)
        if image is None: raise ValueError("Cannot decode TUM RGB image")
        config=self.root/"calibration.json"
        data=json.loads(config.read_text()) if config.is_file() else None
        calibration=CameraCalibration(config,data,(image.shape[1],image.shape[0])) if data is not None else None
        self._finish(calibration)
        self.timing_source=str(self.root/"rgb.txt")+" (original Unix timestamps)"
        self.depth_timestamps_ns,self.depth_paths=(np.empty(0,np.int64),[])
        if (self.root/"depth.txt").is_file():
            self.depth_timestamps_ns,self.depth_paths=_image_index(self.root/"depth.txt",self.root,require_files=False)
        self.depth_payload_count=sum(path.is_file() for path in self.depth_paths)
        self.depth_scale=float(data.get("depth_scale",5000.)) if data is not None else 5000.
        if not np.isfinite(self.depth_scale) or self.depth_scale<=0:
            raise ValueError("TUM PNG depth scale must be positive")
        self.ground_truth_timestamps_ns,self.ground_truth_values=_numeric_index(self.root/"groundtruth.txt",7)
        _validate_ground_truth(self.ground_truth_values,self.root/"groundtruth.txt")
        self.depth_indices=[]
        for stamp in self.timestamps_ns:
            pivot=int(np.searchsorted(self.depth_timestamps_ns,stamp))
            candidates=[index for index in [pivot-1,pivot] if 0<=index<len(self.depth_paths)]
            closest=min(candidates,key=lambda index:abs(int(self.depth_timestamps_ns[index])-int(stamp))) if candidates else None
            self.depth_indices.append(closest if closest is not None and abs(int(self.depth_timestamps_ns[closest])-int(stamp))<=20_000_000 else None)

    def read_depth(self,i):
        if not 0<=i<self.count: raise ValueError("Frame outside source")
        index=self.depth_indices[i]
        if index is None:
            return None,{"available":False,"reason":"no depth image within 20 ms of RGB"}
        if not self.depth_paths[index].is_file():
            return None,{"available":False,"reason":"depth index exists but its image payload is absent"}
        depth=cv2.imread(str(self.depth_paths[index]),cv2.IMREAD_UNCHANGED)
        if depth is None or depth.ndim!=2 or depth.dtype!=np.uint16 or depth.shape!=(self.height,self.width):
            raise ValueError("TUM depth must be uint16 PNG matching original RGB dimensions")
        return depth,{"available":True,"timestamp_ns":int(self.depth_timestamps_ns[index]),
                      "rgb_delta_ns":int(self.depth_timestamps_ns[index])-self.timestamp_ns(i),
                      "units_per_meter":self.depth_scale,"invalid_value":0,"registered_to":"raw_rgb",
                      "processed_rgb_aligned":self.calibration is not None and self.calibration.maps is None}

    def dataset_metadata(self):
        return {"dataset_format":self.dataset_format,"primary_stream":"rgb","camera_view":"rgb",
                "timestamp_origin_ns":self.timestamp_ns(0),"timestamp_domain":"original_unix_ns",
                "relative_time_origin_ns":self.timestamp_ns(0),
                "streams":{"rgb":{"available":True,"count":self.count,"source":"dataset_sensor"},
                    "depth":{"available":self.depth_payload_count>0,"count":self.depth_payload_count,
                             "reference_count":len(self.depth_paths),
                             "reference_exists":bool(self.depth_paths) or self.source_manifest.get("depth_reference_exists",False),
                             "matched_rgb_frames":sum(index is not None and self.depth_paths[index].is_file() for index in self.depth_indices),
                             "association_max_delta_ns":20_000_000,"units_per_meter":self.depth_scale,
                             "invalid_value":0,"registered_to":"raw_rgb",
                             "processed_rgb_aligned":self.calibration is not None and self.calibration.maps is None},
                    "imu":{"available":False},
                    "ground_truth":{"available":bool(len(self.ground_truth_timestamps_ns)),
                        "count":len(self.ground_truth_timestamps_ns),"source":str(self.root/"groundtruth.txt"),
                        "kind":"dataset_ground_truth","pose_frame":"rgb_optical_pose_in_mocap_world",
                        "pose_convention":"T_world_camera","reference_frame":"mocap_world",
                        "sensor_frame":"rgb_optical","position_units":"meters",
                        "quaternion_order":"xyzw","transform_applied":False}},
                "original_size":[self.width,self.height],
                "consecutive_frames":self.source_manifest.get("consecutive_frames"),
                "processed_size":self.frame_calibration()["processed_size"],
                "camera_model":self.frame_calibration()["processed_camera_model"]}


def detect_source(path):
    path=Path(path).expanduser().resolve()
    root=path if path.is_dir() else path.parent
    candidates=[root,root.parent,root.parent.parent]
    if (path.is_dir() or path.name=="stereo.json") and (root/"stereo.json").is_file():
        from studio_extra_sources import StereoSource
        return StereoSource(root)
    if (path.is_dir() or path.name=="rgbd.json") and (root/"rgbd.json").is_file():
        from studio_rgbd_preview import RgbdPreviewSource
        return RgbdPreviewSource(root)
    if (path.is_dir() or path.name=="surround.json") and (root/"surround.json").is_file():
        from studio_surround import SurroundSource
        return SurroundSource(root)
    for candidate in candidates:
        for mav in [candidate/"mav0",candidate]:
            camera=mav/"cam0"
            recognizable=(camera/"data.csv").is_file() or (camera/"sensor.yaml").is_file() or (mav.name=="mav0" and camera.is_dir())
            if recognizable:
                if not (camera/"data.csv").is_file() or not (camera/"sensor.yaml").is_file():
                    raise ValueError("Incomplete EuRoC camera: data.csv and sensor.yaml are required; generic camera fallback is disabled")
                primary="cam1" if root.is_relative_to(mav) and "cam1" in root.relative_to(mav).parts else "cam0"
                return EurocSource(mav,primary)
        if (candidate/"rgb.txt").is_file():
            return TumRgbdSource(candidate)
    return None
