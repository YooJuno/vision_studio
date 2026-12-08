"""Independent camera/geometry/VO core. Camera FLU: forward, left, up."""
from __future__ import annotations
import json
import math
import re
import time
from pathlib import Path
import cv2
import numpy as np

# Camera optical (+right,+down,+forward) -> camera FLU.
C = np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
EDGES = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]

def read_image(path: Path, flags=cv2.IMREAD_COLOR):
    # Python opens the native filesystem path before OpenCV decodes the bytes.
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), flags) if data else None


def corners(box):
    local = np.array([[1,1,-1],[1,-1,-1],[-1,-1,-1],[-1,1,-1],
                      [1,1,1],[1,-1,1],[-1,-1,1],[-1,1,1]],float)*np.asarray(box["size"])/2
    a = box["yaw_rad"]
    r = np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
    return local@r.T+box["center"]

def project(points,k,projection=None):
    optical = np.asarray(points)@C
    if projection is None:
        homogeneous = optical@np.asarray(k).T
    else:
        homogeneous = np.c_[optical,np.ones(len(optical))]@np.asarray(projection).T
    valid = np.isfinite(homogeneous).all(1)&(homogeneous[:,2]>.1)
    return homogeneous[:,:2]/np.maximum(homogeneous[:,2:3],.1),valid

def quaternion(r):
    rv,_ = cv2.Rodrigues(np.asarray(r,float))
    angle = float(np.linalg.norm(rv))
    return [0.,0.,0.,1.] if angle<1e-10 else [*(rv[:,0]/angle*math.sin(angle/2)).tolist(),math.cos(angle/2)]

def align_positions(estimate,reference,scale=False):
    """Offline comparison only. Never silently turns monocular VO into meters."""
    a,b = np.asarray(estimate,float),np.asarray(reference,float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or len(a)<3:
        raise ValueError("Need at least three matched 3D positions")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Alignment needs finite positions")
    aa,bb = a-a.mean(0),b-b.mean(0)
    variance = np.mean(np.sum(aa*aa,axis=1))
    if variance<1e-12:
        raise ValueError("Cannot align a stationary trajectory")
    u,s,vt = np.linalg.svd(bb.T@aa/len(a))
    d = np.diag([1.,1.,1. if np.linalg.det(u@vt)>=0 else -1.])
    r = u@d@vt
    factor = float(np.sum(s*np.diag(d))/variance) if scale else 1.
    translation = b.mean(0)-factor*r@a.mean(0)
    aligned = factor*a@r.T+translation
    return aligned,{"alignment":"Sim3" if scale else "SE3","scale":factor,
                    "ate_rmse":float(np.sqrt(np.mean(np.sum((aligned-b)**2,axis=1)))),
                    "rotation":r.tolist(),"translation":translation.tolist()}

def read_tum(path,*,exact_timestamps=False):
    """Read TUM poses; exact mode returns integer ns in the first column."""
    rows=[]
    for number,line in enumerate(Path(path).read_text().splitlines(),1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            v=[float(x) for x in line.split()]
        except ValueError as error:
            raise ValueError(f"TUM row {number}: expected eight finite numbers") from error
        if len(v)!=8 or not np.isfinite(v).all():
            raise ValueError(f"TUM row {number}: expected eight finite numbers")
        if exact_timestamps:
            from studio_datasets import timestamp_ns
            v[0]=timestamp_ns(line.split()[0])
        if rows and v[0]<=rows[-1][0]:
            raise ValueError("TUM timestamps must increase")
        q=np.array(v[4:])
        if np.linalg.norm(q)<1e-8:
            raise ValueError("Zero quaternion")
        v[4:]=(q/np.linalg.norm(q)).tolist()
        rows.append(v)
    if not rows:
        raise ValueError("Empty trajectory")
    return rows

class DemoSource:
    count,fps,width,height = 100,10.,960,540
    name,synthetic = "Synthetic road / known geometry",True
    timing_source,calibration_source = "synthetic 10 Hz","synthetic ground truth"
    def __init__(self,scenario="drive"):
        if scenario not in {"drive","lead_departure","rear_approach"}:
            raise ValueError("Unknown synthetic scenario")
        self.scenario=scenario
        self.name="Synthetic "+scenario.replace("_"," ")+" / known geometry"
        self.ego_speed_mps=3.2 if scenario=="drive" else 0.
        self.T_vehicle_camera_flu={"translation":[0.,0.,0.],"orientation_xyzw":[0.,0.,0.,1.]}
        self.k=np.array([[670.,0,480.],[0,670.,270.],[0,0,1.]])
        rng=np.random.default_rng(42)
        self.landmarks=np.r_[
            np.c_[rng.uniform(2,95,1800),rng.uniform(-12,12,1800),np.full(1800,-1.6)],
            np.c_[rng.uniform(2,100,1600),rng.choice([-10.,10.],1600),rng.uniform(-1.5,8,1600)]]
        self.colors=rng.integers(75,235,(len(self.landmarks),3)).tolist()
    def time(self,i): return i/self.fps
    def timestamp_ns(self,i): return round(self.time(i)*1e9)
    def pose(self,i):
        return np.array([i*.32,.5*math.sin(i*.012),0.]) if self.scenario=="drive" else np.zeros(3)
    def frame(self,i):
        image=np.full((self.height,self.width,3),(65,48,35),np.uint8)
        image[270:]=(39,42,44)
        pos=self.pose(i)
        uv,valid=project(self.landmarks-pos,self.k)
        for j in np.argsort((self.landmarks-pos)[:,0])[::-1]:
            u,v=uv[j]
            if valid[j] and 4<u<956 and 4<v<536:
                s=2 if j%3 else 3
                cv2.rectangle(image,(int(u)-s,int(v)-s),(int(u)+s,int(v)+s),self.colors[j],-1)
        for y in [-5.4,-1.8,1.8,5.4]:
            for x in np.arange(0,100,6):
                uv,valid=project(np.array([[x,y,-1.59],[x+3,y,-1.59]])-pos,self.k)
                if valid.all(): cv2.line(image,tuple(uv[0].astype(int)),tuple(uv[1].astype(int)),(185,190,192),2)
        boxes=self.boxes(i)
        for box in sorted(boxes,key=lambda b:b["center"][0],reverse=True):
            uv,valid=project(corners(box),self.k)
            if valid.all(): cv2.fillConvexPoly(image,cv2.convexHull(uv.astype(np.int32)),(80,85,89))
        return image,boxes
    def boxes(self,i):
        pos=self.pose(i)
        boxes=[]
        objects=[
            ("car-17",[18+i*.14,0,-.8],[4.4,1.8,1.6],0.),
            ("car-08",[30+i*.22,3.6,-.85],[4.6,1.9,1.5],.03),
            ("ped-04",[26,-6.6+i*.012,-.72],[.55,.55,1.76],0.)]
        if self.scenario=="lead_departure":
            objects=[
                ("car-17",[18+max(0,self.time(i)-2)*1.8,0,-.8],[4.4,1.8,1.6],0.),
                ("car-08",[30,3.6,-.85],[4.6,1.9,1.5],.03)]
        elif self.scenario=="rear_approach":
            objects=[
                ("car-17",[18,0,-.8],[4.4,1.8,1.6],0.),
                ("rear-12",[-26+min(20,self.time(i)*2.4),0,-.8],[4.4,1.8,1.6],0.)]
        for ident,center,size,yaw in objects:
            boxes.append({"track_id":ident,"class_name":"pedestrian" if ident.startswith("ped") else "car",
                          "center":(np.asarray(center)-pos).tolist(),"size":size,"yaw_rad":yaw,
                          "source":"ground_truth","frame_id":"camera_flu"})
        return boxes
    def semantic_mask(self,i):
        mask=np.zeros((self.height,self.width),np.uint8)
        mask[270:]=1
        for box in sorted(self.boxes(i),key=lambda b:b["center"][0],reverse=True):
            uv,valid=project(corners(box),self.k)
            if valid.all():
                cv2.fillConvexPoly(mask,cv2.convexHull(uv.astype(np.int32)),3 if box["class_name"]=="pedestrian" else 2)
        return mask,{"source":"synthetic_ground_truth","kind":"ground_truth",
                     "classes":[{"id":0,"name":"background"},{"id":1,"name":"road"},
                                {"id":2,"name":"car"},{"id":3,"name":"pedestrian"}]}

class FileSource:
    synthetic=False
    def __init__(self,path):
        root=Path(path).expanduser().resolve()
        self.input_path=str(root)
        from studio_datasets import detect_source,read_source_manifest,file_recorded_clock
        directory=root if root.is_dir() else root.parent
        self.source_manifest,self.manifest_root=read_source_manifest([directory,directory.parent,directory.parent.parent])
        rig_image=(self.source_manifest.get("dataset_format") in {"surround_avm","calibrated_stereo","rgbd_manifest"} or
                   any((folder/name).is_file() for folder in [directory,directory.parent,directory.parent.parent]
                       for name in ("surround.json","stereo.json","rgbd.json")))
        if rig_image and root.is_file() and root.suffix.lower() in {".png",".jpg",".jpeg",".bmp",".tif",".tiff"}:
            # An explicitly selected rig image is a raw, untimed independent
            # camera input for 2D perception, not the whole AVM composite.
            self.source_manifest={"dataset_format":"image_sequence","independent_samples":True,
                "vo_supported":False,"camera_view":root.stem}
            self.manifest_root=None
        self._adapter=detect_source(root)
        if self._adapter is not None:
            return
        if self.source_manifest.get("dataset_format") in {"euroc_mav","tum_rgbd","surround_avm","calibrated_stereo","rgbd_manifest","kitti_stereo","rgbd_mapping"}:
            raise ValueError("Dataset format is incomplete: its required camera manifest or timestamp index is missing")
        self.name,self.cap,self.paths=str(root),None,[]
        self.independent_images=False
        self.vo_supported=True
        self.per_image_calibration=None
        self.label_to_image_translation=np.zeros(3)
        self.calibration_key=None
        self.image_camera=2
        self._next_video_index=0
        self.fps,self.times,self.timing_source=10.,None,"assumed 10 Hz"
        self.timestamps_ns=None
        self.clock_metadata={"timestamp_domain":"assumed_relative_time","timestamp_basis":"Assumed 10 Hz; no recorded camera clock"}
        self.calibration_source="approximate; load calibrated pinhole intrinsics for measurement"
        if root.is_file() and root.suffix.lower() not in {".png",".jpg",".jpeg",".bmp",".tif",".tiff"}:
            self.cap=cv2.VideoCapture(str(root))
            if not self.cap.isOpened(): raise ValueError("Cannot open video")
            self.count=int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps=float(self.cap.get(cv2.CAP_PROP_FPS))
            if np.isfinite(fps) and fps>0:
                self.fps,self.timing_source=fps,"video FPS (constant-rate assumption)"
                self.clock_metadata={"timestamp_domain":"video_constant_rate_assumption",
                                     "timestamp_basis":"Frame index / video FPS; no per-frame recorded camera clock"}
        else:
            if root.is_file(): self.paths=[root]
            else:
                for folder in [directory,directory/"image_2",directory/"image_02"/"data",directory/"cam0"/"data",directory/"images"]:
                    paths=[p for p in folder.glob("*") if p.suffix.lower() in {".png",".jpg",".jpeg",".bmp",".tif",".tiff"}]
                    if paths:
                        self.paths=sorted(paths,key=lambda p:[int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)",p.name)])
                        break
            self.count=len(self.paths)
        if not 0<self.count<=10_000_000: raise ValueError("No camera frames found")
        if self.paths:
            for camera in range(4):
                if any(part in {f"image_{camera}",f"image_0{camera}"} for part in self.paths[0].parts):
                    self.image_camera=camera
                    break
            candidates=[directory,directory.parent,directory.parent.parent,
                        self.paths[0].parent,self.paths[0].parent.parent]
            self.per_image_calibration=next((folder/"calib" for folder in candidates
                if (folder/"calib"/(self.paths[0].stem+".txt")).is_file()),None)
            if self.per_image_calibration is None and (self.source_manifest.get("dataset_format")=="kitti_object" or
                any((folder/"calib").is_dir() and (folder/"label_2").is_dir() for folder in candidates)):
                raise ValueError("KITTI Object import needs matching calib/<stem>.txt for every image")
            self.independent_images=self.per_image_calibration is not None
            self.independent_images|=self.source_manifest.get("independent_samples",False) is True
            # Class-annotated still image collections have no temporal contract
            # merely because their filenames happen to sort numerically.
            annotation_collection=any((folder/"classes.json").is_file() and
                any((folder/name).is_dir() for name in ["masks","labels_color","semantic_masks"])
                for folder in [directory,directory.parent])
            self.independent_images|=annotation_collection and self.source_manifest.get("consecutive_frames") is not True
            self.vo_supported=not self.independent_images and self.source_manifest.get("vo_supported",True) is not False
            if self.per_image_calibration is not None and any(not (self.per_image_calibration/(path.stem+".txt")).is_file() for path in self.paths):
                raise ValueError("KITTI Object import needs matching calib/<stem>.txt for every image")
        image=self.read(0)
        self.height,self.width=image.shape[:2]
        self.k=np.array([[max(self.width,self.height)*.9,0,self.width/2],
                         [0,max(self.width,self.height)*.9,self.height/2],[0,0,1.]])
        self.projection=np.c_[self.k,np.zeros(3)]
        if self.per_image_calibration is not None:
            self.load_projection(self.per_image_calibration/(self.paths[0].stem+".txt"))
        for folder in [] if self.per_image_calibration is not None else [directory,directory.parent,directory.parent.parent]:
            if (folder/"calibration.json").is_file():
                self.set_calibration(folder/"calibration.json"); break
            if (folder/"calib.txt").is_file():
                self.load_projection(folder/"calib.txt")
                break
        if self.paths and not self.independent_images:
            folders=[directory,directory.parent]
            if self.manifest_root is not None:
                folders.insert(0,self.manifest_root)
            if self.paths[0].parent.name=="data" and self.paths[0].parent.parent.name.startswith("image_0"):
                folders.insert(0,self.paths[0].parent.parent)
            clock=file_recorded_clock(self.paths,folders,self.source_manifest,self.manifest_root,allow_subset=root.is_file())
            if clock is not None:
                self.timestamps_ns,self.times,self.timing_source,self.clock_metadata=clock
                if self.count>1:
                    self.fps=float(1e9/np.median(np.diff(self.timestamps_ns)))
        if self.independent_images:
            self.timing_source="independent sample index; not recorded time"
            self.clock_metadata={"timestamp_domain":"independent_sample_index",
                                 "timestamp_basis":"Independent sample index; not recorded time"}
        self.timestamps_recorded=self.times is not None and not self.independent_images
        raw_camera_layout=bool(self.paths and self.paths[0].parent.name=="data" and
            self.paths[0].parent.parent.name in {"image_00","image_01","image_02","image_03"})
        raw_camera_layout|=str(self.source_manifest.get("dataset","")).startswith("KITTI Raw")
        self.dataset_format=self.source_manifest.get("dataset_format",
            "kitti_object" if self.per_image_calibration is not None else "kitti_raw" if raw_camera_layout else
            "video" if self.cap is not None else "image_sequence")
        self.camera_view=self.source_manifest.get("camera_view","camera")
        self.vo_unavailable_reason="Independent still-image samples are not an ordered temporal VO sequence" if self.independent_images else ""
        self.consecutive_frames=self.source_manifest.get("consecutive_frames")
        if self.source_manifest.get("consecutive_frames") is False and not self.independent_images:
            self.vo_supported=False
            self.vo_unavailable_reason="Sparse example contains nonconsecutive camera frames; use a consecutive recording for VO"
        typed_camera=self.paths and (self.paths[0].parent.name.startswith("image_") or
            (self.paths[0].parent.name=="data" and self.paths[0].parent.parent.name.startswith("image_")))
        if typed_camera and not self.independent_images and all(path.stem.isdigit() for path in self.paths):
            indices=[int(path.stem) for path in self.paths]
            if len(indices)>1 and any(b-a!=1 for a,b in zip(indices,indices[1:])):
                self.consecutive_frames=False
                self.vo_supported=False
                self.vo_unavailable_reason="Camera filenames contain nonconsecutive frame indices; use a consecutive recording for VO"
        typed_kitti=self.dataset_format=="kitti_raw" or str(self.source_manifest.get("dataset","")).startswith("KITTI Raw")
        if typed_kitti and (self.times is None or self.calibration_source.startswith("approximate")):
            self.vo_supported=False
            self.vo_unavailable_reason="KITTI Raw VO requires recorded same-camera timestamps and rectified camera calibration"
        if typed_camera and self.calibration_source.startswith("approximate"):
            self.vo_supported=False
            self.vo_unavailable_reason="Typed camera images need their matching camera calibration; VO disabled"
        if self.independent_images and self.calibration_source.startswith("approximate"):
            self.k=None
            self.projection=None
            self.calibration_source="unavailable: independent samples have no camera calibration"
        self.labels=next((p for p in [directory/"label_2",directory.parent/"label_2"] if p.is_dir()),None)
        self.masks=next((p for folder in [directory,directory.parent]
                        for p in [folder/"masks",folder/"semantic_masks",folder/"segmentation"]
                        if p.is_dir()),None)
        self.semantic_classes={}
        for folder in [directory,directory.parent]:
            classes=folder/"classes.json"
            if classes.is_file():
                catalog=json.loads(classes.read_text())
                entries=catalog.get("classes",[]) if isinstance(catalog,dict) else catalog
                if not isinstance(entries,list):
                    raise ValueError("Semantic classes.json must contain a classes list")
                for entry in entries:
                    if not isinstance(entry,dict) or not isinstance(entry.get("id"),int) or not isinstance(entry.get("name"),str):
                        raise ValueError("Semantic class entries need integer id and name")
                    self.semantic_classes[entry["id"]]=dict(entry)
                break
    def __getattr__(self,name):
        adapter=self.__dict__.get("_adapter")
        if adapter is not None:
            return getattr(adapter,name)
        raise AttributeError(name)
    def set_calibration(self,path):
        if self._adapter is not None:
            return self._adapter.set_calibration(path)
        if self.per_image_calibration is not None:
            raise ValueError("KITTI Object calibration is bound to each image stem; use its calib/<stem>.txt")
        data=json.loads(Path(path).read_text()); k=np.asarray(data["K"],float)
        if k.shape!=(3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0 or not np.allclose(k[2],[0,0,1],atol=1e-9):
            raise ValueError("K must be a finite 3x3 pinhole camera matrix")
        if data.get("width",self.width)!=self.width or data.get("height",self.height)!=self.height:
            raise ValueError("Calibration and camera frame sizes differ")
        distortion=np.asarray(data.get("D",[]),float)
        if data.get("model","pinhole")!="pinhole" or not np.isfinite(distortion).all() or np.any(np.abs(distortion)>1e-10):
            raise ValueError("VO needs undistorted pinhole frames; undistort fisheye/distorted inputs first")
        original=None
        original_key=None
        projection_keys=[key for key in data if re.fullmatch(r"P[0-3]|P_rect_0[0-3]",key)]
        if projection_keys:
            key=next((key for key in [f"P_rect_0{self.image_camera}",f"P{self.image_camera}"] if key in data),None)
            if key is None:
                raise ValueError("Calibration projection does not match the selected image camera")
            original=np.asarray(data[key],float)
            if original.shape!=(3,4) or not np.isfinite(original).all() or not np.allclose(original[:,:3],k,rtol=1e-10,atol=1e-10):
                raise ValueError("Original rectified camera projection does not match K")
            original_key=key
        self.k,self.calibration_source=k,str(path)
        self.projection=np.c_[k,k@self.label_to_image_translation]
        self.calibration_key=None
        self.calibrated=data.get("intrinsics_calibrated",True) is True
        self.calibration_reference=data.get("calibration_source")
        self.original_projection=original
        self.original_projection_key=original_key
        self.calibration_kind=data.get("calibration_kind","dataset_rectified_projection" if projection_keys else "provided_pinhole_intrinsics")
        # A later UI calibration import can satisfy a missing-intrinsics guard.
        # It cannot turn independent / sparse images into a temporal recording.
        if self.__dict__.get("vo_unavailable_reason") in {
                "Typed camera images need their matching camera calibration; VO disabled",
                "KITTI Raw VO requires recorded same-camera timestamps and rectified camera calibration"}:
            typed_kitti=self.dataset_format=="kitti_raw" or str(self.source_manifest.get("dataset","")).startswith("KITTI Raw")
            if not self.independent_images and self.consecutive_frames is not False and not (typed_kitti and self.times is None):
                self.vo_supported=self.source_manifest.get("vo_supported",True) is not False
                if self.vo_supported:
                    self.vo_unavailable_reason=""
    def load_projection(self,path):
        matrices={}
        keys=(f"P{self.image_camera}",f"P_rect_0{self.image_camera}")
        for line in Path(path).read_text().splitlines():
            if ":" not in line: continue
            key,value=line.split(":",1)
            if key.strip() not in keys: continue
            values=np.fromstring(value,sep=" ")
            if len(values)==12 and np.isfinite(values).all():
                matrices[key.strip()]=values.reshape(3,4)
        key=next((candidate for candidate in keys if candidate in matrices),None)
        if key is None:
            raise ValueError(f"Calibration {path} has no projection for image_{self.image_camera}; do not substitute another camera")
        projection=matrices[key]
        k=projection[:,:3]
        if min(k[0,0],k[1,1])<=0 or not np.allclose(k[2],[0,0,1],atol=1e-6):
            raise ValueError("KITTI rectified projection has invalid pinhole intrinsics")
        self.k,self.projection=k,projection
        # KITTI Object locations are in rectified camera0 coordinates. The
        # image camera has parallel rectified axes and this optical translation.
        self.label_to_image_translation=np.linalg.solve(k,projection[:,3])
        self.calibration_source=str(path)+":"+key
        self.calibration_key=key
        self.calibrated=True
        self.calibration_kind="dataset_rectified_projection"
        self.calibration_reference=self.calibration_source
        self.original_projection=projection.copy()
        self.original_projection_key=key
    def frame_calibration(self):
        if self._adapter is not None:
            return self._adapter.frame_calibration()
        return {"K":None if self.k is None else self.k.tolist(),
                "projection":None if self.projection is None else self.projection.tolist(),
                "source":self.calibration_source,"projection_key":self.calibration_key,
                "original_K":None if self.k is None else self.k.tolist(),
                "original_projection":None if getattr(self,"original_projection",None) is None else self.original_projection.tolist(),
                "original_projection_key":getattr(self,"original_projection_key",None),
                "intrinsics_calibrated":getattr(self,"calibrated",False),
                "calibration_kind":getattr(self,"calibration_kind","approximate"),
                "calibration_reference":getattr(self,"calibration_reference",None),
                "width":self.width,"height":self.height,
                "original_camera_model":"pinhole" if self.k is not None else "unknown",
                "processed_camera_model":"pinhole" if self.k is not None else "unknown",
                "original_size":[self.width,self.height],"processed_size":[self.width,self.height],
                "undistortion_applied":False,
                "image_camera":f"camera{self.image_camera}_rectified_optical" if self.calibration_key else
                    "image_camera_optical" if self.k is not None else "unknown",
                "box_frame":"camera_flu",
                "label_frame":"camera0_rectified_optical" if self.calibration_key else
                    "image_camera_optical" if self.k is not None else "unknown",
                "T_image_optical_label_rect":{"translation":self.label_to_image_translation.tolist(),
                                               "orientation_xyzw":[0.,0.,0.,1.]} if self.calibration_key else None}
    def project_box(self,box):
        if self._adapter is not None:
            if self.k is None:
                raise ValueError("Cannot project a box without camera calibration")
            return project(corners(box),self.k)
        # Native boxes live in the actual image-camera FLU frame. Convert their
        # corners back to the label frame before applying the preserved full P.
        label_corners=corners(box)-(C@self.label_to_image_translation)
        return project(label_corners,self.k,self.projection)
    def read(self,i):
        if self._adapter is not None:
            return self._adapter.read(i)
        if not 0<=i<self.count: raise ValueError("Frame outside source")
        if self.cap is not None:
            if i!=self._next_video_index:
                if not self.cap.set(cv2.CAP_PROP_POS_FRAMES,i):
                    raise ValueError(f"Video backend cannot seek to frame {i}")
            ok,image=self.cap.read()
            if not ok: raise ValueError(f"Cannot decode frame {i}")
            self._next_video_index=i+1
        else:
            image=read_image(self.paths[i])
            if image is None: raise ValueError(f"Cannot decode {self.paths[i].name}")
        if not self.independent_images and image.shape[:2] != (getattr(self,"height",image.shape[0]),getattr(self,"width",image.shape[1])):
            raise ValueError("Camera frame size changed within the recording")
        return image
    def time(self,i):
        if self._adapter is not None:
            return self._adapter.time(i)
        return float(self.times[i]) if self.times is not None else i/self.fps
    def timestamp_ns(self,i):
        if self._adapter is not None:
            return self._adapter.timestamp_ns(i)
        if self.timestamps_ns is not None:
            return int(self.timestamps_ns[i])
        return round(self.time(i)*1e9)
    def frame(self,i):
        if self._adapter is not None:
            return self._adapter.frame(i)
        image,boxes=self.read(i),[]
        if self.per_image_calibration is not None:
            self.height,self.width=image.shape[:2]
            self.load_projection(self.per_image_calibration/(self.paths[i].stem+".txt"))
        path=self.labels/(self.paths[i].stem+".txt") if self.labels is not None and self.paths else None
        if path is not None and path.is_file():
            for line in path.read_text().splitlines():
                v=line.split()
                if len(v)<15 or v[0]=="DontCare": continue
                h,w,l=map(float,v[8:11]); x,y,z,a=map(float,v[11:15])
                if not np.isfinite([h,w,l,x,y,z,a]).all() or min(h,w,l)<=0 or z<=0: continue
                center=C@(np.array([x,y-h/2,z])+self.label_to_image_translation)
                boxes.append({"class_name":v[0],"track_id":"","center":center.tolist(),"size":[l,w,h],
                              "yaw_rad":-a-math.pi/2,"source":"ground_truth","frame_id":"camera_flu"})
        return image,boxes
    def close(self):
        if self._adapter is not None:
            return self._adapter.close()
        if self.cap is not None: self.cap.release()
    def semantic_mask(self,i):
        if self._adapter is not None:
            return self._adapter.semantic_mask(i)
        if self.masks is None or not self.paths:
            return None,{"source":None,"kind":"ground_truth","error":"No imported semantic mask for this camera frame"}
        path=self.masks/(self.paths[i].stem+".png")
        if not path.is_file():
            return None,{"source":None,"kind":"ground_truth","error":"No imported semantic mask for this camera frame"}
        mask=read_image(path,cv2.IMREAD_UNCHANGED)
        if mask is None or mask.ndim!=2 or mask.shape!=(self.height,self.width):
            return None,{"source":"provided_mask_annotation","kind":"ground_truth",
                         "error":"Imported masks must be single-channel class IDs matching camera dimensions"}
        ids=np.unique(mask).tolist()
        return mask,{"source":"provided_mask_annotation","kind":"ground_truth",
                     "classes":[self.semantic_classes.get(int(value),{"id":int(value),"name":f"class_{value}"}) for value in ids],
                     "annotation_path":str(path)}
    def dataset_metadata(self):
        if self._adapter is not None:
            return self._adapter.dataset_metadata()
        return {"dataset_format":self.dataset_format,"camera_view":self.camera_view,
                **self.clock_metadata,
                "consecutive_frames":self.consecutive_frames,
                "original_size":[self.width,self.height],"processed_size":[self.width,self.height],
                "camera_model":"pinhole" if self.k is not None else "unknown",
                "streams":{"rgb":{"available":True,"count":self.count,"source":"input_camera"},
                           "semantic_ground_truth":{"available":self.masks is not None,"kind":"provided_annotation"},
                           "box_ground_truth":{"available":self.labels is not None,"kind":"provided_annotation"}}}

def metadata(s):
    result={"name":s.name,"count":s.count,"fps":s.fps,"width":s.width,"height":s.height,
            "input_path":getattr(s,"input_path",None),
            "K":None if s.k is None else s.k.tolist(),
            "calibration_source":s.calibration_source,"timing_source":s.timing_source,"synthetic":s.synthetic,
            "camera_frame":"camera_flu","box_units":"meters",
            "units":"meters","geometry_source":"synthetic_ground_truth" if s.synthetic else "dataset_annotations",
            "intrinsics_calibrated":getattr(s,"calibrated",not s.calibration_source.startswith(("approximate","unavailable"))),
            "scenario":getattr(s,"scenario","recording"),
            "dataset_format":getattr(s,"dataset_format","synthetic" if s.synthetic else "unknown"),
            "timestamps_recorded":getattr(s,"timestamps_recorded",False),
            "camera_view":getattr(s,"camera_view","front"),
            "ego_speed_mps":getattr(s,"ego_speed_mps",None),
            "T_vehicle_camera_flu":getattr(s,"T_vehicle_camera_flu",None),
            "scenario_note":"rear object in synthetic 3D ground truth; no rear detector"
                if getattr(s,"scenario","")=="rear_approach" else ""}
    result["vo_supported"]=getattr(s,"vo_supported",True)
    result["vo_unavailable_reason"]=getattr(s,"vo_unavailable_reason","")
    result["independent_images"]=getattr(s,"independent_images",False)
    if hasattr(s,"frame_calibration"):
        result["camera_calibration"]=s.frame_calibration()
    if hasattr(s,"dataset_metadata"):
        result.update(s.dataset_metadata())
    return result

class VisualOdometry:
    """Ordered ORB/KLT baselines. Translation has arbitrary scale; no loop closure."""
    def __init__(self,method,k,first_frame=0):
        if method not in {"orb_vo","klt_vo"}: raise ValueError("Unknown baseline")
        k=np.asarray(k,float)
        if k.shape!=(3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0:
            raise ValueError("VO requires finite calibrated pinhole intrinsics")
        if type(first_frame) is not int or first_frame<0:
            raise ValueError("VO start frame must be a nonnegative integer")
        self.method,self.k,self.previous,self.index=method,k,None,first_frame-1
        self.last_timestamp_ns=None
        self.transform,self.rows,self.orb=np.eye(4),[],cv2.ORB_create(nfeatures=2200)
        self.previous_orb=None
    def step(self,image,index,timestamp,timestamp_ns=None):
        if index!=self.index+1: raise ValueError("VO requires every frame in order; reset before seeking")
        if not np.isfinite(timestamp):
            raise ValueError("Frame timestamp must be finite")
        if timestamp_ns is None:
            timestamp_ns=round(timestamp*1e9)
        elif not isinstance(timestamp_ns,(int,np.integer)) or isinstance(timestamp_ns,bool):
            raise ValueError("Exact timestamp_ns must be an integer")
        timestamp_ns=int(timestamp_ns)
        if self.last_timestamp_ns is not None and timestamp_ns<=self.last_timestamp_ns:
            raise ValueError("VO timestamps must strictly increase")
        if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
            raise ValueError("VO requires uint8 BGR camera frames")
        if self.previous is not None and image.shape[:2]!=self.previous.shape:
            raise ValueError("VO frame dimensions changed; reset the estimator")
        start=time.perf_counter(); gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        current_orb=self.orb.detectAndCompute(gray,None) if self.method=="orb_vo" else None
        p0,p1=np.empty((0,2),np.float32),np.empty((0,2),np.float32)
        status,inliers="initialized",0
        if self.previous is not None:
            if self.method=="orb_vo":
                a,da=self.previous_orb; b,db=current_orb
                if da is not None and db is not None:
                    pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2)
                    matches=[p[0] for p in pairs if len(p)==2 and p[0].distance<.72*p[1].distance]
                    p0=np.float32([a[m.queryIdx].pt for m in matches]).reshape(-1,2)
                    p1=np.float32([b[m.trainIdx].pt for m in matches]).reshape(-1,2)
            else:
                old=cv2.goodFeaturesToTrack(self.previous,maxCorners=1800,qualityLevel=.01,minDistance=9)
                if old is not None:
                    new,good,_=cv2.calcOpticalFlowPyrLK(self.previous,gray,old,None)
                    if new is not None:
                        back,good_back,_=cv2.calcOpticalFlowPyrLK(gray,self.previous,new,None)
                        if back is not None:
                            keep=good.ravel().astype(bool)&good_back.ravel().astype(bool)&(np.linalg.norm(old-back,axis=2).ravel()<1)
                            p0,p1=old[keep,0],new[keep,0]
            keep=np.isfinite(p0).all(1)&np.isfinite(p1).all(1); p0,p1=p0[keep],p1[keep]
            status="insufficient_features"
            if len(p0)>=20:
                status="low_parallax"
                if np.median(np.linalg.norm(p1-p0,axis=1))>.15:
                    e,mask=cv2.findEssentialMat(p0,p1,self.k,cv2.RANSAC,.999,1.)
                    status="pose_unreliable"
                    if e is not None and mask is not None and e.shape==(3,3):
                        # Default recoverPose removes points farther than 50
                        # normalized baselines. Forward road motion often has
                        # useful background points farther away than that.
                        recovered=cv2.recoverPose(e,p0,p1,self.k,distanceThresh=1000.,mask=mask)
                        inliers,r,t,pose_mask=recovered[:4]
                        if inliers>=15 and inliers/max(1,len(p0))>=.25:
                            relative=np.eye(4); relative[:3,:3],relative[:3,3]=r,t[:,0]
                            self.transform=self.transform@np.linalg.inv(relative); status="tracked"
                            p1=p1[pose_mask.ravel()>0]
        self.previous,self.index,self.last_timestamp_ns=gray,index,timestamp_ns
        self.previous_orb=current_orb
        r=C@self.transform[:3,:3]@C.T; position=C@self.transform[:3,3]
        row={"frame":index,"timestamp_ns":timestamp_ns,"position":position.tolist(),
             "orientation_xyzw":quaternion(r),"status":status,"inliers":int(inliers),
             "processing_ms":(time.perf_counter()-start)*1000,"units":"arbitrary",
             "pose_valid":status in {"initialized","tracked"}}
        self.rows.append(row)
        return row,p1

def write_run(folder,vo,source):
    if not vo.rows:
        raise ValueError("Cannot export an empty VO run")
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=False)
    with (folder/"trajectory.tum").open("w") as out:
        out.write("# timestamp tx ty tz qx qy qz qw; camera_flu; arbitrary scale\n")
        for row in vo.rows:
            # Invalid frames keep their last display pose in run.json, but are
            # not presented as accepted estimates to trajectory evaluators.
            if not row.get("pose_valid",row["status"] in {"initialized","tracked"}):
                continue
            ns=int(row["timestamp_ns"]); seconds,fraction=divmod(abs(ns),1_000_000_000)
            stamp=("-" if ns<0 else "")+f"{seconds}.{fraction:09d}"
            out.write(stamp+" "+" ".join(f"{v:.12g}" for v in [*row["position"],*row["orientation_xyzw"]])+"\n")
    manifest={"schema_version":1,"algorithm":vo.method,"kind":"visual_odometry","units":"arbitrary",
              "pose_convention":"T_world_camera_flu","quaternion_order":"xyzw","ordered_frames":True,
              "source":metadata(source),"frames":vo.rows}
    manifest["accepted_poses"]=sum(row.get("pose_valid",False) for row in vo.rows)
    manifest["loop_closure"]=False
    (folder/"run.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
    return str(folder)
