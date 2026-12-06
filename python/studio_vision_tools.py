"""CPU image tools with explicit pixel units and bounded tracker state.

These are small baselines, not ByteTrack, physical object velocity estimation,
camera fault diagnosis, or a collision-risk estimator. Camera motion contributes
to both image-space tracking velocities and optical flow.
"""
from __future__ import annotations
import math
import time
import cv2
import numpy as np
import studio_native_kernels as native


def _gray(image):
    if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim not in {2,3} or not min(image.shape[:2]):
        raise ValueError("Expected a nonempty uint8 grayscale or BGR image")
    if image.ndim==3 and image.shape[2]!=3:
        raise ValueError("Color images must have three BGR channels")
    return np.ascontiguousarray(image if image.ndim==2 else cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))


def _bgr(image):
    return cv2.cvtColor(image,cv2.COLOR_GRAY2BGR) if image.ndim==2 else image.copy()


def _iou(a,b):
    low=np.maximum(a[:2],b[:2]);high=np.minimum(a[2:],b[2:])
    intersection=float(np.maximum(0.,high-low).prod())
    area_a=float((a[2]-a[0])*(a[3]-a[1]));area_b=float((b[2]-b[0])*(b[3]-b[1]))
    return intersection/(area_a+area_b-intersection) if intersection else 0.


def _optimal_assignment(cost):
    """Gated maximum-cardinality, minimum-cost rectangular assignment.

Shortest augmenting paths solve the assignment globally. Dummy columns permit
unmatched rows; their penalty prioritizes feasible cardinality over IoU cost.
No SciPy dependency is required.
"""
    cost=np.asarray(cost,float)
    if cost.ndim!=2:
        raise ValueError("Assignment costs must be a matrix")
    rows,columns=cost.shape
    if not rows or not columns:
        return []
    if np.any(np.isnan(cost)) or np.any(cost[np.isfinite(cost)]<0) or np.any(cost[np.isfinite(cost)]>1):
        raise ValueError("Finite gated assignment costs must be between zero and one")
    penalty=float(rows+1)
    matrix=np.concatenate((np.where(np.isfinite(cost),cost,penalty*(rows+1)),
                           np.full((rows,rows),penalty)),axis=1)
    total=matrix.shape[1]
    u=np.zeros(rows+1);v=np.zeros(total+1)
    owner=np.zeros(total+1,np.int64);way=np.zeros(total+1,np.int64)
    for row in range(1,rows+1):
        owner[0]=row;column=0
        slack=np.full(total+1,np.inf);used=np.zeros(total+1,bool)
        while True:
            used[column]=True
            current=int(owner[column])
            available=np.flatnonzero(~used[1:])+1
            reduced=matrix[current-1,available-1]-u[current]-v[available]
            better=reduced<slack[available]
            changed=available[better];slack[changed]=reduced[better];way[changed]=column
            next_column=int(available[np.argmin(slack[available])]);delta=float(slack[next_column])
            u[owner[used]]+=delta;v[used]-=delta;slack[~used]-=delta
            column=next_column
            if not owner[column]:
                break
        while column:
            previous=int(way[column]);owner[column]=owner[previous];column=previous
    return [(int(owner[column])-1,column-1) for column in range(1,columns+1)
            if owner[column] and np.isfinite(cost[int(owner[column])-1,column-1])]


def _measurement(box):
    return np.r_[(box[:2]+box[2:])*.5,box[2:]-box[:2]]


def _box(state):
    return np.r_[state[:2]-state[2:4]*.5,state[:2]+state[2:4]*.5]


class Tracker2D:
    """IoU-greedy or constant-velocity Kalman + gated optimal association.

    Call reset on a source/model change or seek. Nonmonotonic clocks, a long
    temporal gap and an observed image-size change reset automatically. Repeated
    preview requests should reuse the caller's result instead of updating twice.
    """
    def __init__(self,method="kalman_iou",*,iou_threshold=.2,min_confidence=.25,
                 max_missing_s=.75,max_missing_frames=5,max_tracks=128,
                 max_detections=128,max_gap_s=2.):
        if method not in {"kalman_iou","iou"}:
            raise ValueError("Unknown 2D tracker; choose kalman_iou or iou")
        for name,value in [("iou_threshold",iou_threshold),("min_confidence",min_confidence)]:
            if not isinstance(value,(int,float,np.number)) or isinstance(value,(bool,np.bool_)) or not math.isfinite(value) or not 0<value<=1:
                raise ValueError(name+" must be finite and in (0,1]")
        for name,value in [("max_tracks",max_tracks),("max_detections",max_detections),("max_missing_frames",max_missing_frames)]:
            if not isinstance(value,(int,np.integer)) or isinstance(value,(bool,np.bool_)) or not 0<int(value)<=1024:
                raise ValueError(name+" must be an integer between 1 and 1024")
        for name,value in [("max_missing_s",max_missing_s),("max_gap_s",max_gap_s)]:
            if not isinstance(value,(int,float,np.number)) or isinstance(value,(bool,np.bool_)) or not math.isfinite(value) or value<=0:
                raise ValueError(name+" must be finite and positive")
        self.method=method;self.iou_threshold=float(iou_threshold);self.min_confidence=float(min_confidence)
        self.max_missing_ns=round(float(max_missing_s)*1e9);self.max_gap_ns=round(float(max_gap_s)*1e9)
        self.max_missing_frames=int(max_missing_frames);self.max_tracks=int(max_tracks);self.max_detections=int(max_detections)
        self.epoch=0;self.reset()

    def reset(self,reason="new_sequence"):
        self.epoch+=1;self.tracks={};self.next_id=1;self.last_timestamp_ns=None
        self.image_size=None;self.reset_reason=str(reason)

    def _info(self,state,**extra):
        return {"available":state!="suppressed","state":state,"method":self.method,
                "association":"gated optimal assignment" if self.method=="kalman_iou" else "greedy IoU",
                "association_backend":"cpp" if native.LIBRARY is not None else "python",
                "motion_model":"constant-velocity Kalman" if self.method=="kalman_iou" else "last observed box",
                "coordinate_units":"pixels","velocity_units":"pixels/second",
                "pixel_frame":"image +x right, +y down","ego_motion_compensated":False,
                "velocity_scope":"image motion includes camera motion; not physical object speed",
                "uses_input_track_ids":False,"epoch":self.epoch,"reset_reason":self.reset_reason,
                "active_tracks":len(self.tracks),"image_size":None if self.image_size is None else list(self.image_size),
                "iou_threshold":self.iou_threshold,"min_confidence":self.min_confidence,
                "max_missing_s":self.max_missing_ns/1e9,"max_missing_frames":self.max_missing_frames,
                "max_tracks":self.max_tracks,**extra}

    def _parse(self,detections):
        if not isinstance(detections,(list,tuple)):
            raise ValueError("2D detections must be a list of bbox_xyxy dictionaries")
        accepted=[];rejected=low_confidence=0;sizes=set()
        for detection in detections:
            try:
                if not isinstance(detection,dict):raise ValueError()
                box=np.asarray(detection["bbox_xyxy"],float)
                confidence=float(detection.get("confidence",1.))
                name=detection["class_name"]
                if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[2:]<=box[:2]) or not isinstance(name,str) or not name or not math.isfinite(confidence) or not 0<=confidence<=1:
                    raise ValueError()
                size=detection.get("image_size")
                if size is not None:
                    if not isinstance(size,(list,tuple)) or len(size)!=2 or any(not isinstance(value,(int,np.integer)) or isinstance(value,(bool,np.bool_)) or value<=0 for value in size):
                        raise ValueError()
                    size=tuple(map(int,size));sizes.add(size)
                if confidence<self.min_confidence:
                    low_confidence+=1;continue
                ident=detection.get("class_id")
                if not isinstance(ident,(int,np.integer)) or isinstance(ident,(bool,np.bool_)):
                    ident=None
                accepted.append({"box":box.copy(),"class_name":name,"class_id":None if ident is None else int(ident),
                                 "confidence":confidence,"detection_source":str(detection.get("source","supplied_detections"))})
            except (ValueError,TypeError,KeyError,OverflowError):
                rejected+=1
        if len(sizes)>1:
            raise ValueError("2D detection image_size values disagree within one frame")
        accepted.sort(key=lambda detection:-detection["confidence"])
        dropped=max(0,len(accepted)-self.max_detections)
        return accepted[:self.max_detections],next(iter(sizes),None),rejected,low_confidence,dropped

    def _predict(self,track,stamp):
        if self.method=="kalman_iou":
            dt=(stamp-track["state_ns"])/1e9
            if native.LIBRARY is not None:
                native.kalman_predict(track["state"],track["covariance"],dt)
            else:
                transition=np.eye(8);transition[:4,4:]=np.eye(4)*dt
                process=np.zeros((8,8));eye=np.eye(4)*2500.
                process[:4,:4]=eye*dt**4/4;process[:4,4:]=eye*dt**3/2
                process[4:,:4]=eye*dt**3/2;process[4:,4:]=eye*dt**2
                track["state"]=transition@track["state"]
                track["covariance"]=transition@track["covariance"]@transition.T+process
        track["state_ns"]=stamp;track["age_frames"]+=1

    def _correct(self,track,detection,stamp):
        observed=_measurement(detection["box"])
        if self.method=="kalman_iou":
            if native.LIBRARY is not None:
                native.kalman_correct(track["state"],track["covariance"],observed)
            else:
                covariance=track["covariance"];noise=np.eye(4)*4.
                gain=np.linalg.solve(covariance[:4,:4]+noise,covariance[:4,:]).T
                track["state"]+=gain@(observed-track["state"][:4])
                residual=np.eye(8);residual[:,:4]-=gain
                track["covariance"]=residual@covariance@residual.T+gain@noise@gain.T
        else:
            dt=(stamp-track["last_seen_ns"])/1e9
            track["state"][4:]=(observed-track["last_observed"])/dt
            track["state"][:4]=observed
        track.update(detection);track["last_observed"]=observed
        track["last_seen_ns"]=stamp;track["hits"]+=1;track["missed_frames"]=0

    def update(self,detections,timestamp_ns):
        started=time.perf_counter()
        if not isinstance(timestamp_ns,(int,np.integer)) or isinstance(timestamp_ns,(bool,np.bool_)) or not -(2**63)<=int(timestamp_ns)<2**63:
            self.reset("invalid_timestamp")
            return [],self._info("suppressed",error="timestamp_ns must be signed 64-bit integer nanoseconds")
        stamp=int(timestamp_ns)
        parsed,size,rejected,low,dropped=self._parse(detections)
        if self.last_timestamp_ns is not None:
            if stamp<=self.last_timestamp_ns:self.reset("non_monotonic_timestamp")
            elif stamp-self.last_timestamp_ns>self.max_gap_ns:self.reset("temporal_gap")
        if size is not None:
            if self.image_size is not None and list(size)!=self.image_size:self.reset("image_size_changed")
            self.image_size=list(size)
        self.tracks={key:track for key,track in self.tracks.items() if stamp-track["last_seen_ns"]<=self.max_missing_ns}
        for track in self.tracks.values():self._predict(track,stamp)
        self.tracks={key:track for key,track in self.tracks.items() if np.isfinite(track["state"]).all() and np.all(track["state"][2:4]>0)}
        keys=list(self.tracks)
        matches=self._associate(keys,parsed)
        matched_tracks={row for row,_ in matches};matched_detections={column for _,column in matches}
        for row,column in matches:self._correct(self.tracks[keys[row]],parsed[column],stamp)
        for row,key in enumerate(keys):
            if row not in matched_tracks:self.tracks[key]["missed_frames"]+=1
        self.tracks={key:track for key,track in self.tracks.items() if track["missed_frames"]<=self.max_missing_frames}
        overflow=0
        for column,detection in enumerate(parsed):
            if column in matched_detections:continue
            if len(self.tracks)>=self.max_tracks:overflow+=1;continue
            key=self.next_id;self.next_id+=1;observed=_measurement(detection["box"])
            self.tracks[key]={**detection,"state":np.r_[observed,np.zeros(4)],
                "covariance":np.diag([10.]*4+[10000.]*4),"last_observed":observed,
                "first_seen_ns":stamp,"last_seen_ns":stamp,"state_ns":stamp,
                "age_frames":1,"hits":1,"missed_frames":0}
        self.last_timestamp_ns=stamp
        result=[]
        for key,track in sorted(self.tracks.items()):
            coasting=track["missed_frames"]>0
            item={"track_id":f"t2-{self.epoch}-{key}","class_name":track["class_name"],
                "class_id":track["class_id"],"confidence":track["confidence"],
                "bbox_xyxy":_box(track["state"]).tolist(),"observed_bbox_xyxy":track["box"].tolist(),
                "velocity_px_s":track["state"][4:6].tolist(),"age_s":(stamp-track["first_seen_ns"])/1e9,
                "age_frames":track["age_frames"],"hits":track["hits"],"missed_frames":track["missed_frames"],
                "status":"coasting" if coasting else "confirmed" if track["hits"]>=2 else "tentative",
                "observed_this_frame":not coasting,"source":"prediction","detection_source":track["detection_source"],
                "coordinate_units":"pixels","velocity_units":"pixels/second",
                "ego_motion_compensated":False,"tracking_source":self.method}
            if self.image_size is not None:item["image_size"]=list(self.image_size)
            result.append(item)
        info=self._info("tracking",input_detections=len(detections),accepted_detections=len(parsed),
            rejected_detections=rejected,low_confidence_detections=low,detection_limit_dropped=dropped,
            capacity_dropped=overflow,input_sources=sorted({detection["detection_source"] for detection in parsed}),
            processing_ms=(time.perf_counter()-started)*1000)
        self.reset_reason=""
        return result,info

    def _associate(self,keys,parsed):
        if native.LIBRARY is not None:
            tracks=[(_box(self.tracks[key]["state"]),self.tracks[key]["class_name"]) for key in keys]
            detections=[(detection["box"],detection["class_name"]) for detection in parsed]
            return native.match_2d(tracks,detections,self.iou_threshold,self.method=="kalman_iou")
        cost=np.full((len(keys),len(parsed)),np.inf)
        for row,key in enumerate(keys):
            track=self.tracks[key];expected=_box(track["state"])
            for column,detection in enumerate(parsed):
                if detection["class_name"]!=track["class_name"]:continue
                overlap=_iou(expected,detection["box"])
                if overlap>=self.iou_threshold:cost[row,column]=1-overlap
        if self.method=="kalman_iou":
            matches=_optimal_assignment(cost)
        else:
            matches=[];used_rows=set();used_columns=set()
            for row,column in sorted(zip(*np.where(np.isfinite(cost))),key=lambda pair:cost[pair]):
                if row not in used_rows and column not in used_columns:
                    matches.append((int(row),int(column)));used_rows.add(row);used_columns.add(column)
        return matches


def dense_flow(previous,current,method="farneback",*,visualization_max_px=20.):
    """Previous-to-current image displacement in pixels per frame pair."""
    started=time.perf_counter();gray=_gray(current)
    if method not in {"farneback","dis"}:raise ValueError("Unknown dense flow method")
    if not isinstance(visualization_max_px,(int,float)) or isinstance(visualization_max_px,bool) or not math.isfinite(visualization_max_px) or visualization_max_px<=0:
        raise ValueError("visualization_max_px must be finite and positive")
    info={"method":method,"kind":"estimate","source":"opencv_dense_optical_flow","provider":"OpenCV / CPU",
          "flow_units":"pixels/frame","direction":"previous_to_current","pixel_frame":"image +x right, +y down",
          "ego_motion_compensated":False,"metric_motion_available":False,"ttc_available":False,
          "scope":"Apparent image motion includes camera motion; no physical velocity or TTC",
          "image_size":[gray.shape[1],gray.shape[0]],"visualization_max_magnitude_px":float(visualization_max_px)}
    if previous is None:
        return _bgr(current),{**info,"available":False,"error":"A previous ordered camera frame is required",
                              "processing_ms":(time.perf_counter()-started)*1000}
    old=_gray(previous)
    if old.shape!=gray.shape:raise ValueError("Dense flow images must have equal sizes")
    if min(gray.shape)<16:raise ValueError("Dense flow images must be at least 16x16")
    if method=="farneback":
        flow=cv2.calcOpticalFlowFarneback(old,gray,None,.5,3,21,3,5,1.2,0)
    else:
        if not hasattr(cv2,"DISOpticalFlow_create"):raise ValueError("This OpenCV runtime has no DIS optical flow")
        flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(old,gray,None)
    valid=np.isfinite(flow).all(2)
    magnitude=np.linalg.norm(np.where(valid[:,:,None],flow,0.).astype(np.float64),axis=2)
    angle=np.arctan2(flow[:,:,1],flow[:,:,0])%(2*np.pi)
    hsv=np.zeros((*gray.shape,3),np.uint8)
    hsv[:,:,0]=np.asarray(np.where(valid,angle,0)*90/np.pi,np.uint8)
    hsv[:,:,1]=255;hsv[:,:,2]=np.asarray(np.clip(magnitude/visualization_max_px*255,0,255),np.uint8)
    visualization=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
    values=magnitude[valid];samples=flow[valid]
    return visualization,{**info,"available":bool(valid.any()),"image_size":[gray.shape[1],gray.shape[0]],
        "valid_fraction":float(valid.mean()),"median_dx_px":float(np.median(samples[:,0])) if len(samples) else None,
        "median_dy_px":float(np.median(samples[:,1])) if len(samples) else None,
        "median_magnitude_px":float(np.median(values)) if len(values) else None,
        "mean_magnitude_px":float(values.mean()) if len(values) else None,
        "p95_magnitude_px":float(np.percentile(values,95)) if len(values) else None,
        "processing_ms":(time.perf_counter()-started)*1000}


def image_quality(image,previous=None):
    """Heuristic evidence only: scene, camera settings and resolution affect it."""
    started=time.perf_counter();gray=_gray(image)
    laplacian=float(cv2.Laplacian(gray,cv2.CV_64F).var())
    mean=float(gray.mean());dark=float(np.mean(gray<=10));bright=float(np.mean(gray>=245))
    candidates=[]
    if laplacian<40.:candidates.append("low_texture_or_blur_candidate")
    if mean<40. or dark>.5:candidates.append("underexposure_candidate")
    if mean>215. or bright>.5:candidates.append("overexposure_candidate")
    delta=None;unchanged=None
    if previous is not None:
        old=_gray(previous)
        if old.shape!=gray.shape:raise ValueError("Quality comparison images must have equal sizes")
        difference=cv2.absdiff(old,gray)
        delta=float(difference.mean());unchanged=bool(delta<=.25 and np.mean(difference>2)<=.001)
        if unchanged:candidates.append("unchanged_image_candidate")
    return {"available":True,"kind":"heuristic","source":"image_quality_heuristics","provider":"OpenCV / CPU",
            "image_size":[gray.shape[1],gray.shape[0]],"mean_luma":mean,"std_luma":float(gray.std()),
            "dark_fraction":dark,"bright_fraction":bright,"laplacian_variance":laplacian,
            "mean_absolute_gray_delta":delta,"unchanged_candidate":unchanged,"candidates":candidates,
            "thresholds":{"blur_laplacian_variance":40.,"dark_gray_max":10,"bright_gray_min":245},
            "scope":"Heuristic candidates only; a static, dark or textureless scene can be normal. No camera fault confirmed.",
            "processing_ms":(time.perf_counter()-started)*1000}
