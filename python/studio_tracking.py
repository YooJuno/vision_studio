"""Constant-velocity greedy association over supplied 3D boxes.

This module does not detect objects. Input GT IDs are deliberately ignored.
Velocities are relative to the camera frame, not world-frame object speeds.
"""
from __future__ import annotations
import math
import numpy as np


class CvGreedyTracker:
    def __init__(self,gate_m=3.,max_missing_s=.7):
        self.gate_m=float(gate_m)
        self.max_missing_s=float(max_missing_s)
        self.epoch=0
        self.reset()

    def reset(self,reason="new_sequence"):
        self.tracks={}
        self.next_id=1
        self.last_timestamp_ns=None
        self.epoch+=1
        self.reset_reason=reason

    def update(self,boxes,timestamp_ns,units="meters"):
        if units!="meters":
            self.reset("metric_box_units_required")
            return [],self.info("suppressed")
        if not isinstance(timestamp_ns,(int,np.integer)) or isinstance(timestamp_ns,bool):
            self.reset("invalid_timestamp")
            return [],self.info("suppressed")
        if self.last_timestamp_ns is not None and timestamp_ns<=self.last_timestamp_ns:
            self.reset("non_monotonic_timestamp")
        t=timestamp_ns/1e9
        detections=[]
        for box in boxes:
            try:
                center=np.asarray(box["center"],float)
                size=np.asarray(box["size"],float)
                yaw=float(box.get("yaw_rad",0))
            except (TypeError,ValueError,KeyError):
                continue
            if center.shape!=(3,) or size.shape!=(3,) or not np.isfinite(center).all() or not np.isfinite(size).all() or min(size)<=0 or not math.isfinite(yaw):
                continue
            detections.append({"center":center,"size":size,"yaw_rad":yaw,
                               "class_name":str(box.get("class_name","unknown")),
                               "source":str(box.get("source","provided_box")),
                               "frame_id":str(box.get("frame_id","camera_flu"))})
        self.tracks={key:track for key,track in self.tracks.items()
                     if 0<=t-track["last_seen"]<=self.max_missing_s}
        candidates=[]
        for key,track in self.tracks.items():
            dt=t-track["timestamp"]
            expected=track["center"]+track["velocity"]*dt
            for index,detection in enumerate(detections):
                if track["class_name"]!=detection["class_name"] or track["frame_id"]!=detection["frame_id"]:
                    continue
                distance=float(np.linalg.norm(expected-detection["center"]))
                if distance<=self.gate_m:
                    candidates.append((distance,key,index))
        used_tracks,used_detections=set(),set()
        for distance,key,index in sorted(candidates):
            if key in used_tracks or index in used_detections:
                continue
            track,detection=self.tracks[key],detections[index]
            dt=t-track["last_seen"]
            observed_velocity=(detection["center"]-track["observed_center"])/dt if dt>0 else np.zeros(3)
            # Predictive state is updated from observations only, so coasting
            # frames do not fabricate new velocity measurements.
            velocity=observed_velocity if track["hits"]==1 else .5*track["velocity"]+.5*observed_velocity
            track.update(detection)
            track.update(velocity=velocity,observed_center=detection["center"].copy(),
                         timestamp=t,last_seen=t,hits=track["hits"]+1,predicted=False)
            used_tracks.add(key)
            used_detections.add(index)
        for key,track in self.tracks.items():
            if key not in used_tracks:
                track["center"]=track["center"]+track["velocity"]*(t-track["timestamp"])
                track["timestamp"]=t
                track["predicted"]=True
        for index,detection in enumerate(detections):
            if index in used_detections:
                continue
            key=self.next_id
            self.next_id+=1
            self.tracks[key]={**detection,"velocity":np.zeros(3),"observed_center":detection["center"].copy(),
                              "timestamp":t,"last_seen":t,"first_seen":t,"hits":1,"predicted":False}
        self.last_timestamp_ns=timestamp_ns
        results=[]
        for key,track in sorted(self.tracks.items()):
            results.append({"track_id":f"cv-{key}","class_name":track["class_name"],
                            "center":track["center"].tolist(),"size":track["size"].tolist(),
                            "yaw_rad":track["yaw_rad"],"source":"prediction",
                            "detection_source":track["source"],"frame_id":track["frame_id"],
                            "relative_velocity_mps":track["velocity"].tolist(),
                            "velocity_frame":track["frame_id"],"age_s":t-track["first_seen"],
                            "hits":track["hits"],"predicted":track["predicted"],
                            "status":"coasting" if track["predicted"] else "confirmed" if track["hits"]>=2 else "tentative",
                            "units":"meters","tracking_source":"CV-greedy / ground_truth_boxes"
                                if track["source"]=="ground_truth" else "CV-greedy / supplied_boxes"})
        info=self.info("tracking",detections)
        self.reset_reason=""
        return results,info

    def info(self,state,detections=None):
        sources=sorted({d["source"] for d in detections or []})
        return {"method":"CV-greedy","state":state,"epoch":self.epoch,"reset_reason":self.reset_reason,
                "input_source":"ground_truth_boxes" if sources and sources==["ground_truth"] else "supplied_boxes",
                "input_sources":sources,"uses_input_track_ids":False,"velocity_frame":"camera_flu",
                "ego_motion_compensated":False}
