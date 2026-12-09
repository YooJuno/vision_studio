"""Persistent worker: little-endian uint32 JSON size, JSON, optional RGBA bytes."""
import json
from collections import OrderedDict
import importlib.util
import struct
import sys
import time
import traceback
from pathlib import Path
import cv2
import numpy as np
from studio_core import DemoSource,FileSource,VisualOdometry,metadata,corners,project,EDGES,read_tum,write_run,align_positions,quaternion
from studio_adas import AdasRules
from studio_tracking import CvGreedyTracker
from studio_segmentation import PersonSegmentation,DeepLabSegmentation,install_model,colorize,valid_weights,MODEL_PATH,MODEL_SPECS,model_path
from studio_models import MODEL_REGISTRY,get_model,install_model as install_extra_model,model_status as extra_model_status


def model_catalog():
    entries=[]
    for ident,name,scope,license_name,upstream in [
        ("pphumanseg","PPHumanSeg","Person / background","Apache-2.0","https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg"),
        ("deeplabv3_mobilenet","DeepLabV3 MobileNetV3","VOC21; no road or lane class","Torchvision BSD-3-Clause; checkpoint training data terms apply","https://pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.deeplabv3_mobilenet_v3_large.html")]:
        installed=valid_weights(model_path(ident),ident)
        missing=[module for module in (["torch","torchvision"] if ident=="deeplabv3_mobilenet" else ["cv2"])
                 if importlib.util.find_spec(module) is None]
        entries.append({"model":ident,"name":name,"task":"segmentation","class_scope":scope,
            "license":license_name,"upstream":upstream,"installed":installed,
            "available":installed and not missing,"missing_dependencies":missing,"download_bytes":MODEL_SPECS[ident]["bytes"]})
    for ident,spec in MODEL_REGISTRY.items():
        entries.append({**spec,**extra_model_status(ident),"model":ident})
    return entries

def exact(stream,n):
    blocks=[]
    while n:
        block=stream.read(n)
        if not block: raise EOFError
        blocks.append(block); n-=len(block)
    return b"".join(blocks)

class Engine:
    def __init__(self):
        self.source,self.vo=None,None
        self.adas=AdasRules()
        self.tracker=CvGreedyTracker()
        self.segmenter=None
        self.deeplab_segmenter=None
        self.extra_models={}
        self.last_evaluated_index=None
        self.clear_cache()
    def clear_cache(self):
        # One decoded frame and at most two masks; long recordings cannot grow
        # this cache. Render overlays always use a copy of the original pixels.
        self.cached_index=None
        self.cached_frame=None
        self.mask_cache=OrderedDict()
        self.detection_cache={}
        self.cached_temporal=None
        self.previous_raw=None
        self.tool_cache={}
        self.tracker_2d=None
        self.tracker_2d_key=None
        self.tracker_2d_result=None
    def frame(self,index):
        hit=self.cached_index==index and self.cached_frame is not None
        if not hit:
            if self.cached_frame is not None:self.previous_raw=(self.cached_index,self.cached_frame[0])
            self.cached_frame=None
            self.cached_index=None
            self.mask_cache.clear()
            self.detection_cache.clear()
            self.tool_cache.clear()
            self.cached_frame=self.source.frame(index)
            self.cached_index=index
        return *self.cached_frame,hit
    def cache_bytes(self):
        size=0 if self.cached_frame is None else self.cached_frame[0].nbytes
        if self.previous_raw is not None:size+=self.previous_raw[1].nbytes
        return int(size+sum(mask.nbytes for mask,_ in self.mask_cache.values())+sum(image.nbytes for image,_ in self.tool_cache.values()))
    def previous_image(self,index):
        if index<=0:return None
        if self.previous_raw is not None and self.previous_raw[0]==index-1:return self.previous_raw[1]
        image=self.source.frame(index-1)[0]
        self.previous_raw=(index-1,image)
        return image
    def surround_frame(self,r,index,preview_width,started):
        from studio_surround import MODES
        if r["op"]!="frame" or r.get("view","rgb") not in {"rgb","surround"}:
            raise ValueError("AVM needs its surround view; pinhole VO and 2D perception views are separate inputs")
        mode=r.get("model","avm_feather")
        if mode=="annotation":mode="avm_feather"
        if mode not in MODES:raise ValueError("Unknown AVM algorithm/view")
        image,info=self.source.surround_frame(index,mode)
        stages=dict(info["stages_ms"])
        result={"index":index,"timestamp_ns":self.source.timestamp_ns(index),
            "relative_time_s":self.source.time(index),"camera_view":"four-camera ground-plane AVM",
            "view":"surround","model":mode,"surround":info,"boxes":[],"tracks":[],"events":[],
            "event_state":{},"tracking":{"state":"suppressed","reset_reason":"AVM provides no metric 3D object tracks"},
            "geometry_source":"calibrated_ground_plane_projection","overlays":False}
        pixels=None
        if r.get("image",True):
            stage=time.perf_counter()
            scale=min(1.,preview_width/image.shape[1])
            if scale!=1:image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            stages["overlay_resize"]=(time.perf_counter()-stage)*1000
            stage=time.perf_counter()
            rgba=cv2.cvtColor(image,cv2.COLOR_BGR2RGBA)
            pixels=rgba.tobytes()
            stages["rgba_pack"]=(time.perf_counter()-stage)*1000
            result.update(width=rgba.shape[1],height=rgba.shape[0])
        result["image_bytes"]=0 if pixels is None else len(pixels)
        result["performance"]={"stages_ms":stages,"worker_total_ms":(time.perf_counter()-started)*1000,
            "frame_cache_hit":info["frame_cache_hit"],"avm_render_cache_hit":info["render_cache_hit"],
            "cache_bytes":self.source.cache_bytes(),"preview_width":preview_width,
            "scope":"AVM decode/remap/blend/layout; excludes one-time map setup, IPC, rendering and display"}
        return result,pixels
    def handle(self,r):
        started=time.perf_counter()
        op=r["op"]
        if op=="workbench":
            from studio_workbench import Workbench
            if not hasattr(self,"workbench"):self.workbench=Workbench()
            return self.workbench.handle(r)
        if op in {"demo","open"}:
            new=DemoSource(r.get("scenario","drive")) if op=="demo" else FileSource(r["path"])
            source_metadata=metadata(new)
            if self.source is not None and hasattr(self.source,"close"): self.source.close()
            self.source,self.vo=new,None
            self.adas.reset()
            self.tracker.reset()
            self.last_evaluated_index=None
            self.clear_cache()
            return {"source":source_metadata},None
        if op=="import_tum":
            units=r.get("units","arbitrary")
            if units not in {"meters","arbitrary"}: raise ValueError("Unknown trajectory units")
            rows=read_tum(r["path"],exact_timestamps=True)
            return {"trajectory":[{"timestamp_ns":int(v[0]),"position":v[1:4],"orientation_xyzw":v[4:]} for v in rows],
                    "units":units,"name":Path(r["path"]).stem},None
        if op=="model_catalog":
            return {"models":model_catalog()},None
        if op in {"install_segmentation","install_model"}:
            model=r.get("model","pphumanseg")
            if model in MODEL_SPECS:result=install_model(model=model)
            elif model in MODEL_REGISTRY:result=install_extra_model(model)
            else:raise ValueError("Unknown optional model")
            self.segmenter=None
            self.deeplab_segmenter=None
            self.mask_cache.clear()
            self.detection_cache.clear()
            self.extra_models.clear()
            self.tracker_2d=None;self.tracker_2d_key=None;self.tracker_2d_result=None
            return {"segmentation":result},None
        if op=="segmentation_status":
            model=r.get("model","pphumanseg")
            if model not in MODEL_SPECS:
                raise ValueError("Unknown optional segmentation model")
            return {"segmentation":{"model":model,"installed":valid_weights(model_path(model),model),
                                    "class_scope":"person/background" if model=="pphumanseg" else "VOC21; no road or lane class"}},None
        if self.source is None: raise ValueError("Open camera data first")
        if op=="calibration":
            if self.source.synthetic: raise ValueError("Synthetic calibration is fixed")
            self.source.set_calibration(r["path"]); self.vo=None
            self.adas.reset("calibration_changed")
            self.tracker.reset("calibration_changed")
            self.last_evaluated_index=None
            self.clear_cache()
            return {"source":metadata(self.source)},None
        if op=="vo_start":
            if not getattr(self.source,"vo_supported",True):
                if getattr(self.source,"vo_unavailable_reason",""):
                    raise ValueError(self.source.vo_unavailable_reason)
                if getattr(self.source,"independent_images",False):
                    raise ValueError("These inputs are independent samples, not an ordered temporal VO sequence")
                raise ValueError("VO requires a supported, calibrated pinhole camera; inspect calibration metadata")
            first_frame=r.get("first_frame",0)
            if type(first_frame) is not int or not 0<=first_frame<self.source.count:
                raise ValueError("VO start frame is outside the source")
            self.vo=VisualOdometry(r["algorithm"],self.source.k,first_frame)
            self.adas.reset("ordered_vo_run")
            self.tracker.reset("ordered_vo_run")
            self.last_evaluated_index=None
            self.cached_temporal=None
            self.tracker_2d=None;self.tracker_2d_key=None;self.tracker_2d_result=None
            return {"algorithm":self.vo.method,"units":"arbitrary"},None
        if op=="vo_finish":
            if self.vo is None or not self.vo.rows: raise ValueError("No VO run to export")
            return {"run_path":write_run(r["path"],self.vo,self.source)},None
        if op=="vo_align":
            if not self.source.synthetic:
                raise ValueError("This alignment needs the synthetic source's known camera poses")
            if self.vo is None:
                raise ValueError("Run VO before alignment")
            valid=[row for row in self.vo.rows if row.get("pose_valid",False)]
            positions=np.array([row["position"] for row in valid])
            reference=np.array([self.source.pose(row["frame"]) for row in valid])
            _,report=align_positions(positions,reference,scale=True)
            rotation=np.array(report["rotation"])
            translation=np.array(report["translation"])
            aligned=[]
            for row in self.vo.rows:
                result=dict(row)
                result["position"]=(report["scale"]*rotation@np.array(row["position"])+translation).tolist()
                # Apply the alignment rotation to orientations as well.
                # Native VO stores optical transforms internally; rows carry
                # FLU quaternions, reconstructed here without an extra library.
                x,y,z,w=row["orientation_xyzw"]
                orientation=np.array([
                    [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                    [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                    [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
                result["orientation_xyzw"]=quaternion(rotation@orientation)
                result["units"]="meters"
                aligned.append(result)
            report["ate_rmse_m"]=report.pop("ate_rmse")
            report["evaluated_frames"]=len(valid)
            report["reference"]="synthetic_ground_truth"
            return {"trajectory":aligned,"units":"meters","native_units":"arbitrary",
                    "source":"offline_demo_alignment","algorithm":self.vo.method,
                    "alignment":report},None
        if op not in {"frame","vo_step"}: raise ValueError("Unknown operation")
        if not isinstance(r.get("index"),int) or isinstance(r.get("index"),bool):
            raise ValueError("Frame index must be an integer")
        requested_view=r.get("view","rgb")
        if requested_view not in {"rgb","segmentation","detection","surround","motion","quality","stereo"}:
            raise ValueError("Unknown camera view")
        preview_width=r.get("preview_width",960)
        if not isinstance(preview_width,int) or isinstance(preview_width,bool) or not 320<=preview_width<=1920:
            raise ValueError("Preview width must be an integer between 320 and 1920")
        i=r["index"]
        if not 0<=i<self.source.count:raise ValueError("Frame outside source")
        if getattr(self.source,"dataset_format","")=="surround_avm":
            return self.surround_frame(r,i,preview_width,started)
        if requested_view=="surround":
            raise ValueError("Open a calibrated four-camera AVM dataset for surround view")
        selected_model=r.get("model",r.get("segmentation_model","annotation"))
        segmentation_models={ident for ident,spec in MODEL_REGISTRY.items() if spec["task"]=="segmentation"}
        detection_models={ident for ident,spec in MODEL_REGISTRY.items() if spec["task"]=="detection_2d"}
        if requested_view=="segmentation" and selected_model not in {"annotation",*MODEL_SPECS,*segmentation_models}:
            raise ValueError("Unknown segmentation model")
        if requested_view=="detection" and selected_model not in detection_models:
            raise ValueError("Unknown 2D detection model")
        stage=time.perf_counter()
        image,boxes,frame_hit=self.frame(i)
        stages={"decode":(time.perf_counter()-stage)*1000}
        timestamp_ns=self.source.timestamp_ns(i) if hasattr(self.source,"timestamp_ns") else round(self.source.time(i)*1e9)
        result={"index":i,"timestamp_ns":timestamp_ns,"boxes":boxes,
                "relative_time_s":self.source.time(i),
                "overlays":bool(r.get("overlays",True)),
                "segmentation_model":selected_model,"model":selected_model,
                "scenario":getattr(self.source,"scenario","recording"),
                "camera_view":getattr(self.source,"camera_view","front"),
                "ego_speed_mps":getattr(self.source,"ego_speed_mps",None),
                "T_vehicle_camera_flu":getattr(self.source,"T_vehicle_camera_flu",None)}
        if hasattr(self.source,"frame_calibration"):
            result["camera_calibration"]=self.source.frame_calibration()
        points=[]
        stage=time.perf_counter()
        if op=="vo_step":
            if self.vo is None: raise ValueError("Start VO first")
            result["pose"],points=self.vo.step(image,i,self.source.time(i),timestamp_ns=timestamp_ns)
        stages["vo"]=(time.perf_counter()-stage)*1000
        if self.source.synthetic: result["ground_truth_position"]=self.source.pose(i).tolist()
        stage=time.perf_counter()
        temporal_hit=self.last_evaluated_index==i and self.cached_temporal is not None
        if temporal_hit:
            result.update(self.cached_temporal)
        else:
            if op=="frame" and self.last_evaluated_index!=i-1:
                self.adas.reset("preview_seek")
                self.tracker.reset("preview_seek")
            if getattr(self.source,"independent_images",False):
                self.tracker.reset("independent_images")
                result["tracking"]=self.tracker.info("suppressed")
            else:
                result["tracks"],result["tracking"]=self.tracker.update(boxes,timestamp_ns,units="meters")
            result["events"],result["event_state"]=self.adas.update(
                timestamp_ns,boxes,result["ego_speed_mps"],result["T_vehicle_camera_flu"],
                units="meters",source="synthetic_ground_truth" if self.source.synthetic else "ground_truth")
            self.cached_temporal={key:result[key] for key in ("tracks","tracking","events","event_state") if key in result}
        stages["tracking_adas"]=(time.perf_counter()-stage)*1000
        self.last_evaluated_index=i
        if op=="vo_step":
            # This row is also owned by vo.rows; reports keep the exact
            # rule outputs from ordered replay, with their explicit GT source.
            result["pose"]["events"]=result["events"]
        tracking_issue = ("independent_images" if getattr(self.source,"independent_images",False)
                          else "nonconsecutive_frames" if getattr(self.source,"consecutive_frames",None) is False
                          else "single_frame" if self.source.count<2 else "")
        needs_pixel_tracking=requested_view=="detection" and r.get("tracker_2d","off")!="off" and not tracking_issue
        if not r.get("image",True) and not needs_pixel_tracking:
            result.update({"image_bytes":0,"performance":{"stages_ms":stages,
                "worker_total_ms":(time.perf_counter()-started)*1000,"frame_cache_hit":frame_hit,
                "temporal_cache_hit":temporal_hit,"cache_bytes":self.cache_bytes(),
                "scope":"worker computation; excludes JSON serialization, IPC and rendering"}})
            return result,None
        result["view"]="rgb"
        tool_started=time.perf_counter()
        if requested_view in {"motion","quality","stereo"}:
            key=(i,requested_view,selected_model)
            tool_hit=key in self.tool_cache
            if tool_hit:
                image,information=self.tool_cache[key]
                information={**information,"cache_hit":True}
            else:
                if requested_view=="motion":
                    from studio_vision_tools import dense_flow
                    if getattr(self.source,"independent_images",False):
                        raise ValueError("Optical flow needs a temporal image pair, not independent still samples")
                    previous=self.previous_image(i)
                    method="dis" if selected_model=="flow_dis" else "farneback"
                    image,information=dense_flow(previous,image,method)
                    information.update(reference_index=i-1 if i else None,reference_timestamp_ns=self.source.timestamp_ns(i-1) if i and hasattr(self.source,"timestamp_ns") else None,
                        current_timestamp_ns=timestamp_ns,metric_velocity_available=False)
                elif requested_view=="quality":
                    from studio_vision_tools import image_quality
                    previous=self.previous_image(i) if not getattr(self.source,"independent_images",False) else None
                    information=image_quality(image,previous)
                    image=image.copy()
                    cv2.putText(image,"CAMERA QUALITY / heuristic measurements",(12,26),cv2.FONT_HERSHEY_SIMPLEX,.6,(80,225,245),1,cv2.LINE_AA)
                else:
                    from studio_stereo import stereo_depth
                    if not hasattr(self.source,"secondary_frame"):
                        raise ValueError("Stereo depth needs an explicitly calibrated rectified left/right dataset")
                    right,detail=self.source.secondary_frame(i)
                    if right is None or detail.get("rectified") is not True:
                        raise ValueError("Stereo depth needs matching rectified and synchronized camera inputs")
                    # Keep the default search for typical road sequences and
                    # reduce it for smaller calibrated inputs.
                    disparities=min(64,(image.shape[1]-6)//16*16)
                    preview,information,_=stereo_depth(image,right,fx=detail.get("fx"),baseline_m=detail.get("baseline_m"),rectified=True,
                        cx_left=detail.get("cx_left"),cx_right=detail.get("cx_right"),num_disparities=disparities)
                    if information["available"]:image=preview
                    information["camera_pair"]=detail
                information={**information,"cache_hit":False}
                self.tool_cache.clear();self.tool_cache[key]=(image,information)
            result["view"]=requested_view if information.get("available",True) else "rgb"
            result[requested_view]=information
            stages[requested_view]=(time.perf_counter()-tool_started)*1000
        stage=time.perf_counter()
        segmentation_hit=False
        if requested_view=="segmentation":
            model=selected_model
            if model in self.mask_cache:
                mask,stored=self.mask_cache[model]
                self.mask_cache.move_to_end(model)
                information={**stored,"original_processing_ms":stored.get("processing_ms"),"processing_ms":0.}
                segmentation_hit=True
            elif model=="annotation":
                mask,information=self.source.semantic_mask(i)
            elif model in {"pphumanseg","deeplabv3_mobilenet"}:
                try:
                    if model=="pphumanseg":
                        if self.segmenter is None:
                            self.segmenter=PersonSegmentation()
                        mask,information=self.segmenter.predict(image)
                    else:
                        if self.deeplab_segmenter is None:
                            self.deeplab_segmenter=DeepLabSegmentation()
                        mask,information=self.deeplab_segmenter.predict(image)
                except (ValueError,OSError,cv2.error,RuntimeError,ImportError) as error:
                    mask,information=None,{"kind":"prediction","source":model,"model":model,
                                           "available":False,"error":str(error)}
            elif model in segmentation_models:
                try:
                    if model not in self.extra_models:self.extra_models[model]=get_model(model)
                    mask,information=self.extra_models[model].predict(image)
                except (ValueError,OSError,cv2.error,RuntimeError,ImportError) as error:
                    mask,information=None,{"kind":"prediction","source":model,"model":model,
                        "available":False,"error":str(error)}
            else:
                raise ValueError("Unknown segmentation model")
            if mask is not None:
                if not segmentation_hit:
                    self.mask_cache[model]=(mask,dict(information))
                    while len(self.mask_cache)>2: self.mask_cache.popitem(last=False)
                image,information=colorize(image,mask,information)
                result["view"]="segmentation"
            else:
                information["available"]=False
            information["cache_hit"]=segmentation_hit
            result["segmentation"]=information
        stages["segmentation"]=(time.perf_counter()-stage)*1000
        stage=time.perf_counter()
        detection_hit=False
        if requested_view=="detection":
            model=selected_model
            try:
                if model in self.detection_cache:
                    detections,stored=self.detection_cache[model]
                    information={**stored,"processing_ms":0.,"original_processing_ms":stored.get("processing_ms")}
                    detection_hit=True
                else:
                    if model not in self.extra_models:self.extra_models[model]=get_model(model)
                    detections,information=self.extra_models[model].predict(image)
                    self.detection_cache[model]=(detections,dict(information))
                image=image.copy()
                tracker_method=r.get("tracker_2d","off")
                if tracker_method not in {"off","iou","kalman_iou"}:raise ValueError("Unknown pixel-space tracker")
                if tracker_method!="off" and not tracking_issue:
                    from studio_vision_tools import Tracker2D
                    tracker_key=(i,model,tracker_method)
                    if self.tracker_2d_key==tracker_key:
                        tracks,tracking=self.tracker_2d_result
                        tracking={**tracking,"cache_hit":True}
                    else:
                        if self.tracker_2d is None or self.tracker_2d_key is None or self.tracker_2d_key[1:]!=(model,tracker_method):
                            self.tracker_2d=Tracker2D(tracker_method)
                        elif i!=self.tracker_2d_key[0]+1:self.tracker_2d.reset("preview_seek")
                        tracks,tracking=self.tracker_2d.update(detections,timestamp_ns)
                        tracking={**tracking,"cache_hit":False}
                        self.tracker_2d_key=tracker_key;self.tracker_2d_result=(tracks,tracking)
                    result["tracks_2d"],result["tracking_2d"]=tracks,tracking
                else:
                    self.tracker_2d=None;self.tracker_2d_key=None;self.tracker_2d_result=None
                    if tracker_method!="off":
                        result["tracking_2d"]={"available":False,"state":"suppressed","reset_reason":tracking_issue}
                for item in detections:
                    x0,y0,x1,y1=np.asarray(item["bbox_xyxy"],int)
                    cv2.rectangle(image,(x0,y0),(x1,y1),(88,224,255),2)
                    label=f'{item["class_name"]} {item["confidence"]:.2f}'
                    cv2.putText(image,label,(max(0,x0),max(15,y0-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(88,224,255),1,cv2.LINE_AA)
                for track in result.get("tracks_2d",[]):
                    x0,y0,x1,y1=np.asarray(track["bbox_xyxy"],int)
                    cv2.rectangle(image,(x0,y0),(x1,y1),(245,190,80),1)
                    cv2.putText(image,"ID "+str(track["track_id"]),(max(0,x0),max(15,y1+15)),cv2.FONT_HERSHEY_SIMPLEX,.5,(245,190,80),1,cv2.LINE_AA)
                result["view"]="detection"
                result["detections_2d"]=detections
                information.update(available=True,cache_hit=detection_hit)
            except (ValueError,OSError,cv2.error,RuntimeError,ImportError) as error:
                information={"kind":"prediction","model":model,"source":model,"available":False,"error":str(error)}
            result["detection"]=information
        stages["detection"]=(time.perf_counter()-stage)*1000
        if not r.get("image",True):
            result.update(image_bytes=0,performance={"stages_ms":stages,"worker_total_ms":(time.perf_counter()-started)*1000,
                "frame_cache_hit":frame_hit,"temporal_cache_hit":temporal_hit,"cache_bytes":self.cache_bytes(),
                "scope":"worker computation; pixel tracking processed even when preview transfer is skipped"})
            return result,None
        stage=time.perf_counter()
        if r.get("overlays",True):
            if image is self.cached_frame[0] or requested_view in {"motion","quality","stereo"}: image=image.copy()
            for point in points[:400]: cv2.circle(image,tuple(np.asarray(point,dtype=int)),2,(155,225,100),-1)
            for box in boxes:
                uv,valid=self.source.project_box(box) if hasattr(self.source,"project_box") else project(corners(box),self.source.k)
                for a,b in EDGES:
                    if valid[a] and valid[b]: cv2.line(image,tuple(uv[a].astype(int)),tuple(uv[b].astype(int)),(225,207,75),2)
                if valid.all():
                    x,y=np.min(uv,axis=0).astype(int)
                    cv2.putText(image,"GT "+box["class_name"],(max(0,x),max(20,y-8)),cv2.FONT_HERSHEY_SIMPLEX,.5,(225,207,75),1,cv2.LINE_AA)
        scale=min(1.,preview_width/image.shape[1])
        if scale!=1: image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        stages["overlay_resize"]=(time.perf_counter()-stage)*1000
        stage=time.perf_counter()
        rgba=cv2.cvtColor(image,cv2.COLOR_BGR2RGBA)
        pixels=rgba.tobytes()
        stages["rgba_pack"]=(time.perf_counter()-stage)*1000
        result.update({"width":rgba.shape[1],"height":rgba.shape[0],"image_bytes":rgba.nbytes})
        result["performance"]={"stages_ms":stages,"worker_total_ms":(time.perf_counter()-started)*1000,
            "frame_cache_hit":frame_hit,"segmentation_cache_hit":segmentation_hit,
            "detection_cache_hit":detection_hit,
            "temporal_cache_hit":temporal_hit,"cache_bytes":self.cache_bytes(),"preview_width":preview_width,
            "scope":"worker computation; excludes JSON serialization, IPC and rendering"}
        return result,pixels

def main():
    engine=Engine(); inp,out=sys.stdin.buffer,sys.stdout.buffer
    while True:
        try:
            size,=struct.unpack("<I",exact(inp,4))
            if not 0<size<=1024*1024: raise ValueError("Invalid request size")
            payload=exact(inp,size)
        except EOFError: return
        except ValueError as error:
            print(str(error),file=sys.stderr)
            return
        try:
            request=json.loads(payload)
            if not isinstance(request,dict):
                raise ValueError("Request must be a JSON object")
            response,pixels=engine.handle(request); response["ok"]=True
        except Exception as error:
            traceback.print_exc(file=sys.stderr); response,pixels={"ok":False,"error":str(error)},None
        payload=json.dumps(response,allow_nan=False).encode()
        out.write(struct.pack("<I",len(payload))); out.write(payload)
        if pixels is not None: out.write(pixels)
        out.flush()

if __name__=="__main__": main()
