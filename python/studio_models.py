"""Optional, pinned CPU models. Importing this registry never imports torch.

Detector decoding follows the published OpenCV Zoo model contracts:
https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models
Only image pixels are returned by detectors; monocular metric geometry is absent.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import ssl
import tempfile
import time
import urllib.request
import cv2
import numpy as np
from studio_paths import STATE_ROOT

ZOO_REVISION="48b10fa505aeb51fbd127fc60a5c660040e823b7"
HF_REVISION="d3b7801ed329668d5bff04cd33365fa37f538c3b"
HF_REPO="nvidia/segformer-b0-finetuned-cityscapes-768-768"
CACHE_ROOT=STATE_ROOT/".cache"/"models"
COCO_CLASSES=("person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse",
    "sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase",
    "frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard",
    "surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana",
    "apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone",
    "microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush")
CITYSCAPES_CLASSES=("road","sidewalk","building","wall","fence","pole","traffic light","traffic sign",
    "vegetation","terrain","sky","person","rider","car","truck","bus","train","motorcycle","bicycle")
# Official Cityscapes train-ID colors, also used by the HF checkpoint's 19 labels.
CITYSCAPES_COLORS=((128,64,128),(244,35,232),(70,70,70),(102,102,156),(190,153,153),(153,153,153),
    (250,170,30),(220,220,0),(107,142,35),(152,251,152),(70,130,180),(220,20,60),(255,0,0),
    (0,0,142),(0,0,70),(0,60,100),(0,80,100),(0,0,230),(119,11,32))


def _zoo_artifact(folder,filename,size,digest):
    return {"filename":filename,"bytes":size,"sha256":digest,
            "url":f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{ZOO_REVISION}/models/{folder}/{filename}"}


MODEL_REGISTRY={
    "segformer_b0_cityscapes":{
        "name":"SegFormer B0 / Cityscapes19","task":"segmentation","class_scope":"Cityscapes19; road, sidewalk, vehicles, people",
        "upstream":f"https://huggingface.co/{HF_REPO}/tree/{HF_REVISION}","revision":HF_REVISION,
        "license":"NVIDIA SegFormer license: non-commercial research/evaluation only",
        "license_url":"https://github.com/NVlabs/SegFormer/blob/master/LICENSE",
        "runtime_modules":["torch","transformers"],"provider":"Hugging Face Transformers / CPU",
        "preprocessing":"Published processor: RGB, resize512x512, ImageNet normalization; no TTA",
        "artifacts":[{"filename":name,"bytes":size,"sha256":digest,
                      "url":f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{name}"}
            for name,size,digest in [
                ("config.json",1680,"649ba4afbaa11ee730b14ad5e31bd50f2e2d5be661a291e31a91512510dba8d9"),
                ("preprocessor_config.json",272,"d96ab2cb112985c19d5ea32f1d1f2369104fc78b1379f5ce26e33ca8646202a7"),
                ("pytorch_model.bin",14957601,"5651662ddb59fc9ec6e343cb6a0535e8339885b2a5ca9661dc5721454e9ed7e9")]]},
    "yolox_s":{
        "name":"YOLOX-s / COCO80","task":"detection_2d","class_scope":"COCO80 2D bounding boxes; no metric distance",
        "upstream":f"https://github.com/opencv/opencv_zoo/tree/{ZOO_REVISION}/models/object_detection_yolox",
        "revision":ZOO_REVISION,"license":"Apache-2.0",
        "license_url":f"https://github.com/opencv/opencv_zoo/blob/{ZOO_REVISION}/models/object_detection_yolox/LICENSE",
        "runtime_modules":["cv2"],"provider":"OpenCV DNN / CPU",
        "preprocessing":"RGB,640x640 top-left letterbox114, unnormalized float32",
        "artifacts":[_zoo_artifact("object_detection_yolox","object_detection_yolox_2022nov.onnx",35858002,
                       "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063")]},
    "nanodet":{
        "name":"NanoDet-m-plus1.5x / COCO80","task":"detection_2d","class_scope":"COCO80 2D bounding boxes; no metric distance",
        "upstream":f"https://github.com/opencv/opencv_zoo/tree/{ZOO_REVISION}/models/object_detection_nanodet",
        "revision":ZOO_REVISION,"license":"Apache-2.0",
        "license_url":f"https://github.com/opencv/opencv_zoo/blob/{ZOO_REVISION}/models/object_detection_nanodet/LICENSE",
        "runtime_modules":["cv2"],"provider":"OpenCV DNN / CPU",
        "preprocessing":"RGB,416x416 centered zero letterbox, published mean/std",
        "artifacts":[_zoo_artifact("object_detection_nanodet","object_detection_nanodet_2022nov.onnx",3800954,
                       "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186")]}}

# The lane adapter also exposes metadata without importing its optional runtime.
from studio_lane import MODEL_SPEC as _LANE_SPEC
MODEL_REGISTRY["twinlitenet"]=_LANE_SPEC


def _spec(model):
    if model not in MODEL_REGISTRY:
        raise ValueError(f"Unknown optional model: {model}")
    return MODEL_REGISTRY[model]


def model_directory(model):
    _spec(model)
    return CACHE_ROOT/model


def _valid_artifact(path,spec):
    if not path.is_file() or path.stat().st_size!=spec["bytes"]:
        return False
    digest=hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda:source.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()==spec["sha256"]


def model_status(model):
    spec=_spec(model); folder=model_directory(model)
    installed=all(_valid_artifact(folder/file["filename"],file) for file in spec["artifacts"])
    missing=[module for module in spec["runtime_modules"] if importlib.util.find_spec(module) is None]
    return {"model":model,"task":spec["task"],"installed":installed,"available":installed and not missing,
            "missing_dependencies":missing,"path":str(folder),"license":spec["license"],
            "license_url":spec["license_url"],"upstream":spec["upstream"],
            "download_bytes":sum(file["bytes"] for file in spec["artifacts"]),
            "error":"Optional weights are missing or fail checksum verification" if not installed else
                    "Install requirements-models.txt for missing optional runtime dependencies" if missing else ""}


def _download_artifact(target,spec):
    if not spec["url"].startswith("https://"):
        raise ValueError("Pinned model downloads require HTTPS")
    try:
        import certifi
    except ImportError:
        certifi=None
    context=ssl.create_default_context(cafile=certifi.where() if certifi is not None else None)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent,prefix=target.name+".",suffix=".tmp",delete=False) as output:
            temporary=Path(output.name); count=0; digest=hashlib.sha256()
            with urllib.request.urlopen(spec["url"],timeout=30,context=context) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("Model download redirected away from HTTPS")
                while True:
                    block=response.read(65536)
                    if not block: break
                    count+=len(block)
                    if count>spec["bytes"]:
                        raise ValueError("Downloaded model exceeds its pinned size")
                    digest.update(block);output.write(block)
        if count!=spec["bytes"] or digest.hexdigest()!=spec["sha256"]:
            raise ValueError("Downloaded model failed its pinned size/SHA256 check")
        os.replace(temporary,target);temporary=None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def install_model(model):
    spec=_spec(model); folder=model_directory(model);folder.mkdir(parents=True,exist_ok=True)
    cached=True
    for artifact in spec["artifacts"]:
        target=folder/artifact["filename"]
        if not _valid_artifact(target,artifact):
            _download_artifact(target,artifact);cached=False
    return {**model_status(model),"cached":cached,
            "files":[{"filename":file["filename"],"sha256":file["sha256"]} for file in spec["artifacts"]]}


def _image(image):
    if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or not min(image.shape[:2]):
        raise ValueError("Models require a nonempty uint8 BGR camera image")
    return image


def _letterbox(image,size,center=False,padding=114,interpolation=cv2.INTER_LINEAR):
    height,width=image.shape[:2]; ratio=min(size/height,size/width)
    scaled_w,scaled_h=max(1,int(width*ratio)),max(1,int(height*ratio))
    left=(size-scaled_w)//2 if center else 0
    top=(size-scaled_h)//2 if center else 0
    canvas=np.full((size,size,3),padding,np.uint8)
    canvas[top:top+scaled_h,left:left+scaled_w]=cv2.resize(image,(scaled_w,scaled_h),interpolation=interpolation)
    return canvas,(scaled_w/width,scaled_h/height,left,top)


def _restore_boxes(boxes,transform,size):
    sx,sy,left,top=transform; width,height=size
    result=np.asarray(boxes,float).copy().reshape(-1,4)
    result[:,[0,2]]=np.clip((result[:,[0,2]]-left)/sx,0,width)
    result[:,[1,3]]=np.clip((result[:,[1,3]]-top)/sy,0,height)
    return result


def _detections(boxes,scores,classes,image_size,threshold,nms_threshold):
    boxes=np.asarray(boxes,float).reshape(-1,4);scores=np.asarray(scores,float).reshape(-1)
    classes=np.asarray(classes,int).reshape(-1)
    valid=np.isfinite(boxes).all(1)&np.isfinite(scores)&(scores>=threshold)&(scores<=1.)&\
          (classes>=0)&(classes<len(COCO_CLASSES))&(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
    boxes,scores,classes=boxes[valid],scores[valid],classes[valid]
    keep=[]
    for ident in np.unique(classes):
        group=np.flatnonzero(classes==ident)
        xywh=boxes[group].copy();xywh[:,2:]-=xywh[:,:2]
        local=np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(),scores[group].tolist(),threshold,nms_threshold),int).reshape(-1)
        keep.extend(group[local].tolist())
    keep=sorted(keep,key=lambda index:-scores[index])[:300]
    return [{"class_id":int(classes[index]),"class_name":COCO_CLASSES[classes[index]],
             "confidence":float(scores[index]),"bbox_xyxy":boxes[index].tolist(),
             "image_size":list(image_size),"source":"prediction"} for index in keep]


class _OpenCvDetector:
    def __init__(self,model,threshold=.35,nms_threshold=.5):
        state=model_status(model)
        if not state["available"]:
            raise ValueError(state["error"])
        self.model=model;self.threshold=threshold;self.nms_threshold=nms_threshold
        artifact=_spec(model)["artifacts"][0]
        weights=model_directory(model)/artifact["filename"]
        self.net=cv2.dnn.readNetFromONNX(np.frombuffer(weights.read_bytes(),np.uint8))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def _info(self,started,image):
        spec=_spec(self.model)
        return {"available":True,"kind":"prediction","source":"opencv_zoo_"+self.model,
                "model":self.model,"task":"detection_2d","provider":spec["provider"],
                "processing_ms":(time.perf_counter()-started)*1000,
                "classes":[{"id":i,"name":name} for i,name in enumerate(COCO_CLASSES)],
                "confidence_threshold":self.threshold,"nms_iou_threshold":self.nms_threshold,
                "nms":"class-wise","image_size":[image.shape[1],image.shape[0]],
                "class_id_space":"COCO80 contiguous model indices; not original COCO category_id",
                "coordinate_units":"pixels","geometry_scope":"2D only; metric depth unavailable",
                "weights_sha256":spec["artifacts"][0]["sha256"],"license":spec["license"]}


class YoloXDetector(_OpenCvDetector):
    def __init__(self):
        super().__init__("yolox_s")
        grids=[];strides=[]
        for stride in [8,16,32]:
            y,x=np.mgrid[:640//stride,:640//stride]
            grids.append(np.column_stack((x.ravel(),y.ravel())))
            strides.append(np.full((x.size,1),stride,np.float32))
        self.grid=np.concatenate(grids).astype(np.float32);self.strides=np.concatenate(strides)

    def _decode(self,output):
        raw=np.asarray(output).reshape(-1,85)
        if len(raw)!=len(self.grid) or not np.isfinite(raw).all():
            raise ValueError("Unexpected YOLOX output shape or nonfinite values")
        center=(raw[:,:2]+self.grid)*self.strides
        extent=np.exp(np.clip(raw[:,2:4],-50,50))*self.strides
        boxes=np.c_[center-extent/2,center+extent/2]
        probabilities=raw[:,4:5]*raw[:,5:]
        return boxes,probabilities.max(1),probabilities.argmax(1)

    def predict(self,image):
        _image(image);started=time.perf_counter()
        rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB);padded,transform=_letterbox(rgb,640)
        self.net.setInput(cv2.dnn.blobFromImage(padded.astype(np.float32)))
        boxes,scores,classes=self._decode(self.net.forward())
        boxes=_restore_boxes(boxes,transform,(image.shape[1],image.shape[0]))
        result=_detections(boxes,scores,classes,(image.shape[1],image.shape[0]),self.threshold,self.nms_threshold)
        return result,self._info(started,image)


class NanoDetDetector(_OpenCvDetector):
    def __init__(self):
        super().__init__("nanodet",nms_threshold=.6)
        self.anchors=[]
        for stride in [8,16,32]:
            y,x=np.mgrid[:416//stride,:416//stride]
            self.anchors.append(np.column_stack((x.ravel(),y.ravel())).astype(np.float32)*stride+(stride-1)*.5)

    def _decode(self,outputs):
        if len(outputs)!=6:
            raise ValueError("Unexpected NanoDet output head count")
        boxes=[];scores=[];classes=[]
        for level,stride in enumerate([8,16,32]):
            probabilities=np.asarray(outputs[level*2]).reshape(-1,80)
            distribution=np.asarray(outputs[level*2+1]).reshape(-1,4,8)
            anchors=self.anchors[level]
            if len(probabilities)!=len(anchors) or len(distribution)!=len(anchors) or not np.isfinite(probabilities).all() or not np.isfinite(distribution).all():
                raise ValueError("Unexpected NanoDet output dimensions or nonfinite values")
            confidence=probabilities.max(1);ident=probabilities.argmax(1)
            selected=np.argsort(confidence)[-1000:]
            distribution=distribution[selected]
            exponent=np.exp(distribution-distribution.max(axis=2,keepdims=True))
            distance=(exponent/exponent.sum(axis=2,keepdims=True)*np.arange(8)).sum(2)*stride
            center=anchors[selected]
            boxes.append(np.c_[center-distance[:,:2],center+distance[:,2:]])
            scores.append(confidence[selected]);classes.append(ident[selected])
        return np.concatenate(boxes),np.concatenate(scores),np.concatenate(classes)

    def predict(self,image):
        _image(image);started=time.perf_counter()
        rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        padded,transform=_letterbox(rgb,416,center=True,padding=0,interpolation=cv2.INTER_AREA)
        normalized=(padded.astype(np.float32)-np.array([103.53,116.28,123.675],np.float32))/np.array([57.375,57.12,58.395],np.float32)
        self.net.setInput(cv2.dnn.blobFromImage(normalized))
        outputs=self.net.forward(self.net.getUnconnectedOutLayersNames())
        boxes,scores,classes=self._decode(outputs)
        boxes=_restore_boxes(boxes,transform,(image.shape[1],image.shape[0]))
        result=_detections(boxes,scores,classes,(image.shape[1],image.shape[0]),self.threshold,self.nms_threshold)
        return result,self._info(started,image)


class SegFormerSegmentation:
    def __init__(self):
        state=model_status("segformer_b0_cityscapes")
        if not state["available"]:
            raise ValueError(state["error"])
        try:
            import torch
            from transformers import SegformerImageProcessor,SegformerForSemanticSegmentation
        except (ImportError,OSError,RuntimeError) as error:
            raise ValueError("SegFormer needs working optional torch>=2.6 + transformers4.x; install requirements-models.txt") from error
        self.torch=torch;self.threads=min(4,max(1,os.cpu_count() or 1));torch.set_num_threads(self.threads)
        folder=str(model_directory("segformer_b0_cityscapes"))
        processor=json.loads((Path(folder)/"preprocessor_config.json").read_text())
        # This official checkpoint predates ImageProcessor's renamed argument.
        # Interpret the verified local JSON through the known class, not Auto*.
        processor.pop("feature_extractor_type",None)
        processor["do_reduce_labels"]=processor.pop("reduce_labels",False)
        self.processor=SegformerImageProcessor.from_dict(processor)
        self.net=SegformerForSemanticSegmentation.from_pretrained(folder,local_files_only=True,trust_remote_code=False,
                                                                use_safetensors=False,weights_only=True).to("cpu").eval()
        if [self.net.config.id2label[index] for index in range(19)]!=list(CITYSCAPES_CLASSES):
            raise ValueError("Unexpected SegFormer checkpoint class mapping")

    def predict(self,image):
        _image(image);started=time.perf_counter()
        batch=self.processor(images=cv2.cvtColor(image,cv2.COLOR_BGR2RGB),return_tensors="pt")
        with self.torch.inference_mode():
            logits=self.net(**batch).logits
            if logits.ndim!=4 or logits.shape[:2]!=(1,19):
                raise ValueError("Unexpected SegFormer output dimensions")
            logits=self.torch.nn.functional.interpolate(logits,size=image.shape[:2],mode="bilinear",align_corners=False)
            mask=logits.argmax(1)[0].numpy().astype(np.uint8)
        spec=_spec("segformer_b0_cityscapes")
        return mask,{"available":True,"kind":"prediction","source":"nvidia_segformer_b0_cityscapes19",
            "model":"segformer_b0_cityscapes","task":"segmentation","provider":spec["provider"],
            "processing_ms":(time.perf_counter()-started)*1000,"threads":self.threads,
            "input_size":list(batch["pixel_values"].shape[-2:][::-1]),
            "class_id_space":"Cityscapes trainId0..18; not original Cityscapes labelId or CamVid IDs",
            "classes":[{"id":index,"name":name,"color_rgb":list(CITYSCAPES_COLORS[index])} for index,name in enumerate(CITYSCAPES_CLASSES)],
            "class_scope":spec["class_scope"],"weights_sha256":spec["artifacts"][-1]["sha256"],"license":spec["license"]}


def get_model(model):
    _spec(model)
    if model=="twinlitenet":
        from studio_lane import LaneSegmentation
        state=model_status(model)
        if not state["available"]:
            raise ValueError(state["error"])
        return LaneSegmentation(path=model_directory(model))
    return {"segformer_b0_cityscapes":SegFormerSegmentation,"yolox_s":YoloXDetector,"nanodet":NanoDetDetector}[model]()
