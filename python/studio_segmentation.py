"""Semantic annotations and an optional checksum-pinned person segmenter."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import ssl
import tempfile
import time
import urllib.request
import cv2
import numpy as np
from studio_paths import STATE_ROOT

try:
    import certifi
except ImportError:
    certifi=None

MODEL_NAME="pphumanseg"
MODEL_SHA256="552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24"
MODEL_BYTES=6163938
MODEL_URL=("https://media.githubusercontent.com/media/opencv/opencv_zoo/"
           "48b10fa505aeb51fbd127fc60a5c660040e823b7/models/human_segmentation_pphumanseg/"
           "human_segmentation_pphumanseg_2023mar.onnx")
MODEL_PATH=STATE_ROOT/".cache"/"models"/"human_segmentation_pphumanseg_2023mar.onnx"
MODEL_SPECS={
    "pphumanseg":{"filename":MODEL_PATH.name,"url":MODEL_URL,"bytes":MODEL_BYTES,"sha256":MODEL_SHA256},
    "deeplabv3_mobilenet":{
        "filename":"deeplabv3_mobilenet_v3_large-fc3c493d.pth",
        "url":"https://download.pytorch.org/models/deeplabv3_mobilenet_v3_large-fc3c493d.pth",
        "bytes":44356159,
        # Full hash verified from the official HTTPS artifact; matches
        # torchvision's published fc3c493d checkpoint hash prefix.
        "sha256":"fc3c493d68e89cc31ef488c803d5d7dd2f3190fb570598faa49fef69be8e5e70"}}


def model_path(name):
    if name not in MODEL_SPECS:
        raise ValueError("Unknown optional segmentation model")
    return MODEL_PATH.parent/MODEL_SPECS[name]["filename"]


def valid_weights(path,model="pphumanseg"):
    spec=MODEL_SPECS[model]
    path=Path(path)
    return path.is_file() and path.stat().st_size==spec["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest()==spec["sha256"]


def install_model(path=None,model="pphumanseg"):
    if model not in MODEL_SPECS:
        raise ValueError("Unknown optional segmentation model")
    spec=MODEL_SPECS[model]
    path=Path(path) if path is not None else model_path(model)
    if valid_weights(path,model):
        return {"model":model,"installed":True,"cached":True,"path":str(path),"sha256":spec["sha256"]}
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+".",suffix=".tmp",delete=False) as out:
            temporary=Path(out.name)
            digest=hashlib.sha256()
            count=0
            # Python.org macOS distributions may not have a system CA bundle.
            # certifi is an alternate trusted CA store, not an insecure bypass.
            context=ssl.create_default_context(cafile=certifi.where() if certifi is not None else None)
            with urllib.request.urlopen(spec["url"],timeout=30,context=context) as response:
                while True:
                    block=response.read(65536)
                    if not block: break
                    count+=len(block)
                    if count>spec["bytes"]:
                        raise ValueError("Unexpected model size")
                    digest.update(block)
                    out.write(block)
        if count!=spec["bytes"] or digest.hexdigest()!=spec["sha256"]:
            raise ValueError("Downloaded model failed its pinned size/SHA256 check")
        os.replace(temporary,path)
        temporary=None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return {"model":model,"installed":True,"cached":False,"path":str(path),"sha256":spec["sha256"]}


class PersonSegmentation:
    def __init__(self,path=MODEL_PATH):
        if not valid_weights(path):
            raise ValueError("Optional PPHumanSeg weights are not installed or fail checksum verification")
        # OpenCV's filename overload cannot read some Windows Unicode paths.
        self.net=cv2.dnn.readNetFromONNX(np.frombuffer(Path(path).read_bytes(),dtype=np.uint8))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def predict(self,image):
        started=time.perf_counter()
        rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        normalized=(cv2.resize(rgb,(192,192)).astype(np.float32)/255.-.5)/.5
        blob=np.ascontiguousarray(normalized.transpose(2,0,1)[None])
        self.net.setInput(blob)
        output=self.net.forward()
        if output.ndim!=4 or output.shape[0]!=1 or output.shape[1]!=2:
            raise ValueError("Unexpected PPHumanSeg output shape")
        logits=cv2.resize(output[0].transpose(1,2,0),(image.shape[1],image.shape[0]),interpolation=cv2.INTER_LINEAR)
        mask=np.argmax(logits,axis=2).astype(np.uint8)
        return mask,{"available":True,"kind":"prediction","source":"opencv_zoo_pphumanseg",
                     "model":MODEL_NAME,"weights_sha256":MODEL_SHA256,
                     "classes":[{"id":0,"name":"background"},{"id":1,"name":"person"}],
                     "processing_ms":(time.perf_counter()-started)*1000,
                     "provider":"OpenCV DNN / CPU"}


class DeepLabSegmentation:
    """Published VOC21 comparator. CPU only; no road/lane class."""
    def __init__(self,path=None):
        path=model_path("deeplabv3_mobilenet") if path is None else Path(path)
        if not valid_weights(path,"deeplabv3_mobilenet"):
            raise ValueError("Optional DeepLab VOC21 weights are not installed or fail checksum verification")
        try:
            import torch
            from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large,DeepLabV3_MobileNet_V3_Large_Weights
        except (ImportError,OSError,RuntimeError) as error:
            raise ValueError("DeepLab requires a working optional torch + torchvision installation") from error
        self.torch=torch
        self.threads=min(4,max(1,os.cpu_count() or 1))
        torch.set_num_threads(self.threads)
        weights=DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
        self.categories=weights.meta["categories"]
        self.transform=weights.transforms()
        # Do not let the model constructor download a second backbone.
        self.net=deeplabv3_mobilenet_v3_large(weights=None,weights_backbone=None,
                                            num_classes=len(self.categories),aux_loss=True)
        state=torch.load(path,map_location="cpu",weights_only=True)
        self.net.load_state_dict(state,strict=True)
        self.net.eval()

    def predict(self,image):
        started=time.perf_counter()
        rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        tensor=self.torch.from_numpy(rgb).permute(2,0,1)
        batch=self.transform(tensor).unsqueeze(0)
        with self.torch.inference_mode():
            output=self.net(batch)["out"]
            if output.shape[1]!=len(self.categories):
                raise ValueError("Unexpected DeepLab output classes")
            output=self.torch.nn.functional.interpolate(output,size=image.shape[:2],mode="bilinear",align_corners=False)
            mask=output.argmax(1)[0].cpu().numpy().astype(np.uint8)
        return mask,{"available":True,"kind":"prediction","source":"torchvision_deeplabv3_mobilenet_v3_large_voc21",
                     "model":"deeplabv3_mobilenet","weights":"COCO_WITH_VOC_LABELS_V1",
                     "weights_sha256":MODEL_SPECS["deeplabv3_mobilenet"]["sha256"],
                     "classes":[{"id":i,"name":name} for i,name in enumerate(self.categories)],
                     "processing_ms":(time.perf_counter()-started)*1000,
                     "provider":"torchvision / CPU","threads":self.threads,
                     "class_scope":"VOC21; no road or lane class"}


PALETTE=np.array([[38,42,51],[83,149,82],[210,158,65],[167,90,181],
                  [188,112,64],[114,167,190],[106,86,198],[160,174,83],
                  [128,64,64],[64,128,64],[64,64,128],[128,128,64],[64,128,128],
                  [128,64,128],[160,96,128],[96,160,128],[128,160,96],[96,128,160],
                  [160,128,96],[128,96,160],[176,144,128]],np.uint8)


# OpenCV's byte lookup avoids an image-sized int64 index allocation. Preserve
# the existing modulo palette, including ID 255, exactly.
PALETTE_LUT=PALETTE[np.arange(256)%len(PALETTE)].reshape(256,1,3)


def colorize(image,mask,info):
    custom={}
    for entry in info.get("classes",[]):
        if "color_rgb" not in entry:
            continue
        rgb=np.asarray(entry["color_rgb"])
        if rgb.shape!=(3,) or not np.issubdtype(rgb.dtype,np.number) or not np.isfinite(rgb).all() or np.any(rgb<0) or np.any(rgb>255) or np.any(rgb!=rgb.astype(np.uint8)):
            raise ValueError("Semantic class color_rgb must contain three bytes")
        custom[int(entry["id"])]=rgb.astype(np.uint8)[::-1]
    if mask.dtype==np.uint8:
        lookup=PALETTE_LUT
        if custom:
            lookup=PALETTE_LUT.copy()
            for ident,bgr in custom.items():
                if not 0<=ident<256:
                    raise ValueError("Byte semantic masks need byte class IDs")
                lookup[ident,0]=bgr
        colors=cv2.applyColorMap(mask,lookup)
    else:
        colors=PALETTE[mask.astype(np.int64)%len(PALETTE)]
        for ident,bgr in custom.items():
            colors[mask==ident]=bgr
    result=cv2.addWeighted(image,.25,colors,.75,0)
    classes=[]
    for entry in info.get("classes",[]):
        item=dict(entry)
        item["color_rgb"]=custom.get(int(item["id"]),PALETTE[int(item["id"])%len(PALETTE)])[::-1].tolist()
        classes.append(item)
    return result,{**info,"classes":classes,"available":True}
