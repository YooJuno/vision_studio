"""Small generated ground-plane camera inputs; never third-party imagery."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def make_fixture(root, frames=1, colors=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    names=("front","back","left","right")
    colors=colors or [(0,0,0),(100,100,100),(100,100,100),(100,100,100)]
    data={"schema_version":1,"kind":"surround_avm","name":"Synthetic AVM regression fixture",
        "canvas":{"width":64,"height":48,"units":"pixels","vehicle_rect":[28,20,36,28]},
        "cameras":[],"frames":[],"max_skew_ns":1000}
    for name in names:
        data["cameras"].append({"id":name,"model":"pinhole","roi":[0,0,64,48],
            "calibration":{"camera_matrix":[[50,0,32],[0,50,24],[0,0,1]],"dist_coeffs":[],
                "resolution":[64,48],"project_matrix":np.eye(3).tolist()}})
    for index in range(frames):
        group={"images":{}}
        if frames>1:
            group["timestamps_ns"]={name:1_500_000_000_000_000_001+index*50_000_003+i*100 for i,name in enumerate(names)}
        for name,color in zip(names,colors):
            relative=f"{name}-{index}.png"
            pixels=np.full((48,64,3),color,np.uint8)
            ok,encoded=cv2.imencode('.png',pixels)
            if not ok:raise RuntimeError("Cannot encode fixture")
            (root/relative).write_bytes(encoded.tobytes())
            group["images"][name]=relative
        data["frames"].append(group)
    if frames>1:data["clock_domain"]="synthetic_shared_capture_clock"
    save_fixture(root,data)
    return data


def save_fixture(root,data):
    (Path(root)/"surround.json").write_text(json.dumps(data,indent=2)+'\n')


if __name__=="__main__":
    if len(sys.argv)!=2:raise SystemExit("usage: surround_fixture.py OUTPUT_FOLDER")
    make_fixture(sys.argv[1],frames=2,colors=[(65,85,110),(80,120,140),(60,100,150),(85,130,175)])
