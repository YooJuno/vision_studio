"""Run the same ordered baselines as the native GUI, without a window."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from studio_worker import Engine


def run(args):
    engine=Engine()
    if args.input=="demo":
        result,_=engine.handle({"op":"demo","scenario":args.scenario})
    else:
        result,_=engine.handle({"op":"open","path":args.input})
    if args.calibration:
        result,_=engine.handle({"op":"calibration","path":args.calibration})
    total=result["source"]["count"]
    if args.max_frames is not None:
        if args.max_frames<1:
            raise ValueError("--max-frames must be positive")
        total=min(total,args.max_frames)
    engine.handle({"op":"vo_start","algorithm":args.algorithm})
    for index in range(total):
        engine.handle({"op":"vo_step","index":index,"image":False})
    result,_=engine.handle({"op":"vo_finish","path":args.output})
    folder=Path(result["run_path"])
    report={"run_path":str(folder),"algorithm":args.algorithm,"frames":total,
            "accepted_poses":sum(row["pose_valid"] for row in engine.vo.rows),
            "units":"arbitrary","loop_closure":False,
            "synthetic":engine.source.synthetic}
    if args.evaluate_demo:
        aligned,_=engine.handle({"op":"vo_align"})
        (folder/"demo_alignment.json").write_text(json.dumps(aligned,indent=2,allow_nan=False))
        report["offline_demo_alignment"]=aligned["alignment"]
    if args.preview:
        frame,pixels=engine.handle({"op":"frame","index":total-1})
        rgba=np.frombuffer(pixels,np.uint8).reshape(frame["height"],frame["width"],4)
        destination=Path(args.preview)
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(destination),cv2.cvtColor(rgba,cv2.COLOR_RGBA2BGR)):
            raise ValueError("Cannot save preview image")
        report["preview"]=str(destination)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",default="demo",help="Video, image sequence/KITTI folder, or demo")
    parser.add_argument("--scenario",choices=["drive","lead_departure","rear_approach"],default="drive")
    parser.add_argument("--algorithm",choices=["orb_vo","klt_vo"],default="orb_vo")
    parser.add_argument("--output",required=True,help="New run directory; existing directories are never overwritten")
    parser.add_argument("--calibration",help="Pinhole calibration.json matching source dimensions")
    parser.add_argument("--max-frames",type=int)
    parser.add_argument("--evaluate-demo",action="store_true",help="Explicit offline Sim3 alignment against synthetic camera poses")
    parser.add_argument("--preview",help="Optional last-frame PNG/JPG, with GT overlays")
    args=parser.parse_args()
    try:
        print(json.dumps(run(args),indent=2,allow_nan=False))
    except (ValueError,OSError,cv2.error) as error:
        print(f"error: {error}",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
