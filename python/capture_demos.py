#!/usr/bin/env python3
"""Build GIFs from actual native framebuffer snapshots at selected source times.

Uses the existing app CLI, never fabricated UI. VO/ADAS snapshots replay every
preceding frame so stateful outputs are not created by seeking directly.
Requires an installed ffmpeg and Pillow; does not download models or datasets.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
CASES=("surround","adas","odometry","detection")


def plan(case,samples):
    from studio_core import FileSource
    from studio_surround import MODES
    if case=="surround":
        path=ROOT/".cache/examples/surround_avm_example"
        source=FileSource(path)
        source.close()
        modes=["avm_hard","avm_feather","avm_feather_gain","avm_coverage","avm_undistorted"]
        return [{"index":0,"mode":mode,"args":["--input",str(path),"--view","surround","--model",mode],
                 "timestamp_ns":None} for mode in modes],1.,{
            "source":"Zhao Liang four-camera AVM example, MIT, copyright 2020 Zhao Liang",
            "kind":"still_group_algorithm_comparison","capture_timestamps_available":False,
            "license":"MIT upstream example; Studio UI MIT",
            "source_url":"https://github.com/neozhaoliang/surround-view-system-introduction/tree/d7abb757203f608901b461eda4c6a5364e71d0d1"}
    if case=="adas":
        indices=sorted({1+round(i*74/max(1,samples-1)) for i in range(samples)})
        return [{"index":i,"timestamp_ns":i*100_000_000,"args":["--demo","--scenario","lead_departure",
                 "--auto-vo","orb_vo","--frames",str(i+1),"--view","rgb"]} for i in indices],\
            (len(indices)-1)/((indices[-1]-indices[0])/10),{
                "kind":"synthetic_ground_truth_rule_replay","source":"Studio generated lead-departure scenario",
                "license":"MIT","note":"Supplied synthetic GT objects; not learned 3D perception or road-validated ADAS"}
    path=ROOT/".cache/examples/kitti_raw_0005_120"
    source=FileSource(path)
    first=1 if case=="odometry" else 0
    indices=sorted({first+round(i*(source.count-1-first)/max(1,samples-1)) for i in range(samples)})
    rows=[]
    for i in indices:
        args=["--input",str(path)]
        if case=="odometry":args += ["--auto-vo","orb_vo","--frames",str(i+1),"--view","odometry"]
        else:args += ["--frame",str(i),"--view","detection","--model","nanodet"]
        rows.append({"index":i,"timestamp_ns":source.timestamp_ns(i),"args":args})
    duration=source.time(indices[-1])-source.time(indices[0]);source.close()
    if case=="detection":
        from studio_worker import Engine
        engine=Engine();engine.handle({"op":"open","path":str(path)})
        result,_=engine.handle({"op":"frame","index":indices[0],"view":"detection","model":"nanodet"})
        if result.get("view")!="detection" or not result.get("detection",{}).get("available"):
            raise RuntimeError("NanoDet actual inference is unavailable; install verified weights before recording")
        engine.source.close()
    return rows,(len(rows)-1)/duration,{
        "kind":"recorded_driving_sample","source":"KITTI Raw 2011_09_26_drive_0005 camera02",
        "source_url":"https://www.cvlibs.net/datasets/kitti/",
        "license":"CC BY-NC-SA 3.0 for KITTI-derived demo media; Studio code remains MIT",
        "license_url":"https://creativecommons.org/licenses/by-nc-sa/3.0/",
        "attribution":"Andreas Geiger, Philip Lenz, Christoph Stiller, Raquel Urtasun. Vision meets Robotics: The KITTI Dataset. IJRR 2013.",
        "note":"Monocular VO has arbitrary scale; detections are pixel boxes, not metric 3D objects",
        "source_duration_s":duration}


def capture(case,binary,output,samples,width,keep,overwrite):
    import PIL
    from PIL import Image
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg:raise RuntimeError("Install ffmpeg before capturing demos")
    output.mkdir(parents=True,exist_ok=True)
    destination=output/(case+".gif")
    if destination.exists() and not overwrite:raise FileExistsError(f"Use --overwrite to regenerate {destination}")
    rows,fps,provenance=plan(case,samples)
    directory=ROOT/".cache/demo-capture"/(case+"-"+uuid.uuid4().hex[:10])
    directory.mkdir(parents=True)
    start=time.perf_counter()
    for number,row in enumerate(rows):
        frame=directory/f"frame-{number:04d}.ppm"
        command=[str(binary),*row["args"],"--preview-width","1280","--screenshot",str(frame),"--quit-after","2"]
        result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=180)
        if result.returncode or not frame.is_file():
            raise RuntimeError(f"Native capture failed at {case} frame {row['index']}: {result.stderr[-3000:]}")
        row["frame_sha256"]=hashlib.sha256(frame.read_bytes()).hexdigest()
        row["command"]=[str(Path(item).relative_to(ROOT)) if str(item).startswith(str(ROOT)+"/") else item for item in command]
        print(f"{case}: {number+1}/{len(rows)} source frame {row['index']}",flush=True)
    temporary=output/(case+".part.gif")
    graph=f"scale={width}:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=192:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
    encode=[ffmpeg,"-hide_banner","-loglevel","error","-y","-framerate",f"{fps:.9f}",
            "-i",str(directory/"frame-%04d.ppm"),"-filter_complex",graph,"-loop","0",str(temporary)]
    subprocess.run(encode,check=True,timeout=180)
    with Image.open(temporary) as gif:
        count=gif.n_frames
        durations=[]
        for i in range(count):
            gif.seek(i);gif.load();durations.append(gif.info.get("duration",0))
        size=list(gif.size)
    if count<2 or sum(durations)<=0:raise RuntimeError("GIF is not an animation")
    temporary.replace(destination)
    manifest={"schema_version":1,"case":case,"provenance":provenance,
        "capture":"Native OpenGL framebuffer snapshots at sampled source times; replayed prefixes preserve VO/ADAS history",
        "playback":"Presentation GIF; sampled timing and GIF quantization are not live processing FPS",
        "nominal_fps":fps,"source_snapshots":len(rows),"gif_frames":count,"duration_ms":sum(durations),
        "dimensions":size,"bytes":destination.stat().st_size,"sha256":hashlib.sha256(destination.read_bytes()).hexdigest(),
        "pillow":PIL.__version__,"capture_wall_seconds":time.perf_counter()-start,
        "frames":[{k:v for k,v in row.items() if k!="args"} for row in rows]}
    destination.with_suffix(".json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if not keep:
        for frame in directory.glob("frame-*.ppm"):frame.unlink()
        directory.rmdir()
    print(json.dumps({"gif":str(destination),"frames":count,"duration_ms":sum(durations),"bytes":manifest["bytes"]}),flush=True)
    return destination


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",choices=(*CASES,"all"),default="all")
    parser.add_argument("--binary",type=Path,default=ROOT/"build/vision_studio")
    parser.add_argument("--output",type=Path,default=ROOT/"docs/demos")
    parser.add_argument("--samples",type=int,default=20)
    parser.add_argument("--width",type=int,default=1100)
    parser.add_argument("--keep-frames",action="store_true")
    parser.add_argument("--overwrite",action="store_true")
    args=parser.parse_args()
    if not 4<=args.samples<=60 or not 640<=args.width<=1600:parser.error("samples 4..60 and width 640..1600 required")
    binary=args.binary.resolve()
    if not binary.is_file():parser.error("Build the native app first")
    for case in CASES if args.case=="all" else (args.case,):
        capture(case,binary,args.output.resolve(),args.samples,args.width,args.keep_frames,args.overwrite)


if __name__=="__main__":main()
