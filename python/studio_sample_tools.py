"""Additional bounded samplers; fetch_examples owns locking, budget and jobs."""
from __future__ import annotations
import binascii
import hashlib
import json
from pathlib import Path
import re
import zipfile
import cv2
import numpy as np
from studio_paths import STATE_ROOT


def _sample_root(item,cache):
    ident=item.get("id")
    if not isinstance(ident,str) or not re.fullmatch(r"[A-Za-z0-9_-]+",ident):
        raise ValueError("Sample id must be a simple dataset identifier")
    return Path(cache)/ident


def fetch_kitti_stereo(item,cache,budget):
    from fetch_examples import (HTTPRange,kitti_member,write_file,json_file,verified_existing,
        mark_incomplete,DownloadError,parse_calibration,kitti_timestamp_ns,decoded_image)
    cache=Path(cache);root=_sample_root(item,cache)
    if verified_existing(root,budget):return {"dataset":item["id"],"path":str(root),"cached":True}
    mark_incomplete(item,root);settings=item["source"]
    count=settings.get("frame_count",16);start=settings.get("start_frame",0)
    if not isinstance(count,int) or isinstance(count,bool) or not 2<=count<=32 or not isinstance(start,int) or isinstance(start,bool) or start<0:
        raise DownloadError("KITTI stereo sampler supports2..32 consecutive pairs")
    max_skew=settings.get("max_skew_ns",5_000_000)
    if not isinstance(max_skew,int) or isinstance(max_skew,bool) or max_skew<0:raise DownloadError("Invalid stereo skew limit")
    stems=[f"{index:010d}" for index in range(start,start+count)]
    left_prefix=settings["archive_camera_root"];right_prefix=settings["archive_right_camera_root"]
    if not left_prefix.endswith("image_02/") or not right_prefix.endswith("image_03/"):
        raise DownloadError("This sampler requires original KITTI camera02/03 streams")
    budget.emit(phase="metadata",files_done=0,files_total=count*2,message="Reading KITTI stereo archive index")
    remote=HTTPRange(settings["archive_url"],budget)
    if remote.size!=settings.get("archive_bytes",remote.size) or remote.etag!=settings.get("archive_etag",remote.etag):
        raise DownloadError("KITTI archive identity differs from the pinned source")
    donors=[cache/"kitti_raw_0005_120",STATE_ROOT/".cache/examples/kitti_raw_0005_120",cache/"kitti_raw_0005"]
    def donor(name):return next((folder/name for folder in donors if (folder/name).is_file()),None)
    files=[]
    with zipfile.ZipFile(remote) as archive:
        for camera,prefix in [("02",left_prefix),("03",right_prefix)]:
            name=f"source/image_{camera}_timestamps.txt"
            files.append(kitti_member(remote,archive,prefix+"timestamps.txt",root,name,donor(name)))
        cal_remote=HTTPRange(settings["calibration_archive_url"],budget)
        with zipfile.ZipFile(cal_remote) as calibration_archive:
            name="source/calib_cam_to_cam.txt"
            files.append(kitti_member(cal_remote,calibration_archive,
                settings["calibration_archive_root"]+"calib_cam_to_cam.txt",root,name,donor(name)))
        full=[(root/f"source/image_{camera}_timestamps.txt").read_text().splitlines() for camera in ["02","03"]]
        if any(len(values)<start+count for values in full):raise DownloadError("Camera timestamps do not cover requested stereo frames")
        original=[values[start:start+count] for values in full]
        stamps=[[kitti_timestamp_ns(value) for value in values] for values in original]
        if any(any(b<=a for a,b in zip(values,values[1:])) for values in stamps):raise DownloadError("Stereo camera clocks must increase")
        skews=[b-a for a,b in zip(*stamps)]
        if any(abs(value)>max_skew for value in skews):raise DownloadError("Measured stereo timestamp skew exceeds the configured limit")
        shape=None
        for index,stem in enumerate(stems):
            for camera,folder,prefix in [("02","image_2",left_prefix),("03","image_3",right_prefix)]:
                budget.checkpoint();name=folder+"/"+stem+".png"
                budget.emit(phase="downloading",files_done=index*2+(camera=="03"),files_total=count*2,
                            current_file=name,message="Preparing time-checked stereo pair")
                files.append(kitti_member(remote,archive,prefix+"data/"+stem+".png",root,name,donor(name)))
                image=decoded_image(root/name)
                if image.ndim!=3 or image.shape[2]!=3:raise DownloadError("KITTI color camera image is not BGR8")
                if shape is None:shape=image.shape[:2]
                if image.shape[:2]!=shape:raise DownloadError("Stereo camera image dimensions differ")
            budget.emit(files_done=(index+1)*2)
    height,width=shape;values=parse_calibration(root/"source/calib_cam_to_cam.txt")
    cameras={};translations=[]
    for label,camera in [("left","02"),("right","03")]:
        if len(values.get("P_rect_"+camera,[]))!=12 or values.get("S_rect_"+camera)!=[float(width),float(height)]:
            raise DownloadError("Original rectified KITTI projection/resolution is missing or inconsistent")
        projection=np.asarray(values["P_rect_"+camera],float).reshape(3,4);k=projection[:,:3]
        if not np.isfinite(projection).all() or min(k[0,0],k[1,1])<=0:raise DownloadError("Invalid original KITTI camera projection")
        translations.append(np.linalg.solve(k,projection[:,3]))
        cameras[label]={"frame_id":"camera"+camera+"_rectified_optical","width":width,"height":height,
            "model":"pinhole","calibrated":True,"K":k.tolist(),"D":[0.,0.,0.,0.,0.],"P":projection.tolist(),
            "R_rect":np.asarray(values["R_rect_"+camera],float).reshape(3,3).tolist(),
            "original_sensor_K":np.asarray(values["K_"+camera],float).reshape(3,3).tolist(),
            "original_sensor_D":values["D_"+camera],"input_intrinsics":"P_rect_"+camera+" first3columns",
            "R_rect_role":"Original raw-camera rectification retained; not applied again to these rectified input images"}
    translation=translations[1]-translations[0]
    # KITTI's supplied rectified cameras have parallel axes, but their P fourth
    # columns retain small y/z differences. Rectify this full relative T again.
    r1,r2,p1,p2,q,_,_=cv2.stereoRectify(np.asarray(cameras["left"]["K"]),np.zeros(5),
        np.asarray(cameras["right"]["K"]),np.zeros(5),(width,height),np.eye(3),translation,
        flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
    if not all(np.isfinite(matrix).all() for matrix in [r1,r2,p1,p2,q]) or abs(p2[1,3])>1e-7 or p2[0,3]>=0:
        raise DownloadError("KITTI source could not produce strict positive-disparity horizontal rectification")
    frames=[{"left":"image_2/"+stem+".png","right":"image_3/"+stem+".png",
             "left_timestamp_ns":stamps[0][index],"right_timestamp_ns":stamps[1][index]} for index,stem in enumerate(stems)]
    stereo={"schema_version":1,"type":"stereo","input_rectified":True,"consecutive_frames":True,"cameras":cameras,
        "extrinsics":{"R_right_left":np.eye(3).tolist(),"T_right_left_m":translation.tolist(),"units":"meters",
            "source":"R=I; T=inv(K3)P3[:,3]-inv(K2)P2[:,3] for original parallel rectified KITTI cameras",
            "original_t2":translations[0].tolist(),"original_t3":translations[1].tolist()},
        "timing":{"clock_id":"kitti_recorded_calendar_timezone_unspecified","shared_clock":True,"synthetic":False,
            "max_skew_ns":max_skew,"source":"Original same-drive camera02/03 calendar clocks; no UTC offset assigned"},"frames":frames}
    files.append(json_file(root,"stereo.json",stereo,replace=True))
    files.append(write_file(root,"timestamps_ns.txt",("\n".join(map(str,stamps[0]))+"\n").encode(),replace=True))
    source={"schema_version":1,"complete":True,"dataset":item["name"],"dataset_format":"calibrated_stereo",
        "official_page":item["homepage"],"license":item["license"],"license_url":item.get("license_url"),
        "frame_count":count,"consecutive_frames":True,"temporal_sequence":True,"timestamps_available":True,
        "stereo_supported":True,"vo_supported":True,"vo_scope":"Monocular-left only, arbitrary scale; stereo depth is a separate metric tool",
        "stems":stems,"timestamps":{"selected_original_left":original[0],"selected_original_right":original[1],
            "left_ns":stamps[0],"right_ns":stamps[1],"skew_ns":skews,"observed_max_skew_ns":max(map(abs,skews)),
            "max_skew_ns":max_skew,"basis":"Original recorded Gregorian wall-clock, timezone unspecified"},
        "sampling":{"archive_url":remote.url,"full_archive_downloaded":False,
                    "reused_left_frames":sum(bool(file.get("reused_local_file")) and file["path"].startswith("image_2/") for file in files),
                    "last_operation_body_bytes":budget.bytes_done},
        "annotations":"No ego pose, object labels, semantic masks, IMU or LiDAR payload. Original sensor calibration is provenance, not supplied sensor data.",
        "files":files,"publication":"Local ignored cache only; original dataset pixels are not committed or redistributed."}
    budget.checkpoint();json_file(root,"SOURCE.json",source,replace=True)
    return {"dataset":item["id"],"path":str(root),"frames":count,"stereo_pairs":count,
            "observed_max_skew_ns":max(map(abs,skews)),"reused_files":sum(bool(file.get("reused_local_file")) for file in files)}


def fetch_redwood_rgbd(item,cache,budget):
    from fetch_examples import (HTTPRange,write_file,json_file,verified_existing,mark_incomplete,
        DownloadError,decoded_image,safe_path,MAX_MEMBER)
    cache=Path(cache);root=_sample_root(item,cache)
    if verified_existing(root,budget):return {"dataset":item["id"],"path":str(root),"cached":True}
    mark_incomplete(item,root);settings=item["source"]
    filename="SampleRedwoodRGBDImages.zip"
    candidates=[cache.parent/filename,STATE_ROOT/".cache"/filename]
    archive_path=next((path for path in candidates if path.is_file()),candidates[0])
    expected_size=settings["archive_bytes"];expected_hash=settings["archive_sha256"]
    if not isinstance(expected_size,int) or not 0<expected_size<=MAX_MEMBER:raise DownloadError("Redwood ZIP size exceeds bounded standalone limit")
    if archive_path.is_file():
        packed=archive_path.read_bytes()
    else:
        remote=HTTPRange(settings["archive_url"],budget)
        if remote.size!=expected_size:raise DownloadError("Redwood ZIP size differs from pinned release")
        packed=remote.at(0,expected_size)
    if len(packed)!=expected_size or hashlib.sha256(packed).hexdigest()!=expected_hash:
        raise DownloadError("Redwood ZIP failed pinned size/SHA256 verification")
    if not archive_path.is_file():write_file(archive_path.parent,archive_path.name,packed)
    files=[]
    budget.emit(phase="validating",files_done=0,files_total=5,message="Extracting verified official Open3D RGB-D example")
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                safe_path(root,info.filename)
                if info.file_size>MAX_MEMBER:raise DownloadError("Redwood ZIP member exceeds bounded size")
            members=["camera_primesense.json","odometry.log","trajectory.log","rgbd.match"]
            members += [f"{folder}/{index:05d}.{extension}" for index in range(5) for folder,extension in [("color","jpg"),("depth","png")]]
            for name in members:
                budget.checkpoint();info=archive.getinfo(name);data=archive.read(info)
                destination=name if name.startswith(("color/","depth/")) or name=="camera_primesense.json" else "source/"+name
                result=write_file(root,destination,data,archive_url=settings["archive_url"],member=name,replace=True)
                result["crc32"]=f"{info.CRC:08x}";files.append(result)
    except (zipfile.BadZipFile,KeyError) as error:
        raise DownloadError("Redwood ZIP is invalid or lacks required RGB/depth members") from error
    camera=json.loads((root/"camera_primesense.json").read_text())
    width,height=camera["width"],camera["height"]
    k=np.asarray(camera["intrinsic_matrix"],float).reshape(3,3,order="F")
    if not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0 or not np.allclose(k[2],[0,0,1]):raise DownloadError("Invalid original PrimeSense intrinsics")
    frames=[]
    for index in range(5):
        budget.checkpoint();rgb=f"color/{index:05d}.jpg";depth=f"depth/{index:05d}.png"
        color_image=decoded_image(root/rgb);depth_image=decoded_image(root/depth)
        if color_image.shape!=(height,width,3) or depth_image.shape!=(height,width) or depth_image.dtype!=np.uint16:
            raise DownloadError("Redwood RGB/depth sizes or uint16 depth payload differ from calibration")
        stamp=index*100_000_000
        frames.append({"rgb":rgb,"depth":depth,"timestamp_ns":stamp,"depth_timestamp_ns":stamp})
        budget.emit(files_done=index+1,current_file=rgb)
    rgbd={"schema_version":1,"type":"rgbd",
        "camera":{"width":width,"height":height,"K":k.tolist(),"model":"pinhole","rectified":True,"calibrated":True},
        "depth":{"registered_to":"rgb","units_per_meter":1000,"invalid_value":0,"measurement":"optical_z"},
        "timing":{"clock_id":"redwood_example_order","source":"explicit synthetic ordering (not capture clock)",
                  "synthetic":True,"max_rgb_depth_skew_ns":0},
        "world":{"frame_id":"camera0_flu","gravity_aligned":False,"alignment_source":"none"},"frames":frames}
    files.append(json_file(root,"rgbd.json",rgbd,replace=True))
    source={"schema_version":1,"complete":True,"dataset":item["name"],"dataset_format":"rgbd_manifest",
        "official_page":item["homepage"],"license":item["license"],"license_status":"Dataset sample redistribution conditions not confirmed; code MIT is separate",
        "source_conditions_reference":settings["archive_url"],"frame_count":5,"timestamps_available":False,
        "synthetic_timing":True,"images_synthetic":False,"camera_intrinsics_source":"Original camera_primesense.json (column-major matrix)",
        "depth_units_per_meter":1000,"depth_registered_to":"rgb","gravity_aligned":False,
        "reference_files":{"odometry.log":"Reference only; not imported as ground truth or an estimate",
                           "trajectory.log":"Reference only; not imported as ground truth or an estimate"},
        "sampling":{"archive_bytes":expected_size,"archive_sha256":expected_hash,"selected_rgbd_pairs":5},
        "files":files,"publication":"Local ignored example cache only; sample redistribution rights are not inferred from the Open3D code license."}
    budget.checkpoint();json_file(root,"SOURCE.json",source,replace=True)
    return {"dataset":item["id"],"path":str(root),"frames":5,"rgbd_pairs":5,"synthetic_timing":True}
