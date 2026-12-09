"""Native workbench operations: validated scene review and metric RGB-D mapping."""
from pathlib import Path
import json
import time
import cv2
import numpy as np
import yaml
from studio_paths import RESOURCE_ROOT, STATE_ROOT

ROOT=RESOURCE_ROOT


class Workbench:
    def __init__(self):
        self.scene=None
        self.session=None
        self.mapping=None
        self.grid=None
        self.route=None
        self.review=None
        self.state={"kind":"empty","report":{},"primitives":{"boxes":[],"lines":[],"points":[]}}

    def mapping_state(self, new_session=None):
        session=self.session if new_session is None else new_session
        result=session.view(include_grid=True)
        grid=result.get("grid") if (result.get("grid") or {}).get("available",False) else None
        preview_frame=result["poses"][-1]["frame"] if result["poses"] else session.first_frame
        image=session.source.read(preview_frame)[0] if grid is None else None
        cloud=result["cloud"]
        points=[{"position":p,"color_rgb":c} for p,c in zip(cloud["points"][:20000],cloud["colors_rgb"][:20000])]
        poses=[pose for pose in result["poses"] if pose["pose_valid"]]
        lines=[{"start":a["position"],"end":b["position"],"color_rgb":[70,230,140]} for a,b in zip(poses,poses[1:])]
        report={key:value for key,value in result.items() if key not in {"cloud","landmarks","poses","grid"}}
        report.update(cloud_points=len(cloud["points"]),pose_count=len(poses),
                      landmark_count=len(result["landmarks"]["points"]),preview_frame=preview_frame,
                      grid_status=result.get("grid"),last_pose=poses[-1] if poses else None)
        if isinstance(report["grid_status"],dict):report["grid_status"]={k:v for k,v in report["grid_status"].items() if k!="data"}
        if new_session is not None:
            self.session=new_session
            self.route=None;self.review=None
        self.mapping=result
        self.grid=grid
        self.state={"kind":"rgbd_mapping","report":report,"primitives":{"frame_id":result["frame_id"],
            "units":"meters","boxes":[],"lines":lines,"points":points}}
        return self.grid_image() if grid is not None else image

    def grid_image(self):
        from studio_mapping import grid_array
        data=grid_array(self.grid)
        image=np.full((*data.shape,3),205,np.uint8)
        image[data==0]=(245,245,245);image[data==100]=(20,25,35)
        if self.route and self.route.get("success"):
            xy=np.floor((np.asarray(self.route["path"])-np.asarray(self.grid["origin"][:2]))/self.grid["resolution_m"]).astype(np.int32)
            cv2.polylines(image,[xy],False,(50,70,240),max(1,round(min(image.shape[:2])/180)))
            for point,color in [(xy[0],(70,200,50)),(xy[-1],(240,130,40))]:cv2.circle(image,tuple(point),2,color,-1)
        image=np.flipud(image).copy()
        scale=min(4.,800/max(image.shape[:2]))
        return cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)

    def export_dir(self,request,kind):
        base=Path(request.get("output_dir") or STATE_ROOT/".cache/exports").expanduser()
        return base/(kind+"-"+str(time.time_ns()))

    def handle(self,r):
        from studio_scene_io import load_scene,render_primitives,synthetic_scene,save_scene
        action=r.get("action")
        image=None
        if action in {"scene_open","scene_demo"}:
            self.scene=load_scene(r["path"]) if action=="scene_open" else load_scene(ROOT/"config/demo_scene.json") if (ROOT/"config/demo_scene.json").is_file() else synthetic_scene()
            self.grid=None;self.route=None;self.review=None
            primitives=render_primitives(self.scene,max_points=12000,max_lines=12000)
            self.state={"kind":"scene","report":{key:self.scene.get(key) for key in ("scene_id","source","provenance","timestamp_ns","timestamp_domain","frame_id","units")},
                        "primitives":primitives}
            self.state["report"]["counts"]=primitives["counts"]
        elif action=="scene_export":
            if self.scene is None or self.state["kind"]!="scene":raise ValueError("Load a scene first")
            directory=self.export_dir(r,"scene");directory.mkdir(parents=True)
            path=save_scene(directory/"scene.json",self.scene)
            self.state["report"]["export"]=str(path)
        elif action in {"mapping_open","mapping_run"}:
            from studio_rgbd import MAX_MAPPING_FRAMES, RgbdMappingSession
            options={"first_frame":r.get("first_frame",0),
                     "max_frames":min(MAX_MAPPING_FRAMES,max(1,int(r.get("max_frames",120))))}
            session=RgbdMappingSession(r["path"],options)
            if action=="mapping_run":
                while session.next_frame is not None:
                    session.step()
            image=self.mapping_state(session)
        elif action in {"mapping_step","mapping_advance","mapping_result"}:
            if self.session is None or self.state["kind"]!="rgbd_mapping":raise ValueError("Open a mapping recording first")
            if action=="mapping_advance":
                frames=r.get("frames",1)
                if type(frames) is not int or not 1<=frames<=32:
                    raise ValueError("Mapping chunks need 1 to 32 frames")
                self.route=None
                self.mapping=None
                for _ in range(frames):
                    if self.session.next_frame is None:break
                    self.session.step()
                return {"processed_frames":len(self.session.poses),"next_frame":self.session.next_frame,"image_bytes":0},None
            if action=="mapping_step":
                self.route=None
                self.session.step()
            image=self.mapping_state()
        elif action=="mapping_export":
            if self.session is None or self.state["kind"]!="rgbd_mapping":raise ValueError("Build a RGB-D map first")
            if self.mapping is None:self.mapping_state()
            exports=self.session.export(self.export_dir(r,"mapping"),include_grid=self.grid is not None)
            image=self.mapping_state();self.state["report"]["exports"]=exports
        elif action=="localize":
            from studio_rgbd import localize_frame
            if self.session is None or self.state["kind"]!="rgbd_mapping":raise ValueError("Build a visual landmark map first")
            if self.mapping is None:self.mapping_state()
            index=int(r.get("index",0))
            rgb=self.session.source.read(index)[0]
            saved_map=r.get("map_path") or self.mapping
            result=localize_frame(rgb,self.session.source.camera,saved_map)
            result["query_frame"]=index
            result["query_used_in_current_map"]=any(p["frame"]==index and p["pose_valid"] for p in self.mapping["poses"]) if not r.get("map_path") else None
            self.state["report"]["localization"]=result
            image=rgb
        elif action=="grid_demo":
            from studio_mapping import build_occupancy
            x,y=np.meshgrid(np.arange(0,10.01,.12),np.arange(-4,4.01,.12))
            floor=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
            wall=np.r_[np.c_[np.arange(0,10.01,.1),np.full(101,-4.),np.ones(101)],
                       np.c_[np.arange(0,10.01,.1),np.full(101,4.),np.ones(101)]]
            block=np.array([[5.,yy,1.] for yy in np.arange(-.5,2.01,.1)])
            observed=np.r_[floor,wall,block]
            scans=[([xx,0,1.2],observed) for xx in (1.,3.,6.,8.)]
            self.grid=build_occupancy(scans,resolution_m=.1,floor_z_m=0.,gravity_aligned=True,frame_id="synthetic_map")
            self.route=None
            self.state={"kind":"occupancy_grid","report":{"source":"synthetic measured-ray fixture","units":"meters","gravity_aligned":True,
                "unknown_free_occupied":"-1 / 0 / 100","ray_backend":self.grid["ray_backend"],"robot_commands":False},"primitives":{"units":"meters","frame_id":"synthetic_map",
                "boxes":[],"lines":[],"points":[{"position":p.tolist(),"color_rgb":[80,160,220]} for p in np.r_[wall,block]]}}
            image=self.grid_image()
        elif action=="grid_open":
            path=Path(r["path"]).expanduser().resolve();meta=yaml.safe_load(path.read_text())
            if meta.get("mode","trinary")!="trinary":raise ValueError("Map preview supports trinary ROS maps only")
            origin=meta["origin"]
            if len(origin)!=3 or not np.isfinite(origin).all() or abs(origin[2])>1e-8:raise ValueError("Grid preview currently requires a zero-yaw ROS map origin")
            resolution=float(meta["resolution"])
            if not np.isfinite(resolution) or resolution<=0:raise ValueError("Map resolution must be positive meters/cell")
            filename=Path(meta["image"]);filename=filename if filename.is_absolute() else path.parent/filename
            gray=cv2.imdecode(np.frombuffer(filename.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
            if gray is None or gray.size>500000:raise ValueError("Map image missing or exceeds bounded preview")
            probability=gray/255. if meta.get("negate",0) else 1-gray/255.
            occupied=float(meta.get("occupied_thresh",.65));free=float(meta.get("free_thresh",.196))
            if not 0<=free<occupied<=1:raise ValueError("Map thresholds must satisfy 0<=free<occupied<=1")
            data=np.full(gray.shape,-1,np.int8);data[probability>occupied]=100;data[probability<free]=0
            self.grid={"available":True,"width":gray.shape[1],"height":gray.shape[0],"resolution_m":resolution,
                "origin":[origin[0],origin[1],0.],"frame_id":"map","units":"meters","gravity_aligned":True,"data":np.flipud(data).ravel().tolist()}
            self.route=None
            self.state={"kind":"occupancy_grid","report":{"source":str(path),"units":"meters","robot_commands":False},"primitives":{"boxes":[],"lines":[],"points":[]}}
            image=self.grid_image()
        elif action=="plan":
            from studio_mapping import astar_path
            if self.grid is None:raise ValueError("Load or build a gravity-aligned metric occupancy grid first")
            self.route=astar_path(self.grid,r["start"],r["goal"],inflation_radius_m=float(r.get("inflation_m",.2)))
            self.state["report"]["path_preview"]=self.route
            path=self.route.get("path",[])
            self.state["primitives"]["lines"]=[{"start":[*a,.08],"end":[*b,.08],"color_rgb":[250,100,80]} for a,b in zip(path,path[1:])]
            image=self.grid_image()
        elif action=="grid_export":
            from studio_mapping import export_nav2
            if self.grid is None:raise ValueError("A valid metric occupancy grid is required")
            directory=self.export_dir(r,"nav2");directory.mkdir(parents=True)
            self.state["report"]["exports"]=export_nav2(self.grid,directory)
            image=self.grid_image()
        elif action=="teacher_project":
            from studio_scene_io import project_teacher_boxes_to_camera
            if self.scene is None or self.state["kind"]!="scene":raise ValueError("Load LiDAR teacher prediction SceneSnapshot first")
            camera=json.loads(Path(r["path"]).read_text())
            self.review=project_teacher_boxes_to_camera(self.scene,camera["K"],image_size=camera["image_size"],
                T_camera_source=camera["T_camera_source"],calibrated=camera.get("calibrated",False),
                calibration_id=camera.get("calibration_id",""),image_timestamp_ns=camera.get("timestamp_ns"),
                image_timestamp_domain=camera.get("timestamp_domain"),max_time_delta_ns=camera.get("max_time_delta_ns",0),
                camera_id=camera.get("camera_id","camera"),distortion=camera.get("distortion"))
            self.state["report"]["pseudo_label_review"]={key:self.review[key] for key in self.review if key!="candidates"}
            self.state["report"]["pseudo_label_review"]["candidate_count"]=len(self.review["candidates"])
        elif action=="teacher_export":
            from studio_scene_io import save_review
            if self.review is None or self.state["kind"]!="scene":raise ValueError("Project teacher predictions before export")
            directory=self.export_dir(r,"pseudo-labels");directory.mkdir(parents=True)
            self.state["report"]["export"]=str(save_review(directory/"review.json",self.review))
        else:raise ValueError("Unknown workbench action")
        response={"workspace":self.state,"image_bytes":0}
        pixels=None
        if image is not None:
            self.state["preview_kind"]="grid" if self.grid is not None and action!="localize" else "frame"
            scale=min(1.,960/image.shape[1])
            if scale!=1:image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            rgba=cv2.cvtColor(image,cv2.COLOR_BGR2RGBA);pixels=rgba.tobytes()
            response.update(width=rgba.shape[1],height=rgba.shape[0],image_bytes=len(pixels))
        return response,pixels
