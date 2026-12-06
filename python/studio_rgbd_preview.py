"""RGB-D dataset preview adapter; metric mapping is a separate workbench run."""
from pathlib import Path
import numpy as np
from studio_rgbd import RgbdSource


class RgbdPreviewSource:
    synthetic=False
    dataset_format="rgbd_mapping"
    camera_view="rgbd_rgb"
    independent_images=False
    vo_supported=False
    vo_unavailable_reason="Use RGB-D mapping in Workbench to process measured depth and metric camera motion"

    def __init__(self,path):
        self.reader=RgbdSource(path)
        self.input_path=str(Path(path).expanduser().resolve())
        self.name="RGB-D / "+self.reader.root.name
        self.k=self.reader.k
        self.width,self.height,self.count=self.reader.width,self.reader.height,self.reader.count
        self.timestamps_recorded=not self.reader.timing.get("synthetic",False)
        self.fps=1e9/float(np.median(np.diff([frame["timestamp_ns"] for frame in self.reader.frames]))) if self.count>1 else 0.
        self.timing_source=self.reader.timing.get("source","explicit RGB-D group clock")
        self.calibration_source="RGB-D manifest: calibrated registered pinhole K and measured optical-Z depth"

    def frame(self,index):return self.reader.read(index)[0],[]
    def read(self,index):return self.reader.read(index)[0]
    def depth_frame(self,index):return self.reader.read(index)[1]
    def time(self,index):return (self.timestamp_ns(index)-self.timestamp_ns(0))/1e9
    def timestamp_ns(self,index):return self.reader.frames[index]["timestamp_ns"]
    def close(self):pass
    def set_calibration(self,path):raise ValueError("RGB-D K and depth registration belong to rgbd.json; edit it and reopen")
    def frame_calibration(self):return {"original_camera_model":"pinhole","processed_camera_model":"pinhole","K":self.k.tolist(),"depth_registered":True}
    def dataset_metadata(self):
        return {"streams":{"rgb":{"available":True,"count":self.count},"depth":{"available":True,"count":self.count}},
                "rgbd_mapping_supported":True,"source_clock":self.reader.timing,"metric_mapping_available":True}
    def semantic_mask(self,index):return None,{"available":False,"kind":"ground_truth","source":"no semantic masks in RGB-D sample"}
