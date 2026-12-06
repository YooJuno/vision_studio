"""Strict metric scene-result I/O and calibrated LiDAR-teacher review projection.

This module imports results; it does not run a detector or turn 2D boxes into
metric geometry. Teacher projections remain unreviewed pseudo-label candidates.
All rotations are proper rigid transforms, quaternions are xyzw, and timestamps
are signed int64 nanoseconds. PLY/cloud I/O belongs to studio_mapping.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Optional

import numpy as np

MAX_JSON_BYTES=16*1024*1024
MAX_BOXES=2048
MAX_POLYLINES=1024
MAX_VERTICES=50000
MAX_OCCUPANCY_CELLS=100000
MAX_CLASSES=4096
MAX_GRID_AXIS=4096
MAX_COORDINATE=1e9
FRAMES={"ego_flu","camera_flu","lidar_flu","world"}
SOURCES={"prediction","ground_truth","pseudo_label_candidate"}
BOX_EDGES=((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7))
BOX_SIGNS=np.array([[1,1,-1],[1,-1,-1],[-1,-1,-1],[-1,1,-1],
                    [1,1,1],[1,-1,1],[-1,-1,1],[-1,1,1]],float)
DEFAULT_COLORS=((70,190,240),(95,220,155),(245,175,75),(190,145,235),(220,100,100))


class SceneValidationError(ValueError):
    pass


def _keys(value,required,optional,name):
    if not isinstance(value,dict):
        raise SceneValidationError(f"{name} must be an object")
    if any(not isinstance(key,str) for key in value):
        raise SceneValidationError(f"{name} keys must be strings")
    missing=set(required)-value.keys()
    unexpected=value.keys()-set(required)-set(optional)
    if missing or unexpected:
        raise SceneValidationError(f"{name}: missing {sorted(missing)}, unknown {sorted(unexpected)}")


def _string(value,name,maximum=256):
    if not isinstance(value,str) or not value.strip() or len(value)>maximum or any(ord(c)<32 for c in value):
        raise SceneValidationError(f"{name} must be a nonempty string, at most {maximum} characters")
    return value


def exact_ns(value,name="timestamp_ns"):
    if not isinstance(value,int) or isinstance(value,bool) or not -(1<<63)<=value<(1<<63):
        raise SceneValidationError(f"{name} must be signed int64 nanoseconds, never float or bool")
    return value


def _integer(value,name,minimum,maximum):
    if not isinstance(value,int) or isinstance(value,bool) or not minimum<=value<=maximum:
        raise SceneValidationError(f"{name} must be an integer in {minimum}..{maximum}")
    return value


def _number(value,name,minimum=-MAX_COORDINATE,maximum=MAX_COORDINATE):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not minimum<=value<=maximum or not math.isfinite(value):
        raise SceneValidationError(f"{name} must be a finite number in {minimum}..{maximum}")
    return float(value)


def _vector(value,count,name,minimum=-MAX_COORDINATE,maximum=MAX_COORDINATE):
    if not isinstance(value,(list,tuple)) or len(value)!=count:
        raise SceneValidationError(f"{name} must have {count} components")
    return tuple(_number(v,name,minimum,maximum) for v in value)


def _quaternion(value,name="orientation_xyzw"):
    q=np.asarray(_vector(value,4,name,-1.,1.),float)
    norm=float(np.linalg.norm(q))
    if abs(norm-1.)>1e-5:
        raise SceneValidationError(f"{name} must be a unit quaternion in xyzw order")
    return tuple((q/norm).tolist())


def rotation_xyzw(value):
    x,y,z,w=_quaternion(value)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def rigid_transform(value,name="T_target_source"):
    if not isinstance(value,(list,tuple,np.ndarray)):
        raise SceneValidationError(f"{name} must be a finite 4x4 rigid transform")
    raw=np.asarray(value)
    booleans=any(isinstance(item,(bool,np.bool_)) for item in np.asarray(value,dtype=object).flat)
    if raw.shape!=(4,4) or booleans or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise SceneValidationError(f"{name} must be a finite 4x4 rigid transform")
    matrix=raw.astype(float)
    r=matrix[:3,:3]
    if (not np.allclose(matrix[3],[0,0,0,1],atol=1e-9,rtol=0) or
            not np.allclose(r.T@r,np.eye(3),atol=1e-6,rtol=0) or
            abs(float(np.linalg.det(r))-1.)>1e-6 or np.max(np.abs(matrix[:3,3]))>MAX_COORDINATE):
        raise SceneValidationError(f"{name} must have proper rotation, unit scale and homogeneous last row")
    return matrix


def _rotation_quaternion(r):
    # Largest diagonal method is stable for rotations near180degrees.
    values=np.array([1+r[0,0]-r[1,1]-r[2,2],1-r[0,0]+r[1,1]-r[2,2],
                     1-r[0,0]-r[1,1]+r[2,2],1+np.trace(r)])
    index=int(np.argmax(values));q=np.zeros(4)
    q[index]=math.sqrt(max(0.,float(values[index])))/2
    denominator=4*q[index]
    if index==3:
        q[:3]=[r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1]]
        q[:3]/=denominator
    elif index==0:
        q[1:]=[(r[0,1]+r[1,0])/denominator,(r[0,2]+r[2,0])/denominator,(r[2,1]-r[1,2])/denominator]
    elif index==1:
        q[0]=(r[0,1]+r[1,0])/denominator
        q[2]=(r[1,2]+r[2,1])/denominator
        q[3]=(r[0,2]-r[2,0])/denominator
    else:
        q[0]=(r[0,2]+r[2,0])/denominator
        q[1]=(r[1,2]+r[2,1])/denominator
        q[3]=(r[1,0]-r[0,1])/denominator
    q/=np.linalg.norm(q)
    if q[3]<0:q=-q
    return q.tolist()


def _clean(value):
    if isinstance(value,dict):return {key:_clean(item) for key,item in value.items() if item is not None or key=="probability"}
    if isinstance(value,(list,tuple)):return [_clean(item) for item in value]
    return value


@dataclass(frozen=True)
class Provenance:
    producer:str
    model_id:Optional[str]=None
    model_sha256:Optional[str]=None
    dataset_id:Optional[str]=None
    annotation_origin:Optional[str]=None
    notes:Optional[str]=None

    @classmethod
    def from_dict(cls,value,source):
        _keys(value,{"producer"},{"model_id","model_sha256","dataset_id","annotation_origin","notes"},"provenance")
        parsed={key:_string(item,"provenance."+key,2048 if key=="notes" else 256) for key,item in value.items()}
        digest=parsed.get("model_sha256")
        if digest and (len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest)):
            raise SceneValidationError("model_sha256 must be64lowercase hexadecimal characters")
        origin=parsed.get("annotation_origin")
        if source=="ground_truth" and origin not in {"human","synthetic","dataset"}:
            raise SceneValidationError("Ground truth requires explicit human/synthetic/dataset annotation_origin")
        if source!="ground_truth" and origin is not None:
            raise SceneValidationError("Prediction/pseudo-label provenance cannot declare human ground-truth annotation_origin")
        return cls(**parsed)


@dataclass(frozen=True)
class Box3D:
    id:str
    class_name:str
    center:tuple
    size:tuple
    orientation_xyzw:tuple
    confidence:Optional[float]
    source:str
    provenance:Provenance


@dataclass(frozen=True)
class MapPolyline:
    id:str
    class_name:str
    points:tuple
    closed:bool
    confidence:Optional[float]
    source:str
    provenance:Provenance


@dataclass(frozen=True)
class OccupancyCell:
    index:tuple
    class_id:int
    probability:Optional[float]
    state:str


@dataclass(frozen=True)
class SparseOccupancy:
    origin:tuple
    voxel_size:tuple
    shape:tuple
    cells:tuple


@dataclass(frozen=True)
class SemanticClass:
    id:int
    name:str
    color_rgb:tuple


@dataclass(frozen=True)
class SceneSnapshot:
    scene_id:str
    timestamp_ns:int
    frame_id:str
    units:str
    source:str
    provenance:Provenance
    boxes:tuple=()
    vector_map:tuple=()
    occupancy:Optional[SparseOccupancy]=None
    classes:tuple=()
    timestamp_domain:str="unspecified"
    T_world_frame:Optional[tuple]=None
    schema_version:int=1
    type:str="SceneSnapshot"

    def to_dict(self):
        result=_clean(asdict(self))
        if len(json.dumps(result,allow_nan=False,separators=(",",":")).encode())>MAX_JSON_BYTES:
            raise SceneValidationError("Canonical scene exceeds16MiB")
        return result

    @classmethod
    def from_dict(cls,value):
        return parse_scene(value)


def _item_provenance(item,scene_source,scene_provenance,name):
    if item.get("source",scene_source)!=scene_source:
        raise SceneValidationError(f"{name}.source must equal scene.source; use separate snapshots for GT and prediction")
    return Provenance.from_dict(item["provenance"],scene_source) if "provenance" in item else scene_provenance


def _confidence(value,source):
    if value is None:return 1. if source=="ground_truth" else None
    return _number(value,"confidence",0.,1.)


def parse_scene(data):
    if isinstance(data,SceneSnapshot):data=data.to_dict()
    try:
        encoded=json.dumps(data,allow_nan=False,separators=(",",":"))
    except (ValueError,TypeError,OverflowError,RecursionError) as error:
        raise SceneValidationError("Scene must contain finite JSON values only") from error
    if len(encoded.encode())>MAX_JSON_BYTES:
        raise SceneValidationError("Scene exceeds16MiB JSON limit")
    _keys(data,{"schema_version","type","scene_id","timestamp_ns","frame_id","units","source","provenance"},
          {"boxes","vector_map","occupancy","classes","timestamp_domain","T_world_frame"},"SceneSnapshot")
    if type(data["schema_version"]) is not int or data["schema_version"]!=1 or data["type"]!="SceneSnapshot":
        raise SceneValidationError("Expected SceneSnapshot schema_version1")
    if data["units"]!="meters":raise SceneValidationError("Scene geometry requires meters; arbitrary/pixel units are rejected")
    if _string(data["frame_id"],"frame_id") not in FRAMES:raise SceneValidationError("Unknown scene frame_id")
    source=_string(data["source"],"source")
    if source not in SOURCES:raise SceneValidationError("Unknown scene source")
    provenance=Provenance.from_dict(data["provenance"],source)
    boxes=[];identifiers=set()
    raw_boxes=data.get("boxes",[])
    if not isinstance(raw_boxes,list) or len(raw_boxes)>MAX_BOXES:raise SceneValidationError("Too many boxes or invalid boxes list")
    for item in raw_boxes:
        _keys(item,{"id","class_name","center","size","orientation_xyzw"},{"confidence","source","provenance"},"box")
        ident=_string(item["id"],"box.id")
        if ident in identifiers:raise SceneValidationError("Duplicate box ID")
        identifiers.add(ident)
        boxes.append(Box3D(ident,_string(item["class_name"],"box.class_name"),
            _vector(item["center"],3,"box.center"),_vector(item["size"],3,"box.size",1e-6,100000.),
            _quaternion(item["orientation_xyzw"]),_confidence(item.get("confidence"),source),source,
            _item_provenance(item,source,provenance,"box")))
    polylines=[];vertices=0;identifiers=set()
    raw_lines=data.get("vector_map",[])
    if not isinstance(raw_lines,list) or len(raw_lines)>MAX_POLYLINES:raise SceneValidationError("Too many vector-map polylines")
    for item in raw_lines:
        _keys(item,{"id","class_name","points"},{"closed","confidence","source","provenance"},"polyline")
        ident=_string(item["id"],"polyline.id")
        if ident in identifiers:raise SceneValidationError("Duplicate polyline ID")
        identifiers.add(ident)
        points=item["points"]
        closed=item.get("closed",False)
        if type(closed) is not bool:raise SceneValidationError("polyline.closed must be bool")
        if not isinstance(points,list) or len(points)<(3 if closed else 2):raise SceneValidationError("Polyline needs at least2points, or3for a closed polygon")
        vertices+=len(points)
        if vertices>MAX_VERTICES:raise SceneValidationError("Vector-map vertex limit exceeded")
        polylines.append(MapPolyline(ident,_string(item["class_name"],"polyline.class_name"),
            tuple(_vector(point,3,"polyline.point") for point in points),closed,
            _confidence(item.get("confidence"),source),source,_item_provenance(item,source,provenance,"polyline")))
    classes=[];class_ids=set()
    raw_classes=data.get("classes",[])
    if not isinstance(raw_classes,list) or len(raw_classes)>MAX_CLASSES:raise SceneValidationError("Semantic class limit exceeded")
    for item in raw_classes:
        _keys(item,{"id","name","color_rgb"},set(),"semantic class")
        ident=_integer(item["id"],"class.id",0,65535)
        if ident in class_ids:raise SceneValidationError("Duplicate semantic class ID")
        class_ids.add(ident)
        color=item["color_rgb"]
        if not isinstance(color,list) or len(color)!=3:raise SceneValidationError("class.color_rgb needs3bytes")
        classes.append(SemanticClass(ident,_string(item["name"],"class.name"),tuple(_integer(v,"color",0,255) for v in color)))
    occupancy=None
    raw=data.get("occupancy")
    if raw is not None:
        _keys(raw,{"origin","voxel_size","shape","cells"},set(),"occupancy")
        shape=raw["shape"]
        if not isinstance(shape,list) or len(shape)!=3:raise SceneValidationError("Occupancy shape needs3axes")
        shape=tuple(_integer(v,"occupancy.shape",1,MAX_GRID_AXIS) for v in shape)
        cells=raw["cells"]
        if not isinstance(cells,list) or len(cells)>MAX_OCCUPANCY_CELLS:raise SceneValidationError("Occupancy cell limit exceeded")
        parsed=[];seen=set()
        for cell in cells:
            _keys(cell,{"index","class_id","probability","state"},set(),"occupancy cell")
            index=cell["index"]
            if not isinstance(index,list) or len(index)!=3:raise SceneValidationError("Cell index needs3axes")
            index=tuple(_integer(v,"cell.index",0,shape[axis]-1) for axis,v in enumerate(index))
            if index in seen:raise SceneValidationError("Duplicate occupancy cell index")
            seen.add(index)
            state=_string(cell["state"],"cell.state")
            if state not in {"occupied","free","unknown"}:raise SceneValidationError("Unknown occupancy state")
            ident=_integer(cell["class_id"],"cell.class_id",-1,65535)
            if (state=="unknown")!=(ident==-1):raise SceneValidationError("Unknown cells use class_id=-1; observed states require nonnegative class IDs")
            probability=None if cell["probability"] is None else _number(cell["probability"],"cell.probability",0.,1.)
            if state!="unknown" and probability is None:raise SceneValidationError("Observed occupancy requires a reported probability")
            if class_ids and ident>=0 and ident not in class_ids:raise SceneValidationError("Occupancy class is absent from the class legend")
            parsed.append(OccupancyCell(index,ident,probability,state))
        occupancy=SparseOccupancy(_vector(raw["origin"],3,"occupancy.origin"),
            _vector(raw["voxel_size"],3,"occupancy.voxel_size",1e-6,10000.),shape,tuple(parsed))
    world=None
    if "T_world_frame" in data:
        matrix=rigid_transform(data["T_world_frame"],"T_world_frame")
        if data["frame_id"]=="world" and not np.allclose(matrix,np.eye(4),atol=1e-9,rtol=0):
            raise SceneValidationError("A world-frame scene cannot declare nonidentity T_world_frame")
        world=tuple(tuple(row) for row in matrix.tolist())
    return SceneSnapshot(_string(data["scene_id"],"scene_id"),exact_ns(data["timestamp_ns"]),data["frame_id"],"meters",source,
        provenance,tuple(boxes),tuple(polylines),occupancy,tuple(classes),
        _string(data.get("timestamp_domain","unspecified"),"timestamp_domain"),world)


def validate_scene(data):
    return parse_scene(data).to_dict()


def _unique_pairs(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise SceneValidationError("Duplicate JSON object key: "+key)
        result[key]=value
    return result


def load_scene(path):
    path=Path(path)
    if path.stat().st_size>MAX_JSON_BYTES:raise SceneValidationError("Scene file exceeds16MiB")
    def invalid_constant(value):raise SceneValidationError("Nonfinite JSON constant: "+value)
    try:
        with path.open("rb") as stream:payload=stream.read(MAX_JSON_BYTES+1)
        if len(payload)>MAX_JSON_BYTES:raise SceneValidationError("Scene file exceeds16MiB")
        value=json.loads(payload.decode("utf-8"),object_pairs_hook=_unique_pairs,parse_constant=invalid_constant)
    except (json.JSONDecodeError,UnicodeError,RecursionError) as error:
        raise SceneValidationError("Invalid scene JSON") from error
    return validate_scene(value)


def _write_json(path,data,overwrite=False):
    payload=(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode()
    if len(payload)>MAX_JSON_BYTES:raise SceneValidationError("Export exceeds16MiB")
    path=Path(path)
    if path.exists() and not overwrite:raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+".",suffix=".tmp",delete=False) as stream:
            temporary=Path(stream.name);stream.write(payload)
        os.replace(temporary,path)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)
    return path


def save_scene(path,scene,*,overwrite=False):
    return _write_json(path,validate_scene(scene),overwrite)


def box_corners(box):
    if isinstance(box,Box3D):
        return BOX_SIGNS*np.asarray(box.size)/2@rotation_xyzw(box.orientation_xyzw).T+box.center
    return BOX_SIGNS*np.asarray(box["size"])/2@rotation_xyzw(box["orientation_xyzw"]).T+box["center"]


def render_primitives(scene,*,max_points=20000,max_lines=20000,include_free=False,include_unknown=False,
                      T_target_source=None,target_frame=None):
    scene=parse_scene(scene)
    _integer(max_points,"max_points",0,MAX_OCCUPANCY_CELLS)
    _integer(max_lines,"max_lines",0,MAX_VERTICES+MAX_POLYLINES)
    if type(include_free) is not bool or type(include_unknown) is not bool:raise SceneValidationError("Occupancy visibility options must be bool")
    if T_target_source is None:
        if target_frame not in (None,scene.frame_id):raise SceneValidationError("Changing frame requires an explicit rigid transform")
        matrix=np.eye(4);target_frame=scene.frame_id
    else:
        matrix=rigid_transform(T_target_source)
        if target_frame not in FRAMES:raise SceneValidationError("Explicit target_frame is required with a transform")
    def transform(points):return np.asarray(points)@matrix[:3,:3].T+matrix[:3,3]
    boxes=[]
    for index,box in enumerate(scene.boxes):
        rotation=matrix[:3,:3]@rotation_xyzw(box.orientation_xyzw)
        boxes.append({**_clean(asdict(box)),"center":transform(box.center).tolist(),
            "orientation_xyzw":_rotation_quaternion(rotation),"yaw_rad":math.atan2(rotation[1,0],rotation[0,0]),
            "corners":transform(box_corners(box)).tolist(),"color_rgb":list(DEFAULT_COLORS[index%len(DEFAULT_COLORS)])})
    lines=[];line_count=0
    for index,line in enumerate(scene.vector_map):
        points=transform(line.points)
        pairs=list(zip(points,points[1:]))
        if line.closed and not np.allclose(points[0],points[-1],atol=1e-9,rtol=0):pairs.append((points[-1],points[0]))
        for start,end in pairs:
            line_count+=1
            if len(lines)<max_lines:
                lines.append({"start":start.tolist(),"end":end.tolist(),"object_id":line.id,
                    "class_name":line.class_name,"color_rgb":list(DEFAULT_COLORS[index%len(DEFAULT_COLORS)]),
                    "confidence":line.confidence,"source":line.source})
    points=[];eligible=0;hidden=0
    colors={item.id:list(item.color_rgb) for item in scene.classes}
    if scene.occupancy:
        occupancy=scene.occupancy
        for cell in occupancy.cells:
            if (cell.state=="free" and not include_free) or (cell.state=="unknown" and not include_unknown):
                hidden+=1;continue
            eligible+=1
            if len(points)>=max_points:continue
            center=np.asarray(occupancy.origin)+(np.asarray(cell.index)+.5)*occupancy.voxel_size
            color=[115,120,130] if cell.state=="unknown" else colors.get(cell.class_id,list(DEFAULT_COLORS[cell.class_id%len(DEFAULT_COLORS)]))
            points.append({"position":transform(center).tolist(),"size":list(occupancy.voxel_size),
                "orientation_xyzw":_rotation_quaternion(matrix[:3,:3]),
                "class_id":cell.class_id,"probability":cell.probability,"state":cell.state,
                "color_rgb":color,"source":scene.source})
    return {"scene_id":scene.scene_id,"timestamp_ns":scene.timestamp_ns,"timestamp_domain":scene.timestamp_domain,
        "provenance":_clean(asdict(scene.provenance)),"frame_id":target_frame,"units":"meters",
        "source":scene.source,"boxes":boxes,"lines":lines,"points":points,
        "counts":{"boxes":len(boxes),"polylines":len(scene.vector_map),"line_segments":line_count,
            "rendered_lines":len(lines),"occupancy_cells":len(scene.occupancy.cells) if scene.occupancy else 0,
            "eligible_points":eligible,"hidden_by_state":hidden,"rendered_points":len(points)},
        "render_truncated":line_count>len(lines) or eligible>len(points)}


def _clip_line_2d(a,b,width,height):
    direction=b-a;t0,t1=0.,1.
    for p,q in ((-direction[0],a[0]),(direction[0],width-a[0]),(-direction[1],a[1]),(direction[1],height-a[1])):
        if abs(p)<1e-14:
            if q<0:return None
        elif p<0:t0=max(t0,q/p)
        else:t1=min(t1,q/p)
        if t0>t1:return None
    return [list(a+t0*direction),list(a+t1*direction)]


def project_teacher_boxes_to_camera(scene,K,T_camera_lidar=None,image_size=None,*,T_camera_source=None,
        calibrated=False,calibration_id="",camera_id="camera",distortion=None,near_m=.1,min_confidence=0.,
        min_image_fraction=0.,image_timestamp_ns=None,image_timestamp_domain=None,max_time_delta_ns=0):
    """Project imported metric teacher predictions into a rectified camera.

    T_camera_lidar maps lidar_flu into camera optical (+right,+down,+forward).
    For another scene frame supply T_camera_source instead. Visibility is only
    near-plane/image-FOV clipping; this function performs no occlusion test.
    """
    scene=parse_scene(scene)
    if scene.source!="prediction" or not scene.provenance.model_id:
        raise SceneValidationError("Teacher input must be prediction with explicit model_id provenance")
    if calibrated is not True:raise SceneValidationError("Teacher projection requires verified camera calibration")
    calibration_id=_string(calibration_id,"calibration_id")
    camera_id=_string(camera_id,"camera_id")
    if (T_camera_lidar is None)==(T_camera_source is None):raise SceneValidationError("Provide exactly one T_camera_lidar or T_camera_source")
    if T_camera_lidar is not None and scene.frame_id!="lidar_flu":raise SceneValidationError("T_camera_lidar requires lidar_flu input; use T_camera_source for other frames")
    matrix=rigid_transform(T_camera_lidar if T_camera_source is None else T_camera_source,"T_camera_source")
    raw=np.asarray(K)
    if (raw.shape!=(3,3) or any(isinstance(v,(bool,np.bool_)) for v in np.asarray(K,dtype=object).flat)
            or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all()):raise SceneValidationError("K must be a finite3x3 pinhole matrix")
    k=raw.astype(float)
    if k[0,0]<=0 or k[1,1]<=0 or not np.allclose(k[2],[0,0,1],atol=1e-9,rtol=0) or abs(k[1,0])>1e-9:
        raise SceneValidationError("K must be a calibrated pinhole intrinsic matrix")
    if distortion is not None:
        d=np.asarray(distortion)
        if d.ndim!=1 or d.dtype.kind not in "fiu" or not np.isfinite(d).all() or np.any(np.abs(d)>1e-10):
            raise SceneValidationError("Projection requires rectified/undistorted image pixels and matching K")
    if not isinstance(image_size,(list,tuple)) or len(image_size)!=2:raise SceneValidationError("image_size must be [width,height]")
    width,height=[_integer(v,"image_size",1,16384) for v in image_size]
    if width*height>64000000:raise SceneValidationError("Camera image exceeds64million pixels")
    near=_number(near_m,"near_m",1e-4,1000.)
    minimum=_number(min_confidence,"min_confidence",0.,1.)
    minimum_fraction=_number(min_image_fraction,"min_image_fraction",0.,1.)
    delta=None
    time_verified=False
    _integer(max_time_delta_ns,"max_time_delta_ns",0,1000000000)
    if image_timestamp_domain is not None:_string(image_timestamp_domain,"image_timestamp_domain")
    if image_timestamp_ns is not None:
        delta=exact_ns(image_timestamp_ns,"image_timestamp_ns")-scene.timestamp_ns
        if abs(delta)>max_time_delta_ns:raise SceneValidationError("Teacher and camera timestamps exceed the declared alignment tolerance")
        if image_timestamp_domain is not None:
            if _string(image_timestamp_domain,"image_timestamp_domain")!=scene.timestamp_domain:
                raise SceneValidationError("Teacher and camera use different timestamp domains")
            time_verified=scene.timestamp_domain!="unspecified"
    candidates=[];rejected=[]
    for box in scene.boxes:
        confidence=box.confidence
        if confidence is None:raise SceneValidationError("Every teacher box needs a reported confidence")
        if not box.provenance.model_id:raise SceneValidationError("Every teacher box needs model_id provenance")
        if confidence<minimum:
            rejected.append({"id":box.id,"reason":"below_teacher_confidence_threshold","teacher_confidence":confidence});continue
        camera=box_corners(box)@matrix[:3,:3].T+matrix[:3,3]
        segments=[];all_uv=[]
        for first,second in BOX_EDGES:
            a,b=camera[first].copy(),camera[second].copy()
            if a[2]<near and b[2]<near:continue
            if a[2]<near:a=a+(near-a[2])/(b[2]-a[2])*(b-a)
            if b[2]<near:b=b+(near-b[2])/(a[2]-b[2])*(a-b)
            projected=np.stack([a,b])@k.T
            uv=projected[:,:2]/projected[:,2:3]
            if not np.isfinite(uv).all():raise SceneValidationError("Teacher projection produced nonfinite pixels")
            all_uv.extend(uv.tolist())
            clipped=_clip_line_2d(uv[0],uv[1],width,height)
            if clipped is not None:segments.append(clipped)
        if not all_uv:
            rejected.append({"id":box.id,"reason":"behind_near_plane","teacher_confidence":confidence});continue
        uv=np.asarray(all_uv);low=uv.min(0);high=uv.max(0)
        unclipped=[*low.tolist(),*high.tolist()]
        low=np.maximum(low,[0,0]);high=np.minimum(high,[width,height])
        extent=high-low
        if np.any(extent<=0):
            rejected.append({"id":box.id,"reason":"outside_camera_image","teacher_confidence":confidence});continue
        area=float(np.prod(np.asarray(unclipped[2:])-unclipped[:2]))
        fraction=float(np.prod(extent)/area) if area>0 else 0.
        if fraction<minimum_fraction:
            rejected.append({"id":box.id,"reason":"insufficient_projected_bbox_in_image","teacher_confidence":confidence});continue
        rotation=matrix[:3,:3]@rotation_xyzw(box.orientation_xyzw)
        center=matrix[:3,:3]@box.center+matrix[:3,3]
        candidates.append({"teacher_box_id":box.id,"class_name":box.class_name,"confidence":confidence,
            "source":"pseudo_label_candidate","review_state":"unreviewed","human_ground_truth":False,
            "bbox_xyxy":[*low.tolist(),*high.tolist()],"bbox_unclipped_xyxy":unclipped,
            "bbox_in_image_fraction":min(1.,max(0.,fraction)),"near_plane_clipped":bool(np.any(camera[:,2]<near)),
            "projection_edges_xy":segments,"teacher_provenance":_clean(asdict(box.provenance)),
            "teacher_box":_clean(asdict(box)),
            "box_3d_camera":{"center":center.tolist(),"size":list(box.size),
                "orientation_xyzw":_rotation_quaternion(rotation),"corners":camera.tolist(),"frame_id":"camera_optical","units":"meters"}})
    return {"schema_version":1,"type":"PseudoLabelReview","scene_id":scene.scene_id,
        "timestamp_ns":scene.timestamp_ns,"timestamp_domain":scene.timestamp_domain,
        "camera_id":camera_id,"image_size":[width,height],"image_timestamp_ns":image_timestamp_ns,
        "image_timestamp_domain":image_timestamp_domain,
        "time_alignment_verified":time_verified,"time_delta_ns":delta,
        "source":"pseudo_label_candidate","review_state":"unreviewed","human_ground_truth":False,
        "teacher_provenance":_clean(asdict(scene.provenance)),
        "calibration":{"id":calibration_id,"calibrated":True,"model":"rectified_pinhole",
            "K":k.tolist(),"T_camera_source":matrix.tolist(),"source_frame":scene.frame_id,
            "target_frame":"camera_optical","near_m":near,"max_time_delta_ns":max_time_delta_ns},
        "visibility_scope":"Projected AABB fraction within image and near-plane clipping; no occlusion or truncation ground truth",
        "selection":{"min_confidence":minimum,"min_image_fraction":minimum_fraction},
        "candidates":candidates,"rejected":rejected}


def validate_review(review):
    try:
        payload=json.dumps(review,allow_nan=False,separators=(",",":"))
    except (TypeError,ValueError,OverflowError,RecursionError) as error:
        raise SceneValidationError("Review must contain finite JSON values") from error
    if len(payload.encode())>MAX_JSON_BYTES:raise SceneValidationError("Review exceeds16MiB")
    _keys(review,{"schema_version","type","scene_id","timestamp_ns","timestamp_domain","camera_id","image_size",
        "image_timestamp_ns","image_timestamp_domain","time_alignment_verified","time_delta_ns","source","review_state",
        "human_ground_truth","teacher_provenance","calibration","visibility_scope","selection","candidates","rejected"},set(),"PseudoLabelReview")
    if (type(review["schema_version"]) is not int or review["schema_version"]!=1 or review["type"]!="PseudoLabelReview" or
            review["source"]!="pseudo_label_candidate" or review["human_ground_truth"] is not False or
            review["review_state"]!="unreviewed"):
        raise SceneValidationError("Export expects unreviewed pseudo-label candidates, never human GT")
    exact_ns(review["timestamp_ns"])
    if review["time_delta_ns"] is not None:exact_ns(review["time_delta_ns"],"time_delta_ns")
    _string(review["visibility_scope"],"visibility_scope",1024)
    candidates=review["candidates"]
    if not isinstance(candidates,list) or len(candidates)>MAX_BOXES:raise SceneValidationError("Invalid review candidates")
    rejected=review["rejected"]
    if not isinstance(rejected,list) or len(rejected)+len(candidates)>MAX_BOXES:raise SceneValidationError("Review box limit exceeded")
    calibration=review["calibration"]
    _keys(calibration,{"id","calibrated","model","K","T_camera_source","source_frame","target_frame","near_m","max_time_delta_ns"},set(),"review calibration")
    if calibration["calibrated"] is not True or calibration["model"]!="rectified_pinhole" or calibration["target_frame"]!="camera_optical":
        raise SceneValidationError("Review camera calibration must be verified rectified pinhole")
    selection=review["selection"]
    _keys(selection,{"min_confidence","min_image_fraction"},set(),"review selection")
    teacher_boxes=[];ids=set()
    for candidate in candidates:
        _keys(candidate,{"teacher_box_id","class_name","confidence","source","review_state","human_ground_truth","bbox_xyxy",
            "bbox_unclipped_xyxy","bbox_in_image_fraction","near_plane_clipped","projection_edges_xy","teacher_provenance","teacher_box","box_3d_camera"},set(),"candidate")
        if candidate["source"]!="pseudo_label_candidate" or candidate["human_ground_truth"] is not False or candidate["review_state"]!="unreviewed":
            raise SceneValidationError("A teacher candidate cannot be exported as human ground truth")
        _number(candidate["confidence"],"confidence",0.,1.)
        _number(candidate["bbox_in_image_fraction"],"bbox_in_image_fraction",0.,1.)
        if type(candidate["near_plane_clipped"]) is not bool:raise SceneValidationError("near_plane_clipped must be bool")
        _vector(candidate["bbox_xyxy"],4,"bbox_xyxy")
        _vector(candidate["bbox_unclipped_xyxy"],4,"bbox_unclipped_xyxy")
        ident=_string(candidate["teacher_box_id"],"teacher_box_id")
        if ident in ids:raise SceneValidationError("Duplicate teacher box ID in review")
        ids.add(ident)
        teacher_boxes.append(candidate["teacher_box"])
    teacher_scene={"schema_version":1,"type":"SceneSnapshot","scene_id":review["scene_id"],"timestamp_ns":review["timestamp_ns"],
        "timestamp_domain":review["timestamp_domain"],"frame_id":calibration["source_frame"],"units":"meters","source":"prediction",
        "provenance":review["teacher_provenance"],"boxes":teacher_boxes}
    expected=project_teacher_boxes_to_camera(teacher_scene,calibration["K"],image_size=review["image_size"],
        T_camera_source=calibration["T_camera_source"],calibrated=True,calibration_id=calibration["id"],camera_id=review["camera_id"],
        near_m=calibration["near_m"],min_confidence=selection["min_confidence"],min_image_fraction=selection["min_image_fraction"],
        image_timestamp_ns=review["image_timestamp_ns"],image_timestamp_domain=review["image_timestamp_domain"],max_time_delta_ns=calibration["max_time_delta_ns"])
    if len(expected["candidates"])!=len(candidates):raise SceneValidationError("Review candidates no longer satisfy their recorded projection selection")
    if type(review["time_alignment_verified"]) is not bool or review["time_alignment_verified"]!=expected["time_alignment_verified"] or review["time_delta_ns"]!=expected["time_delta_ns"]:
        raise SceneValidationError("Review time-alignment metadata disagrees with original timestamps")
    for actual,wanted in zip(candidates,expected["candidates"]):
        for field in ("teacher_box_id","class_name","confidence","teacher_provenance","teacher_box","near_plane_clipped"):
            if actual[field]!=wanted[field]:raise SceneValidationError("Review must preserve teacher confidence/provenance/geometry: "+field)
        for field in ("bbox_xyxy","bbox_unclipped_xyxy","bbox_in_image_fraction","projection_edges_xy"):
            try:
                equal=np.allclose(actual[field],wanted[field],atol=1e-7,rtol=0)
            except (ValueError,TypeError):equal=False
            if not equal:raise SceneValidationError("Review projection differs from teacher geometry: "+field)
        box=actual["box_3d_camera"]
        _keys(box,{"center","size","orientation_xyzw","corners","frame_id","units"},set(),"camera box")
        if box["frame_id"]!="camera_optical" or box["units"]!="meters":raise SceneValidationError("Review camera box must retain optical metric frame")
        _vector(box["center"],3,"camera box center")
        _vector(box["size"],3,"camera box size",1e-6,100000.)
        if not isinstance(box["corners"],list) or len(box["corners"])!=8:raise SceneValidationError("Camera box must have8corners")
        for corner in box["corners"]:_vector(corner,3,"camera box corner")
        edges=actual["projection_edges_xy"]
        if not isinstance(edges,list) or len(edges)>12:raise SceneValidationError("Projected box has at most12edges")
        for edge in edges:
            if not isinstance(edge,list) or len(edge)!=2:raise SceneValidationError("Projected edge needs2endpoints")
            for point in edge:_vector(point,2,"projected edge point")
        for field in ("center","size","corners"):
            try:equal=np.allclose(box[field],wanted["box_3d_camera"][field],atol=1e-7,rtol=0)
            except (ValueError,TypeError):equal=False
            if not equal:raise SceneValidationError("Review3D camera geometry differs from calibrated teacher projection")
        if not np.allclose(rotation_xyzw(box["orientation_xyzw"]),rotation_xyzw(wanted["box_3d_camera"]["orientation_xyzw"]),atol=1e-7,rtol=0):
            raise SceneValidationError("Review3D camera orientation differs from teacher projection")
    for item in rejected:
        _keys(item,{"id","reason","teacher_confidence"},set(),"rejected teacher box")
        ident=_string(item["id"],"rejected.id")
        if ident in ids:raise SceneValidationError("Duplicate accepted/rejected teacher ID")
        ids.add(ident)
        _string(item["reason"],"rejection reason")
        _number(item["teacher_confidence"],"teacher_confidence",0.,1.)
    return json.loads(payload)


def save_review(path,review,*,overwrite=False):
    return _write_json(path,validate_review(review),overwrite)


def synthetic_scene(timestamp_ns=0):
    """Known geometry fixture, explicitly synthetic GT; no model inference."""
    return validate_scene({"schema_version":1,"type":"SceneSnapshot","scene_id":"synthetic-scene",
        "timestamp_ns":exact_ns(timestamp_ns),"timestamp_domain":"synthetic_clock","frame_id":"ego_flu","units":"meters",
        "source":"ground_truth","provenance":{"producer":"vision_studio.synthetic_scene","annotation_origin":"synthetic",
            "notes":"Known synthetic geometry fixture; no learned model inference"},
        "boxes":[{"id":"fixture-car","class_name":"car","center":[12.,0.,.9],"size":[4.,1.8,1.6],"orientation_xyzw":[0.,0.,0.,1.]}],
        "vector_map":[{"id":"left-boundary","class_name":"road_boundary","points":[[0.,3.,0.],[15.,3.,0.],[30.,4.,0.]]},
                      {"id":"right-boundary","class_name":"road_boundary","points":[[0.,-3.,0.],[15.,-3.,0.],[30.,-2.,0.]]}],
        "classes":[{"id":0,"name":"free","color_rgb":[80,145,85]},{"id":1,"name":"vehicle","color_rgb":[70,190,240]}],
        "occupancy":{"origin":[0.,-5.,0.],"voxel_size":[1.,1.,1.],"shape":[30,10,4],
            "cells":[{"index":[12,5,0],"class_id":1,"probability":1.,"state":"occupied"},
                     {"index":[3,5,0],"class_id":0,"probability":0.,"state":"free"},
                     {"index":[29,9,3],"class_id":-1,"probability":None,"state":"unknown"}]}})
