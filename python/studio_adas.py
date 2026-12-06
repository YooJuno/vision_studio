"""Small deterministic ADAS rule examples, not production safety functions.

Inputs must be metric tracked objects in a calibrated camera frame, known ego
speed, and T_vehicle_camera_flu. Monocular VO output is never a substitute.
"""
from __future__ import annotations
import math
import numpy as np


class AdasRules:
    def __init__(self):
        self.reset()

    def reset(self, reason="new_sequence"):
        self.previous = {}
        self.last_timestamp_ns = None
        self.lead_id = None
        self.lead_baseline = None
        self.lead_armed_since = None
        self.lead_pending_since = None
        self.lead_active = False
        self.rear_id = None
        self.rear_pending_since = None
        self.rear_active = False
        self.reset_reason = reason

    def suppressed(self, reason):
        self.reset(reason)
        return [], {"lead_departure":{"state":"suppressed","reason":reason},
                    "rear_collision_risk":{"state":"suppressed","reason":reason},
                    "reset_reason":reason}

    @staticmethod
    def transform_matrix(transform):
        if not isinstance(transform,dict):
            raise ValueError("missing_extrinsics")
        p=np.asarray(transform.get("translation",[]),float)
        q=np.asarray(transform.get("orientation_xyzw",[]),float)
        if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(p).all() or not np.isfinite(q).all():
            raise ValueError("invalid_extrinsics")
        if abs(np.linalg.norm(q)-1.)>1e-4:
            raise ValueError("invalid_extrinsics")
        x,y,z,w=q
        r=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                    [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                    [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        return r,p

    def update(self,timestamp_ns,objects,ego_speed_mps,transform,units="meters",source="prediction"):
        if units!="meters":
            return self.suppressed("metric_units_required")
        if not isinstance(timestamp_ns,(int,np.integer)) or isinstance(timestamp_ns,bool):
            return self.suppressed("invalid_timestamp")
        if self.last_timestamp_ns is not None and timestamp_ns<=self.last_timestamp_ns:
            return self.suppressed("non_monotonic_timestamp")
        try:
            ego_speed_mps=float(ego_speed_mps)
        except (TypeError,ValueError):
            return self.suppressed("known_ego_speed_required")
        if not math.isfinite(ego_speed_mps):
            return self.suppressed("known_ego_speed_required")
        try:
            rotation,translation=self.transform_matrix(transform)
        except (ValueError,TypeError) as error:
            return self.suppressed(str(error))
        if not isinstance(objects,list):
            return self.suppressed("tracked_objects_required")
        t=timestamp_ns/1e9
        vehicles=[]
        for obj in objects:
            if not isinstance(obj,dict):
                continue
            ident=obj.get("track_id")
            if not ident or str(obj.get("class_name","")).lower() not in {"car","truck","bus","van","vehicle"}:
                continue
            try:
                center,size=np.asarray(obj.get("center",[]),float),np.asarray(obj.get("size",[]),float)
            except (ValueError,TypeError):
                continue
            if center.shape!=(3,) or size.shape!=(3,) or not np.isfinite(center).all() or not np.isfinite(size).all() or min(size)<=0:
                continue
            position=rotation@center+translation
            if abs(position[1])>1.4+size[1]/2:
                continue
            vehicles.append({"id":str(ident),"position":position,"size":size,"source":source})
        state={"reset_reason":self.reset_reason,
               "lead_departure":{"state":"ready","reason":"no_lead_vehicle"},
               "rear_collision_risk":{"state":"ready","reason":"no_rear_vehicle"}}
        events=[]
        front=sorted([v for v in vehicles if v["position"][0]>0],key=lambda v:v["position"][0])
        rear=sorted([v for v in vehicles if v["position"][0]<0],key=lambda v:-v["position"][0])

        def speed(v):
            previous=self.previous.get(v["id"])
            if previous is None:
                return None
            dt=t-previous[0]
            return None if not 0<dt<=1. else float((v["position"][0]-previous[1])/dt)

        if not front or abs(float(ego_speed_mps))>.3:
            self.lead_id=None
            self.lead_baseline=None
            self.lead_armed_since=None
            self.lead_pending_since=None
            self.lead_active=False
            if abs(float(ego_speed_mps))>.3:
                state["lead_departure"]={"state":"suppressed","reason":"ego_is_moving"}
        else:
            lead=front[0]
            gap=float(lead["position"][0]-lead["size"][0]/2-2.2)
            if lead["id"]!=self.lead_id:
                self.lead_id=lead["id"]
                self.lead_baseline=gap
                self.lead_armed_since=t
                self.lead_pending_since=None
                self.lead_active=False
            velocity=speed(lead)
            state["lead_departure"]={"state":"ready","reason":"observing_same_lead",
                                     "object_id":lead["id"],"distance_m":gap}
            armed=t-self.lead_armed_since>=.5
            moving=velocity is not None and velocity>.4 and gap-self.lead_baseline>.7
            if armed and moving:
                if self.lead_pending_since is None:
                    self.lead_pending_since=t
                entered=not self.lead_active
                if t-self.lead_pending_since>=.4:
                    self.lead_active=True
                    state["lead_departure"]["state"]="active"
                    state["lead_departure"]["reason"]="same_lead_moved_away_while_ego_stopped"
                    events.append({"type":"lead_departure","level":"info","object_id":lead["id"],
                                   "timestamp_ns":timestamp_ns,"source":source,"distance_m":gap,
                                   "reason":"same lead moved away while ego remained stopped",
                                   "transition":"entered" if entered else "active"})
                else:
                    state["lead_departure"].update(state="pending",reason="departure_persistence")
            elif self.lead_active and velocity is not None and velocity>=-.1:
                state["lead_departure"].update(state="active",reason="lead_departure_latched")
                events.append({"type":"lead_departure","level":"info","object_id":lead["id"],
                               "timestamp_ns":timestamp_ns,"source":source,"distance_m":gap,
                               "reason":"lead departure remains latched until ego moves or lead changes",
                               "transition":"active"})
            else:
                self.lead_pending_since=None
                if velocity is not None and velocity<-.1:
                    self.lead_active=False
                if not self.lead_active and velocity is not None and abs(velocity)<.15:
                    self.lead_baseline=min(self.lead_baseline,gap)

        if not rear:
            self.rear_id=None
            self.rear_pending_since=None
            self.rear_active=False
        else:
            obj=rear[0]
            gap=float(-obj["position"][0]-obj["size"][0]/2-2.2)
            closing=speed(obj)
            if obj["id"]!=self.rear_id:
                self.rear_id=obj["id"]
                self.rear_pending_since=None
                self.rear_active=False
            state["rear_collision_risk"]={"state":"ready","reason":"observing_rear_vehicle",
                                          "object_id":obj["id"],"distance_m":gap}
            ttc=gap/closing if gap>0 and closing is not None and closing>.3 else None
            risk=ttc is not None and math.isfinite(ttc) and ttc<3.
            if risk:
                if self.rear_pending_since is None:
                    self.rear_pending_since=t
                entered=not self.rear_active
                if t-self.rear_pending_since>=.3:
                    self.rear_active=True
                    state["rear_collision_risk"].update(state="active",reason="positive_closing_speed_and_low_ttc",ttc_s=ttc)
                    events.append({"type":"rear_collision_risk","level":"warning","object_id":obj["id"],
                                   "timestamp_ns":timestamp_ns,"source":source,"distance_m":gap,
                                   "closing_speed_mps":closing,"ttc_s":ttc,"transition":"entered" if entered else "active",
                                   "reason":"rear vehicle is closing with low longitudinal TTC; impact is not confirmed"})
                else:
                    state["rear_collision_risk"].update(state="pending",reason="risk_persistence",ttc_s=ttc)
            elif self.rear_active and ttc is not None and ttc<4.:
                state["rear_collision_risk"].update(state="active",reason="ttc_hysteresis",ttc_s=ttc)
                events.append({"type":"rear_collision_risk","level":"warning","object_id":obj["id"],
                               "timestamp_ns":timestamp_ns,"source":source,"distance_m":gap,
                               "closing_speed_mps":closing,"ttc_s":ttc,"transition":"active",
                               "reason":"rear TTC warning hysteresis; impact is not confirmed"})
            else:
                self.rear_pending_since=None
                self.rear_active=False
                if gap<=0:
                    state["rear_collision_risk"].update(state="suppressed",reason="nonpositive_gap_not_impact_evidence")
                elif closing is None:
                    state["rear_collision_risk"]["reason"]="velocity_warmup"
                elif closing<=.3:
                    state["rear_collision_risk"]["reason"]="not_closing"
        self.previous={v["id"]:(t,float(v["position"][0])) for v in vehicles}
        self.last_timestamp_ns=timestamp_ns
        self.reset_reason=""
        return events,state
