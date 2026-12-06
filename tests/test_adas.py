from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_adas import AdasRules
from studio_core import DemoSource
from studio_worker import Engine

TF={"translation":[0.,0.,0.],"orientation_xyzw":[0.,0.,0.,1.]}

def vehicle(x,ident="lead",y=0):
    return {"class_name":"car","track_id":ident,"center":[x,y,-.8],"size":[4.,1.8,1.6],"source":"ground_truth"}

class RuleTests(unittest.TestCase):
    def test_lead_departure_requires_same_id_stop_and_persistence(self):
        rules=AdasRules()
        first=None
        for index in range(25):
            x=20+max(0,index-10)*.2
            events,state=rules.update(index*100_000_000,[vehicle(x)],0,TF,source="synthetic_ground_truth")
            if events and first is None:
                first=index
            if index<18:
                self.assertFalse(events)
        self.assertIsNotNone(first)
        self.assertGreaterEqual(first,18)
        self.assertEqual(events[0]["type"],"lead_departure")
        self.assertEqual(events[0]["source"],"synthetic_ground_truth")
        events,state=rules.update(2_500_000_000,[vehicle(23)],1.,TF)
        self.assertFalse(events)
        self.assertEqual(state["lead_departure"]["reason"],"ego_is_moving")

    def test_id_switch_and_short_spike_do_not_trigger(self):
        rules=AdasRules()
        for index in range(20):
            ident=str(index//2)
            events,_=rules.update(index*100_000_000,[vehicle(20+index,ident)],0,TF)
            self.assertFalse(events)
        rules.reset()
        for index in range(20):
            x=21 if index==12 else 20
            events,_=rules.update(index*100_000_000,[vehicle(x)],0,TF)
            self.assertFalse(events)

    def test_rear_ttc_warns_only_for_positive_closing(self):
        rules=AdasRules()
        warnings=[]
        for index in range(14):
            events,state=rules.update(index*100_000_000,[vehicle(-16+index*.4,"rear")],0,TF)
            warnings.extend(events)
        self.assertTrue(warnings)
        self.assertTrue(all(e["type"]=="rear_collision_risk" and e["ttc_s"]>0 and e["closing_speed_mps"]>0 for e in warnings))
        self.assertIn("impact is not confirmed",warnings[-1]["reason"])
        rules.reset()
        for index in range(14):
            events,_=rules.update(index*100_000_000,[vehicle(-8-index*.4,"rear")],0,TF)
            self.assertFalse(events)

    def test_stationary_rear_and_adjacent_lane_do_not_warn(self):
        for mode in ["stationary","adjacent"]:
            rules=AdasRules()
            for index in range(14):
                obj=vehicle(-8 if mode=="stationary" else -16+index*.4,"rear",0 if mode=="stationary" else 6)
                events,_=rules.update(index*100_000_000,[obj],0,TF)
                self.assertFalse(events)

    def test_missing_inputs_and_arbitrary_scale_are_suppressed(self):
        for speed,tf,units in [(None,TF,"meters"),(0,None,"meters"),(0,TF,"arbitrary"),
                               ("unknown",TF,"meters"),(np.nan,TF,"meters"),
                               (0,{"translation":[0,0,0],"orientation_xyzw":[0,0,0,0]},"meters")]:
            rules=AdasRules()
            events,state=rules.update(0,[vehicle(20)],speed,tf,units=units)
            self.assertFalse(events)
            self.assertEqual(state["lead_departure"]["state"],"suppressed")
            self.assertEqual(state["rear_collision_risk"]["state"],"suppressed")

    def test_non_monotonic_clock_clears_history(self):
        rules=AdasRules()
        rules.update(1_000_000_000,[vehicle(20)],0,TF)
        events,state=rules.update(1_000_000_000,[vehicle(30)],0,TF)
        self.assertFalse(events)
        self.assertEqual(state["reset_reason"],"non_monotonic_timestamp")
        self.assertFalse(rules.previous)

    def test_synthetic_scenarios_and_seek_reset(self):
        for scenario,expected in [("lead_departure","lead_departure"),("rear_approach","rear_collision_risk")]:
            source=DemoSource(scenario)
            rules=AdasRules()
            seen=[]
            for index in range(source.count):
                _,boxes=source.frame(index)
                events,_=rules.update(round(source.time(index)*1e9),boxes,source.ego_speed_mps,
                                      source.T_vehicle_camera_flu,source="synthetic_ground_truth")
                seen.extend(events)
            self.assertTrue(any(e["type"]==expected for e in seen))
        engine=Engine()
        result,_=engine.handle({"op":"demo","scenario":"rear_approach"})
        self.assertEqual(result["source"]["camera_view"],"front")
        self.assertIn("no rear detector",result["source"]["scenario_note"])
        for index in range(72):
            result,_=engine.handle({"op":"frame","index":index,"image":False})
        self.assertTrue(result["events"])
        result,_=engine.handle({"op":"frame","index":80,"image":False})
        self.assertFalse(result["events"])
        self.assertEqual(result["event_state"]["reset_reason"],"preview_seek")

if __name__=="__main__":
    unittest.main()
