import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"python"))
from studio_worker import exact

class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.process=subprocess.Popen([sys.executable,str(ROOT/"python"/"studio_worker.py")],
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    def tearDown(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
        self.process.stderr.close()
    def request(self,obj=None,payload=None):
        if payload is None:
            payload=json.dumps(obj).encode()
        self.process.stdin.write(struct.pack("<I",len(payload))+payload)
        self.process.stdin.flush()
        size,=struct.unpack("<I",exact(self.process.stdout,4))
        reply=json.loads(exact(self.process.stdout,size))
        pixels=exact(self.process.stdout,reply.get("image_bytes",0))
        return reply,pixels
    def test_frame_payload_ordered_vo_and_error_recovery(self):
        reply,_=self.request({"op":"demo"})
        self.assertTrue(reply["ok"])
        reply,pixels=self.request({"op":"frame","index":0})
        self.assertEqual(len(pixels),reply["width"]*reply["height"]*4)
        rgba=np.frombuffer(pixels,np.uint8).reshape(reply["height"],reply["width"],4)
        self.assertTrue(np.all(rgba[:,:,3]==255))
        self.assertEqual(len(reply["boxes"]),3)
        self.assertTrue(all(b["source"]=="ground_truth" for b in reply["boxes"]))
        reply,pixels=self.request({"op":"frame","index":1,"image":False})
        self.assertEqual(pixels,b"")
        self.assertEqual(reply["image_bytes"],0)
        reply,_=self.request(payload=b"bad json")
        self.assertFalse(reply["ok"])
        reply,_=self.request({"op":"vo_start","algorithm":"klt_vo"})
        self.assertTrue(reply["ok"])
        reply,_=self.request({"op":"vo_step","index":1,"image":False})
        self.assertFalse(reply["ok"])
        reply,_=self.request({"op":"vo_step","index":0,"image":False})
        self.assertTrue(reply["ok"])
        self.assertEqual(reply["pose"]["status"],"initialized")

class CliTests(unittest.TestCase):
    def test_headless_export_and_preview(self):
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/"run"
            preview=Path(temporary)/"preview.png"
            result=subprocess.run([sys.executable,str(ROOT/"python"/"run_vo.py"),"--input","demo",
                                   "--algorithm","orb_vo","--max-frames","8","--output",str(output),
                                   "--evaluate-demo","--preview",str(preview)],
                                  capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr)
            report=json.loads(result.stdout)
            self.assertEqual(report["units"],"arbitrary")
            self.assertFalse(report["loop_closure"])
            self.assertTrue(report["synthetic"])
            self.assertTrue((output/"trajectory.tum").is_file())
            self.assertTrue((output/"run.json").is_file())
            self.assertTrue((output/"demo_alignment.json").is_file())
            self.assertTrue(preview.is_file())
    def test_invalid_algorithm_does_not_claim_engine_is_available(self):
        result=subprocess.run([sys.executable,str(ROOT/"python"/"run_vo.py"),"--algorithm","orb_slam3",
                               "--output","unused"],capture_output=True,text=True,timeout=10)
        self.assertNotEqual(result.returncode,0)
        self.assertIn("invalid choice",result.stderr)

if __name__=="__main__":
    unittest.main()
