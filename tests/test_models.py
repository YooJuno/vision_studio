import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"python"))
import studio_models as models


class ModelContractTests(unittest.TestCase):
    def test_registry_is_pinned_and_import_does_not_load_optional_torch(self):
        self.assertEqual(set(models.MODEL_REGISTRY),{"segformer_b0_cityscapes","yolox_s","nanodet","twinlitenet"})
        for spec in models.MODEL_REGISTRY.values():
            self.assertIn(spec["task"],["segmentation","detection_2d"])
            self.assertTrue(spec["license"])
            for artifact in spec["artifacts"]:
                self.assertTrue(artifact["url"].startswith("https://"))
                self.assertEqual(len(artifact["sha256"]),64)
                self.assertGreater(artifact["bytes"],0)
        command="import sys;sys.path.insert(0,"+repr(str(ROOT/"python"))+");import studio_models;assert 'torch' not in sys.modules;assert 'transformers' not in sys.modules"
        result=subprocess.run([sys.executable,"-c",command],capture_output=True,text=True,timeout=15)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_uninstalled_model_never_downloads_during_prediction_construction(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(models,"CACHE_ROOT",Path(temporary)), \
                mock.patch.object(models.urllib.request,"urlopen",side_effect=AssertionError("unexpected network")):
            for name in models.MODEL_REGISTRY:
                self.assertFalse(models.model_status(name)["installed"])
                with self.assertRaisesRegex(ValueError,"weights are missing"):
                    models.get_model(name)

    def test_corrupt_download_is_rejected_atomically_and_no_temporary_file_remains(self):
        spec={**models.MODEL_REGISTRY["nanodet"],"artifacts":[{"filename":"model.onnx","bytes":3,
              "sha256":hashlib.sha256(b"abc").hexdigest(),"url":"https://example.invalid/model.onnx"}]}
        class Response(io.BytesIO):
            def geturl(self): return "https://example.invalid/model.onnx"
        with tempfile.TemporaryDirectory() as temporary,mock.patch.object(models,"CACHE_ROOT",Path(temporary)), \
                mock.patch.dict(models.MODEL_REGISTRY,{"test_model":spec}), \
                mock.patch.object(models.urllib.request,"urlopen",return_value=Response(b"xyz")):
            folder=models.model_directory("test_model");folder.mkdir()
            target=folder/"model.onnx";target.write_bytes(b"old")
            with self.assertRaisesRegex(ValueError,"size/SHA256"):
                models.install_model("test_model")
            self.assertEqual(target.read_bytes(),b"old")
            self.assertEqual([path.name for path in folder.iterdir()],["model.onnx"])

    def test_letterbox_and_inverse_coordinates_preserve_original_pixels(self):
        image=np.full((100,200,3),[11,22,33],np.uint8)
        padded,transform=models._letterbox(image,416,center=True,padding=0)
        self.assertEqual(padded.shape,(416,416,3))
        np.testing.assert_array_equal(padded[0,0],[0,0,0])
        np.testing.assert_array_equal(padded[104,0],[11,22,33])
        restored=models._restore_boxes([[41.6,124.8,374.4,291.2]],transform,(200,100))
        np.testing.assert_allclose(restored,[[20,10,180,90]],atol=1e-12)

    def test_yolox_anchor_decoding_uses_objectness_times_class_probability(self):
        detector=object.__new__(models.YoloXDetector)
        detector.grid=np.array([[3,2]],np.float32);detector.strides=np.array([[8]],np.float32)
        output=np.zeros((1,1,85),np.float32)
        output[0,0,:5]=[.5,.5,np.log(2),np.log(4),.5]
        output[0,0,5+2]=.8
        boxes,scores,classes=detector._decode(output)
        np.testing.assert_allclose(boxes,[[20,4,36,36]],atol=1e-6)
        self.assertAlmostEqual(float(scores[0]),.4,places=6)
        self.assertEqual(classes.tolist(),[2])

    def test_nanodet_distribution_decoding_recovers_distance_boxes(self):
        detector=object.__new__(models.NanoDetDetector)
        detector.anchors=[np.array([[19.5,19.5]],np.float32) for _ in range(3)]
        heads=[]
        for level in range(3):
            probability=np.zeros((1,1,80),np.float32)
            if level==0: probability[0,0,2]=.9
            distance=np.full((1,1,4,8),-100,np.float32);distance[:,:,:,2]=100
            heads.extend([probability,distance.reshape(1,1,32)])
        boxes,scores,classes=detector._decode(heads)
        np.testing.assert_allclose(boxes[0],[3.5,3.5,35.5,35.5],atol=1e-6)
        self.assertEqual(classes[0],2)
        self.assertAlmostEqual(float(scores[0]),.9,places=6)

    def test_classwise_nms_filters_duplicates_invalid_boxes_and_keeps_other_classes(self):
        result=models._detections([[0,0,10,10],[0,0,10,10],[0,0,10,10],[2,2,1,1],[np.nan,0,10,10]],
                                  [.9,.8,.7,.95,.99],[2,2,0,2,2],(20,20),.35,.5)
        self.assertEqual([row["class_name"] for row in result],["car","person"])
        for row in result:
            self.assertEqual(row["source"],"prediction")
            self.assertEqual(row["image_size"],[20,20])
            self.assertNotIn("center",row)
            self.assertNotIn("distance",row)


class InstalledModelSmokeTests(unittest.TestCase):
    def test_actual_optional_weights_produce_valid_camera_pixel_outputs(self):
        import cv2
        available=[name for name in models.MODEL_REGISTRY if models.model_status(name)["available"]]
        if not available:
            self.skipTest("Ignored optional model weights are not installed")
        samples=sorted((ROOT/".cache"/"examples"/"camvid_samples"/"images").glob("*.png"))
        image=cv2.imread(str(samples[-1])) if samples else np.zeros((64,96,3),np.uint8)
        for name in available:
            with self.subTest(model=name):
                output,info=models.get_model(name).predict(image)
                self.assertEqual(info["model"],name)
                self.assertEqual(info["kind"],"prediction")
                self.assertTrue(info["available"])
                self.assertGreater(info["processing_ms"],0)
                if models.MODEL_REGISTRY[name]["task"]=="segmentation":
                    self.assertEqual(output.shape,image.shape[:2])
                    self.assertEqual(output.dtype,np.uint8)
                    self.assertLess(int(output.max()),len(info["classes"]))
                    self.assertEqual(info["classes"][0]["name"],"road" if name=="segformer_b0_cityscapes" else "background")
                else:
                    self.assertIsInstance(output,list)
                    for detection in output:
                        x1,y1,x2,y2=detection["bbox_xyxy"]
                        self.assertTrue(0<=x1<x2<=image.shape[1])
                        self.assertTrue(0<=y1<y2<=image.shape[0])
                        self.assertGreaterEqual(detection["confidence"],info["confidence_threshold"])
                        self.assertEqual(detection["source"],"prediction")
                json.dumps(info,allow_nan=False)


if __name__=="__main__":
    unittest.main()
