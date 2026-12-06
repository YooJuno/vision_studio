from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_segmentation import PALETTE,colorize


class PaletteTests(unittest.TestCase):
    def test_fast_palette_preserves_every_byte_label_and_strided_masks(self):
        image=np.random.default_rng(2).integers(0,256,(16,16,3),dtype=np.uint8)
        mask=np.arange(256,dtype=np.uint8).reshape(16,16)
        for labels in (mask,mask[:,::-1],mask.astype(np.uint16)+512):
            reference=cv2.addWeighted(image,.25,PALETTE[labels.astype(np.int64)%len(PALETTE)],.75,0)
            output,information=colorize(image,labels,{"classes":[{"id":255,"name":"ignore"}]})
            np.testing.assert_array_equal(output,reference)
            self.assertTrue(information["available"])
            self.assertEqual(information["classes"][0]["color_rgb"],PALETTE[255%len(PALETTE)][::-1].tolist())


if __name__=="__main__":
    unittest.main()
