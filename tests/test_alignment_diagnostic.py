import unittest
import cv2
import numpy as np
from alignment_audit import diagnose


class AlignmentTests(unittest.TestCase):
    def test_known_translation(self):
        rng=np.random.default_rng(2026)
        image=rng.integers(0,256,(512,512,3),dtype=np.uint8)
        shifted=cv2.warpAffine(image,np.float32([[1,0,5],[0,1,4]]),(512,512))
        result,_=diagnose(image,shifted)
        self.assertEqual(result['status'],'distributed_correspondences')
        self.assertAlmostEqual(result['median_displacement_px'],np.sqrt(41),delta=.5)

    def test_blank_images_do_not_pass(self):
        image=np.zeros((128,128,3),np.uint8)
        result,_=diagnose(image,image)
        self.assertEqual(result['status'],'inconclusive')
