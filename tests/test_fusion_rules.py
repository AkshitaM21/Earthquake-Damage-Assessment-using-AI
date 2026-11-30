import unittest
import numpy as np
from evaluate_fusion import fuse, matches

class FusionContracts(unittest.TestCase):
    def test_duplicate_detection_matches_only_once(self):
        box=np.array([[0,0,10,10],[0,0,10,10]],dtype=np.float32)
        result=matches(box,np.array([0,0]),box[:1],np.array([0]))
        self.assertTrue(result[0].all()); self.assertFalse(result[1].any())

    def test_wrong_class_and_empty_truth(self):
        box=np.array([[0,0,10,10]],dtype=np.float32)
        self.assertFalse(matches(box,np.array([1]),box,np.array([0])).any())
        self.assertFalse(matches(box,np.array([0]),np.zeros((0,4)),np.array([])).any())

    def test_no_coverage_cannot_create_detection(self):
        b,c,l=fuse(np.array([[0,0,4,4]]),np.array([.9]),np.array([1]),
            np.ones((4,4)),np.ones((4,4,4))/4,np.zeros((4,4),bool))
        self.assertEqual(len(b),0)

    def test_supported_known_prediction(self):
        severity=np.zeros((4,4,4)); severity[2]=1
        b,c,l=fuse(np.array([[0,0,4,4]]),np.array([.9]),np.array([2]),
            np.ones((4,4)),severity,np.ones((4,4),bool))
        self.assertEqual(l.tolist(),[2]); self.assertAlmostEqual(c[0],.855)

if __name__=='__main__':unittest.main()
