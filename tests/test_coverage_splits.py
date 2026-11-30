import unittest
import numpy as np
from coverage_and_splits import coverage_masks, assignment, inventory_pairs


class CoverageSplits(unittest.TestCase):
    def test_black_is_not_declared_nodata(self):
        a=np.zeros((2,2,3),dtype=np.int16)
        a[0,0,1]=-99
        valid,black=coverage_masks(a,-99)
        self.assertFalse(valid[0,0])
        self.assertTrue(valid[1,1])
        self.assertTrue(black[1,1])
        self.assertFalse(black[0,0])

    def test_entire_target_reserved(self):
        for part in ['tier1','tier3','hold','test']:
            self.assertEqual(assignment(part,'mexico-earthquake'),'test')
        self.assertEqual(assignment('tier1','hurricane-florence'),'validation')
        self.assertEqual(assignment('hold','hurricane-florence'),'unused')
        self.assertEqual(assignment('tier1','palu-tsunami'),'train')

    def test_incomplete_and_duplicate_rejected(self):
        row={'path':'geotiffs/tier1/images/event_0001_pre_disaster.tif','kind':'file','bytes':'10'}
        with self.assertRaises(ValueError): inventory_pairs([row])
        with self.assertRaises(ValueError): inventory_pairs([row,row])


if __name__=='__main__': unittest.main()
