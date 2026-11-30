import unittest
import numpy as np
from shapely.geometry import box
from resolve_pilot import conservative_masks


class OverlapTests(unittest.TestCase):
    def test_conflict_ignored_but_building_preserved(self):
        masks,_,stats=conservative_masks([('a',box(0,0,3,3),1),('b',box(2,0,4,3),4)],5,5)
        self.assertEqual(stats['overlap_pixels'],3)
        self.assertEqual(stats['different_label_overlap_pixels'],3)
        self.assertEqual(masks['damage'][1,2],255)
        self.assertEqual(masks['building'][1,2],1)
        self.assertEqual(masks['instance_valid'][1,2],0)

    def test_same_label_overlap_still_ambiguous_instance(self):
        _,_,stats=conservative_masks([('a',box(0,0,3,3),1),('b',box(2,0,4,3),1)],5,5)
        self.assertEqual(stats['different_label_overlap_pixels'],0)
        self.assertEqual(stats['overlap_pixels'],3)

    def test_order_invariance_with_three_way_overlap(self):
        features=[('a',box(0,0,3,3),1),('b',box(2,0,4,3),4),('c',box(1,1,4,4),255)]
        a,_,sa=conservative_masks(features,5,5)
        b,_,sb=conservative_masks(features[::-1],5,5)
        for key in ('damage','building','damage_valid','instance_valid','overlap'):
            np.testing.assert_array_equal(a[key],b[key])
        self.assertEqual(sa,sb)
