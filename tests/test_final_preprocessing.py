import unittest
import numpy as np
from shapely.geometry import box
from finish_preprocessing import border_padding, make_masks

class FinalPreprocessing(unittest.TestCase):
    def test_border_connected_not_isolated(self):
        image=np.ones((6,6,3),np.uint8)
        image[0:2,0]=0; image[3,3]=0; image[1,1]=0
        mask=border_padding(image)
        self.assertTrue(mask[1,1]); self.assertFalse(mask[3,3])
        self.assertEqual(mask.sum(),3)

    def test_subpixel_recorded_without_fabrication(self):
        masks,ids,stats=make_masks([('tiny',box(.1,.1,.2,.2),4)],3,3)
        self.assertEqual(stats['subpixel_objects'],1)
        self.assertEqual(ids[0]['raster_pixels'],0)
        self.assertEqual(masks['building'].sum(),0)

    def test_conflicting_overlap_ignored_and_union_retained(self):
        features=[('a',box(0,0,2,2),1),('b',box(1,1,3,3),4)]
        a,_,stats=make_masks(features,3,3)
        b,_,_=make_masks(features[::-1],3,3)
        self.assertEqual(a['damage'][1,1],255)
        self.assertEqual(a['instances'][1,1],0)
        self.assertEqual(a['building'].sum(),7)
        self.assertEqual(stats['conflicting_pixels'],1)
        np.testing.assert_array_equal(a['damage'],b['damage'])

if __name__=='__main__': unittest.main()
