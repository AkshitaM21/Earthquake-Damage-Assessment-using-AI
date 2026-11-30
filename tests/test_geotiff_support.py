import unittest
from unittest.mock import patch
import numpy as np
from xbdprep.core import read_rgb, load_features


class GeoTiffTests(unittest.TestCase):
    def test_int16_conversion_is_exact(self):
        data = np.array([[[0, 127, 255]]], dtype=np.int16)
        with patch('tifffile.imread', return_value=data):
            result = read_rgb('example.tif')
        np.testing.assert_array_equal(result, data)
        self.assertEqual(result.dtype, np.uint8)

    def test_out_of_range_rejected(self):
        for value in (-1, 256):
            with patch('tifffile.imread', return_value=np.full((2, 2, 3), value, dtype=np.int16)):
                with self.assertRaises(ValueError):
                    read_rgb('example.tif')

    def test_wrong_channel_layout_rejected(self):
        with patch('tifffile.imread', return_value=np.zeros((3, 10, 10), dtype=np.int16)):
            with self.assertRaises(ValueError):
                read_rgb('example.tif')

    def test_tolerance_keeps_original_geometry_and_logs(self):
        doc = {'features': {'xy': [{'properties': {'uid': 'one', 'subtype': 'destroyed'},
                                  'wkt': 'POLYGON ((-0.05 1, 2 1, 2 3, -0.05 3, -0.05 1))'}]}}
        log = []
        with patch('xbdprep.core.read_json', return_value=doc):
            with self.assertRaises(ValueError):
                load_features('example.json', 10, 10, True)
            _, features = load_features('example.json', 10, 10, True, .1, log)
        self.assertEqual(features[0][1].bounds[0], -.05)
        self.assertAlmostEqual(log[0]['overrun_pixels'], .05)
