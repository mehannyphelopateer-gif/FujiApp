"""The diagnostic should detect softened structure even when flat noise falls."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from private_dr100_detail import local_detail,measure_detail


class DetailTests(unittest.TestCase):
    def test_blur_and_translation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            rng=np.random.default_rng(77)
            rgb=rng.integers(20,220,size=(256,256,3),dtype=np.uint8)
            rgb=cv2.GaussianBlur(rgb,(0,0),1)
            rgb[:64]=127
            frames=[rgb,np.roll(rgb,1,axis=1),cv2.GaussianBlur(np.roll(rgb,1,axis=1),(0,0),.7)]
            for index,a in zip([5,3,4],frames):
                self.assertTrue(cv2.imwrite(str(folder/f'0-{index}.png'),a))
            (original,blur),n=local_detail(folder,0)
            self.assertGreater(n,5)
            for band in ('light','color'):
                self.assertLess(original[band+'_local_error'],1e-5)
                self.assertAlmostEqual(original[band+'_local_projection'],1,places=5)
                self.assertLess(blur[band+'_local_projection'],.9)
                self.assertGreater(blur[band+'_local_error'],.1)
            a,b=measure_detail(folder,0,slots=(5,4))
            self.assertEqual(a['light_1'],0)
            self.assertGreater(b['light_1'],a['light_1'])
