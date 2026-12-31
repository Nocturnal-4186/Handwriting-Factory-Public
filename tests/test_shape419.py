import unittest
import numpy as np

from handwriting_factory.shape419 import calibrate, refine
from handwriting_factory.review419 import errors, normalize


class TestStrokeCalibration(unittest.TestCase):
    def test_shift_towards_straight_ink(self):
        mask = np.full((512,512),255,np.uint8)
        mask[248:264,60:450] = 0
        y = 32+.4*np.sin(np.linspace(0,4*np.pi,80))
        line = np.c_[np.linspace(9,55,80), y, np.full(80,2.)]
        adjusted = refine(line,mask)
        self.assertLess(np.std(adjusted[:,1]),np.std(y)/3)
        self.assertTrue(np.allclose(adjusted[[0,-1],:2],line[[0,-1],:2],atol=.001))
        self.assertTrue(np.array_equal(refine(line[:2],mask),line[:2]))

    def test_affine_update(self):
        x = np.eye(6)
        residual = np.arange(36).reshape(6,2,3)
        delta = calibrate(x,residual)
        pred = np.c_[x,np.ones(6)]@delta
        self.assertLess(np.max(abs(pred-residual.reshape(6,6))),.1)

    def test_align_without_warp(self):
        mask = np.full((128,128),255,np.uint8)
        mask[24:50,36:42] = 0
        x = normalize(mask)
        y = normalize(np.roll(mask,5,axis=0))
        self.assertEqual(errors(x,y),[1.,0.])
