import unittest

import numpy as np
import torch

from handwriting_factory.smooth418 import filter_curve, smooth, paint, objective
from handwriting_factory.structure416 import loss_fn


class TestSmooth(unittest.TestCase):
    def test_line_and_jitter(self):
        t = np.arange(40,dtype=float)
        np.testing.assert_allclose(filter_curve(t,5.),t,atol=1e-7)
        s = np.c_[t,22+.15*(-1)**t,2+.3*(-1)**t]
        q = smooth(s)
        np.testing.assert_allclose(q[[0,-1]],s[[0,-1]],atol=.001)
        self.assertLess(np.std(q[4:-4,1]),.02)
        self.assertLess(np.std(q[4:-4,2]),.03)

    def test_dot_and_gap(self):
        dot = np.array([[12.,12.,2.]])
        line = np.array([[32.,12.,1.],[54.,12.,2.]])
        im = paint([smooth(dot),smooth(line)],128)
        self.assertLess(im[24,24],50)
        self.assertTrue(np.all(im[:,34:60]==255))

    def test_no_penalty_over_lift(self):
        target = torch.zeros(1,5,4)
        target[0,1,3] = 1
        pred = target.clone()
        pred[0,2:,0] = 2
        self.assertEqual(float(objective(pred,target)-loss_fn(pred,target)),0.)
