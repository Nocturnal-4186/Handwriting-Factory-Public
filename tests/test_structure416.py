import unittest

import numpy as np
import torch

from handwriting_factory.structure416 import SIZE, encode, loss_fn, split_ink


class StructureTests(unittest.TestCase):
    def test_disjoint_dot_and_turn(self):
        paths = [[[0,0]],[[5,5],[5,5],[6,6],[7,5]]]
        profile = [([0],[1]),([0,0,.5,1],[1,1,1,1])]
        target = encode(paths,profile,np.full((64,64),255))
        self.assertEqual(target.shape,(SIZE,4))
        self.assertTrue(np.isfinite(target).all())
        ink = split_ink(target)
        self.assertEqual(list(map(len,ink)),[2,SIZE-2])
        self.assertTrue(np.allclose(ink[0][0,:2],ink[0][1,:2]))
        self.assertGreater(ink[1][0,0]-ink[0][-1,0],30)

    def test_no_direction_penalty_across_lift(self):
        target = torch.zeros((1,4,4))
        target[0,1,3] = 1
        pred = target.clone()
        pred[0,2:,0] = 1
        self.assertAlmostEqual(float(loss_fn(pred,target)-loss_fn(target,target)),.25,places=5)
