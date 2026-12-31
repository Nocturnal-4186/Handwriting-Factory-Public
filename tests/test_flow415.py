import unittest

import numpy as np
from numpy.testing import assert_allclose

from handwriting_factory.flow415 import replace_example, sweep
from handwriting_factory.ink415 import curves, widths
from handwriting_factory.sdt_trial import sequence


class Flow(unittest.TestCase):
    def test_long_sweep(self):
        self.assertGreater(sweep([[[0,0],[4,0]]]),sweep([[[0,0],[2,0]],[[2,0],[4,0]]]))

    def test_replacement(self):
        old = [dict(source_id='a', char='称')]
        raw = {'b':('train',dict(page=2))}
        def change(status,c):
            return replace_example(old,[dict(id='b',status=status,char=c)],raw,'a','b')
        self.assertEqual(change('user','称')[0]['source_id'],'b')
        self.assertEqual(old[0]['source_id'],'a')
        for status,c in [('pending',None),('screened','称'),('user','棒')]:
            with self.assertRaises(ValueError):
                change(status,c)

    def test_pressure(self):
        box = [(0,0),(1,0),(1,4),(0,4),(0,0)]
        assert_allclose(widths(dict(items=[('l',a,b) for a,b in zip(box,box[1:])])),[1])
        class Pen:
            def predict(self,x):
                return np.ones(len(x))
        paths = [[[0,0],[20,3]],[[21,4],[21,4]]]
        strokes = curves(paths,Pen())
        self.assertEqual(len(strokes),2)
        self.assertLess(strokes[0][-1,2],strokes[0][10,2])
        self.assertTrue(all(np.isfinite(p).all() for p in strokes))
        assert_allclose(sequence(paths),sequence(paths,tolerance=.06))
