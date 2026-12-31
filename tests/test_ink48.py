from importlib.util import find_spec
import unittest
import numpy as np


@unittest.skipUnless(all(find_spec(k) for k in ('sklearn','cv2','torch','torchvision','pymupdf')), 'optional ink model')
class InkTests(unittest.TestCase):
    def test_boundaries(self):
        from handwriting_factory.ink48 import compose, paint
        p = np.array([[10.,20.],[11.,20.],[12.,20.]])
        def render(gap, probability):
            return compose(([p,p+[gap+2,0]],[np.ones(3)]*2,[probability],np.zeros((10,2)),2.4),(0,.9,1))
        self.assertEqual(render(5,.5)[1],0)
        self.assertEqual(render(15,.99)[1],0)
        curves,n = render(5,.99)
        self.assertEqual((len(curves),n),(1,1))
        self.assertLess(curves[0][:,2].min(),1.3)
        self.assertLess(paint(curves)[20,14],180)

    def test_width_and_dot(self):
        from handwriting_factory.ink48 import dense, paint, features
        p, = dense([[[1.,1.]]])
        self.assertTrue(np.isfinite(features(p)).all())
        thin = paint([np.c_[p,[1.,1.]]])
        thick = paint([np.c_[p,[3.,3.]]])
        self.assertGreater(thin.sum(),thick.sum())

    def test_no_reference_fallback(self):
        from handwriting_factory.ink48 import personalize
        prep = ([np.zeros((2,2))],[],[],None,2.)
        self.assertIs(personalize(prep,[]),prep)
