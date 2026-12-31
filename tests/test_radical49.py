import unittest
from importlib.util import find_spec
import numpy as np


@unittest.skipUnless(all(find_spec(k) for k in ('sklearn','torch','torchvision','cv2','pymupdf')), 'optional research stack')
class RadicalTests(unittest.TestCase):
    def test_holdout_blocked_before_read(self):
        from handwriting_factory.radical49 import collect
        with self.assertRaises(ValueError):
            collect(None,[dict(char='线')],{'线'},set())

    def test_singleton_and_continuous(self):
        from handwriting_factory.radical49 import prototype
        parts = [np.array([[0,0]]),np.array([[0,2],[2,3],[1,5],[7,6]])]
        result = prototype([parts,parts,[parts[-1]]])
        self.assertEqual(len(result),2)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result[1][-1],[1.,1.])

    def test_component_isolation(self):
        from handwriting_factory.radical49 import transplant
        p = np.array([[2.,5.,2.],[8.,7.,2.],[10.,14.,2.]])
        result = transplant([p,p],[1],[np.array([[0.,0.],[0.,1.],[1.,1.]])],1.)
        np.testing.assert_equal(result[0],p)
        self.assertTrue((result[1][:,2]>0).all())
