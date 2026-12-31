import unittest
from importlib.util import find_spec
import numpy as np


@unittest.skipUnless(all(find_spec(k) for k in ('sklearn','torch','torchvision','cv2','pymupdf')), 'research stack')
class TransferTests(unittest.TestCase):
    def test_untouched_body(self):
        from handwriting_factory.transfer410 import walking
        stroke = np.array([[4.,5.,2.],[6.,7.,3.]])
        old = [stroke.copy() for _ in range(3)]
        out = walking(old,np.ones((2,40,2))*12,.7,-10)
        np.testing.assert_equal(out[0],stroke)
        np.testing.assert_equal(old[-1],stroke)
        self.assertTrue((out[-1][:,2]>0).all())

    def test_ambiguous_schedule(self):
        from handwriting_factory.transfer410 import generated
        with self.assertRaises(ValueError):
            generated({'paths':[[[2,4],[3,8]]]})

    def test_reject_unreadable(self):
        from handwriting_factory.transfer410 import stable
        old = [np.array([[10.,12.,2.],[16.,17.,2.]]) for _ in range(3)]
        self.assertIs(stable(old,np.ones((2,40,2))*15,'走',lambda img:[]),old)
