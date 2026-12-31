import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(all(find_spec(x) for x in ('torch','torchvision','cv2','pymupdf')), 'optional SDT')
class AuditTests(unittest.TestCase):
    def test_split(self):
        from handwriting_factory.audit47 import validate
        for label in ('甲','乙'):
            with self.assertRaises(ValueError):
                validate({label: ['1-1', 0, 2]}, {'甲'}, {'甲'})
        validate({'丙': ['1-1', 0, 2]}, {'甲'}, {'丙'})

    def test_fallback(self):
        from handwriting_factory.audit47 import guarded, metrics
        answers = iter([[('2', .9), ('动', .98)], [('动', .91)]])
        paths = [[[0, 0], [1, 1]]]
        curves, img, params, passed = guarded('动', paths, (1,0,.08), lambda _: next(answers))
        self.assertTrue(passed)
        self.assertEqual(params, (1,0,0))
        np.testing.assert_equal(curves[0], paths[0])
        np.testing.assert_allclose(metrics(img,img), [1,0,0])

    def test_unrecognized(self):
        from handwriting_factory.audit47 import guarded
        _, _, params, passed = guarded('加', [[[0,0],[2,1]]], (1,0,.08), lambda _: [])
        self.assertFalse(passed)
        self.assertEqual(params, (1,0,0))
