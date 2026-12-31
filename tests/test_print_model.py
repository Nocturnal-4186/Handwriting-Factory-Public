import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from handwriting_factory.__main__ import ROOT

try:
    import cv2 as cv
    import numpy as np
except ImportError:
    cv = None


@unittest.skipUnless(cv, "optional model dependencies")
class ModelTests(unittest.TestCase):
    def setUp(self):
        self.page = np.full((200,400),255,np.uint8)
        for x in range(60,180,30):
            cv.rectangle(self.page,(x,50),(x+17,75),0,2)
        self.proposal = dict(box=[[50,46],[200,46],[200,80],[50,80]],
                             text="文字内容", confidence=.999)

    def test_requires_model_and_geometry(self):
        from handwriting_factory.print_model import guided_mask
        mask, hits = guided_mask(self.page,[self.proposal])
        self.assertEqual(len(hits),1)
        self.assertTrue(mask.any())
        for lines in ([],[dict(self.proposal,text="x²+y=1")],
                      [dict(self.proposal,confidence=.5)]):
            self.assertFalse(guided_mask(self.page,lines)[0].any())
        self.assertFalse(guided_mask(np.full_like(self.page,255),[self.proposal])[0].any())

    def test_crossing_and_math(self):
        from handwriting_factory.print_model import guided_mask
        self.page[40:115,186:188]=0
        self.page[61:63,82:85]=0
        mask,_ = guided_mask(self.page,[self.proposal])
        self.assertFalse(mask[:,186:188].any())
        self.assertFalse(mask[61:63,82:85].any())

    def test_cache_identity(self):
        from handwriting_factory.print_model import ChineseLines
        engine = ChineseLines()
        calls = []
        def fake(page, use_cls):
            calls.append(1)
            return [], None
        engine.engine = fake
        with TemporaryDirectory(dir=ROOT) as temp:
            for page in (self.page,self.page.copy(),255-self.page):
                engine.detect(page,Path(temp))
            self.assertEqual(len(calls),2)

    def test_difference_is_reversible(self):
        from handwriting_factory.print_check import compare,gray
        with TemporaryDirectory(dir=ROOT) as temp:
            p=Path(temp)
            compare(self.page,[self.proposal],p)
            self.assertTrue(np.array_equal(gray(p/"old.png"),
                np.minimum(gray(p/"new.png"),gray(p/"delta.png"))))
