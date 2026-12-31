import unittest
from importlib.util import find_spec
from PIL import Image, ImageDraw


@unittest.skipUnless(all(find_spec(k) for k in ("torch", "pymupdf", "cv2")), "optional study dependencies")
class StudyTests(unittest.TestCase):
    def test_scope(self):
        from handwriting_factory.study45 import source
        with self.assertRaises(ValueError):
            source("../outside")

    def test_partition(self):
        from handwriting_factory.repair45 import partition
        rows = [(dict(char=c, largest=i),i) for c in "为切" for i in range(8)]
        train,test = partition(rows,"切")
        self.assertEqual(len(train),4)
        self.assertEqual(len(test),1)
        self.assertNotIn(test[0],train)
        self.assertTrue(all(r["char"]=="为" for r,_ in train+test))

    def test_character_split(self):
        from handwriting_factory.personal45 import split
        rows = [(dict(char=c,confidence=[.99]),0) for c in "山川日月水木天地东西南北云雨草竹石"*6]
        train,hold = split(rows,"草竹石")
        self.assertEqual(len(hold),8)
        self.assertFalse({r["char"] for r,_ in train}&set(hold+list("草竹石")))
        self.assertEqual(len(train),24)

    def test_damage(self):
        from handwriting_factory.repair45 import damage
        im = Image.new("L",(96,96))
        ImageDraw.Draw(im).line((10,48,85,48),255)
        z,mask = damage(im)
        self.assertEqual(mask.sum(),49)
        self.assertEqual(z.sum(),69)
        self.assertFalse((z&mask).any())
