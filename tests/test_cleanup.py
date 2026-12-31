import unittest

try:
    import cv2 as cv
    import numpy as np
except ImportError:
    cv = None


@unittest.skipUnless(cv, "optional cleanup dependencies")
class CleanupTests(unittest.TestCase):
    def test_black_on_black_translation_and_mismatch(self):
        from handwriting_factory.cleanup import paired_black
        blank = np.full((460, 680), 255, np.uint8)
        cv.putText(blank, "PRINTED WORDS", (40, 160), cv.FONT_HERSHEY_SIMPLEX, 2, 0, 3)
        page = cv.warpAffine(blank, np.float32([[1,0,4],[0,1,-3]]), (680,460), borderValue=255)
        cv.line(page, (150, 80), (210, 350), 0, 3)
        result, offset = paired_black(page, blank)
        self.assertEqual(offset, (4,-3))
        self.assertEqual(result[80,150], 0)
        self.assertTrue(np.all(result[:, :145] == 255))
        with self.assertRaises(ValueError):
            paired_black(page, np.flipud(blank).copy())

    def test_math(self):
        from handwriting_factory.cleanup import cleanup
        im = np.full((2000, 1400, 3), 255, np.uint8)
        def line(x,y,u,v):
            cv.line(im,(x,y),(u,v),(0,0,0),3)
        for pts in [(100,80,300,80), (100,105,300,105), (100,200,170,200),
                    (100,400,350,400), (225,270,225,530),
                    (600,300,850,550), (600,550,850,300),
                    (100,750,145,820), (145,820,190,620), (190,620,560,620),
                    (180,1000,560,1000)]:
            line(*pts)
        cv.circle(im,(352,1030),3,(0,0,0),-1)
        cleaned, mask = cleanup(im, bitmap=True)
        self.assertTrue(np.array_equal(im,cleaned))
        self.assertFalse(mask.any())

    def test_graph_line_and_reconstruction(self):
        from handwriting_factory.cleanup import cleanup
        im = np.full((2000,1400,3), 255, np.uint8)
        cv.line(im,(50,1000),(1300,1000),(0,0,0),2)
        for a,b in [((100,350),(450,350)),((275,160),(275,510)),((100,510),(450,160))]:
            cv.line(im,a,b,(0,0,0),2)
        cleaned, mask = cleanup(im)
        self.assertTrue(np.any(mask==3))
        self.assertTrue(np.any(mask==4))
        removed = np.where(mask[:,:,None]>0,im,255)
        self.assertTrue(np.array_equal(np.minimum(cleaned,removed),im))
        self.assertFalse(cleanup(im,preserve_objects=True)[1].any())

    def test_repeated_footer(self):
        from handwriting_factory.cleanup import footer_marks, recurring, cleanup
        im = np.full((600,800,3),255,np.uint8)
        cv.putText(im, "footer123", (30,510),cv.FONT_HERSHEY_SIMPLEX,1,(255,150,0),2)
        marks = footer_marks(im)
        self.assertTrue(marks)
        self.assertFalse(recurring({1:marks,2:marks})[1])
        boxes = recurring({1:marks,2:marks,3:marks})[1]
        self.assertTrue(np.any(cleanup(im,boxes)[1]==1))

    def test_no_template(self):
        from handwriting_factory.cleanup import cleanup
        im = np.full((500,700,3),255,np.uint8)
        for x in range(50,350,30):
            cv.rectangle(im,(x,50),(x+15,75),(0,0,0),2)
        cv.line(im,(90,220),(165,210),(0,0,0),2)
        result,mask = cleanup(im, bitmap=True)
        self.assertTrue(np.any(mask==2))
        self.assertTrue(np.array_equal(result[200:],im[200:]))
