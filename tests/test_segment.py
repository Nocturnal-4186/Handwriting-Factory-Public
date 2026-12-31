import json
import unittest

try:
    import cv2
    import numpy as np
    from handwriting_factory.segment import split
except ImportError:
    cv2 = None


def line(text, right=80, bottom=30, score=.93):
    return dict(text=text, box=[[0,0],[right,0],[right,bottom],[0,bottom]], confidence=score)


@unittest.skipUnless(cv2, "optional cleanup dependencies")
class SegmentTests(unittest.TestCase):
    def setUp(self):
        self.page = np.full((100, 100, 3), 255, np.uint8)

    def test_uneven_width_and_faint_ink(self):
        self.page[5:20, 4:23] = (255, 240, 248)
        self.page[3:24, 28:74] = (255, 0, 0)
        self.page[24, 79] = 0
        before = self.page.copy()
        result = split(self.page, [line("  "), line("汉 字")])
        self.assertEqual([g["box"] for g in result], [[4,5,23,20], [28,3,74,24]])
        self.assertEqual(result[1]["category"], "han")
        self.assertEqual(result[1]["line_index"], 1)
        self.assertEqual(result[1]["confidence"], .93)
        self.assertTrue(np.array_equal(self.page, before))
        json.dumps(result)

    def test_touching_formula(self):
        self.page[10:15, 0:80] = 0
        result = split(self.page, [line("x+2", score=.7)])
        self.assertEqual([g["category"] for g in result], ["latin", "math", "digit"])
        for g in result:
            self.assertTrue({"possible_formula","touching","low_confidence"} <= set(g["flags"]))
        self.assertEqual(sum(g["box"][2]-g["box"][0] for g in result), 80)

    def test_margin_and_vertical(self):
        self.page[4:15, 8:32] = 0
        self.page[25:40, 5:29] = 0
        self.page[50:75, 5:28] = 0
        result = split(self.page, [line("文",30,24)])
        self.assertEqual(result[0]["box"], [8,4,32,15])
        result = split(self.page, [line("文字。",30,90)])
        self.assertEqual(result[2]["box"], [5,50,28,75])
        self.assertIn("vertical_order", result[2]["flags"])
        self.assertEqual(result[2]["category"], "punctuation")

    def test_empty_too_narrow_and_invalid(self):
        self.page[5, 5] = 0
        self.assertEqual(split(self.page, [line("墨"), line("白", -1)]), [])
        self.page[5:10, 5] = 0
        self.assertEqual(split(self.page, [line("太窄")]), [])
        for bad in (float("nan"), -1, 2):
            with self.assertRaises(ValueError):
                split(self.page, [line("一", score=bad)])
        with self.assertRaises(ValueError):
            split(self.page[:,:,0], [])

    def test_narrow_mixed_width_detection(self):
        self.page[:5, :8] = 0
        result = split(self.page, [line("汉字测试iiii")])
        self.assertEqual([g["box"][0] for g in result], list(range(8)))
        self.assertTrue(all("tiny" in g["flags"] for g in result))
