import unittest
from PIL import Image, ImageDraw

try:
    from handwriting_factory.pen_trace import compose, trace
except ImportError:
    compose = None


@unittest.skipUnless(compose, "cleanup dependencies required")
class PenTraceTests(unittest.TestCase):
    def setUp(self):
        self.parts = {"arc": ["A", [[20, 50], [70, 50]]]}
        self.layout = [["arc", [20, 25, 75, 65]]]

    def donor(self, height, width=5):
        mask = Image.new("L", (96, 96))
        ImageDraw.Draw(mask).line([(20, 50), (45, height), (70, 50)], 255, width)
        return mask

    def test_changes_with_donor_bend_and_pen_width(self):
        def render(height, width):
            return compose({"A": self.donor(height, width)}, self.parts, self.layout)
        top = render(30, 5)
        bottom = render(70, 5)
        self.assertEqual(top.tobytes(), render(30, 5).tobytes())
        self.assertGreater(top.crop((38, 20, 55, 35)).histogram()[255], 0)
        self.assertEqual(bottom.crop((38, 20, 55, 35)).histogram()[255], 0)
        self.assertGreater(render(30, 8).histogram()[255], top.histogram()[255])

    def test_never_bridges_disconnected_ink(self):
        mask = self.donor(30)
        ImageDraw.Draw(mask).rectangle((40, 0, 50, 95), fill=0)
        with self.assertRaisesRegex(ValueError, "disconnected"):
            compose({"A": mask}, self.parts, self.layout)

    def test_rejects_unavailable_donor_and_invalid_guides(self):
        with self.assertRaisesRegex(ValueError, "unknown training donor"):
            compose({"B": self.donor(30)}, self.parts, self.layout)
        for guides in ([], [[20, 50]], [[0, 0], [20, 50]], [[20, 50], [99, 50]]):
            with self.assertRaises(ValueError):
                trace(self.donor(30), guides)
