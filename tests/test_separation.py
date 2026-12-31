import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import ImageChops

from handwriting_factory.__main__ import ROOT, initialize

try:
    import pymupdf as pdf
except ImportError:
    pdf = None


@unittest.skipUnless(pdf, "PDF support required")
class SeparationTests(unittest.TestCase):
    def test_black_overlap_and_print(self):
        from handwriting_factory.separation import isolate
        layers = []
        for printed in (False, True):
            with pdf.open() as doc:
                page = doc.new_page(width=300, height=300)
                if printed:
                    page.insert_text((25, 100), "PRINTED", fontsize=42)
                    page.draw_rect((25, 120, 220, 140), fill=(0, 0, 1))
                ink = page.add_ink_annot([[(30, 90), (160, 90), (200, 150)]])
                ink.set_colors(stroke=(0, 0, 0))
                ink.update()
                original, layer, _, _, stats = isolate(page, 600)
                self.assertGreater(stats["native_pixels"], 0)
                layers.append(layer)
        self.assertIsNone(ImageChops.difference(*layers).getbbox())
        self.assertIsNotNone(ImageChops.difference(original, layers[1]).getbbox())

    def test_vector_and_rule(self):
        from handwriting_factory.separation import isolate
        with pdf.open() as doc:
            page = doc.new_page(width=300, height=300)
            page.insert_text((30, 30), "TITLE", color=(1, 0, 0))
            page.draw_line((10, 40), (290, 40), color=(0, 0, 1))
            page.draw_circle((100, 150), 10, fill=(1, 0, 0), color=None)
            _, obj, _, _, stats = isolate(page, 300)
            self.assertEqual(stats["curves"], 1)
            self.assertEqual(obj.getpixel((100, 150)), (255, 0, 0))
            self.assertEqual(obj.crop((0, 0, 300, 100)).getextrema(), ((255, 255),)*3)

    def test_authorization_and_isolation(self):
        from handwriting_factory.separate_job import run, numbers
        self.assertEqual(len(numbers(759)), 19)
        with TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            (root / "pyproject.toml").write_bytes((ROOT / "pyproject.toml").read_bytes())
            initialize(root)
            for name in ("a", "b"):
                src = root / "INPUT" / name
                src.mkdir()
                (src / "authorization.json").write_text(json.dumps(dict(
                    writer_id=name, separate=name=="a", separation_reference="fixture")))
                with pdf.open() as doc:
                    doc.new_page().insert_text((20, 80), "PRINT")
                    doc.save(src / "x.pdf")
            path = root / "INPUT/a/x.pdf"
            digest = hashlib.sha256(path.read_bytes()).digest()
            a, b = run(root)
            self.assertIn("error", b)
            self.assertFalse((root / "PROCESSING/b").exists())
            self.assertEqual(a["pages"], 1)
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), digest)
            from handwriting_factory.review import render
            output = root / "PROCESSING"
            report = output / "review.html"
            render(output, list(output.glob("*/separation/*/manifest.json")), report)
            self.assertEqual(report.read_text("utf8").count("<article"), 1)
            self.assertIn("无候选", report.read_text("utf8"))

    def test_bitmap_layers(self):
        from handwriting_factory.separation import isolate
        from PIL import Image, ImageDraw
        from io import BytesIO
        src = Image.new("RGB", (300, 300), "white")
        draw = ImageDraw.Draw(src)
        draw.line((5, 10, 295, 10), fill=(30, 120, 210), width=3)
        draw.rectangle((50, 50, 80, 80), fill="black")
        draw.rectangle((100, 150, 120, 160), fill="blue")
        buf = BytesIO()
        src.save(buf, format="PNG")
        with pdf.open() as doc:
            page = doc.new_page(width=300, height=300)
            page.insert_image(page.rect, stream=buf.getvalue())
            _, _, color, dark, stats = isolate(page, 300)
            self.assertEqual(color.getpixel((60, 10)), (255, 255, 255))
            self.assertEqual(color.getpixel((110, 155)), (0, 0, 255))
            self.assertEqual(dark.getpixel((60, 60)), (0, 0, 0))
            self.assertEqual(stats["native_pixels"], 0)
