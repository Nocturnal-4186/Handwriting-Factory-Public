import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from handwriting_factory.glyph_review import render


class GlyphReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name)
        (self.job / "pages").mkdir()
        Image.new("RGB", (300, 150), "white").save(self.job / "pages/d0-p1.png")
        Image.new("RGB", (50, 50), "blue").save(self.job / "字 #1.png")
        self.row = dict(glyph_id="id1", character="字", image="字 #1.png",
                        category="han", confidence=.95, flags=["uncertain"],
                        evidence=dict(key="d0-p1", source="</script><script>alert(1)</script>",
                                      page=1, box=[10, 10, 60, 60], line_index=0))

    def make(self, records):
        doc = dict(writer_id="示例", job="abc", records=records)
        (self.job / "manifest.json").write_text(json.dumps(doc), encoding="utf8")
        return render(self.job)

    def test_relative_images_and_escaped_data(self):
        text = self.make([self.row]).read_text(encoding="utf8")
        self.assertIn("%E5%AD%97%20%231.png", text)
        self.assertIn("pages/d0-p1.png", text)
        self.assertNotIn("<script>alert(1)", text)
        self.assertNotIn(str(self.job), text)
        with self.assertRaises(FileExistsError):
            self.make([self.row])

    def test_invalid_paths_and_duplicate_records(self):
        for image in ("../x.png", r"C:\x.png", "https://host/x.png", "pages/../x.png"):
            with self.subTest(image=image), self.assertRaises(ValueError):
                self.make([dict(self.row, image=image)])
        with self.assertRaises(ValueError):
            self.make([self.row, self.row])
        with self.assertRaises(ValueError):
            self.make([dict(self.row, evidence=dict(self.row["evidence"], key="../x"))])
        self.assertFalse((self.job / "review.html").exists())

    def test_empty_job(self):
        self.assertIn('"records": []', self.make([]).read_text(encoding="utf8"))
