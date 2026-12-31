import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

try:
    import pymupdf as pdf
    from handwriting_factory.clean_job import clean_writer
    from handwriting_factory.glyph_source import load_pages
    from handwriting_factory.separate_job import process_writer
except ImportError:
    pdf = None


@unittest.skipUnless(pdf, "optional PDF and cleanup dependencies")
class GlyphSourceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.writer = "测试"
        src = self.root / "INPUT" / self.writer
        out = self.root / "PROCESSING"
        out.mkdir()
        self.path = src / "第一批" / "练习.pdf"
        self.path.parent.mkdir(parents=True)
        (src / "authorization.json").write_text(json.dumps(
            dict(writer_id=self.writer, separate=True, separation_reference="synthetic")), "utf8")
        with pdf.open() as doc:
            page = doc.new_page(width=500, height=60)
            page.add_ink_annot([[(20, 20), (40, 40), (50, 15)]])
            doc.new_page(width=500, height=60)
            doc.save(self.path)
        self.parent = process_writer(src, out)["job"]
        self.job = clean_writer(out / self.writer, src)["job"]
        self.base = out / self.writer / "cleanup" / self.job

    def test_verified_coordinates_and_empty_page(self):
        job, parent, pages = load_pages(self.root, self.writer)
        self.assertEqual((job, parent), (self.job, self.parent))
        self.assertEqual(len(pages), 1)
        row = pages[0]
        self.assertEqual(row["source"], "第一批/练习.pdf")
        self.assertEqual(row["size"], [2000, 240])
        self.assertEqual(row["transform"]["pixel_to_page"], [.25, 0, 0, .25, 0, 0])
        self.assertEqual(row["clean_sha256"], hashlib.sha256(row["path"].read_bytes()).hexdigest())
        self.assertTrue(row["review_only"])

    def test_changed_pdf_and_paths(self):
        for writer, job in (("../foo", None), (self.writer, "../job")):
            with self.assertRaises(ValueError):
                load_pages(self.root, writer, job)
        with self.path.open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_pages(self.root, self.writer, self.job)

    def test_untrusted_cleanup(self):
        file = self.base / "manifest.json"
        for field, bad in (("writer_id", "other"), ("parent", "../other"),
                           ("key", "../page"), ("source", "../other/file.pdf"),
                           ("review_only", False), ("page", 2)):
            with self.subTest(field=field):
                doc = json.loads(file.read_text("utf8"))
                original = file.read_bytes()
                target = doc if field in doc else doc["records"][0]
                target[field] = bad
                file.write_text(json.dumps(doc), "utf8")
                with self.assertRaises(ValueError):
                    load_pages(self.root, self.writer)
                file.write_bytes(original)

    def test_tampered_layers(self):
        for name in ("clean", "removed", "mask"):
            with self.subTest(layer=name):
                path = self.base / "d01-p0001" / (name + ".png")
                old = path.read_bytes()
                with Image.open(path) as im:
                    changed = im.copy()
                changed.paste(1 if name == "mask" else (0, 0, 0), (0, 0, *changed.size))
                changed.save(path)
                with self.assertRaisesRegex(ValueError, "reconstruction"):
                    load_pages(self.root, self.writer)
                path.write_bytes(old)
