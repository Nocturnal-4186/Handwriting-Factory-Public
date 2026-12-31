import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from handwriting_factory.__main__ import initialize, ROOT
from handwriting_factory.factory import ingest


class BatchTests(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory(dir=ROOT)
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        (self.root / "pyproject.toml").write_bytes((ROOT / "pyproject.toml").read_bytes())
        initialize(self.root)
        self.output = self.root / "PROCESSING"
        self.a = self.writer("a")

    def writer(self, name):
        folder = self.root / "INPUT" / name
        folder.mkdir()
        (folder / "authorization.json").write_text(json.dumps(
            dict(writer_id=name, reference="fixture", preprocess=True)))
        return folder

    def pages(self, name="a"):
        return list((self.output / name).glob("pages/*/*/page.json"))

    def test_dedup_and_incremental(self):
        b = self.writer("b")
        (self.a / "中文").mkdir()
        page = self.a / "中文" / "字.PNG"
        Image.new("L", (80, 80), 255).save(page)
        original = page.read_bytes()
        (b / "字.png").write_bytes(original)
        (self.a / "copy.png").write_bytes(original)
        Image.new("L", (80, 80), 200).save(self.a / "字.PNG")
        first, second = ingest(self.root)
        self.assertEqual((first["created"], first["reused"], second["created"]), (2, 1, 1))
        self.assertNotEqual(first["job_id"], second["job_id"])
        self.assertEqual(len(self.pages()), 2)
        self.assertEqual(json.loads(self.pages("b")[0].read_bytes())["writer_id"], "b")
        self.assertEqual(first["review"], 3)
        first, second = ingest(self.root)
        self.assertEqual((first["reused"], second["reused"]), (3, 1))
        self.assertEqual(page.read_bytes(), original)
        mask = self.pages("b")[0].with_name("mask.png")
        mask.write_bytes(b"damaged")
        first, second = ingest(self.root)
        self.assertEqual((first["failed"], second["failed"]), (0, 1))
        self.assertEqual(mask.read_bytes(), b"damaged")

    def test_authorization(self):
        b = self.writer("b")
        (b / "authorization.json").write_bytes((self.a / "authorization.json").read_bytes())
        (self.root / "INPUT" / "missing").mkdir()
        (self.root / "INPUT" / "loose.png").write_bytes(b"")
        results = ingest(self.root)
        self.assertEqual(sum("error" in row for row in results), 3)
        self.assertEqual(list(self.output.iterdir()), [self.output / "a"])

    def test_limits_corrupt_exif_and_logs(self):
        (self.a / "bad.jpg").write_bytes(b"bad")
        Image.new("L", (20001, 2)).save(self.a / "wide.png")
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (80, 40), "white").save(self.a / "ok.jpeg", exif=exif)
        report, = ingest(self.root)
        self.assertEqual((report["created"], report["failed"]), (1, 2))
        self.assertEqual(json.loads(self.pages()[0].read_bytes())["params"]["size"], [40, 80])
        log = self.output / "a/jobs" / (report["job_id"] + ".json")
        self.assertEqual(len(json.loads(log.read_bytes())["records"]), 3)

    def test_skew_and_faint_ink(self):
        image = Image.new("L", (600, 400), 255)
        draw = ImageDraw.Draw(image)
        for y in range(40, 380, 40):
            for x in range(20, 560, 40):
                draw.line([(x, y), (x+22, y), (x+9, y+12)], fill=220, width=2)
        image.rotate(3, fillcolor=255).save(self.a / "sample.png")
        report, = ingest(self.root)
        self.assertEqual(report["created"], 1, report)
        meta, = self.pages()
        params = json.loads(meta.read_bytes())["params"]
        self.assertAlmostEqual(params["correction_degrees"], -3, delta=0.5)
        self.assertTrue(params["review"])
        with Image.open(meta.with_name("mask.png")) as mask:
            self.assertGreater(mask.histogram()[0], 4000)
        with Image.open(meta.with_name("preview.png")) as preview:
            preview.verify()

    def test_hard_link(self):
        b = self.writer("b")
        Image.new("L", (40, 40)).save(self.a / "x.png")
        os.link(self.a / "x.png", b / "x.png")
        self.assertEqual([r["failed"] for r in ingest(self.root)], [1, 1])

    def test_byte_and_pixel_limits(self):
        config = self.root / "pyproject.toml"
        config.write_bytes(config.read_bytes().replace(b"33554432", b"500").replace(b"24000000", b"100"))
        Image.new("L", (11, 10)).save(self.a / "large.png")
        (self.a / "big.jpg").write_bytes(bytes(501))
        self.assertEqual(ingest(self.root)[0]["failed"], 2)
