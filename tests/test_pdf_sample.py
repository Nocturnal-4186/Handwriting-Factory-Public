import json
import tempfile
import unittest
from pathlib import Path

from handwriting_factory.__main__ import ROOT, initialize
from handwriting_factory.factory import ingest

try:
    import pymupdf
except ImportError:
    pymupdf = None


@unittest.skipUnless(pymupdf, "optional PDF adapter")
class PdfTest(unittest.TestCase):
    def test_sample(self):
        from handwriting_factory.pdf_sample import sample_numbers
        self.assertEqual(sample_numbers(5), [1, 2, 3, 4, 5])
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_bytes((ROOT / "pyproject.toml").read_bytes())
            initialize(root)
            src = root / "INPUT/测试"
            src.mkdir()
            with pymupdf.open() as doc:
                for i in range(8):
                    doc.new_page().insert_text((30, 80), str(i))
                doc.save(src / "样本.pdf")
            self.assertIn("error", ingest(root, pdf_sample=True)[0])
            (src / "authorization.json").write_text(json.dumps(dict(
                writer_id="测试", preprocess=True, reference="generated fixture")))
            self.assertEqual(ingest(root)[0]["created"], 0)
            (src / "bad.pdf").write_bytes(b"broken")
            result, = ingest(root, pdf_sample=True)
            self.assertEqual((result["created"], result["failed"]), (5, 1), result)
            log = root / "PROCESSING/测试/jobs" / (result["job_id"] + ".json")
            record = json.loads(log.read_bytes())["records"][1]
            self.assertEqual([p["page"] for p in record["pages"]], [1, 3, 5, 7, 8])
            self.assertEqual(ingest(root, pdf_sample=True)[0]["reused"], 5)
            page = record["pages"][0]
            color = root / "PROCESSING/测试/pages/pdf-color-v1" / page["sha256"] / "color.png"
            import hashlib
            self.assertEqual(hashlib.sha256(color.read_bytes()).hexdigest(), page["sha256"])
            color.write_bytes(b"damaged")
            self.assertEqual(ingest(root, pdf_sample=True)[0]["failed"], 2)
