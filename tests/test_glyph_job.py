import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import pymupdf as pdf
    from handwriting_factory.clean_job import clean_writer
    from handwriting_factory.separate_job import process_writer
    from handwriting_factory.glyph_job import build, verify_job, authorize, sha
    from handwriting_factory.glyph_library import ReviewedGlyphs, import_review, snapshot
except ImportError:
    pdf = None


class FixtureOCR:
    version = "fixture"

    def detect(self, gray, cache):
        return [dict(box=[[50, 40], [230, 40], [230, 190], [50, 190]],
                     text="人", confidence=.91)]


@unittest.skipUnless(pdf, "PDF and cleanup dependencies required")
class GlyphJobTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.writer = "合成"
        src = self.root / "INPUT" / self.writer
        src.mkdir(parents=True)
        self.auth = src / "authorization.json"
        self.permission = dict(writer_id=self.writer, separate=True, separation_reference="test",
                               glyphs=True, glyph_reference="test")
        self.auth.write_text(json.dumps(self.permission))
        out = self.root / "PROCESSING"
        out.mkdir()
        with pdf.open() as doc:
            page = doc.new_page(width=500, height=60)
            page.add_ink_annot([[(20, 40), (35, 15), (50, 40)]])
            doc.save(src / "1.pdf")
        (src / "2.pdf").write_bytes((src / "1.pdf").read_bytes())
        process_writer(src, out)
        clean_writer(out / self.writer, src)
        self.job = build(self.root, self.writer, FixtureOCR())["job"]
        self.dest, self.doc = verify_job(self.root, self.writer, self.job)
        self.rows = self.doc["records"]
        self.batch = dict(writer_id=self.writer, job=self.job, decisions=[
            dict(glyph_id=row["glyph_id"], character="A" if i == 0 else "人",
                 action="accept" if i == 0 else "reject") for i, row in enumerate(self.rows)])

    def test_review_roundtrip(self):
        self.assertEqual(len(self.rows), 2)
        self.assertEqual(len(self.doc["index"]["人"]), 1)
        path = self.root / "review.json"
        path.write_text(json.dumps(self.batch))
        result = import_review(self.root, self.writer, path)
        self.assertEqual(result, import_review(self.root, self.writer, path))
        self.assertEqual((result["accepted"], result["rejected"]), (1, 1))
        store = ReviewedGlyphs(self.root, self.writer, self.job, result["review"])
        self.assertFalse(store.find("人"))
        sample, = store.find("A")
        self.assertEqual(sample["category"], "latin")
        self.assertEqual(sample["origin"], "captured")
        self.assertEqual(sample["ocr_character"], "人")
        self.assertEqual(sample["evidence"], self.rows[0]["evidence"])
        self.assertEqual(self.rows[0]["review"], "pending")
        Path(result["path"]).write_text("{}")
        with self.assertRaises(ValueError):
            ReviewedGlyphs(self.root, self.writer, self.job, result["review"])

    def test_invalid_decisions(self):
        row = self.batch["decisions"][0]
        for update in [dict(writer_id="b"), dict(job="foreign"), dict(decisions=[row,row]),
                       dict(decisions=[]), *[dict(decisions=[dict(row, **kw)]) for kw in
                       [dict(character="ab"), dict(action="maybe"), dict(glyph_id="unknown"),
                        dict(origin="generated")]]]:
            with self.assertRaises(ValueError):
                snapshot(self.doc, dict(self.batch, **update))

    def test_wrong_evidence_and_crop(self):
        manifest = self.dest / "manifest.json"
        data = manifest.read_bytes()
        for change in [dict(origin="generated"), dict(review="accepted"), dict(writer_id="other"),
                       dict(image="../other.png"), dict(confidence=.99), dict(evidence={})]:
            doc = json.loads(data)
            doc["records"][0].update(change)
            manifest.write_text(json.dumps(doc))
            checksum = self.dest / "checksum.json"
            checksum.write_text(json.dumps(dict(sha256=sha(manifest.read_bytes()))))
            with self.assertRaises(ValueError):
                verify_job(self.root, self.writer, self.job)
        manifest.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "changed glyph manifest"):
            verify_job(self.root, self.writer, self.job)
        checksum.write_text(json.dumps(dict(sha256=sha(data))))
        (self.dest / self.rows[0]["image"]).write_bytes(b"broken")
        with self.assertRaises((OSError, ValueError)):
            verify_job(self.root, self.writer, self.job)

    def test_permissions(self):
        for change in [dict(glyphs=False), dict(revoked=True), dict(writer_id="b"),
                       dict(glyph_reference=" "), dict(separate=False)]:
            self.auth.write_text(json.dumps(dict(self.permission, **change)))
            with self.assertRaises(ValueError):
                verify_job(self.root, self.writer, self.job)
        with self.assertRaises(ValueError):
            authorize(self.root, "../合成")

    def test_trial_is_bound_to_one_job(self):
        self.auth.write_text(json.dumps(dict(writer_id=self.writer, separate=True,
                                             separation_reference="fixture")))
        trial = self.dest.parents[1] / "glyph-permission.json"
        trial.write_text(json.dumps(dict(self.permission, job=self.job)))
        authorize(self.root, self.writer, self.job)
        for job in (None, "0"*32):
            with self.assertRaises(ValueError):
                authorize(self.root, self.writer, job)

    def test_style_trial(self):
        from handwriting_factory.style_trial import run
        from PIL import Image, ImageDraw
        src = self.auth.parent
        out = self.root / "PROCESSING"
        with pdf.open() as doc:
            for i in range(3):
                page = doc.new_page(width=500, height=60)
                page.add_ink_annot([[(20, 40), (22+i*10, 15), (50, 40)]])
            doc.save(src / "3.pdf")
        process_writer(src, out)
        clean_writer(out / self.writer, src)
        job = build(self.root, self.writer, FixtureOCR())["job"]
        dest, doc = verify_job(self.root, self.writer, job)
        samples = {r["image_sha256"]: r for r in doc["records"]}
        self.assertGreaterEqual(len(samples), 3)
        path = self.root / "review.json"
        decisions = []
        templates = self.root / "models" / "templates"
        templates.mkdir(parents=True)
        for c, row in zip("ABC", samples.values()):
            decisions.append(dict(glyph_id=row["glyph_id"], action="accept", character=c))
            (templates / f"{ord(c):04X}.png").write_bytes((dest / row["image"]).read_bytes())
        path.write_text(json.dumps(dict(writer_id=self.writer, job=job, decisions=decisions)))
        review = import_review(self.root, self.writer, path)["review"]
        args = self.root, self.writer, job, review
        rights = dict(self.permission, train=True, train_reference="fixture",
                      generate=True, generate_reference="fixture")
        for change in [dict(train=False), dict(generate=False), dict(revoked=True),
                       dict(train_reference=" "), dict(generate_reference=1)]:
            self.auth.write_text(json.dumps(dict(rights, **change)))
            with self.assertRaises(ValueError):
                run(*args, "D")
        self.auth.write_text(json.dumps(rights))
        with self.assertRaises(ValueError):
            run(*args, "A")
        with self.assertRaises(FileNotFoundError):
            run(*args, "D")
        im = Image.new("L", (80, 80), 255)
        ImageDraw.Draw(im).ellipse((10, 10, 65, 65), outline=0, width=6)
        for name in ("0044", "0045"):
            im.save(templates / (name + ".png"))
        result = run(*args, "DDE")
        self.assertEqual((result["training"], result["validation"], result["generated"]), (2, 1, 2))
        self.assertEqual(result["after"], 1)
        report = Path(result["path"])
        self.assertTrue(report.is_file())
        meta = json.loads(report.with_name("manifest.json").read_bytes())
        self.assertFalse(set(meta["training_ids"]) & set(meta["validation_ids"]))
        self.assertEqual(meta["records"][-1]["flags"], ["duplicate"])
        for row in meta["records"]:
            self.assertEqual((row["origin"], row["review"]), ("generated", "pending"))
            self.assertEqual(sha(report.with_name(row["image"]).read_bytes()), row["image_sha256"])
        self.auth.write_text(json.dumps(self.permission))
        local = out / self.writer / "holdout-permission.json"
        scoped = dict(rights, job=job, review=review)
        local.write_text(json.dumps(scoped))
        with self.assertRaises(ValueError):
            run(*args, "D")
        holdout = run(*args)
        self.assertEqual(holdout["generated"], 0)
        folder = Path(holdout["path"]).parent
        manifest = (folder / "manifest.json").read_bytes()
        data = json.loads(manifest)
        page = (folder / "evaluation.html").read_text(encoding="utf8")
        self.assertIn(sha(manifest), page)
        self.assertNotIn("0044.png", page)
        for check in data["validation"]:
            self.assertEqual([x["glyph_id"] for x in check["captures"]],
                             data["validation_ids"][check["character"]])
            for x in check["captures"]:
                self.assertIn(x["image"], page)
                self.assertEqual(sha((folder / x["image"]).read_bytes()), x["image_sha256"])
        donor = next(iter(data["training_ids"]))
        target = next(iter(data["validation_ids"]))
        recipe = dict(writer_id=self.writer, job=job, review=review,
                      parts={"bend": [donor, [[18, 71], [77, 71]]]},
                      layout={target: [["bend", [25, 20, 60, 70]]]})
        config = self.root / "layout.json"
        config.write_text(json.dumps(recipe))
        pen = Path(run(*args, pen_layout=config)["path"]).parent
        manifest = json.loads((pen / "manifest.json").read_bytes())
        self.assertEqual(manifest["model"], "pen-trace-v1")
        self.assertEqual(manifest["donor_ids"]["bend"], data["training_ids"][donor][0])
        self.assertTrue((pen / "compare.html").is_file())
        recipe["parts"]["bend"][0] = target
        config.write_text(json.dumps(recipe))
        with self.assertRaisesRegex(ValueError, "unknown training donor"):
            run(*args, pen_layout=config)
        for change in [dict(writer_id="other"), dict(job="0"*32), dict(review="0"*32),
                       dict(revoked=True), dict(generate=False)]:
            local.write_text(json.dumps(dict(scoped, **change)))
            with self.assertRaises(ValueError):
                run(*args)
        local.write_text(json.dumps(scoped))
        self.auth.write_text(json.dumps(dict(self.permission, train=False)))
        with self.assertRaises(ValueError):
            run(*args)

    def test_style_learns_non_identity(self):
        from handwriting_factory.style_trial import fit, transform, dice
        from PIL import Image, ImageDraw
        pairs = []
        for x in (32, 48, 64):
            base = Image.new("L", (96, 96))
            ImageDraw.Draw(base).line([(20, 80), (x, 16), (75, 80)], 255, 5)
            pairs.append((base, [transform(base, (10, 1, 90))]))
        params, score = fit(pairs[:2])
        self.assertEqual(score, 1)
        test, (target,) = pairs[-1]
        self.assertGreater(dice(transform(test, params), target), dice(test, target))

    def test_style_rejects_cross_writer_and_duplicate_labels(self):
        from handwriting_factory.style_trial import run
        from unittest.mock import patch
        self.auth.write_text(json.dumps(dict(self.permission, train=True, train_reference="t",
                                             generate=True, generate_reference="g")))
        templates = self.root / "models" / "templates"
        templates.mkdir(parents=True)
        for name in ("0041", "0042"):
            (templates / (name + ".png")).write_bytes((self.dest / self.rows[0]["image"]).read_bytes())
        with patch("handwriting_factory.style_trial.ReviewedGlyphs") as cls:
            store = cls.return_value
            store.directory = self.dest
            store.characters.return_value = ("A", "B")
            for writer, error in [("other", "untrusted"), (self.writer, "different characters")]:
                store.find.side_effect = lambda c: [] if c == "D" else [
                    dict(self.rows[0], writer_id=writer, character=c, review="accepted")]
                with self.assertRaisesRegex(ValueError, error):
                    run(self.root, self.writer, self.job, "a"*32, "D")
