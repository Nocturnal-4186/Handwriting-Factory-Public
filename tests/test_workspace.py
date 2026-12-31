import unittest
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import get_type_hints

from handwriting_factory import processing, ocr, glyphs, inference, rendering, font_export
from handwriting_factory.__main__ import initialize, ROOT


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / "pyproject.toml"
        self.config.write_bytes((ROOT / "pyproject.toml").read_bytes())

    def test_repeat_preserves_original(self):
        initialize(self.root)
        self.assertEqual({p.name for p in self.root.iterdir() if p.is_dir()},
                         {"INPUT", "PROCESSING", "OUTPUT", "ARCHIVE"})
        original = self.root / "INPUT" / "sample"
        original.write_bytes(b"original")
        initialize(self.root)
        self.assertEqual(original.read_bytes(), b"original")

    def test_conflict_before_creation(self):
        conflict = self.root / "ARCHIVE"
        conflict.write_bytes(b"existing")
        with self.assertRaises(ValueError):
            initialize(self.root)
        self.assertFalse((self.root / "INPUT").exists())
        self.assertEqual(conflict.read_bytes(), b"existing")

    def test_config_guard(self):
        data = self.config.read_bytes()
        for old, new in [(b"true", b"false"), (b"INPUT", b"../INPUT"), (b"OUTPUT", b"INPUT")]:
            self.config.write_bytes(data.replace(old, new))
            with self.assertRaises(ValueError):
                initialize(self.root)
            self.assertFalse((self.root / "PROCESSING").exists())

    @unittest.skipUnless(os.name == "nt", "Windows junction")
    def test_junction_rejected(self):
        target = self.root / "target"
        target.mkdir()
        subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", "INPUT", "target"],
                       cwd=self.root, check=True, capture_output=True)
        with self.assertRaises(ValueError):
            initialize(self.root)
        self.assertFalse((self.root / "PROCESSING").exists())

    def test_interfaces_resolve(self):
        for method in (processing.Preprocessor.prepare, ocr.Recognizer.recognize,
                       glyphs.GlyphStore.add, glyphs.GlyphStore.find, inference.Generator.generate,
                       rendering.Renderer.render, font_export.FontExporter.export):
            self.assertIn("return", get_type_hints(method))
