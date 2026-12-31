import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "optional PyTorch dependency")
class InkTests(unittest.TestCase):
    def test_skeleton_and_reference_response(self):
        from PIL import Image, ImageDraw
        from handwriting_factory.ink_net import skeleton, InkNet, generate
        from handwriting_factory.glyph_job import sha
        import numpy as np

        def cross(width):
            im = Image.new("L", (96, 96))
            draw = ImageDraw.Draw(im)
            draw.line((20, 48, 76, 48), 255, width)
            draw.line((48, 20, 48, 76), 255, width)
            return im

        line = skeleton(cross(7))
        self.assertEqual(line[48, 48], 1)
        self.assertLess(line.sum(), 130)
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            path = root / "models" / "ink-net-v1"
            path.mkdir(parents=True)
            torch.manual_seed(3)
            weights = path / "weights.npz"
            np.savez(weights, **{k:v.numpy() for k,v in InkNet().state_dict().items()})
            meta = dict(version=path.name, sha256=sha(weights.read_bytes()), steps=1, characters="A")
            (path / "model.json").write_text(json.dumps(meta))
            def trial(width):
                return generate(root, {"A": (cross(4), [cross(width)])}, {"B": cross(5)})
            a, info = trial(2)
            b, other = trial(8)
            self.assertEqual(info["pretrain_overlap"], [])
            self.assertNotEqual(info["style"], other["style"])
            self.assertNotEqual(a["B"].tobytes(), b["B"].tobytes())
            self.assertEqual(sha(weights.read_bytes()), meta["sha256"])
            weights.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "checksum"):
                trial(4)

    def test_scoped_permission(self):
        from handwriting_factory.style_trial import permission, run
        with TemporaryDirectory() as tmp, patch("handwriting_factory.style_trial.authorize") as auth:
            root = Path(tmp)
            src = root / "INPUT" / "test"
            src.mkdir(parents=True)
            auth.return_value = root, None
            file = src / "authorization.json"
            file.write_text("{}")
            args = root, "test", "a"*32, "b"*32
            data = dict(writer_id="test", job=args[2], review=args[3], characters="AB",
                        train=True, generate=True, train_reference="t", generate_reference="g")
            (root / "ink-permission.json").write_text(json.dumps(data))
            self.assertEqual(permission(*args, "AB", True), (root, "t", "g"))
            for chars, ink in [("C", True), ("AB", False), (None, True)]:
                with self.assertRaises(ValueError):
                    permission(*args, chars, ink)
            with self.assertRaises(ValueError):
                run(*args, pen_layout=root, ink_net=True)
            file.write_text('{"train":false}')
            with self.assertRaises(ValueError):
                permission(*args, "AB", True)
