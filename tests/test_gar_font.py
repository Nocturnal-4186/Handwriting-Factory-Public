import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image, ImageDraw

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "optional PyTorch dependency")
class GarTests(unittest.TestCase):
    def test_pretrained_scope(self):
        from handwriting_factory.style_trial import permission, run
        with TemporaryDirectory() as tmp, patch("handwriting_factory.style_trial.authorize") as authorize:
            root = Path(tmp)
            src = root / "INPUT" / "test"
            src.mkdir(parents=True)
            authorize.return_value = root, None
            file = src / "authorization.json"
            file.write_text("{}")
            args = root, "test", "a"*32, "b"*32
            data = dict(writer_id="test", job=args[2], review=args[3], scope="local-pretrained",
                        train=True, generate=True, train_reference="t", generate_reference="g")
            path = root / "pretrained-permission.json"
            path.write_text(json.dumps(data))
            self.assertEqual(permission(*args, "AB", gar_font=True), (root, "t", "g"))
            for ink in [True, False]:
                with self.assertRaises(ValueError):
                    permission(*args, "AB", ink_net=ink)
            for change in [dict(scope="other"), dict(review="c"*32), dict(writer_id="x"),
                           dict(revoked=True), dict(generate=False)]:
                path.write_text(json.dumps(dict(data, **change)))
                with self.assertRaises(ValueError):
                    permission(*args, "AB", gar_font=True)
            path.write_text(json.dumps(data))
            file.write_text('{"train":false}')
            with self.assertRaises(ValueError):
                permission(*args, "AB", gar_font=True)
            with self.assertRaisesRegex(ValueError, "one model"):
                run(*args, ink_net=True, gar_font=True)

    def test_corrupt_checkpoint(self):
        from handwriting_factory.gar_font import load
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "models" / "gar44"
            folder.mkdir(parents=True)
            (folder / "generator_ckpt_pruned.pt").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load(Path(tmp))

    def test_shape_and_polarity(self):
        from handwriting_factory.gar_font import canonical, distance, tensor
        a = Image.new("L",(64,64))
        with self.assertRaises(ValueError):
            canonical(a)
        ImageDraw.Draw(a).line((10,32,51,32),255,4)
        x = tensor([a], torch.zeros(1))
        self.assertEqual(tuple(x.shape), (1,3,64,64))
        self.assertEqual(x[0,0,32,32],-1)
        self.assertEqual(x[0,0,0,0],1)
        canon = canonical(a)
        self.assertEqual(canon.size, (96,96))
        self.assertEqual(distance(canon,canon), 0)
        self.assertGreater(distance(canon,canonical(a.rotate(90))), 0)

    def test_readable_candidate_before_shape(self):
        from handwriting_factory.gar_font import rank_candidates, canonical
        a = Image.new("L", (64,64))
        ImageDraw.Draw(a).line((10,32,51,32),255,4)
        b = a.rotate(90)
        with patch("handwriting_factory.print_model.ChineseLines") as ocr:
            ocr.side_effect = [([["wrong", .99]], None), ([["x", .91]], None)]
            key, output, metrics = rank_candidates("x", canonical(a), {"direct":a, "lora60":b}, ocr)
        self.assertEqual(key, "lora60")
        self.assertEqual(output.tobytes(), canonical(b).tobytes())
        self.assertEqual(metrics["direct"]["distance"], 0)
