import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(all(find_spec(k) for k in ('torch','torchvision','sklearn','cv2','pymupdf')),
                     'optional SDT dependencies')
class Study413Tests(unittest.TestCase):
    def setUp(self):
        from handwriting_factory.motion412 import measured
        self.item = measured(dict(paths=[[[0, 0], [4, 9]], [[5, 1], [7, 8]]],
                                  confidence=.91, quality=.8, agreement=.75, ocr='手'))

    def test_reshape_preserves_pen_lifts_and_input(self):
        from handwriting_factory.brush413 import reshape
        paths = reshape(self.item, .85, -.1)
        self.assertEqual(list(map(len, paths)), [2, 2])
        np.testing.assert_allclose(paths[0][-1], [2.5, 9])
        self.assertEqual(self.item['paths'][0][-1], [4, 9])

    def test_local_ink_preserves_separate_strokes(self):
        from handwriting_factory.brush413 import ink, nib, render
        class Pen:
            def predict(self, features):
                return np.linspace(1, 2.4, len(features))
        strokes = nib(self.item['paths'], Pen())
        self.assertEqual(len(strokes), 2)
        self.assertGreater(strokes[1][-1, 2], strokes[0][0, 2])
        thin = render(strokes, .7)
        self.assertGreater(ink(thin), 0)
        self.assertLess(ink(thin), ink(render(strokes, 1.)))

    def test_shorter_requires_similar_confidence_and_consensus(self):
        from handwriting_factory.brush413 import shorter
        a = self.item
        b = dict(a, habit=a['habit'].copy(), quality=.79)
        b['habit'][2] *= .75
        self.assertEqual(shorter([a, b], 0, .2), 1)
        self.assertEqual(shorter([a, b], 0, 0.), 0)
        for changed in [dict(b, confidence=.8), dict(b, agreement=.6)]:
            self.assertEqual(shorter([a, changed], 0, .32), 0)

    def test_recognition_failure_restores_original_pixels_and_paths(self):
        from handwriting_factory.brush413 import apply
        class Pen:
            def predict(self, features):
                return np.ones(len(features))
        reads = iter(['毛', '手'])
        v = apply({'手':([self.item], None)}, {'手':0}, Pen(),
                  lambda _: [(next(reads), .9)], [0., .9, 0., .8], {})['手']
        self.assertTrue(v['fallback'])
        self.assertEqual(v['ocr'], '手')
        self.assertEqual(v['paths'], self.item['paths'])
        np.testing.assert_array_equal(v['img'], self.item['img'])

    def test_metrics_average_multiple_samples_within_character(self):
        from handwriting_factory.brush413 import evaluate, ink
        a = self.item
        rows = [dict(char='手', points=a['paths'], sample=image)
                for image in (a['img'], np.full_like(a['img'], 255))]
        m = evaluate({'手':a}, rows)['手']
        self.assertAlmostEqual(m[11], ink(a['img'])/2)
        self.assertAlmostEqual(m[12], 0.)
        self.assertAlmostEqual(m[13], 2*m[14])

    def test_fresh_pages_and_fresh_characters_both_required(self):
        from handwriting_factory.study413 import check_fresh
        train = [dict(char='笔', page=2, paths=[1])]
        dev = [dict(char='迹', page=3, paths=[2])]
        history = (set('旧笔迹'), {(1, 5)}, {1})
        def check(*entries):
            check_fresh(entries, train, dev, history, '新旧笔迹')
        check(['新',4,[1]], ['新',5,[1]])
        for c, p in [('旧',4),('笔',4),('迹',4),('新',1),('新',2),('新',3)]:
            with self.assertRaises(ValueError):
                check([c,p,[4]])
        with self.assertRaises(ValueError):
            check(['新',4,[1]], ['新',4,[1]])

    def test_mismatched_bank_rejected(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from handwriting_factory.eval413 import banks, digest, save
        manifest = dict(writer='a', plan=dict(blind=[['手', 1, [10]]]))
        bank = dict(writer='a', origin='generated', family='prior',
                    manifest=digest(manifest), results={'手':[]})
        for bad in (dict(writer='b'), dict(origin='real'), dict(family='adapted'),
                    dict(manifest='old'), dict(results={'毛':[]})):
            with TemporaryDirectory() as tmp:
                path = Path(tmp)
                save(path/'prior.json', dict(bank, **bad))
                with self.assertRaises(ValueError):
                    banks(path, manifest)
