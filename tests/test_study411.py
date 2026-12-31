import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(all(find_spec(k) for k in ('sklearn','torch','torchvision','cv2','pymupdf')), 'research stack')
class StudyTests(unittest.TestCase):
    def setUp(self):
        self.split = dict(train=[['中',1,[1,2]]], dev=[['开',2,[2]]],
                          blind=[['新',3,[4]],['新',3,[5]]])

    def check(self, seen='', used=()):
        from handwriting_factory.study411 import validate
        validate(self.split, seen, used, '中开新')

    def test_allowed_repeated_sources_for_one_character(self):
        self.check('中')

    def test_unseen(self):
        with self.assertRaises(ValueError):
            self.check('新')
        self.split['dev'] = [['新',2,[2]]]
        with self.assertRaises(ValueError):
            self.check()

    def test_path_isolation(self):
        with self.assertRaises(ValueError):
            self.check(used={(1,1)})
        self.split['blind'] = [['新',1,[2,3]]]
        with self.assertRaises(ValueError):
            self.check()

    def test_motion(self):
        from handwriting_factory.pen411 import habit
        single = np.array([[0,0],[12,9],[8,12],[6,0]])
        h = habit([single])
        g = habit([single[:2],single[2:]])
        self.assertEqual(h[0],1)
        self.assertEqual(g[0],2)
        self.assertGreater(h[1],g[1])
        self.assertAlmostEqual(g[18:].sum(),2.)
        np.testing.assert_allclose(h,habit([single*2+5]))

    def test_pool_stays_serializable(self):
        from handwriting_factory.pen411 import learn, prepare, predict, digest
        from handwriting_factory.sdt_samples import raster
        pts = np.array([[1,2],[7,8],[4,6]])
        data = dict(char='中',points=[pts])
        table = {'中':raster([pts])}
        pool = {'中':[dict(family=k,confidence=1.,paths=[pts.tolist()]) for k in ('old','new')]}
        before = digest(pool)
        prep = prepare(pool, learn([data],table), table)
        self.assertEqual(before, digest(pool))
        self.assertEqual(predict(prep,'baseline')['中']['family'],'old')
        self.assertEqual(predict(prep,[.1,.2,[.2]*5])['中']['family'],'new')

    def test_macro(self):
        from handwriting_factory.pen411 import average
        np.testing.assert_allclose(average({'甲':[1.,.5],'乙':[0.,1.]}),[.5,.75])


    def test_link_identity_and_rejection(self):
        from handwriting_factory.links411 import original, apply_one
        from handwriting_factory.ink48 import dense
        points = [[[0,0],[6,7],[2,11]]]
        v = dict(paths=points,ocr='中')
        ps = dense(points)
        prep = (ps, [np.ones(len(ps[0]))], [], np.zeros((10,2)), 2.)
        before = original(v)
        after = apply_one('中',v,prep,[1,.5,.4],lambda _:[])
        self.assertTrue(after['reverted'])
        np.testing.assert_array_equal(before['img'],after['img'])

    def test_review_drops_same_source_in_both_versions(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from handwriting_factory.review411 import reviewed, digest, mask
        from handwriting_factory.factory import save
        item = dict(paths=[[[0,0],[6,7],[2,11]]],ocr='中')
        ref = dict(char='中',points=item['paths'],sample=mask(item).tolist())
        report = dict(refs=[ref,dict(ref,char='乙')])
        versions = {k:{'中':item,'乙':item} for k in ('base','selected')}
        with TemporaryDirectory() as directory:
            path = Path(directory)
            save(path/'exclude-review.json',dict(results=digest(report),omit={'1':'wrong'}))
            result, filtered = reviewed(path,report,versions)
            self.assertEqual(len(result['refs']),1)
            for k in versions:
                self.assertEqual(list(filtered[k]),['中'])
                self.assertEqual(result['scores'][k]['中'][1],1.)
            self.assertIn('乙',versions['base'])
