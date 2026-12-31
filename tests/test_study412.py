import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(all(find_spec(k) for k in ('torch', 'torchvision', 'sklearn', 'cv2', 'pymupdf')),
                     'optional local SDT research dependencies')
class Study412Tests(unittest.TestCase):
    def test_same_ink_can_be_one_or_two_sweeps(self):
        from handwriting_factory.motion412 import crossing, sweep_profile
        path = np.array([[0, 0], [5, 0], [10, 0]])
        self.assertTrue(crossing(sweep_profile([path])))
        self.assertFalse(crossing(sweep_profile([path[:2], path[1:]])))
        np.testing.assert_allclose(sweep_profile([path]), sweep_profile([path*3+7]))

    def test_repeated_character_in_one_unseen_partition_is_ok(self):
        from handwriting_factory.study412 import check_split
        plan = dict(train=[['中', 4, [9]]], blind=[['外', 6, [1]], ['外', 7, [2]]])
        dev = [dict(char='天', page=2, paths=[2])]
        old = (set('天地'), {(2, 2), (1, 1)}, {1, 2})
        def run():
            check_split(plan, [dict(char='地', page=1)], dev, old, '天地中外')
        run()
        for bad in [['外', 2, [3]], ['外', 4, [1]], ['中', 6, [1]], ['天', 6, [1]]]:
            plan['blind'][0] = bad
            with self.assertRaises(ValueError):
                run()

    def test_equal_pixels_under_distinct_keys_block_reuse(self):
        from handwriting_factory.study412 import verify_crops
        with self.assertRaises(ValueError):
            verify_crops([dict(key='old', sample=[[0, 255]])],
                         [dict(key='new', sample=[[0, 255]])])

    def test_identical_greedy_outputs_do_not_get_extra_votes(self):
        from handwriting_factory.motion412 import unique
        path = [[[0, 0], [4, 3]]]
        good = dict(paths=path, confidence=.9)
        weak = dict(paths=[[[0, 0], [9, 9]]], confidence=0.)
        self.assertEqual(unique([weak, good, dict(good)]), [good])

    def test_each_character_has_one_validation_fold(self):
        from handwriting_factory.rank412 import cross_validate
        groups = {c:([dict(quality=.8), dict(quality=.5)], np.eye(2)) for c in '上下左右东西南北'}
        labels = {c:np.zeros((2, 11)) for c in groups}
        folds, decisions, trials = cross_validate(groups, labels)
        self.assertCountEqual(''.join(folds), groups.keys())
        self.assertEqual(set(decisions), set(groups))
        self.assertTrue(all(t['score'] == 0 for t in trials))
