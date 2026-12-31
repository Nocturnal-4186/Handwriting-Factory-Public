import unittest

from handwriting_factory.general420 import split


class SplitTests(unittest.TestCase):
    def test_all_three_sets_are_disjoint(self):
        rows = [dict(char=c,page=pg,sample=[[i]],decision=kind)
                for i,(c,pg,kind) in enumerate([
                    ('甲',1,'user'),('乙',2,'user'),('丙',3,'screened'),
                    ('丁',2,'screened'),('乙',4,'screened'),('甲',5,'screened'),
                    ('戊',1,'screened')])]
        train,dev,test = split(rows,{'甲'},1,1)
        self.assertEqual([r['char'] for r in train],['丙'])
        self.assertEqual(dev,[rows[0]])
        self.assertEqual(test,[rows[1]])
        with self.assertRaises(ValueError):
            split(rows,{'甲'},1,2)

    def test_no_duplicate_pixels(self):
        rows = [dict(char=c,page=i,sample=[[1]],decision='user') for i,c in enumerate('甲乙丙')]
        with self.assertRaisesRegex(ValueError,'repeated crop'):
            split(rows,{'甲'},1,1)
