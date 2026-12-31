import unittest

from handwriting_factory.expand417 import partition


class HoldoutTests(unittest.TestCase):
    def test_exclude_page_and_glyph(self):
        rows = [dict(char=c,page=p,role=role,decision=decision,variant=i,sample=[[j]])
                for j,(c,p,role,decision,i) in enumerate([
                    ('甲',1,'dev','user',0), ('甲',2,'train','user',1),
                    ('乙',1,'train','user',0), ('丙',3,'dev','screened',0),
                    ('丁',4,'dev','user',0), ('戊',5,'train','user',0)])]
        train,test = partition(rows,'丁',1)
        self.assertEqual([v['char'] for v in test],['甲'])
        self.assertEqual([v['char'] for v in train],list('丙丁戊'))
        with self.assertRaises(ValueError):
            partition(rows,'丁',2)
