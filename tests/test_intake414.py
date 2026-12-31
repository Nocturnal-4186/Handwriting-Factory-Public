from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(all(find_spec(k) for k in ('torch','torchvision','sklearn','cv2','pymupdf')),
                     'optional SDT dependencies')
class ReviewTests(unittest.TestCase):
    def setUp(self):
        from handwriting_factory.intake414 import digest, identity
        self.row = dict(char='旧',page=1,paths=[1],score=1.,sample=[[1]])
        self.key = identity(self.row)
        self.info = dict(id=self.key,role='train',source=digest(self.row),page=1,
                         original='旧',votes=[['旧',1.]]*3)
        self.rows = {self.key:('train',self.row)}
        self.audit = dict(writer='a',pdf='one',records=[self.info])
        self.item = dict(id=self.key,source=self.info['source'],action='confirm',char='新')
        self.packet = dict(audit=digest(self.audit),origin='user',decisions=[self.item])

    def test_perfect_geometry_is_not_recognition(self):
        from handwriting_factory.intake414 import classify
        for vote in (['新',1.],['旧',.979],['',0.],['旧',float('nan')]):
            record = dict(self.info,votes=self.info['votes'][:2]+[vote])
            result, = classify([record],self.rows,{self.key},{})
            self.assertEqual(result['status'],'pending')
            self.assertIsNone(result['char'])

    def test_unreviewed_new_sample_is_pending_even_with_high_scores(self):
        from handwriting_factory.intake414 import classify
        result, = classify([self.info],self.rows,set(),{})
        self.assertEqual(result['status'],'pending')

    def test_human_overrides_candidate_without_changing_archived_row(self):
        from handwriting_factory.intake414 import classify,validate_decisions
        decisions = validate_decisions(self.audit,self.packet)
        result, = classify([self.info],self.rows,{self.key},decisions)
        self.assertEqual((result['status'],result['char']),('user','新'))
        self.assertEqual(self.row['char'],'旧')
        result, = classify([self.info],self.rows,{self.key},{self.key:None})
        self.assertEqual(result['status'],'rejected')

    def test_review_cannot_migrate_to_other_people_pages_or_hashes(self):
        from handwriting_factory.intake414 import validate_decisions
        for audit in (dict(self.audit,writer='b'),dict(self.audit,pdf='two')):
            with self.assertRaises(ValueError):
                validate_decisions(audit,self.packet)
        for items in ([],[self.item]*2,[dict(self.item,source='bad')],[dict(self.item,id='2:1')],
                      [dict(self.item,char='两个')],[dict(self.item,action='guess')]):
            with self.assertRaises(ValueError):
                validate_decisions(self.audit,dict(self.packet,decisions=items))

    def test_same_label_on_another_page_is_not_corrected_by_association(self):
        from handwriting_factory.intake414 import classify,identity,digest
        row = dict(self.row,page=2)
        key = identity(row)
        info = dict(self.info,page=2,id=key,source=digest(row))
        rows = dict(self.rows)
        rows[key] = ('train',row)
        a,b = classify([self.info,info],rows,set(),{self.key:'新'})
        self.assertEqual((a['char'],b['char']),('新',None))

    def test_new_batch_rejects_overlapping_paths(self):
        from handwriting_factory.intake414 import check_paths
        row = dict(self.row,paths=[2])
        check_paths(self.rows,[row])
        for items in ([dict(row,paths=[1,2])],[row,row],[dict(row,paths=[3,2])],[]):
            with self.assertRaises(ValueError):
                check_paths(self.rows,items)

    def test_training_omits_pending_rejected_and_correction_peers(self):
        from handwriting_factory.intake414 import split
        rows,records={},[]
        for i in range(22):
            row = dict(self.row,char=chr(0x4e00+i),page=i+1,sample=[[i]])
            rows[str(i)]=('train',row)
            records.append(dict(id=str(i),char=row['char'],original=row['char'],
                                page=i+1,status='screened',role='train'))
        records[0].update(char=records[1]['char'],status='user')
        records[2].update(page=1)
        records[3].update(status='pending')
        records[4].update(status='rejected')
        records[5].update(role='dev')
        train,refs=split(records,rows)
        self.assertEqual(len(train),16)
        self.assertEqual(refs[0]['char'],records[1]['char'])
        self.assertTrue(all(int(r['source_id'])>=6 for r in train))

    def test_legacy_index_blocks_unreviewed_reload(self):
        from handwriting_factory.sdt_trial import index_data
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'eval414').mkdir()
            with patch('handwriting_factory.sdt_trial.source',return_value=(root/'eval45',unittest.mock.Mock())):
                with self.assertRaisesRegex(ValueError,'quarantined'):
                    index_data('a')
