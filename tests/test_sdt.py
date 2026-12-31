import unittest
from importlib.util import find_spec
import numpy as np


@unittest.skipUnless(all(find_spec(k) for k in ("torch", "torchvision", "pymupdf", "cv2")),
                     "optional SDT research dependencies")
class TestSDT(unittest.TestCase):
    def test_stroke_boundaries(self):
        from handwriting_factory.sdt_trial import sequence, unpack
        paths = [[[1,1],[2,3],[3,4]], [[3,0],[3,2],[4,3]]]
        seq = sequence(paths)
        self.assertEqual(seq[:,3].sum(),2)
        out = unpack(np.vstack((seq[1:], [0,0,0,0,1], [8,9,1,0,0])))
        self.assertEqual(len(out),2)
        self.assertTrue(np.allclose(out[0][0],[0,0]))
        self.assertFalse(np.allclose(out[0][-1],out[1][0]))

    def test_paint_order(self):
        from handwriting_factory.sdt_samples import path_centers
        path = {"items":[("l",(1,2),(3,4)),("l",(3,4),(1,2)),("l",(8,2),(10,4))]}
        np.testing.assert_equal(path_centers(path),[[2,3],[9,3]])

    def test_isolation(self):
        from handwriting_factory.sdt_trial import select, fixed_groups
        rows = [dict(char=chr(0x4e00+i),role="train",score=.95) for i in range(20)]*6
        rows += [dict(char="字",role="test",score=1),dict(char="样",role="dev",score=1),
                 dict(char="另",role="train",score=.6)]
        picks = select(rows)
        self.assertEqual(len(picks),80)
        self.assertFalse(set("字样另")&{r["char"] for r in picks})
        for indices in fixed_groups(picks):
            self.assertEqual(len({picks[i]["char"] for i in indices}),15)

    def test_dev_ranking(self):
        from handwriting_factory.sdt_report import rank
        good = dict(stats=dict(correct=6,mean=[.72,.08]))
        worse = dict(stats=dict(correct=6,mean=[.62,.17]))
        self.assertGreater(rank(good),rank(worse))

    def test_no_image_needed_to_select(self):
        from handwriting_factory.sdt_trial import infer
        import torch
        class Dummy:
            def inference(self,style,content,max_len):
                return torch.tensor([[[1.,1.,0.,1.,0.],[0.,0.,0.,0.,1.]]])
        out = infer(Dummy(),torch.zeros(2,1,64,64),[[0],[1]],None,"字",lambda im:[("字",.9)])
        self.assertEqual(out["字"]["ocr"],"字")
        self.assertEqual(len(out["字"]["paths"]),1)

    def test_guided_prototype_keeps_modal_path_count(self):
        from handwriting_factory.sdt_guided import prototype
        paths = [[[1,1],[1,3],[2,4]],[[1,2],[3,2],[4,3]]]
        examples = [dict(key=str(i),points=paths[:n]) for i,n in enumerate([2,2,1])]
        seq,keys = prototype(examples)
        self.assertEqual(keys,["0","1"])
        self.assertEqual(seq[:,3].sum(),2)

    def test_reject_misread_candidate(self):
        from handwriting_factory.sdt_ensemble import choose
        image = np.full((64,64),255,np.uint8)
        image[10:45,23:26] = 0
        bad = dict(confidence=0.,img=image,paths=[1,2,3])
        good = dict(confidence=.85,img=image,paths=[1])
        self.assertIs(choose([bad,good],[]),good)
