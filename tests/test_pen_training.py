import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(k) for k in ("torch", "torchvision", "cv2", "pymupdf")),
                     "optional SDT dependencies")
class PenTrainingTests(unittest.TestCase):
    def test_padding_after_first_end_has_no_gradient(self):
        import torch
        from handwriting_factory.sdt_trial import trajectory_loss
        logits = torch.zeros((1, 4, 123), requires_grad=True)
        target = torch.tensor([[[1., 2., 1., 0., 0.], [-1., 1., 0., 1., 0.],
                                [0., 0., 0., 0., 1.], [0., 0., 0., 0., 1.]]])
        loss = trajectory_loss(logits, target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertLess(logits.grad[0, 2, 2].item(), 0.)
        self.assertEqual(logits.grad[0, 3].abs().sum().item(), 0.)
        self.assertAlmostEqual(loss.item(), trajectory_loss(logits[:, :3], target[:, :3]).item())

    def test_single_segment_and_initial_dot_round_trip(self):
        from handwriting_factory.sdt_trial import sequence, unpack

        line = sequence([[[0, 0], [4, 0]]])
        self.assertAlmostEqual(float(line[1, 0]), 12**.5, places=5)
        trace = sequence([[[1, 1]], [[0, 2], [3, 2]]])
        parts = unpack(trace[1:])
        self.assertEqual(len(parts), 2)
        self.assertTrue((parts[0] == 0).all())
        self.assertLess(parts[1][0, 0], 0)

    def test_lift_supervision_ignores_coordinates_and_end_padding(self):
        import torch
        from handwriting_factory.sdt_trial import lift_loss

        target = torch.tensor([[[0., 9., 1., 0., 0.],
                                [8., 0., 0., 1., 0.],
                                [0., 0., 0., 0., 1.]]])
        logits = torch.tensor([[[9., -9., -9.], [-9., 9., -9.], [9., 0., -9.]]])
        self.assertLess(lift_loss(logits, target).item(), .001)
        self.assertGreater(lift_loss(logits.flip(2), target).item(), 1.)
