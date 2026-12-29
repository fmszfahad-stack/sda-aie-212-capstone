import unittest
import numpy as np
from src.metrics import box_iou, mask_scores, match_predictions, union_coverage


class MetricTests(unittest.TestCase):
    def test_overlap_and_empty_coverage(self):
        a = np.zeros((4, 4), bool)
        b = a.copy()
        a[0:2, 0:2] = True
        b[0:2, 1:3] = True
        self.assertEqual(mask_scores(a, b), (1/3, 1/2))
        self.assertEqual(union_coverage([a, b, a], (4, 4)), 37.5)
        self.assertEqual(union_coverage([], (4, 4)), 0)
        with self.assertRaises(ValueError):
            union_coverage([a], (3, 4))

    def test_one_to_one_matching(self):
        box = [0, 0, 10, 10]
        self.assertEqual(box_iou(box, box), 1)
        self.assertEqual(match_predictions([box, box], [box], [.2, .9]), [(1, 0, 1.0)])
        self.assertEqual(match_predictions([box], [], [.9]), [])
