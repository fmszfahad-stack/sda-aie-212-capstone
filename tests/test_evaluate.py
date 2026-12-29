import unittest
import numpy as np
from src.evaluate import image_metrics, summarize


class EvaluateTests(unittest.TestCase):
    def test_miss_false_alarm_and_true_negative(self):
        shape=(6,6)
        mask=np.zeros(shape,dtype=bool)
        mask[1:3,1:4]=True
        missed=image_metrics([], [mask], [], shape)
        false=image_metrics([mask], [], [.8], shape)
        clean=image_metrics([], [], [], shape)
        hit=image_metrics([mask], [mask], [.9], shape)
        self.assertEqual(missed["image_mask_iou"],0)
        self.assertEqual(false["fp"],1)
        self.assertIsNone(clean["image_mask_iou"])
        self.assertTrue(clean["true_negative_image"])
        self.assertEqual(hit["image_mask_iou"],1)
        result=summarize([missed,false,clean,hit])
        self.assertEqual(result["mask_f1"],.5)
        self.assertEqual(result["negative_image_false_positive_rate"],.5)
        self.assertEqual(result["iou_images"],3)

    def test_duplicate_prediction_counted_once(self):
        mask=np.ones((4,4),dtype=bool)
        result=image_metrics([mask,mask],[mask],[.8,.5],(4,4))
        self.assertEqual((result["tp"],result["fp"],result["fn"]),(1,1,0))
        self.assertEqual(result["predicted_coverage_pct"],100)
