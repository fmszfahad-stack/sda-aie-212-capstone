import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.data import sha256
from src.predict import predict_image


class TensorFixture:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def tolist(self):
        return self.values.tolist()

    def numpy(self):
        return self.values


class PredictionTests(unittest.TestCase):
    def test_prediction_output_for_one_and_zero_masks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root/"road.png"
            Image.new("RGB",(10,8),"grey").save(image)
            weights = root/"best.pt"
            weights.write_bytes(b"synthetic checkpoint identity")
            settings = dict(checkpoint_sha256=sha256(weights),image_size=640,
                            operating_point={"confidence":.25,"nms":.6})
            (root/"selection.json").write_text(json.dumps(settings))
            mask = np.zeros((8,10),bool)
            mask[0:2,0:4] = True
            for count in (1,0):
                prediction = SimpleNamespace(
                    boxes=SimpleNamespace(conf=TensorFixture([.8] if count else []),
                                          xyxy=TensorFixture([[0,0,4,2]] if count else [])),
                    masks=SimpleNamespace(data=TensorFixture([mask])) if count else None)
                model = SimpleNamespace(predict=lambda **kwargs:[prediction])
                with patch("src.predict.load_model",return_value=model):
                    report=predict_image(image,weights,root/f"out-{count}")
                self.assertEqual(report["count"],count)
                self.assertEqual(report["image_pixel_coverage_pct"],10*count)
                self.assertTrue(Path(report["overlay"]).exists())
                self.assertTrue((root/f"out-{count}"/"prediction.json").exists())
