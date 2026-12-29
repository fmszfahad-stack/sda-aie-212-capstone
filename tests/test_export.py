"""Check the real exported contract when a checkpoint is available."""
import os
import unittest
from pathlib import Path


class ExportTests(unittest.TestCase):
    def test_actual_export_contract(self):
        path = Path(os.environ.get("ROADCHECK_ONNX_PATH", "artifacts/web-export/model.onnx"))
        if not path.exists():
            self.skipTest("Awaiting actual trained-model export")
        from src.export import inspect_contract
        metadata = inspect_contract(path)
        self.assertEqual(metadata["input_shape"], [1, 3, 640, 640])
        self.assertEqual(metadata["predictions_shape"][1], 5+metadata["prototypes_shape"][1])
