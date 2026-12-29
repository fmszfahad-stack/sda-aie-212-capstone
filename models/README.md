# Model checkpoints

The three `best.pt` checkpoints are fine-tuned Ultralytics YOLO11n-seg models, provided under AGPL-3.0. Each folder contains the actual training run settings, selected confidence and checkpoint checksum. Only Model 1 is deployed in the browser.

| Experiment | Path | SHA-256 |
|---|---|---|
| Model 1 (selected) | `model1/best.pt` | `bb5039d4a9a124c5fcd15a8349478c10fabd1234e64ce3ad7f74591c5e326bc8` |
| Model 2 | `experiment-2/best.pt` | `7fd1fb0ff1e1447105390b22db71c1a495bf65504e24c334921ebd58c966ca2c` |
| Model 3 | `experiment-3/best.pt` | `d3433d98978931b39ca50c28e4d8305c9947a98375b0e6e4b32e09b8a9f28aa5` |

Model 1's validated ONNX export with sanitized description metadata is `../web/public/models/model.onnx`, SHA-256 `76acb0aaaac024a75b1320d62fad260379a550b82a173dfd9b11fbe57d833982`; size 11,582,821 bytes. The inference contract is stored in `metadata.json` beside the ONNX model. Export source is `src/deploy.py`. The model weights and selected operating point allow inference without the training datasets. See [model card](../MODEL_CARD.md), [evaluation](../reports/results.md), and [license](../LICENSING.md).

The public copies have sanitized path metadata, with untouched model tensors. [Original-to-public checksum mapping](../reports/model-privacy-mapping.json) associates historical evaluation reports with these release files.

