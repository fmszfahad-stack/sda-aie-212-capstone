# RoadCheck AI — evaluation and deployment results

Three fine-tuning experiments were completed in Google Colab GPU using Ultralytics 8.3.159 and one nano segmentation architecture, YOLO11n-seg. The student selected Model 1 for the final website. The original training artifacts and independent datasets remain preserved privately. All results below are from saved experiment reports or actual deployment checks.

## Dataset quality and split

The automated audit covered 542 Roboflow 640 × 640 polygon-labeled images: 380 originally training, 109 validation and 53 test. It found 59 candidate source-name families (51 crossing the original split), 539 unique byte hashes and three exact duplicate pairs with conflicting annotation hashes. Group-aware allocation used filename families, exact and transformed-image fingerprint matches and manual review. Four images were excluded. The retained labels include explicitly reviewed and structurally valid unreviewed annotations.

| Frozen release | Training | Validation | Independent test |
|---|---:|---:|---:|
| Model 1 and 2, primary r1 | 376 | 108 | 54 |
| Model 3, r2 | 416 | 123 | 54 |

R1 retains 36, nine and five related groups per split, respectively. The manual review records cover 28 training, seven validation and nine test images. R2 adds 40 training and 15 validation clean-road images sourced from the distinct official HRP4K splits. The team visually reviewed 79 development candidates, rejected 24 and used individually verified empty labels for the retained 55. Transformed perceptual hash checks did not find a match at Hamming distance ≤5 against the primary audit, the held-out clean images or each other. Similarity checks are heuristic. The 54-photo test was preserved and the separate 19 verified clean-road photo test was never used for training or confidence selection. The HRP4K source [attribution and licensing](../LICENSING.md) describe access terms.

The two primary release manifest SHA-256 values are stored in each run configuration. Frozen manifests and the source images remain with the team. The primary release hash is `52d68a058d3dbf478405db0ce9f84d8373fd8050c4e1d42df9e41dd0025e71cc`; the updated release hash is `ad9cd8a04cae0b0011bbf49fd968b67fb9a54bbbef94def173c2912e489863f4`.

## Training and validation

All experiments started from `yolo11n-seg.pt`, 640-pixel input, batch size 8, seed 212, Tesla T4 and NMS IoU 0.6. The same confidence candidates 0.15, 0.25, 0.35, 0.50 were considered on validation only, with the selected point maximizing mask F1. No test tuning was used.

| Metric / setting | Model 1 | Model 2 | Model 3 |
|---|---:|---:|---:|
| Epoch budget | 20 | 50 | 20 |
| Actual epochs | 17 | 48 | 13 |
| Peak epoch-log mask mAP50–95 | 26.58% | 24.02% | 28.45% |
| Selected confidence | 0.15 | 0.35 | 0.35 |
| Validation precision at selected threshold | 63.13% | 64.96% | 76.51% |
| Validation recall at selected threshold | 49.78% | 39.21% | 50.22% |
| Validation mask F1 at selected threshold | 55.67% | 48.90% | 60.64% |

The mixed validation set in Model 3 differs from the Model 1/2 validation set. Higher mixed-set validation F1 did not translate to higher independent pothole segmentation performance. Exact selection sweeps are supplied alongside [each checkpoint](../models/README.md) and the [saved epoch CSVs](evidence/).

## Independent evaluation

Predictions are matched one-to-one against instance reference masks at IoU ≥0.50. AP is calculated over confidence-ranked instances. The validation-selected confidence and NMS are used for counts, precision, recall, F1, per-image union-mask IoU and coverage. The clear-road evaluation counts any predicted pothole as a false detection.

| Metric | Model 1 | Model 2 | Model 3 |
|---|---:|---:|---:|
| Primary test photos | 54 | Not evaluated | 54 |
| True positives | 23 | — | 17 |
| False positives | 73 | — | 46 |
| False negatives | 31 | — | 37 |
| Precision | 23.96% | — | 26.98% |
| Recall | 42.59% | — | 31.48% |
| Mask F1 | 30.67% | — | 29.06% |
| Mask mAP50 | 39.43% | — | 23.90% |
| Mask mAP50–95 | 20.54% | — | 12.19% |
| Mean image mask IoU | 30.07% | — | 26.36% |
| Image coverage MAE (percentage points) | 12.07 | — | 7.36 |
| Clear-road test photos | 19 | Not evaluated | 19 |
| False detections on clear photos | 35 | — | 0 |
| Clear photos with false detection | 15/19 (78.95%) | — | 0/19 (0%) |

Actual saved reports: [Model 1 primary](evidence/model1-test.json), [Model 1 clear-road](evidence/model1-negative.json), [Model 3 primary](evidence/model3-test.json), [Model 3 clear-road](evidence/model3-negative.json). Model 2's independent metrics are unavailable and have not been estimated.

## Error analysis and final selection

Model 1 had better independent mask AP and recall than Model 3, and stronger validation F1 than Model 2 on the same validation set. Model 3's background negatives substantially reduced false alarms but increased missed potholes. Model 1 was chosen by the student for a demonstration emphasizing pothole segmentation. Both prior alternatives remain documented. This choice comes with a high false-alarm rate, and the interface explicitly warns about it.

Observed false predictions include painted lane markings and vegetation, while some labeled defects were fragmented or missed. One related test group contained 29 of the 54 test images and contributed 41 of the 73 false positives. This limits generalization claims. A new, separately attributed Bengaluru road photograph gives one predicted region (31.9% confidence and 3.67% coverage); the visible damaged area is outlined, but the photo lacks an independently annotated mask reference. The [clear-road example](../examples/clear-road-false-positive-prediction.jpg) produces one false detection (21.4% confidence and 0.14% pixel coverage). A [second clear-road example](../examples/clear-road-zero-prediction.jpg) produces zero.

## Local deployment verification

The selected original best checkpoint and copy had matching SHA-256. Fresh Python processes produced actual positive and zero-detection results and rejected invalid input. The selected model exported as FP32 ONNX, opset 17, fixed `[1,3,640,640]` RGB input, `[1,37,8400]` predictions and `[1,32,160,160]` mask prototypes. Size 11,582,870 bytes (11.05 MiB). Export SHA-256 `5c24db860978b36deb40c32a3e0e4ea8c9f956bfd900c6701efd20989fa31d69`. No model optimization or retraining was performed.

On six private validation photos and two licensed clear-road test photos, PyTorch and ONNX Runtime CPU matched all eight detection counts, instance mask IoU 1.0 and zero coverage difference. The original compiled web build matched eight counts and union masks at IoU 1.0 (empty-empty equal). It accepted drag-and-drop, rejected invalid files, displayed zero detections, downloaded results and responded on mobile. All external network requests were blocked during the browser test. Original local timing on AMD Ryzen 5 3600 CPU:

| Runtime | Median | 95th percentile |
|---|---:|---:|
| PyTorch CPU | 103 ms | 389 ms |
| ONNX Runtime CPU | 81 ms | 379 ms |
| ONNX Runtime Web WASM | 436 ms | 553 ms |

Python time includes decoding, preprocessing, inference and mask reconstruction; browser time includes preprocessing, inference and mask reconstruction after one warmup. Sample size eight. Public numerical summaries: [Python parity](evidence/python-parity.json), [browser parity](evidence/browser-parity.json), [standalone check](evidence/standalone-report.json) and [JPEG check](evidence/actual-jpeg-check.json). Private parity inputs are excluded from the public submission. The three licensed public examples and predictions can be reproduced without access to Drive.

The publication-ready site uses the same model hash and WASM-only ONNX Runtime Web. It was built from the pinned lockfile and served locally under `/sda-aie-212-capstone/`, the intended GitHub Pages subpath. All eight private-reference detection counts and union masks matched again (union-mask IoU 1.0, median inference 426.5 ms, 95th percentile 503 ms). The three final public JPEGs matched their Python counts (one, one, zero) and passed the coverage and confidence tolerances. The Bengaluru input gave 3.67% Python coverage and 3.68% browser coverage. No external requests, missing assets or page errors were recorded. See [Pages parity](evidence/pages-parity-summary.json) and [public subpath verification](evidence/pages-subpath.json). All 17 Python tests and four JavaScript tests passed from the release checkout, and the public Colab code cells passed syntax checks. The [live Pages verification](evidence/pages-hosted.json) passed after publication: detection counts 1, 1 and 0; coverage 3.68%, 0.14% and 0%; inference times 508, 594 and 454 ms respectively. No external requests, missing assets or page errors were recorded.

Before publication, path metadata was sanitized in the released copies. Historical hashes above identify the unchanged original experiment evidence. See [privacy review](privacy.md) and [original-to-public checksums](model-privacy-mapping.json). The sanitized Model 1 was retested successfully on the three public photos without external requests.
