# Dataset card

## Primary data

**pothole-detection** by potdet, Roboflow Universe. The [project page](https://universe.roboflow.com/potdet/pothole-detection-o4ys9) lists CC BY 4.0, and the saved audit identifies source version 2. The exported `README.roboflow.txt` instead uses a local `v1` label dated December 29, 2026, reports 542 images, and states no augmentation was applied during that export. Confirm exact source lineage and permissions before publicly redistributing any individual samples. Preserve the downloaded archive in Drive.

| Initial automated audit | Observed |
| --- | --- |
| Images with valid polygon rows | 542 |
| Original train / val / test | 380 / 109 / 53 |
| Dimensions | 640 × 640 |
| Empty or missing polygon labels | 0 |
| Roboflow filename families | 59 |
| Families spanning published splits | 51 |
| Exact duplicate image pairs | 3 (all differing label hashes) |

The filename prefixes identify potential source-image lineages, not verified camera sessions. The initial audit does not establish visual label correctness. The high level of filename overlap means the published split cannot be used unchanged. The final release groups filename families, byte matches, visual fingerprint candidates including rotations/flips, and known scenes before allocation. Perceptual hashing is heuristic, and residual unknown scene leakage is possible.

Class 0 is `pothole`. Review the visible abnormal pavement boundary, check missed or merged potholes, verify ambiguous patches and exclude unsupported or uncertain labels with reasons. The saved audit and contact sheets remain in Drive. The raw 542 items are positive-labeled, so the primary release cannot characterize false positives on fully clear images.

## Separate clear-road data

HRP4K-derived 19-image evaluation set (see [attribution and review](reports/negative_sources.md)). It uses no training or validation data, and every retained image has an empty annotation and a recorded visual review. It is not representative of all regions or conditions.

## Release and publication

The audited releases and independent datasets were frozen before training and remain with the team. The release candidate includes no raw dataset archives or private annotations. The three final model checkpoints and Model 1 ONNX export are proposed for AGPL-3.0 distribution. The individually attributed CC BY 4.0 examples are in [examples](examples/ATTRIBUTION.md). See [licensing review](LICENSING.md) for the verified publisher terms and outstanding primary-image ownership uncertainty.
