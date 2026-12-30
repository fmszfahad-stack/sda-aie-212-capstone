# RoadCheck AI — Pothole instance segmentation

RoadCheck AI takes a road photograph and predicts individual pothole masks. The original image, segmentation overlay, predicted count, confidence and visible pixel coverage support human inspection. The lightweight model runs locally in a browser through ONNX Runtime Web.

[Project brief](https://github.com/snow10100/sda-aie-212/blob/main/Computer-Vision-Capstone.md) · [Find datasets and models](RESOURCES.md) · [Optional AI prompt](RESOURCES.md#optional-prompt-for-an-ai-agent)

## Team

Team repository: [sda-aie-212-capstone](https://github.com/fmszfahad-stack/sda-aie-212-capstone).

| Team member | GitHub |
| --- | --- |
| فهد الزهراني | [fmszfahad-stack](https://github.com/fmszfahad-stack) |
| عبدالرحمن العامري | [itisabdulrahmann](https://github.com/itisabdulrahmann) |
| عبدالعزيز البقمي | [aboqami7](https://github.com/aboqami7) |
| محمد العنزي | [mo7mads-oss](https://github.com/mo7mads-oss) |
| مستور القرني | [Mastourqa](https://github.com/Mastourqa) |

## Example

| Input | Model prediction | What the answer means |
| --- | --- | --- |
| [![Road pothole in Bengaluru](examples/pothole-road.jpg)](examples/pothole-road.jpg) | [![Actual segmentation](examples/pothole-road-prediction.jpg)](examples/pothole-road-prediction.jpg) | Model 1 outlines a visible damaged region with 3.67% image coverage and 31.9% confidence. This is an illustrative prediction; the mask has no annotated reference for this photograph. |
| [![Pothole-free road](examples/clear-road-false-positive.jpg)](examples/clear-road-false-positive.jpg) | [![False positive overlay](examples/clear-road-false-positive-prediction.jpg)](examples/clear-road-false-positive-prediction.jpg) | The model falsely detects a region on a manually verified pothole-free road. This illustrates a practical limitation. |
| [![Pothole-free road](examples/clear-road-zero.jpg)](examples/clear-road-zero.jpg) | [![Zero detections](examples/clear-road-zero-prediction.jpg)](examples/clear-road-zero-prediction.jpg) | Correctly produces zero detections and 0% coverage on this cleared image. |

All outputs were produced by the selected checkpoint. The first input is an independently sourced CC0 photograph, and the latter two are CC BY 4.0 HRP4K examples from the separate negative test. [Photo credits and modifications](examples/ATTRIBUTION.md). Prediction JSON files are in `examples/`.

## Dataset

- **Name and source** — [pothole-detection v2, by potdet](https://universe.roboflow.com/potdet/pothole-detection-o4ys9/dataset/2), 542 images with polygons. [HRP4K v1.01](https://doi.org/10.5281/zenodo.21941931), used for a separate 19-image pothole-free evaluation and 55 background development images in Experiment 3.
- **Why it fits** — Individual polygons allow segmentation of potholes rather than coarse bounding-box detection. Empty annotation files support evaluation on pothole-free roads.
- **Quality check** — Converted COCO JSON polygons to YOLO segmentation labels. All 542 images were audited; 59 source-name families and three exact pairs with differing label hashes were identified. Prioritized visual review, family and transformed-hash grouping produced a frozen 376/108/54 train/validation/test split with four exclusions. Of the retained photos, 28 training, seven validation and nine test images had manual review records. Structurally valid unreviewed labels are identified as such. Experiment 3 added 40 reviewed clean-road training images and 15 separate validation images, preserving the 54-image test and 19-image negative set.
- **Limitation** — Primary data have no originally empty labels; source-related scenes are common, and unknown geographic generalization, small defects, shadow, markings and vegetation cause errors. Duplicate hashes reduce leakage risk without guaranteeing that all related scenes are identified.
- **Usage terms** — Publishers declare CC BY 4.0 for the datasets. The primary export has uncertain image-by-image third-party rights, so the raw datasets, Roboflow example images and private manifests are omitted. The public demo photographs have separate attribution. [Data card](DATA_CARD.md) · [Licensing review](LICENSING.md).

## Model

- **Name and version** — Ultralytics [YOLO11n-seg](https://docs.ultralytics.com/models/yolo11/), package 8.3.159. [Download the selected Model 1 checkpoint](models/model1/best.pt) and [corresponding selection settings](models/model1/selection.json). All three [best checkpoints](models/README.md) and run configurations are included.
- **Why we chose it** — One nano model provides instance masks and reasonable CPU/browser inference performance. Its limited training coverage yields false alarms and missed potholes.
- **How we used it** — Fine-tuned from `yolo11n-seg.pt` on Colab GPU at 640 × 640, batch 8 and seed 212. Model 1 ran 17 of 20 allotted epochs; Model 2 ran 48 of 50; Model 3 ran 13 of 20 after adding clean-road examples. Each model used validation-only confidence selection. Model 1 was selected for its stronger independent segmentation AP and recall than Model 3 and stronger validation mask F1 than Model 2. Its confidence is 0.15 and NMS IoU 0.6. [Training and evaluation comparison](reports/results.md).

## How to run the project

**Browser demonstration.** Open the [live GitHub Pages website](https://fmszfahad-stack.github.io/sda-aie-212-capstone/), drop a JPG or PNG road photograph, and inspect the original image beside its overlay. Inference runs inside the visitor's browser, and the result includes count, confidence, pixel coverage and inference time.

**Run locally with Python, without training.** Clone this team repository, open its root and use Python 3.11. The checkpoints and settings are included in the repository.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
python -m pip install -r requirements-deployment.txt
python -m src.predict --weights models/model1/best.pt --image examples/pothole-road.jpg --output artifacts/prediction
```

Open `artifacts/prediction/prediction.png` and `prediction.json`. The report uses the saved confidence threshold. Replace the input with a different photo to run another prediction. The example produces one detection. An unreadable input returns an error; a valid image with no detections outputs zero and 0% coverage. The [Colab notebook](notebooks/roadcheck_colab.ipynb) provides a GPU-free alternative using the same weights.

**Build the site locally.** Install Node.js 24 and pnpm 11.25.0. From the repository root:

```sh
cd web
pnpm install --frozen-lockfile
pnpm test
pnpm build
cd ..
python web/serve_demo.py
```

Open `http://127.0.0.1:8765/`. The ONNX model and its metadata are included; the build copies the pinned WebAssembly runtime assets. [Deployment and verification details](web/README.md).

## Technical notes

- `src/coco.py`, `src/data.py` and `src/review.py` convert and validate polygons, prioritize manual review, group related images, and freeze audited releases. `src/controlled.py` supports the background-image experiment without changing the test sets.
- `src/train.py` fine-tunes a one-class segmenter; `src/evaluate.py` matches instances and calculates mask AP, precision, recall, F1 and coverage error. `src/predict.py` runs inference on new images from saved weights.
- A fixed 640 × 640 RGB letterbox tensor is passed to the FP32 ONNX export. The browser decodes the model's boxes, scores and mask coefficients, applies NMS, reconstructs instance masks and removes padding at the original image resolution. Coverage is the percentage of image pixels in the union of the predicted masks. It cannot estimate physical size, depth or road safety.
- `src/deploy.py` exports and checks the model. `web/src/` implements the browser frontend and `web/verify-browser.cjs` tests real-image consistency. Source code, fine-tuned checkpoints and model export are available under [AGPL-3.0](LICENSE), with applicable [third-party notices](LICENSING.md).

## Evaluation

- **Examples checked** — 54 group-separated primary test images (54 labeled instances), and 19 independently reviewed pothole-free HRP4K images. They were held aside from training and confidence selection. Model 2 has saved validation results only.
- **Comparison** — One-to-one mask matches at IoU ≥0.50. Report mask mAP50 and mAP50–95, precision, recall, F1 and count of extra/missed predictions. Separately report negative image false-positive rate.
- **Observed result** — Model 1 achieved mask mAP50 39.43%, mask mAP50–95 20.54%, 23 true positives, 73 false positives and 31 misses. It made 35 false detections on 15 of 19 clean photos. Model 3 made zero clean-road false detections but its independent mAP50 fell to 23.90% and recall to 31.48%. Both models used their own validation-selected operating point. [Full results and evidence](reports/results.md).
- **One case we examined** — The [cleared HRP4K road](examples/clear-road-false-positive.jpg) had an empty reference label, but [Model 1 outlined pavement](examples/clear-road-false-positive-prediction.jpg). Markings, shadows, vegetation and changes in texture can resemble defects. The example and the independent false-positive rate demonstrate the need for human review.

The exported model measured 11.05 MiB and passed Python/ONNX/browser consistency on eight actual photographs. The original local browser median was 436 ms on an AMD Ryzen 5 3600 CPU. Fresh Python prediction and invalid/zero input handling passed. These are local deployment measurements, not a claim of high accuracy.

## What we would improve

Improve training coverage of accurately annotated genuine potholes and background scenes, especially difficult shadows, markings and local road surfaces. The controlled background experiment reduced false alarms, but also lowered independent pothole recall and AP. Future label review and evaluation should investigate this trade-off with new independently collected examples. The capstone model and test sets are frozen.

**Proposed model selection and evaluation protocol**

| Stage | Method | Outcome |
| --- | --- | --- |
| Validation | Compare Model 1 and Model 3 on a common held-out validation set using predefined mask mAP50–95 and false-positive criteria. | Select the model and calibrate its confidence threshold. |
| Final testing | Evaluate the selected model with fixed settings on an independent, untouched test set. | Measure final segmentation performance and generalization. |
| Deployment | Export the evaluated model to ONNX and verify prediction consistency. | Deploy the validated model through the web application. |

This protocol would strengthen experimental rigor by reserving test data exclusively for final evaluation. The current experiments used different validation sets, and test performance informed the selection of Model 1. A fresh independent test set would therefore be required to obtain an unbiased estimate of final-model performance.

---

Developed as part of **SDA-AIE-212 — Computer Vision Systems Development**  
[SDAIA Academy](https://github.com/SDAIAAcademy)
